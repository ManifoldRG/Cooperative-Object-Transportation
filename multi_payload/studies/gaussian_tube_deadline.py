"""Mass-weighted Gaussian correction plus reusable segment-safe tubes.

Adds cooperative deadline checks to the original two-phase Gaussian sweeps.
Pair corrections split inversely by physical payload mass, as in gated tent.
Segment-aware Gaussian corrections are enabled by default in run().
The legacy node-only path remains available for controlled comparisons.
"""
import time
import numpy as np
from scipy.ndimage import gaussian_filter1d
from gated_tube_deadline import BudgetExpired, remaining, segment_tubes


def relax(nominal, pairs, targets, deadline, sigma=1.5, max_sweeps=5000,
          alpha=.25, tol=.1, masses=None, engine='numba',deltas=None):
    M, nodes, _ = nominal.shape
    N = nodes - 1
    mass = np.ones(M) if masses is None else np.asarray(masses, dtype=float)
    if mass.shape != (M,) or not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ValueError('masses must contain one positive finite value per payload')
    mass = mass / mass.max()
    if engine not in ('numba','numpy'):
        raise ValueError('engine must be numba or numpy')
    if deltas is not None:
        from gaussian_segment_correction import relax_segments
        return relax_segments(nominal,pairs,targets,deadline,sigma=sigma,max_sweeps=max_sweeps,
                              alpha=alpha,tol=tol,mass=mass,deltas=deltas,engine=engine)
    x = np.array(nominal, dtype=float, copy=True, order='C')
    if engine == 'numba':
        from gaussian_numba import project_block
        pair_array = np.asarray(pairs,dtype=np.int64).reshape(-1,2)
        target_array = np.asarray([targets[j,l] for j,l in pairs],dtype=float)

    def sweep(smooth):
        worst = 0.
        if engine == 'numba':
            # Deadline checks between short serial blocks preserve pair ordering.
            for begin in range(0,len(pairs),256):
                remaining(deadline,'gaussian_correction')
                worst = max(worst,project_block(x,pair_array,target_array,mass,
                                               begin,min(begin+256,len(pairs))))
            remaining(deadline,'gaussian_correction')
            if smooth:
                # SciPy's Gaussian filter is already compiled. One batched call
                # retains its reflect boundary rule, kernel and truncation.
                u = x-nominal
                u = (1-alpha)*u + alpha*gaussian_filter1d(u,sigma=sigma,axis=1)
                u[:,[0,1,N]] = 0.
                x[:] = nominal+u
            remaining(deadline,'gaussian_correction')
            return worst
        for j, l in pairs:
            remaining(deadline, 'gaussian_correction')
            d = x[j][2:N] - x[l][2:N]
            dist = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
            need = targets[j, l] - dist
            mask = need > 0
            if mask.any():
                worst = max(worst, float(need[mask].max()))
                g = d[mask] / dist[mask, None]
                total = mass[j] + mass[l]
                x[j][2:N][mask] += mass[l]/total * need[mask, None] * g
                x[l][2:N][mask] -= mass[j]/total * need[mask, None] * g
        if smooth:
            for j in range(M):
                remaining(deadline, 'gaussian_correction')
                u = x[j] - nominal[j]
                u = (1-alpha)*u + alpha*gaussian_filter1d(u, sigma=sigma, axis=0)
                u[[0, 1, N]] = 0.
                x[j] = nominal[j] + u
        return worst

    sweeps, worst = 0, np.inf
    while sweeps < 800 and worst >= 1.:
        worst = sweep(True)
        sweeps += 1
    while sweeps < max_sweeps and worst >= tol:
        worst = sweep(False)
        sweeps += 1
    return (x if worst < tol else None), sweeps, float(worst)


def run(sc, psis, refs, deltas, *, lower, budget, bench, start=None, sigma=1.5, engine='numba',segment_aware=True):
    start = time.perf_counter() if start is None else start
    deadline = start + budget
    stage = 'setup'
    row = dict(J_tubes=None, J_tubes_safe=None, safe_tubes=False, seg_safe_tubes=False,
        tubes_status='no_result', inflation_attempts=[], t_relax=0., t_tubes=0.,
        profile='gauss', inflation_sigma=sigma, inflation_sigma_units='nodes',
        mass_based_push=True, separation_weighting='inverse_physical_mass',
        algorithm_version='segment-aware-mass-weighted-gaussian-v2' if segment_aware else 'mass-weighted-gaussian-v1',
        gaussian_segment_aware=segment_aware,segment_buffer_m=.1 if segment_aware else None,
        gated_tent=False,tube_type='segment',gaussian_engine=engine,
        gaussian_kernel_version=('serial-segment-v2' if segment_aware else 'serial-block-v1') if engine=='numba' else None,
        tube_optimizer='reusable_parameterized_socp', budget_version='whole-gaussian-tube-v1',
        budget_scope='shared deadline: setup, Gaussian correction, tube optimization, verification')
    try:
        remaining(deadline, stage)
        pairs = list(zip(*np.triu_indices(sc.M, 1)))
        nominal = np.asarray([r['r'] for r in refs])
        for headroom in (10., 20.):
            stage = 'gaussian_correction'
            targets = {(i, j): float(deltas[i, j]+headroom) for i, j in pairs}
            t = time.perf_counter()
            try:
                centers, sweeps, residual = relax(nominal, pairs, targets, deadline, sigma=sigma,
                                                 masses=[p.m for p in sc.payloads],engine=engine,
                                                 deltas=deltas if segment_aware else None)
            finally:
                row['t_relax'] += time.perf_counter()-t
            detail = dict(headroom=headroom, sweeps=sweeps, residual=residual)
            row['inflation_attempts'].append(detail)
            if centers is None:
                row['tubes_status'] = 'relax_failed'
                detail['correction_failure']='node or segment clearance not certified within sweep limit'
                break
            if segment_aware:
                stage='gaussian_reference_verification'
                remaining(deadline,stage)
                certificate=bench.node_check(centers,deltas)
                remaining(deadline,stage)
                detail.update(reference_segment_margin_m=certificate['seg_margin'],
                              reference_node_safe=certificate['node_safe'],reference_segment_safe=certificate['seg_safe'])
                if not (certificate['node_safe'] and certificate['seg_safe']):
                    row['tubes_status']='reference_verification_failed'
                    break
            stage = 'tube_optimization'
            t = time.perf_counter()
            try:
                fuel, positions = segment_tubes(sc, psis, centers, pairs, deltas, deadline)
            finally:
                row['t_tubes'] += time.perf_counter()-t
            if fuel is None:
                row['tubes_status'] = 'tube_solve_failed'
                detail['tube_failure'] = str(positions)
                continue
            stage = 'verification'
            remaining(deadline, stage)
            check = bench.node_check(positions, deltas)
            remaining(deadline, stage)
            safe = bool(check['node_safe'] and check['seg_safe'])
            row.update(J_tubes=float(fuel), J_tubes_safe=float(fuel) if safe else None,
                safe_tubes=safe, seg_safe_tubes=check['seg_safe'], seg_margin_tubes=check['seg_margin'],
                tubes_status='safe' if safe else 'unsafe', headroom=headroom)
            break
    except BudgetExpired as exc:
        row.update(tubes_status='budget_timeout', timeout_stage=str(exc))
    except Exception as exc:
        row.update(tubes_status='error', error_tubes=str(exc))
    row['t_inflation_tubes_total'] = time.perf_counter()-start
    if row['t_inflation_tubes_total'] > budget:
        row.update(tubes_status='budget_timeout', timeout_stage=row.get('timeout_stage', stage),
                   J_tubes=None, J_tubes_safe=None, safe_tubes=False, seg_safe_tubes=False)
    return row
