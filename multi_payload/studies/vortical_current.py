"""Position-only nonlinear SCP benchmark for gated tents in a vortical current.

Run --quick for one sphere M=10 case, or --suite for the 80-case campaign.
See vortical_current_README.md for modeling choices and reproduction limits.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import scipy.sparse as sp
import cvxpy as cp

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
import gated_tent as gt
from multi_payload import scenario


@dataclass
class VortexField:
    centers: np.ndarray
    circulation: np.ndarray
    core: float = 90.0
    cc: float = 4e-4
    cd: float = 2e-3
    linearization_floor: float = 1e-3

    def current(self, r, jacobian=False):
        """b=sum Gamma/(2pi) (1-exp(-q/a^2))/q * (-dy,dx,0).

        a=90 m is the exponential core parameter, not the peak-speed radius.
        The analytic limits at the vortex axis avoid division by zero.
        """
        r = np.asarray(r, float)
        d = r[..., None, :2] - self.centers
        q = np.sum(d*d, axis=-1)
        x = q/self.core**2
        small = x < 1e-5
        h = np.empty_like(q)
        hp = np.empty_like(q)
        h[small] = (1-x[small]/2+x[small]**2/6)/self.core**2
        hp[small] = (-.5+x[small]/3-x[small]**2/8)/self.core**4
        h[~small] = -np.expm1(-x[~small])/q[~small]
        hp[~small] = ((x[~small]+1)*np.exp(-x[~small])-1)/q[~small]**2
        turn = np.stack([-d[..., 1], d[..., 0]], axis=-1)
        g = self.circulation/(2*np.pi)
        b = np.zeros_like(r)
        b[..., :2] = np.sum((g*h)[..., None]*turn, axis=-2)
        if not jacobian:
            return b
        J = np.zeros(r.shape[:-1]+(3, 3))
        rot = np.array([[0., -1.], [1., 0.]])
        terms = h[..., None, None]*rot + 2*hp[..., None, None]*turn[..., :, None]*d[..., None, :]
        J[..., :2, :2] = np.sum(g[..., None, None]*terms, axis=-3)
        return b, J

    def drift(self, r, v, jacobian=False):
        b, Db = self.current(r, True) if jacobian else (self.current(r), None)
        nu = np.asarray(v)-b
        speed = np.linalg.norm(nu, axis=-1)
        # The floor belongs ONLY in the linearization, not in the true drift.
        unit = np.divide(nu, speed[..., None], out=np.zeros_like(nu), where=speed[..., None] > 0)
        f = -self.cc*unit-self.cd*speed[..., None]*nu
        if not jacobian:
            return f
        s = np.maximum(speed, self.linearization_floor)
        eye = np.eye(3)
        outer = nu[..., :, None]*nu[..., None, :]
        Dv = -self.cc*(eye/s[..., None, None]-outer/s[..., None, None]**3)
        Dv -= self.cd*(s[..., None, None]*eye+outer/s[..., None, None])
        return f, -Dv@Db, Dv


def make_field(seed=1, target_peak=2.7):
    rng = np.random.default_rng(seed)
    field = VortexField(rng.uniform(-900, 900, (40, 2)), rng.choice([-1., 1.], 40))
    grid = np.linspace(-900, 900, 121)
    x, y = np.meshgrid(grid, grid)
    probes = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], axis=-1)
    speeds = np.linalg.norm(field.current(probes), axis=1)
    field.circulation *= target_peak/speeds.max()
    speeds *= target_peak/speeds.max()
    return field, dict(calibration_grid=121, calibration_square_m=1800.,
                       sampled_peak_m_s=float(speeds.max()), sampled_mean_m_s=float(speeds.mean()))


def velocity(r, dt):
    """Forward-Euler velocities; v_N=0 is the specified terminal velocity."""
    r = np.asarray(r)
    h = np.asarray(dt, float)
    divisor = h[..., None] if h.ndim else h
    return np.concatenate([np.diff(r, axis=-2)/divisor, np.zeros_like(r[..., :1, :])], axis=-2)


def exact_inputs(r, dt, field):
    v = velocity(r, dt)
    h = np.asarray(dt, float)
    divisor = h[..., None] if h.ndim else h
    return np.diff(v, axis=-2)/divisor-field.drift(r[..., :-1, :], v[..., :-1, :])


def fuel(r, dt, field, masses):
    return float(np.sum(np.asarray(dt)*np.asarray(masses)[:, None]*np.linalg.norm(exact_inputs(r, dt, field), axis=-1)))


def rollout(r0, u, dt, field):
    """Independent nonlinear forward-Euler rollout, with no position resets."""
    r = np.asarray(r0, float).copy()
    v = np.zeros_like(r)
    rs, vs = [r.copy()], [v.copy()]
    for k in range(u.shape[1]):
        a = u[:, k]+field.drift(r, v)
        h = float(dt) if np.ndim(dt) == 0 else float(dt[k])
        r, v = r+h*v, v+h*a
        rs.append(r.copy())
        vs.append(v.copy())
    return np.stack(rs, axis=1), np.stack(vs, axis=1)


def segment_distances(r):
    i, j = np.triu_indices(len(r), 1)
    dist, alpha, closest, edge = gt._segment_geometry(r[i]-r[j])
    return i, j, dist, alpha, closest, edge


def verify(r, starts, goals, dt, field, masses, deltas):
    i, j, dist, *_ = segment_distances(r)
    u = exact_inputs(r, dt, field)
    rr, vv = rollout(starts, u, dt, field)
    _, _, rd, *_ = segment_distances(rr)
    margin = float(np.min(dist-deltas[i, j, None]))
    rollout_margin = float(np.min(rd-deltas[i, j, None]))
    position_error = float(np.max(np.linalg.norm(rr-r, axis=-1)))
    start_error = float(np.max(np.linalg.norm(r[:, 0]-starts, axis=-1)))
    terminal_error = float(np.max(np.linalg.norm(rr[:, -1]-goals, axis=-1)))
    rest_error = float(max(np.linalg.norm(velocity(r, dt)[:, 0], axis=-1).max(),
                           np.linalg.norm(vv[:, -1], axis=-1).max()))
    safe = margin >= -1e-6 and rollout_margin >= -1e-6
    dynamics_ok = position_error < 1e-4 and terminal_error < 1e-4 and start_error < 1e-6 and rest_error < 1e-6
    return dict(safe=bool(safe and dynamics_ok), segment_safe=bool(safe), dynamics_ok=bool(dynamics_ok),
                min_segment_margin_m=margin, rollout_min_segment_margin_m=rollout_margin,
                rollout_position_error_m=position_error, terminal_position_error_m=terminal_error,
                rest_velocity_error_m_s=rest_error, fuel_N_s=fuel(r, dt, field, masses),
                max_acceleration_m_s2=float(np.linalg.norm(u, axis=-1).max()),
                verification_model='forward Euler plus exact piecewise-linear segment clearance; not continuous ODE')


def segment_corridors(centers, deltas, cap=150.):
    """One radius per node shared by adjacent segments; triangle inequality.

    eps_i(k)+eps_j(k) <= segment surplus at both ends certifies every
    interpolated point of that segment, even when agents optimize independently.
    """
    eps = np.full(centers.shape[:2], cap)
    i, j, dist, *_ = segment_distances(centers)
    surplus = dist-deltas[i, j, None]
    if surplus.min() < -1e-6:
        raise ValueError('Cannot build corridors around unsafe tent centers')
    for p, (a, b) in enumerate(zip(i, j)):
        per_node = np.full(centers.shape[1], np.inf)
        per_node[:-1] = np.minimum(per_node[:-1], surplus[p])
        per_node[1:] = np.minimum(per_node[1:], surplus[p])
        eps[a] = np.minimum(eps[a], .5*per_node)
        eps[b] = np.minimum(eps[b], .5*per_node)
    return np.maximum(eps, 0.)


class PositionSCP:
    """Reusable conic model: linearize the exact input map, optimize positions.

    Dynamics are eliminated algebraically, so true inputs are reconstructed
    after EVERY trial, never replaced by their affine approximation.
    """
    def __init__(self, starts, goals, N, dt, masses, deltas=None, centers=None, radii=None):
        self.M, self.N = len(starts), N
        self.dt = np.broadcast_to(np.asarray(dt, float), (N,)).copy()
        if not np.isfinite(self.dt).all() or np.any(self.dt <= 0):
            raise ValueError('Interval lengths must be finite and positive')
        M, K, L = self.M, N+1, self.M*N
        self.masses = np.asarray(masses)
        self.deltas = deltas
        self.centers = None if centers is None else np.asarray(centers)
        self.radii = None if radii is None else np.asarray(radii)
        self.starts, self.goals = np.asarray(starts), np.asarray(goals)
        self.R = cp.Variable((M*K, 3))
        self.bar = cp.Parameter((M*K, 3))
        self.tr = cp.Parameter(nonneg=True)
        S = sp.lil_matrix((L, M*K))
        V = sp.lil_matrix((L, M*K))
        A = sp.lil_matrix((L, M*K))
        for j in range(M):
            for k in range(N):
                row, col = j*N+k, j*K+k
                S[row, col] = 1
                h = self.dt[k]
                V[row, col:col+2] = [-1/h, 1/h]
                if k < N-1:
                    g = self.dt[k+1]
                    A[row, col:col+3] = [1/h**2, -1/h**2-1/(h*g), 1/(h*g)]
                else:  # v_N=0 rather than a nonexistent r_{N+1}
                    A[row, col:col+2] = [1/h**2, -1/h**2]
        self.S, self.V, self.A = S.tocsr(), V.tocsr(), A.tocsr()
        self.Ar = [cp.Parameter((L, 3)) for _ in range(3)]
        self.Av = [cp.Parameter((L, 3)) for _ in range(3)]
        self.c = cp.Parameter((L, 3))
        rp, vp = self.S@self.R, self.V@self.R
        affine_drift = self.c+cp.vstack([
            cp.sum(cp.multiply(self.Ar[a], rp), axis=1)+cp.sum(cp.multiply(self.Av[a], vp), axis=1)
            for a in range(3)]).T
        self.U = self.A@self.R-affine_drift
        self.cost = cp.sum(cp.multiply(np.repeat(self.masses, N)*np.tile(self.dt, M), cp.norm(self.U, axis=1)))
        idx = np.arange(M)*K
        cons = [self.R[idx] == starts, self.R[idx+1] == starts, self.R[idx+N] == goals,
                cp.abs(self.R-self.bar) <= self.tr]
        if centers is not None:
            movable = np.array([j*K+k for j in range(M) for k in range(2, N)])
            cons += [cp.norm(self.R[movable]-np.asarray(centers).reshape(-1, 3)[movable], axis=1)
                     <= np.asarray(radii).ravel()[movable]]
        self.plane = None
        objective = self.cost
        if deltas is not None and M > 1:
            i, j = np.triu_indices(M, 1)
            self.pi, self.pj = i, j
            a = (i[:, None]*K+np.arange(N)).ravel()
            b = (j[:, None]*K+np.arange(N)).ravel()
            count = len(a)
            self.plane = cp.Parameter((count, 3))
            self.slack = cp.Variable(count, nonneg=True)
            sep = np.repeat(deltas[i, j], N)
            for offset in (0, 1):
                proj = cp.sum(cp.multiply(self.plane, self.R[a+offset]-self.R[b+offset]), axis=1)
                cons += [proj+self.slack >= sep]
            objective += 1e4*cp.sum(self.slack)
        self.problem = cp.Problem(cp.Minimize(objective), cons)
        assert self.problem.is_dpp()

    def linearize(self, r, field):
        x = r.reshape(-1, 3)
        rp, vp = self.S@x, self.V@x
        f, Ar, Av = field.drift(rp, vp, True)
        for a in range(3):
            self.Ar[a].value, self.Av[a].value = Ar[:, a], Av[:, a]
        self.c.value = f-np.einsum('nij,nj->ni', Ar, rp)-np.einsum('nij,nj->ni', Av, vp)
        self.bar.value = x
        if self.plane is not None:
            *_, closest, edge = segment_distances(r)
            self.plane.value = gt._segment_normals(closest, edge).reshape(-1, 3)

    def merit(self, r, field):
        value = fuel(r, self.dt, field, self.masses)
        if self.plane is not None:
            i, j, dist, *_ = segment_distances(r)
            value += 1e4*np.maximum(self.deltas[i, j, None]-dist, 0).sum()
        return float(value)

    def feasible(self, r):
        if self.centers is not None:
            excess = np.linalg.norm(r-self.centers, axis=-1)-self.radii
            if excess[:, 2:self.N].max(initial=0.) > 1e-6:
                return False
        if self.plane is None:
            return True
        i, j, dist, *_ = segment_distances(r)
        return bool(np.min(dist-self.deltas[i, j, None]) >= -1e-6)

    def solve(self, initial, field, budget=3600., max_iters=300, relative_tol=.001):
        start = time.perf_counter()
        r = np.array(initial, float)
        r[:, 0] = r[:, 1] = self.starts
        r[:, -1] = self.goals
        best = r.copy() if self.feasible(r) else None
        best_cost = fuel(r, self.dt, field, self.masses) if best is not None else np.inf
        tr, history, status = 30., [], 'iteration_limit'
        for it in range(max_iters):
            if time.perf_counter()-start >= budget:
                status = 'budget_timeout'
                break
            self.linearize(r, field)
            self.tr.value = tr
            before = self.merit(r, field)
            remaining = budget-(time.perf_counter()-start)
            if remaining <= 0:
                status = 'budget_timeout'
                break
            try:
                self.problem.solve(solver='CLARABEL', warm_start=True, time_limit=remaining,
                                   tol_gap_abs=1e-7, tol_feas=1e-8, tol_gap_rel=1e-8)
            except cp.error.SolverError:
                status = 'solver_failed'
                break
            # A late iterate is never treated as a successful budgeted solve.
            if time.perf_counter()-start > budget:
                status = 'budget_timeout'
                break
            if self.problem.status not in ('optimal', 'optimal_inaccurate') or self.R.value is None:
                status = 'solver_'+str(self.problem.status)
                break
            trial = self.R.value.reshape(self.M, self.N+1, 3).copy()
            trial[:, 0] = trial[:, 1] = self.starts
            trial[:, -1] = self.goals
            after = self.merit(trial, field)
            predicted = before-float(self.problem.value)
            actual = before-after
            ratio = actual/max(predicted, 1e-12)
            accept = actual > 0 and ratio > .05
            safe = self.feasible(trial)
            cost = fuel(trial, self.dt, field, self.masses)
            # A feasible trial may be retained even when the merit gate rejects it.
            if safe and cost < best_cost:
                best, best_cost = trial.copy(), cost
            history.append(dict(iteration=it+1, accepted=bool(accept), trust_m=tr,
                                exact_fuel_N_s=cost, merit=after, ratio=float(ratio), feasible=safe))
            if accept:
                r = trial
                if safe and actual/max(abs(before), 1.) < relative_tol:
                    status = 'converged'
                    break
                if ratio > .75:
                    tr = min(90., 1.5*tr)
            else:
                # For a smooth stationary feasible point the conic model gives
                # vanishing predicted improvement. Do not confuse a bad model
                # (large predicted decrease but no true decrease) with convergence.
                if self.feasible(r) and 0 <= predicted < relative_tol*max(abs(before), 1.):
                    status = 'converged'
                    break
                tr *= .5
                if tr < 1e-5:
                    status = 'trust_region_stalled'
                    break
        return best, dict(status=status, iterations=len(history), seconds=time.perf_counter()-start,
                          converged=status == 'converged', history=history)



def make_scenario(layout, M, seed, N, tf, radius=None):
    if radius is None:
        radius = ({10:141., 20:900., 40:1300.}.get(M, 900.*np.sqrt(M/20)) if layout == 'sphere'
                  else {20:500., 40:630.}.get(M, 500.*max(1., M/20)**(1/3)))
    sc = scenario.generate('random_seq', M=M, n_points=8, seed=seed, N=N, tf=tf,
                           ring_radius=max(500., radius), max_tries=10000)
    if layout == 'random':
        # Redraw with the actual requested ball radius, retaining native bodies.
        sc = scenario.generate('random_seq', M=M, n_points=8, seed=seed, N=N, tf=tf,
                               ring_radius=radius, max_tries=10000)
    else:
        k = np.arange(M)
        z = 1-2*(k+.5)/M
        theta = k*np.pi*(3-np.sqrt(5))
        points = radius*np.stack([np.sqrt(1-z*z)*np.cos(theta), np.sqrt(1-z*z)*np.sin(theta), z], axis=1)
        Q, _ = np.linalg.qr(np.random.default_rng(seed+77).normal(size=(3, 3)))
        points = points@Q
        for j, p in enumerate(sc.payloads):
            p.x0.r, p.xf.r = points[j], -points[j]
    starts = np.array([p.x0.r for p in sc.payloads])
    goals = np.array([p.xf.r for p in sc.payloads])
    deltas = pairwise_clearances([p.extent for p in sc.payloads])
    pairs = list(zip(*np.triu_indices(M, 1)))
    if any(np.linalg.norm(x[i]-x[j]) < deltas[i, j] for x in (starts, goals) for i, j in pairs):
        raise ValueError('Unsafe endpoints; enlarge --radius')
    return sc, starts, goals, deltas, float(radius)


def pairwise_clearances(radii):
    """Payload enclosing radii plus a 10 m pairwise clearance margin."""
    radii = np.asarray(radii, float)
    if radii.ndim != 1 or not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError('Invalid payload radii')
    delta = radii[:, None] + radii[None, :] + 10.
    np.fill_diagonal(delta, 0.)
    return delta


def _remaining(deadline):
    left = deadline - time.perf_counter()
    if left <= 0:
        raise TimeoutError('method budget exhausted')
    return left


def interpolate_paths(paths, old_times, new_times):
    return np.asarray([[np.interp(new_times, old_times, row[:, d])
                        for d in range(3)] for row in paths]).transpose(0, 2, 1)


def run_prepared_case(data, out=None, *, seed=1, compare=True, budget=3600.,
                      max_iters=300, window=10, headroom=10., relative_tol=.001,
                      node_tol=.1, kappa=.001, max_refinements=5,
                      max_nodes=2000, max_sweeps=100000):
    """Run current GT and centralized SCP from frozen independent nominals.

    Both methods use GT's final grid and the same final-grid nominals. Extra
    nominal solves after refinement count against GT's total pipeline budget.
    Initial nominal preparation and JIT warmup are excluded from method times.
    """
    if not np.isfinite(budget) or budget <= 0 or max_iters < 1 or not np.isfinite(relative_tol) or relative_tol <= 0:
        raise ValueError('Invalid solver budget, iteration cap or tolerance')
    data = {k:np.asarray(v).copy() for k,v in data.items()}
    nominal = data['nominal'].copy()
    M, K = nominal.shape[:2]
    delta = pairwise_clearances(data['radii'])
    field = VortexField(data['vortex_centers'], data['vortex_circulation'])
    old_times = np.arange(K) * float(data['dt'])
    times = old_times.copy()
    starts, goals, masses = data['starts'], data['goals'], data['masses']
    before = time.perf_counter()
    gt.warmup_refined()
    row = dict(benchmark_version='vortical-current-refined-v2', M=M, seed=seed,
               initial_intervals=K-1, nominal_is_global_lower_bound=False,
               jit_seconds_excluded=time.perf_counter()-before,
               settings=dict(window=window, headroom_m=headroom, node_tol_m=node_tol,
                             kappa=kappa, budget_s=budget, scp_relative_tol=relative_tol,
                             clearance_rule='rho_i + rho_j + 10 m'))
    i,j,dist,*_ = segment_distances(nominal)
    row['nominal_conflicting_pairs'] = int(np.any(dist < delta[i,j,None]-1e-6, axis=1).sum())
    paths = dict(nominal_initial=data['nominal'], initial_times=old_times,
                 starts=starts, goals=goals, masses=masses, radii=data['radii'],
                 deltas=delta, vortex_centers=field.centers,
                 vortex_circulation=field.circulation)
    gt_result = dict(status='started', safe=False, converged=False)
    begin = time.perf_counter()
    deadline = begin + budget
    stage = 'correction'
    try:
        centers, times, pinned, gate = gt.deconflict_refined(
            nominal, times, delta, masses, seed=100000+seed, window=window,
            kappa=kappa, headroom=headroom, tol=node_tol,
            max_sweeps=max_sweeps, max_refinements=max_refinements,
            max_nodes=max_nodes, budget_s=_remaining(deadline))
        gt_result.update(gate=gate, deconfliction_seconds=gate['seconds'],
                         refinement_levels=gate['refinement_levels'],
                         final_intervals=len(times)-1,
                         fallback_steps=sum(x['fallback_steps'] for x in gate['levels']))
        paths.update(centers=centers, pinned=pinned)
        nominal = interpolate_paths(data['nominal'], old_times, times)
        if gate['status'] != 'certified':
            gt_result['status'] = 'correction_'+gate['status']
        else:
            _remaining(deadline)
            stage = 'final_grid_nominals'
            gt_result['final_grid_nominal_seconds'] = 0.
            if len(times) != K:
                before = time.perf_counter()
                nominals, infos = [], []
                for j in range(M):
                    model = PositionSCP(starts[j:j+1], goals[j:j+1], len(times)-1,
                                        np.diff(times), masses[j:j+1])
                    r, info = model.solve(nominal[j:j+1], field,
                                          budget=_remaining(deadline), max_iters=max_iters,
                                          relative_tol=relative_tol)
                    _remaining(deadline)
                    if r is None or not info['converged']:
                        raise RuntimeError(f'Final-grid nominal {j}: '+info['status'])
                    nominals.append(r[0]); infos.append(info)
                nominal = np.asarray(nominals)
                gt_result.update(final_grid_nominal_seconds=time.perf_counter()-before,
                                 final_grid_nominal_info=infos)
            stage = 'corridor_optimization'
            before = time.perf_counter()
            eps = segment_corridors(centers, delta, cap=150.)
            solved, infos = [], []
            for j in range(M):
                model = PositionSCP(starts[j:j+1], goals[j:j+1], len(times)-1,
                                    np.diff(times), masses[j:j+1],
                                    centers=centers[j:j+1], radii=eps[j:j+1])
                r, info = model.solve(centers[j:j+1], field,
                                      budget=_remaining(deadline), max_iters=max_iters,
                                      relative_tol=relative_tol)
                infos.append(info); _remaining(deadline)
                if r is None:
                    raise RuntimeError(f'Corridor {j}: '+info['status'])
                solved.append(r[0])
            final = np.asarray(solved)
            gt_result.update(corridor_seconds=time.perf_counter()-before,
                             corridor_agents=infos,
                             converged=all(x['converged'] for x in infos))
            stage = 'verification'
            gt_result.update(verify(final, starts, goals, np.diff(times), field, masses, delta))
            gt_result['status'] = 'verified' if gt_result['safe'] else 'verification_failed'
            paths.update(gated=final, corridor_radii=eps,
                         gated_inputs=exact_inputs(final, np.diff(times), field))
            _remaining(deadline)
    except TimeoutError as exc:
        gt_result.update(status='time_budget', safe=False, converged=False,
                         error=str(exc), failure_stage=stage)
    except Exception as exc:
        gt_result.update(status='error', safe=False, converged=False,
                         error=f'{type(exc).__name__}: {exc}', failure_stage=stage)
    gt_result['seconds'] = gt_result['post_nominal_seconds'] = time.perf_counter()-begin
    if gt_result['seconds'] > budget:
        gt_result.update(status='time_budget', safe=False, converged=False)
    gt_result['fuel_N_s'] = gt_result.get('fuel_N_s') if gt_result['safe'] else None
    row['gated_tent'] = gt_result
    paths.update(times=times, dt=np.diff(times), nominal=nominal, nominal_final=nominal)
    row['final_intervals'] = len(times)-1
    if out is not None:
        out = Path(out); out.mkdir(parents=True, exist_ok=True)
        (out/'progress.json').write_text(json.dumps(row, indent=2, allow_nan=False))
    if compare:
        central_result = dict(safe=False, converged=False, status='started', common_grid=True)
        begin = time.perf_counter(); deadline = begin + budget
        try:
            model = PositionSCP(starts, goals, len(times)-1, np.diff(times), masses, deltas=delta)
            central, info = model.solve(nominal, field, budget=_remaining(deadline),
                                        max_iters=max_iters, relative_tol=relative_tol)
            central_result.update(info)
            _remaining(deadline)
            if central is not None:
                central_result.update(verify(central, starts, goals, np.diff(times), field, masses, delta))
                _remaining(deadline)
                paths.update(centralized=central,
                             centralized_inputs=exact_inputs(central, np.diff(times), field))
        except TimeoutError as exc:
            central_result.update(status='time_budget', safe=False, converged=False, error=str(exc))
        except Exception as exc:
            central_result.update(status='error', safe=False, converged=False,
                                  error=f'{type(exc).__name__}: {exc}')
        central_result['seconds'] = time.perf_counter()-begin
        if central_result['seconds'] > budget:
            central_result.update(status='time_budget', safe=False, converged=False)
        central_result['fuel_N_s'] = central_result.get('fuel_N_s') if central_result['safe'] else None
        row['centralized_scp'] = central_result
        if gt_result['safe'] and central_result['safe']:
            row['gt_over_scp_fuel'] = gt_result['fuel_N_s']/central_result['fuel_N_s']
    if out is not None:
        np.savez_compressed(out/'trajectories.npz', **paths)
        (out/'result.json').write_text(json.dumps(row, indent=2, allow_nan=False))
    return row


def run_case(layout, M, seed, out, *, N=30, tf=1000., radius=None, compare=True,
             budget=3600., max_iters=300, animate=False, window=10,
             headroom=10., relative_tol=.001):
    sc, starts, goals, delta, radius = make_scenario(layout, M, seed, N, tf, radius)
    masses = np.array([p.m for p in sc.payloads]); dt = tf/N
    field, stats = make_field(seed+10000)
    t = np.linspace(0, 1, N+1)
    straight = starts[:,None] + t[None,:,None]*(goals-starts)[:,None]
    straight[:,1] = starts
    nominals, infos = [], []
    begin = time.perf_counter(); deadline = begin + budget
    for j in range(M):
        model = PositionSCP(starts[j:j+1], goals[j:j+1], N, dt, masses[j:j+1])
        r, info = model.solve(straight[j:j+1], field, budget=_remaining(deadline),
                              max_iters=max_iters, relative_tol=relative_tol)
        _remaining(deadline)
        if r is None or not info['converged']:
            raise RuntimeError(f'No converged nominal for payload {j}: '+info['status'])
        nominals.append(r[0]); infos.append(info)
    nominal = np.asarray(nominals)
    preparation = dict(seconds=time.perf_counter()-begin, payloads=infos,
                       total_fuel_N_s=fuel(nominal, dt, field, masses))
    data = dict(nominal=nominal, starts=starts, goals=goals, masses=masses,
                radii=np.array([p.extent for p in sc.payloads]), dt=dt,
                vortex_centers=field.centers, vortex_circulation=field.circulation)
    row = run_prepared_case(data, out, seed=seed, compare=compare, budget=budget,
                            max_iters=max_iters, window=window, headroom=headroom,
                            relative_tol=relative_tol)
    row.update(layout=layout, radius_m=radius, tf_s=tf, field=stats, nominals=preparation)
    (Path(out)/'result.json').write_text(json.dumps(row, indent=2, allow_nan=False))
    if animate and row['gated_tent'].get('safe'):
        from vortical_current_animation import render
        with np.load(Path(out)/'trajectories.npz') as f:
            render(out, f['gated'], f['nominal'], field, tf, f['deltas'], row, times=f['times'])
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quick', action='store_true', help='One sphere M=10 case (default)')
    p.add_argument('--suite', action='store_true', help='80 cases: 4 layout/size classes x 20 seeds')
    p.add_argument('--layout', choices=['sphere', 'random'], default='sphere')
    p.add_argument('--M', type=int, default=10)
    p.add_argument('--seeds', type=int, nargs='+', default=[1])
    p.add_argument('--N', type=int, default=30)
    p.add_argument('--tf', type=float, default=1000.)
    p.add_argument('--radius', type=float)
    p.add_argument('--budget', type=float, default=3600.)
    p.add_argument('--max-iters', type=int, default=300)
    p.add_argument('--window', type=int, default=10)
    p.add_argument('--headroom', type=float, default=10.)
    p.add_argument('--scp-relative-tol', type=float, default=.001)
    p.add_argument('--frozen-input', type=Path, help='Replay a saved inputs.npz with shared initial nominals')
    p.add_argument('--skip-central', action='store_true')
    p.add_argument('--animate', action='store_true')
    p.add_argument('--out', type=Path, default=Path(__file__).parent/'vortical_current_refined_results')
    a = p.parse_args()
    if a.M < 2 or a.N < 3 or a.max_iters < 1 or not np.isfinite(a.tf) or a.tf <= 0 or not np.isfinite(a.budget) or a.budget <= 0:
        p.error('Require M>=2, N>=3, positive finite tf/budget and max-iters>=1')
    if a.radius is not None and (not np.isfinite(a.radius) or a.radius <= 0):
        p.error('radius must be positive and finite')
    if a.suite and a.quick:
        p.error('Choose --quick or --suite')
    if a.window < 1 or not np.isfinite(a.headroom) or a.headroom <= .1 or not np.isfinite(a.scp_relative_tol) or a.scp_relative_tol <= 0:
        p.error('Require window>=1, headroom>0.1 and positive finite SCP tolerance')
    if a.frozen_input:
        with np.load(a.frozen_input) as f:
            data = {k:f[k].copy() for k in f.files}
        row = run_prepared_case(data, a.out, seed=a.seeds[0], compare=not a.skip_central,
                                budget=a.budget, max_iters=a.max_iters, window=a.window,
                                headroom=a.headroom, relative_tol=a.scp_relative_tol)
        print(json.dumps(dict(gt_status=row['gated_tent']['status'],
                              scp_status=row.get('centralized_scp', {}).get('status'),
                              fuel_ratio=row.get('gt_over_scp_fuel'))), flush=True)
        return
    cases = ([(layout, M, seed) for layout, sizes in [('random', [20, 40]), ('sphere', [20, 40])]
              for M in sizes for seed in range(1, 21)] if a.suite else [(a.layout, a.M, seed) for seed in a.seeds])
    rows = []
    a.out.mkdir(parents=True, exist_ok=True)
    for layout, M, seed in cases:
        print(f'Running {layout} M={M} seed={seed}', flush=True)
        folder = a.out/f'{layout}_M{M}_seed{seed}'
        try:
            row = run_case(layout, M, seed, folder, N=a.N, tf=a.tf, radius=a.radius,
                           compare=not a.skip_central, budget=a.budget, max_iters=a.max_iters,
                           animate=a.animate and len(rows) == 0, window=a.window,
                           headroom=a.headroom, relative_tol=a.scp_relative_tol)
        except Exception as exc:
            row = dict(layout=layout, M=M, seed=seed, status='error',
                       error=f'{type(exc).__name__}: {exc}')
            folder.mkdir(parents=True, exist_ok=True)
            (folder/'result.json').write_text(json.dumps(row, indent=2))
        rows.append(row)
        (a.out/'summary.json').write_text(json.dumps(rows, indent=2, allow_nan=False))
        print(json.dumps(dict(case=folder.name, gt_status=row.get('gated_tent', {}).get('status', row.get('status')),
                              error=row.get('error'), gt_fuel=row.get('gated_tent', {}).get('fuel_N_s'),
                              scp_status=row.get('centralized_scp', {}).get('status'),
                              fuel_ratio=row.get('gt_over_scp_fuel'))), flush=True)


if __name__ == '__main__':
    try:
        main()
    except SystemExit as exc:
        exit_code = exc.code if isinstance(exc.code, int) else 1
    except Exception:
        import traceback
        traceback.print_exc()
        exit_code = 1
    else:
        exit_code = 0
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)  # Match the studies' workaround for native-library teardown.
