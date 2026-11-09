"""Shared wall-clock deadline for gated correction, reusable tubes and certification.

Cooperative cancellation: stop between stages/payloads and give Clarabel the
remaining solve time. Setup and a native kernel can overrun; late results are
rejected rather than reported as successful budgeted outputs.
"""
import time

class BudgetExpired(RuntimeError):
    pass

def remaining(deadline,stage):
    seconds=deadline-time.perf_counter()
    if seconds<=0:raise BudgetExpired(stage)
    return seconds

def segment_tubes(sc,psis,centers,pairs,deltas,deadline,cap=150.):
    import numpy as np
    import cvxpy as cp
    import scipy.sparse as spr
    import expand_method as em
    N,M=sc.N,sc.M
    remaining(deadline,'tube_setup')
    X=np.asarray(centers,float);eps=np.full((M,N+1),cap)
    for i,j in pairs:
        remaining(deadline,'tube_corridor_construction')
        dist,_=em._seg_closest(X[i]-X[j]);surplus=dist-deltas[i,j]
        point=np.full(N+1,np.inf)
        point[:-1]=np.minimum(point[:-1],surplus);point[1:]=np.minimum(point[1:],surplus)
        eps[i]=np.minimum(eps[i],.5*point);eps[j]=np.minimum(eps[j],.5*point)
    if eps[:,1:N].min() < -1e-6:return None,'reference segment violates separation'
    eps=np.clip(eps,0.,cap)
    A,b=em._dyn_sparse(sc,psis,0,N)
    scaling=np.ones(9*N+6);scaling[6*(N+1):]=sc.payloads[0].m
    common=A@spr.diags(scaling)
    z=cp.Variable(9*N+6)
    R=cp.reshape(z[:3*(N+1)],(N+1,3),order='C')
    q=cp.reshape(z[6*(N+1):],(N,3),order='C')
    boundary=cp.Parameter(12);center=cp.Parameter((N-1,3));radius=cp.Parameter(N-1,nonneg=True)
    rhs=cp.hstack([boundary,np.zeros(len(b)-12)])
    problem=cp.Problem(cp.Minimize(cp.sum(cp.norm(q,2,axis=1))),
        [common@z==rhs,cp.norm(R[1:N]-center,2,axis=1)<=radius])
    assert problem.is_dpp()
    # Include canonicalization in the deadline, rather than treating setup as free.
    boundary.value=np.concatenate([sc.payloads[0].x0.r,sc.payloads[0].x0.v,sc.payloads[0].xf.r,sc.payloads[0].xf.v])
    center.value=X[0,1:N];radius.value=eps[0,1:N]
    problem.get_problem_data('CLARABEL')
    fuel=0.;paths=[]
    for j,p in enumerate(sc.payloads):
        remaining(deadline,'tube_optimization')
        boundary.value=np.concatenate([p.x0.r,p.x0.v,p.xf.r,p.xf.v])
        center.value=X[j,1:N];radius.value=eps[j,1:N]
        problem.solve(solver='CLARABEL',warm_start=False,time_limit=remaining(deadline,'tube_optimization'))
        remaining(deadline,'tube_optimization')
        if problem.status not in ('optimal','optimal_inaccurate'):return None,f'payload {j} {problem.status}'
        fuel+=p.m*float(problem.value);paths.append(np.asarray(R.value).copy())
    return fuel,paths

def select_tent_order(sc,psis,nominal,pairs,targets,deltas,deadline):
    """Compare three certified tent corrections; no tube solves in selection."""
    import numpy as np
    import gated_tent as gt
    from tent_release import reconstruct
    start=time.perf_counter();mass=[p.m for p in sc.payloads]
    key=lambda pair:mass[pair[0]]+mass[pair[1]]
    orders=[('index',pairs),('increasing_combined_mass',sorted(pairs,key=key)),
            ('decreasing_combined_mass',sorted(pairs,key=key,reverse=True))]
    candidates=[];best=None
    for label,order in orders:
        remaining(deadline,'tent_order_selection')
        t=time.perf_counter()
        centers,gate=gt.deconflict(nominal,order,targets,masses=mass,variant='gated',
            budget_s=remaining(deadline,'tent_order_selection'),deltas=deltas,
            segment_aware=True,window=5,engine='numba')
        trial=dict(order=label,gate_status=gate['status'],sweeps=gate['sweeps'],
            gate_seconds=time.perf_counter()-t,certified=False,reconstructed_fuel=None)
        candidates.append(trial)
        remaining(deadline,'tent_order_selection')
        if centers is None:continue
        cert=gt.certify(centers,pairs,deltas)
        remaining(deadline,'tent_order_scoring')
        trial['certified']=bool(cert['seg_certified'])
        if not trial['certified']:continue
        _,force=reconstruct(sc,psis,centers)
        score=float(np.linalg.norm(force,axis=2).sum())
        remaining(deadline,'tent_order_scoring')
        if not np.isfinite(score):continue
        trial['reconstructed_fuel']=score
        if best is None or score<best[0]:best=(score,centers,gate,label)
    metadata=dict(criterion='minimum reconstructed pre-tube sum of force norms',
        candidates=candidates,seconds=time.perf_counter()-start,
        selected_order=None if best is None else best[3],
        selected_score=None if best is None else best[0])
    if best is None:
        return None,dict(status='no_certified_order',sweeps=0,worst=float('inf')),metadata
    return best[1],best[2],metadata

def run(sc,psis,refs,deltas,*,lower,budget,bench,start=None,variable_headroom=False,headroom_ramp_seconds=50.,lighter_first_tent=False,compare_tent_orders=False):
    import numpy as np
    start=time.perf_counter() if start is None else start
    deadline=start+budget
    if lighter_first_tent and compare_tent_orders:raise ValueError('choose lighter_first_tent or compare_tent_orders, not both')
    row=dict(J_tubes=None,J_tubes_safe=None,safe_tubes=False,seg_safe_tubes=False,
        tubes_status='no_result',inflation_attempts=[],t_relax=0.,t_tubes=0.,
        gated_tent=True,gated_window=5,mass_based_push=True,
        mass_squared_push=False,analytical_release=False,headroom_mode='variable' if variable_headroom else 'constant',
        headroom_initial_m=10.,headroom_ramp_seconds=headroom_ramp_seconds if variable_headroom else 0.,
        lighter_first_tent=bool(lighter_first_tent),tent_pair_order='increasing_combined_mass' if lighter_first_tent else 'index',
        compare_tent_orders=bool(compare_tent_orders),
        tube_type='segment',tube_optimizer='reusable_parameterized_socp',
        budget_version='whole-tent-tube-v1',budget_scope='shared deadline: setup, gated correction, tube optimization, verification')
    stage='setup'
    try:
        import gated_tent as gt
        pairs=list(zip(*np.triu_indices(sc.M,1)));nominal=np.asarray([r['r'] for r in refs])
        tent_pairs=sorted(pairs,key=lambda pair:sc.payloads[pair[0]].m+sc.payloads[pair[1]].m) if lighter_first_tent else pairs
        for headroom in (10.,20.):
            stage='gated_correction'
            extra=bench.headroom_schedule(sc.N,sc.dt,headroom,variable=variable_headroom,ramp_seconds=headroom_ramp_seconds)
            targets=({(i,j):deltas[i,j]+extra[2:sc.N] for i,j in pairs} if variable_headroom else
                     {(i,j):float(deltas[i,j]+headroom) for i,j in pairs})
            t=time.perf_counter()
            selection=None
            if compare_tent_orders:
                centers,gate,selection=select_tent_order(sc,psis,nominal,pairs,targets,deltas,deadline)
                row.update(tent_pair_order=selection['selected_order'],tent_order_selection=selection)
            else:
                centers,gate=gt.deconflict(nominal,tent_pairs,targets,masses=[p.m for p in sc.payloads],
                    variant='gated',budget_s=remaining(deadline,stage),deltas=deltas,segment_aware=True,
                    window=5,engine='numba')
            elapsed=time.perf_counter()-t;row['t_relax']+=elapsed
            detail=dict(headroom=headroom,t_relax=elapsed,gate_status=gate['status'],
                sweeps=gate['sweeps'],residual=float(gate['worst']),
                headroom_max_applied_m=float(extra[2:sc.N].max()),
                headroom_first_movable_m=float(extra[2]),headroom_last_movable_m=float(extra[sc.N-1]))
            row['inflation_attempts'].append(detail)
            if selection is not None:detail['tent_order_selection']=selection
            remaining(deadline,stage)
            if centers is None:row['tubes_status']='relax_failed';break
            stage='tube_optimization';t=time.perf_counter()
            try:fuel,positions=segment_tubes(sc,psis,centers,pairs,deltas,deadline)
            finally:
                elapsed=time.perf_counter()-t;row['t_tubes']+=elapsed;detail['t_tubes']=elapsed
            if fuel is None:row['tubes_status']='tube_solve_failed';detail['tube_failure']=str(positions);continue
            stage='verification';remaining(deadline,stage)
            check=bench.node_check(positions,deltas)
            remaining(deadline,stage)
            safe=bool(check['node_safe'] and check['seg_safe'])
            row.update(J_tubes=float(fuel),J_tubes_safe=float(fuel) if safe else None,
                safe_tubes=safe,seg_safe_tubes=check['seg_safe'],seg_margin_tubes=check['seg_margin'],
                tubes_status='safe' if safe else 'unsafe',headroom=headroom)
            break
    except BudgetExpired as exc:
        row.update(tubes_status='budget_timeout',timeout_stage=str(exc))
    except Exception as exc:
        row.update(tubes_status='error',error_tubes=str(exc))
    row['t_inflation_tubes_total']=time.perf_counter()-start
    # No partially optimized fleet or late certificate is a returned safe output.
    if row['t_inflation_tubes_total']>budget:
        row.update(tubes_status='budget_timeout',timeout_stage=row.get('timeout_stage',stage),
            J_tubes=None,J_tubes_safe=None,safe_tubes=False,seg_safe_tubes=False)
    return row
