"""Run the paper's actual simulations using the selected Manifold repository.

Fresh scenarios and nominals; no archived inputs or support folders required.
Default: 2240 orbital method runs plus 160 nonlinear method runs. Use --check
to validate without solving, or --smoke for one case from each experiment.
"""
from pathlib import Path
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import importlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

SCRIPT_DIR=Path(__file__).resolve().parent
ROOT=SCRIPT_DIR
COUNTS=[20,40,70,100,150,200,300,500]
METHODS=['gt_balls','gt_planes','gaussian','scp']
_handles=[]


# Required orbital support is embedded so this script is independently movable.
EMBEDDED_MODULES={
    'orbital_socp': "\n".join([
        '"""Nonuniform explicit-Euler orbital SOCPs and piecewise-linear corridors.',
        '',
        'Forces are in N, fuel is sum(dt_k * ||F_k||_2) in N s. Reusable',
        'parameterized problems include their initial canonicalization in setup timing.',
        '"""',
        'from time import perf_counter',
        'import numpy as np',
        'import scipy.sparse as sparse',
        'import cvxpy as cp',
        'from gated_tent_numba import refined_segment_certificate as segment_certificate',
        '',
        '',
        'class BudgetExpired(RuntimeError):',
        '    pass',
        '',
        '',
        'def remaining(deadline):',
        '    left=deadline-perf_counter()',
        "    if left<=0:raise BudgetExpired('shared method deadline')",
        '    return left',
        '',
        '',
        'def matrices(times,psis):',
        '    times=np.asarray(times,float);psis=np.asarray(psis,float)',
        '    steps=np.diff(times);n=len(steps)',
        '    if n<2 or not np.isfinite(times).all() or np.any(steps<=0) or psis.shape!=(n,3,6) or not np.isfinite(psis).all():',
        "        raise ValueError('Invalid grid or orbital matrices')",
        '    A=np.tile(np.eye(6),(n,1,1));A[:,:3,3:]=steps[:,None,None]*np.eye(3)',
        '    A[:,3:,:]+=steps[:,None,None]*psis',
        '    H=np.empty((6,3*n));Phi=np.eye(6)',
        '    for k in range(n-1,-1,-1):',
        '        H[:,3*k:3*k+3]=Phi[:,3:]*steps[k];Phi=Phi@A[k]',
        '    return A,H,Phi',
        '',
        '',
        'def propagate(initial,acceleration,A,times):',
        '    x=np.empty((len(times),6));x[0]=initial',
        '    for k,dt in enumerate(np.diff(times)):',
        '        x[k+1]=A[k]@x[k];x[k+1,3:]+=dt*acceleration[k]',
        '    return x',
        '',
        '',
        'def _solve(problem,deadline):',
        "    problem.solve(solver='CLARABEL',warm_start=False,time_limit=remaining(deadline),",
        '        tol_gap_abs=1e-8,tol_gap_rel=1e-8,tol_feas=1e-9,max_iter=250)',
        '    remaining(deadline)',
        "    if problem.status not in ('optimal','optimal_inaccurate'):",
        "        raise RuntimeError(f'SOCP status {problem.status}')",
        '',
        '',
        'class NominalModel:',
        '    """Endpoint SOCP, with a scaled dual-feasible numerical lower certificate."""',
        '    def __init__(self,times,psis):',
        '        self.times=np.asarray(times);self.dt=np.diff(times)',
        '        self.A,self.H,self.Phi=matrices(times,psis);n=len(self.dt)',
        '        self.q=cp.Variable((n,3));self.d=cp.Parameter(6)',
        "        self.eq=self.H@cp.reshape(self.q,(3*n,),order='C')==self.d",
        '        self.problem=cp.Problem(cp.Minimize(self.dt@cp.norm(self.q,2,axis=1)),[self.eq])',
        "        self.d.value=np.zeros(6);self.problem.get_problem_data('CLARABEL')",
        '',
        '    def solve(self,x0,xf,mass,deadline=np.inf):',
        "        if not np.isfinite(mass) or mass<=0:raise ValueError('Mass must be positive and finite')",
        '        self.d.value=np.asarray(xf)-self.Phi@x0;_solve(self.problem,deadline)',
        '        q=np.asarray(self.q.value).copy();x=propagate(x0,q,self.A,self.times)',
        "        if not np.isfinite(q).all() or not np.isfinite(x).all():raise RuntimeError('Nonfinite nominal solution')",
        '        error=float(np.max(np.abs(x[-1]-xf)))',
        "        if error>1e-5:raise RuntimeError(f'Nominal endpoint residual {error:g}')",
        '        lam=-np.asarray(self.eq.dual_value)',
        "        if not np.isfinite(lam).all():raise RuntimeError('Nonfinite nominal dual')",
        '        response=(self.H.T@lam).reshape(-1,3)',
        '        ratio=max(1.,float(np.max(np.linalg.norm(response,axis=1)/self.dt)))',
        '        lam=lam/(ratio*(1+1e-9))',
        '        lower=mass*max(0.,float(self.d.value@lam))',
        '        fuel=mass*float(self.dt@np.linalg.norm(q,axis=1))',
        "        if lower>fuel+1e-5:raise RuntimeError('Invalid nominal primal/dual ordering')",
        '        return dict(r=x[:,:3],v=x[:,3:],F=mass*q,fuel=fuel,lower=lower,',
        '                    endpoint_residual=error,dual_lambda=lam,',
        '                    dual_ratio=float(np.max(np.linalg.norm((self.H.T@lam).reshape(-1,3),axis=1)/self.dt)),',
        '                    status=self.problem.status)',
        '',
        '',
        'def dynamics_constraint(times,A):',
        '    """Sparse equality over [all r, all v, all accelerations]."""',
        '    n=len(times)-1;nv=3*(n+1);rows=[];cols=[];values=[]',
        '    def add(row,col,value):',
        '        if value!=0:rows.append(row);cols.append(col);values.append(value)',
        '    for block,(offset,k) in enumerate(((0,0),(nv,0),(0,n),(nv,n))):',
        '        for d in range(3):add(3*block+d,offset+3*k+d,1.)',
        '    for k,dt in enumerate(np.diff(times)):',
        '        for d in range(6):',
        '            row=12+6*k+d;offset=0 if d<3 else nv;component=d%3',
        '            add(row,offset+3*(k+1)+component,1.)',
        '            for j in range(6):add(row,(0 if j<3 else nv)+3*k+j%3,-A[k,d,j])',
        '            if d>=3:add(row,2*nv+3*k+component,-dt)',
        '    return sparse.csc_matrix((values,(rows,cols)),shape=(12+6*n,2*nv+3*n))',
        '',
        '',
        "def corridors(centers,delta,kind='balls',cap=150.,deadline=np.inf):",
        '    X=np.asarray(centers,float);m,nodes,_=X.shape',
        "    if cap<=0 or kind not in ('balls','planes'):raise ValueError('Invalid corridor settings')",
        '    radii=np.full((m,nodes),cap);walls=[[] for _ in X]',
        '    for i in range(m):',
        '        remaining(deadline)',
        '        for j in range(i+1,m):',
        '            a=X[i,:-1]-X[j,:-1];e=X[i,1:]-X[j,1:]-a',
        '            ee=np.sum(e*e,axis=1);alpha=np.clip(-np.sum(a*e,axis=1)/np.maximum(ee,1e-300),0,1)',
        '            closest=a+alpha[:,None]*e;dist=np.linalg.norm(closest,axis=1);surplus=dist-delta[i,j]',
        "            if np.min(surplus)<-1e-6:raise RuntimeError('Unsafe corrected reference')",
        "            if kind=='balls':",
        '                point=np.r_[surplus,np.inf];point[1:]=np.minimum(point[1:],surplus)',
        '                radii[i]=np.minimum(radii[i],.5*point);radii[j]=np.minimum(radii[j],.5*point)',
        '            else:',
        '                for k in np.flatnonzero(surplus<2*cap+1e-6):',
        '                    normal=closest[k]/dist[k]',
        '                    for node in (k,k+1):',
        '                        if node in (0,nodes-1):continue',
        '                        mid=(X[i,node]+X[j,node])/2',
        '                        walls[i].append((int(node),normal.copy(),float(normal@mid+delta[i,j]/2)))',
        '                        walls[j].append((int(node),-normal.copy(),float(-normal@mid+delta[i,j]/2)))',
        '    return np.maximum(radii,0.),walls',
        '',
        '',
        'class CorridorModel:',
        '    """One reusable SOCP for all masses/boundaries on a given refined grid."""',
        '    def __init__(self,times,psis,wall_nodes=()):',
        '        self.times=np.asarray(times);self.dt=np.diff(times);n=len(self.dt);nv=3*(n+1)',
        '        self.A,_,_=matrices(times,psis);self.equalities=dynamics_constraint(times,self.A)',
        "        self.z=cp.Variable(2*nv+3*n);self.r=cp.reshape(self.z[:nv],(n+1,3),order='C')",
        "        self.q=cp.reshape(self.z[2*nv:],(n,3),order='C');self.boundary=cp.Parameter(12)",
        '        self.center=cp.Parameter((n-1,3));self.radius=cp.Parameter(n-1,nonneg=True)',
        '        rhs=cp.hstack([self.boundary,np.zeros(6*n)])',
        '        constraints=[self.equalities@self.z==rhs,cp.norm(self.r[1:n]-self.center,2,axis=1)<=self.radius]',
        '        self.wall_nodes=np.asarray(wall_nodes,dtype=int)',
        '        self.wall_offsets=np.r_[0,np.cumsum(np.bincount(self.wall_nodes,minlength=n+1))]',
        '        if len(wall_nodes):',
        '            # Fixed row-to-node indexing, three parameterized coefficients per',
        '            # wall. Zero padded rows are 0 >= 0, not a dense walls x states map.',
        '            self.wall_normal=cp.Parameter((len(wall_nodes),3));self.wall_rhs=cp.Parameter(len(wall_nodes))',
        '            constraints.append(cp.sum(cp.multiply(self.wall_normal,self.r[self.wall_nodes]),axis=1)>=self.wall_rhs)',
        '            self.wall_normal.value=np.zeros((len(wall_nodes),3));self.wall_rhs.value=np.zeros(len(wall_nodes))',
        '        self.problem=cp.Problem(cp.Minimize(self.dt@cp.norm(self.q,2,axis=1)),constraints)',
        '        self.boundary.value=np.zeros(12);self.center.value=np.zeros((n-1,3));self.radius.value=np.ones(n-1)',
        "        if not self.problem.is_dpp():raise RuntimeError('Expected a reusable DPP SOCP')",
        "        self.problem.get_problem_data('CLARABEL')",
        '',
        '    def solve(self,x0,xf,mass,centers,radii,walls=(),deadline=np.inf):',
        '        n=len(self.dt);self.boundary.value=np.r_[x0[:3],x0[3:],xf[:3],xf[3:]]',
        '        self.center.value=centers[1:n];self.radius.value=radii[1:n]',
        '        if len(self.wall_nodes):',
        '            normals=np.zeros((len(self.wall_nodes),3));lower=np.zeros(len(self.wall_nodes));used=np.zeros(n+1,dtype=int)',
        '            for node,normal,bound in walls:',
        '                row=self.wall_offsets[node]+used[node];used[node]+=1',
        "                if row>=self.wall_offsets[node+1]:raise ValueError('Insufficient reusable wall slots')",
        '                normals[row]=normal;lower[row]=bound',
        '            self.wall_normal.value=normals;self.wall_rhs.value=lower',
        "        elif len(walls):raise ValueError('Walls supplied to a model with no wall slots')",
        '        _solve(self.problem,deadline);z=np.asarray(self.z.value).copy()',
        "        if not np.isfinite(z).all():raise RuntimeError('Nonfinite corridor solution')",
        '        r=z[:3*(n+1)].reshape(-1,3);v=z[3*(n+1):6*(n+1)].reshape(-1,3);q=z[6*(n+1):].reshape(-1,3)',
        '        eq_error=float(np.max(np.abs(self.equalities@z-np.r_[self.boundary.value,np.zeros(6*n)])))',
        '        ball_error=float(np.max(np.linalg.norm(r[1:n]-centers[1:n],axis=1)-radii[1:n]))',
        '        wall_error=max([lower-normal@r[node] for node,normal,lower in walls]+[0.])',
        "        if max(eq_error,ball_error,wall_error)>1e-5:raise RuntimeError(f'Invalid corridor solution: {eq_error}, {ball_error}, {wall_error}')",
        '        return dict(r=r,v=v,F=mass*q,fuel=mass*float(self.dt@np.linalg.norm(q,axis=1)),',
        '                    equality_residual=eq_error,corridor_residual=max(0.,ball_error,wall_error),status=self.problem.status)',
        '',
        '',
        "def solve_corridors(times,psis,boundaries,masses,centers,delta,kind='balls',cap=150.,deadline=np.inf):",
        '    start=perf_counter();radii,walls=corridors(centers,delta,kind,cap,deadline)',
        '    counts=np.array([np.bincount([node for node,_,_ in entries],minlength=len(times)) for entries in walls])',
        "    wall_nodes=np.repeat(np.arange(len(times)),counts.max(axis=0)) if kind=='planes' else []",
        '    model=CorridorModel(times,psis,wall_nodes)',
        '    setup=perf_counter()-start;remaining(deadline);solutions=[]',
        '    for j,(x0,xf) in enumerate(boundaries):',
        '        solutions.append(model.solve(x0,xf,masses[j],centers[j],radii[j],walls[j],deadline))',
        "    paths=np.array([s['r'] for s in solutions]);pairs=np.array(np.triu_indices(len(paths),1)).T.copy()",
        '    margins=segment_certificate(paths,pairs,delta);remaining(deadline)',
        '    return solutions,dict(seconds=perf_counter()-start,setup_seconds=setup,kind=kind,',
        '        minimum_clearance_margin=float(margins.min()),safe=bool(margins.min()>=-1e-6),',
        "        maximum_dynamics_residual=max(s['equality_residual'] for s in solutions),",
        "        maximum_corridor_residual=max(s['corridor_residual'] for s in solutions),",
        "        fuel_Ns=sum(s['fuel'] for s in solutions),max_wall_rows=max(map(len,walls)))",
    ]),
    'orbital_gt': "\n".join([
        '"""Original GT orbital orchestration bound to the selected Manifold code."""',
        'from time import perf_counter',
        'import numpy as np',
        'from gated_tent import deconflict_refined as deconflict',
        'from .orbital_socp import NominalModel, solve_corridors, remaining, BudgetExpired',
        '',
        'def psi_at(sc,times):',
        '    from spacecraft_libraries.new_opts import th_psi_matrix',
        '    return np.array([np.asarray(th_psi_matrix(sc.mu,sc.a,sc.e,float(t)))[3:6,:] for t in times[:-1]])',
        '',
        '',
        'def nominals(times,psis,boundaries,masses,deadline=np.inf):',
        '    start=perf_counter();model=NominalModel(times,psis);solutions=[]',
        '    for (x0,xf),mass in zip(boundaries,masses):solutions.append(model.solve(x0,xf,mass,deadline))',
        '    return solutions,perf_counter()-start',
        '',
        '',
        'def save_paths(path,times,reference,solutions,nominal,delta,masses,pinned,nominal_times=None):',
        '    if nominal_times is None:nominal_times=times',
        '    np.savez_compressed(path,times=times,corrected_reference=reference,',
        "        positions=np.array([s['r'] for s in solutions]) if solutions else np.empty((0,len(times),3)),",
        "        velocities=np.array([s['v'] for s in solutions]) if solutions else np.empty((0,len(times),3)),",
        "        forces=np.array([s['F'] for s in solutions]) if solutions else np.empty((0,len(times)-1,3)),",
        "        nominal_times=nominal_times,nominal_positions=np.array([s['r'] for s in nominal]),",
        "        nominal_velocities=np.array([s['v'] for s in nominal]),",
        "        nominal_forces=np.array([s['F'] for s in nominal]),",
        "        nominal_dual_lambdas=np.array([s['dual_lambda'] for s in nominal]),",
        "        nominal_primal_fuel_Ns=np.array([s['fuel'] for s in nominal]),",
        "        nominal_dual_lower_Ns=np.array([s['lower'] for s in nominal]),",
        '        masses=masses,deltas=delta,pinned=pinned)',
        '',
        '',
        'def run_gt(args,sc,delta,boundaries,masses,initial,window,kind,file):',
        '    start=perf_counter();deadline=start+args.budget;times=np.linspace(0,sc.tf,sc.N+1)',
        "    reference=np.array([s['r'] for s in initial]);row=dict(status='started',safe=False,window=window,corridor=kind,",
        "        initial_intervals=sc.N,initial_nodes=sc.N+1,method=f'GT_W{window}_{kind}',",
        "        nominal_lower_initial_Ns=sum(s['lower'] for s in initial),nominal_lower_final_Ns=None,fuel_Ns=None,gap_pct=None)",
        "    nominal=initial;nominal_times=times.copy();solutions=[];pinned=np.array([0,1,sc.N]);stage='correction'",
        '    try:',
        '        reference,times,pinned,detail=deconflict(reference,times,delta,masses,',
        '            seed=args.pair_seed+args.current_seed,window=window,kappa=args.kappa,headroom=args.headroom,',
        '            tol=args.node_tol,max_refinements=args.max_refinements,max_nodes=args.max_nodes,',
        '            max_sweeps=args.max_sweeps,budget_s=remaining(deadline),segment_pushes=not args.no_segment_pushes)',
        "        row.update(correction=detail,correction_seconds=detail['seconds'],refinement_levels=detail['refinement_levels'],",
        "            final_intervals=len(times)-1,final_nodes=len(times),node_iterations=sum(s['accepted_iterations'] for s in detail['levels']))",
        "        if detail['status']!='certified':row['status']=detail['status'];return row",
        "        stage='recompute_final_grid_nominals';psis=psi_at(sc,times);remaining(deadline)",
        "        if detail['refinement_levels']:",
        '            nominal,seconds=nominals(times,psis,boundaries,masses,deadline)',
        '            nominal_times=times.copy()',
        '        else:seconds=0.',
        "        lower=sum(s['lower'] for s in nominal)",
        '        row.update(final_grid_nominal_seconds=seconds,nominal_lower_final_Ns=lower,',
        "                   nominal_primal_final_Ns=sum(s['fuel'] for s in nominal))",
        "        stage='corridor_optimization'",
        '        solutions,corridor=solve_corridors(times,psis,boundaries,masses,reference,delta,kind=kind,cap=args.cap,deadline=deadline)',
        "        row.update(corridor_result=corridor,corridor_seconds=corridor['seconds'],fuel_Ns=corridor['fuel_Ns'],safe=corridor['safe'],",
        "            minimum_clearance_margin=corridor['minimum_clearance_margin'],",
        "            gap_pct=100*(corridor['fuel_Ns']/lower-1) if corridor['safe'] and lower>0 else None,",
        "            status='verified' if corridor['safe'] else 'unsafe')",
        '        remaining(deadline)',
        "    except BudgetExpired as exc:row.update(status='time_budget',safe=False,gap_pct=None,error=str(exc),failure_stage=stage)",
        "    except Exception as exc:row.update(status='error',safe=False,gap_pct=None,error=str(exc),failure_stage=stage)",
        '    finally:',
        "        row['seconds']=perf_counter()-start",
        "        row.setdefault('final_intervals',len(times)-1);row.setdefault('final_nodes',len(times))",
        "        row.setdefault('refinement_levels',0)",
        "        if row['seconds']>args.budget:row.update(status='time_budget',safe=False,gap_pct=None,failure_stage=stage)",
        '        # Failed correction states are retained too, never presented as safe plans.',
        '        save_paths(file,times,reference,solutions,nominal,delta,masses,pinned,nominal_times)',
        "        row['trajectory_file']=str(file)",
        '    return row',
    ]),
    'segment_alternating_planes': "\n".join([
        '"""Segment-safe alternating planes with nearby-pair constraint generation.',
        '',
        'Each outer iteration fixes its normals. Pairs within clearance + 50 m seed the',
        'active set; omitted pairs that violate physical segment clearance are added and',
        'the subproblem is re-solved before accepting a trajectory. All physical pairs',
        'are checked. This screening policy does not impose every omitted fixed plane.',
        '"""',
        'from __future__ import annotations',
        'import time',
        'import numpy as np',
        'import cvxpy as cp',
        'import route2_multi as r2',
        'import gated_tent as gt',
        '',
        '',
        'def segment_normals(positions, pairs):',
        '    normals = {}',
        '    for j, l in pairs:',
        '        _, _, closest, edge = gt._segment_geometry(positions[j] - positions[l])',
        '        normals[j, l] = gt._segment_normals(closest, edge)',
        '    return normals',
        '',
        '',
        'def segment_constraints(relative, normals, clearance):',
        '    return [cp.sum(cp.multiply(normals, relative[:-1]), axis=1) >= clearance,',
        '            cp.sum(cp.multiply(normals, relative[1:]), axis=1) >= clearance]',
        '',
        '',
        'def _nearby_pairs(positions, pairs, deltas, margin):',
        '    return {pair for pair in pairs',
        '            if float(gt._segment_geometry(positions[pair[0]] - positions[pair[1]])[0].min())',
        '            <= deltas[pair] + margin}',
        '',
        '',
        'def _violating_pairs(positions, pairs, deltas, tolerance=1e-6):',
        '    return {pair for pair in pairs',
        '            if float(gt._segment_geometry(positions[pair[0]] - positions[pair[1]])[0].min())',
        '            < deltas[pair] - tolerance}',
        '',
        '',
        'def alternate_segments(sc, psis, pairs, refs, deltas, iters=20, budget=80.,',
        '                       return_details=False, progress_callback=None, *,',
        '                       nearby_margin_m=50., relative_fuel_tol=1e-3):',
        '    """Return the best certified iterate; budget is a soft wall-clock limit.',
        '',
        '    Default convergence: <0.1% improvement relative to the previous safe cost.',
        '    Previously activated pairs remain active. New normals are computed only',
        '    after a completely checked safe outer iterate, never during cut generation.',
        '    No tent initialization, tube solve, elastic slack or dynamics change is added.',
        '    """',
        '    if iters < 1 or not np.isfinite(budget) or budget <= 0:',
        "        raise ValueError('require positive iterations and finite positive budget')",
        '    if not np.isfinite(nearby_margin_m) or nearby_margin_m < 0:',
        "        raise ValueError('nearby_margin_m must be finite and nonnegative')",
        '    if not np.isfinite(relative_fuel_tol) or relative_fuel_tol <= 0:',
        "        raise ValueError('relative_fuel_tol must be finite and positive')",
        '    if progress_callback is not None and not callable(progress_callback):',
        "        raise ValueError('progress_callback must be callable')",
        '    start = time.perf_counter()',
        '    pairs = sorted(set(tuple(sorted(pair)) for pair in pairs))',
        '    expected = set(zip(*np.triu_indices(sc.M, 1)))',
        '    if set(pairs) != expected:',
        "        raise ValueError('pairs must include every physical payload pair for full safety checking')",
        '    deltas = np.asarray(deltas, float)',
        "    positions = np.array([ref['r'] for ref in refs], dtype=float)",
        '    best, best_pos = None, None',
        '    history, iterations, capped = [], 0, False',
        '    init_seconds, init_fuel = 0., None',
        "    status = 'no_solution'",
        '    rejected_certificate = None',
        '    last_solver_status = None',
        '    active = set()',
        '    solve_history = []',
        '    initial_active_pairs = None',
        '    last_relative_improvement = None',
        '    solver_error = None',
        '',
        '    def checkpoint(certificate):',
        '        if progress_callback is not None:',
        '            progress_callback(dict(fuel=best, positions=best_pos, iterations=iterations,',
        '                certificate=certificate, fuel_history=list(history),',
        '                elapsed_seconds=time.perf_counter()-start))',
        '',
        '    def finish():',
        '        result = dict(fuel=best, positions=best_pos, iterations=iterations,',
        '            capped=capped, status=status, segment_aware=True,',
        "            initialization='independent_nominals', initialization_seconds=init_seconds,",
        '            initialization_fuel=init_fuel, initialization_gate_status=None,',
        '            fuel_history=history,',
        '            segment_certificate=gt.certify(best_pos, pairs, deltas) if best_pos is not None else None,',
        '            rejected_candidate_certificate=rejected_certificate, solver_status=last_solver_status,',
        '            relative_fuel_tolerance=relative_fuel_tol,',
        '            last_relative_fuel_improvement=last_relative_improvement,',
        '            nearby_margin_m=nearby_margin_m, all_pairs=len(pairs),',
        '            initial_active_pairs=initial_active_pairs or 0, active_pairs=len(active),',
        '            convex_solves=len(solve_history), constraint_generation_history=solve_history,',
        "            screening='nearby physical pairs plus missing segment violations',",
        "            full_pair_verification=True, solver_version=f'nearby-pairs-relative-{100*relative_fuel_tol:g}pct-v1',",
        '            total_seconds=time.perf_counter()-start)',
        "        if solver_error is not None:result['solver_error']=solver_error",
        '        return result if return_details else (best, iterations, capped)',
        '',
        '    cert = gt.certify(positions, pairs, deltas)',
        "    if cert['seg_certified']:",
        "        best = float(sum(np.linalg.norm(ref['F'], axis=1).sum() for ref in refs))",
        '        best_pos = positions.copy(); init_fuel = best; history.append(best)',
        '        init_seconds = time.perf_counter()-start',
        "        status = 'converged';checkpoint(cert)",
        '        return finish()',
        '    init_seconds = time.perf_counter()-start',
        '    rv = [(cp.Variable((sc.N+1, 3)), cp.Variable((sc.N+1, 3)), cp.Variable((sc.N, 3)))',
        '          for _ in range(sc.M)]',
        '    dynamics = []',
        '    for j,(r,v,force) in enumerate(rv):dynamics += r2._dyn(sc,psis,r,v,force,j)',
        '    objective = cp.Minimize(sum(cp.sum(cp.norm(force,2,axis=1)) for _,_,force in rv))',
        '    node_parameters, segment_parameters, pair_constraints = {}, {}, {}',
        '    problem = None',
        '',
        '    def activate(new_pairs, reference):',
        '        nonlocal problem',
        '        new_pairs = sorted(set(new_pairs)-active)',
        '        for j,l in new_pairs:',
        '            node = cp.Parameter((sc.N+1,3)); segment = cp.Parameter((sc.N,3))',
        '            node_parameters[j,l],segment_parameters[j,l] = node,segment',
        '            relative = rv[j][0]-rv[l][0]',
        '            pair_constraints[j,l] = [cp.sum(cp.multiply(node,relative),axis=1)>=deltas[j,l]]',
        '            pair_constraints[j,l] += segment_constraints(relative,segment,deltas[j,l])',
        '        active.update(new_pairs)',
        '        if new_pairs or problem is None:',
        '            constraints = dynamics + [c for pair in sorted(active) for c in pair_constraints[pair]]',
        '            problem = cp.Problem(objective,constraints)',
        '        # Evaluate newly added normals at the SAME outer reference.',
        '        if new_pairs:',
        '            node = r2.nominal_normals([dict(r=x) for x in reference],new_pairs,sc.N)',
        '            segment = segment_normals(reference,new_pairs)',
        '            for pair in new_pairs:',
        '                node_parameters[pair].value=node[pair]',
        '                segment_parameters[pair].value=segment[pair]',
        '',
        "    status = 'iteration_limit'",
        '    for it in range(iters):',
        '        if time.perf_counter()-start >= budget:',
        "            capped,status=True,'budget_capped';break",
        '        reference = positions if best_pos is None else best_pos',
        '        activate(_nearby_pairs(reference,pairs,deltas,nearby_margin_m),reference)',
        '        if initial_active_pairs is None:initial_active_pairs=len(active)',
        '        node = r2.nominal_normals([dict(r=x) for x in reference],sorted(active),sc.N)',
        '        segment = segment_normals(reference,sorted(active))',
        '        for pair in active:',
        '            node_parameters[pair].value=node[pair]',
        '            segment_parameters[pair].value=segment[pair]',
        '        completed = False',
        '        while True:',
        '            if time.perf_counter()-start >= budget:',
        "                capped,status=True,'budget_capped';break",
        '            solve_start=time.perf_counter();ok=False',
        '            try:',
        "                problem.solve(solver='CLARABEL',warm_start=True,ignore_dpp=True,",
        '                    tol_feas=1e-9,tol_gap_abs=1e-8,tol_gap_rel=1e-8)',
        '                last_solver_status=problem.status',
        "                ok=problem.status in ('optimal','optimal_inaccurate')",
        '            except cp.error.SolverError as exc:',
        "                last_solver_status='solver_error';solver_error=str(exc)",
        '            iterations=it+1',
        '            record=dict(outer_iteration=it+1,active_pairs=len(active),',
        '                scalar_clearance_rows=len(active)*(3*sc.N+1),',
        '                seconds=time.perf_counter()-solve_start,solver_status=last_solver_status)',
        '            solve_history.append(record)',
        '            if not ok:',
        "                status='solver_failed' if best is not None else 'no_solution';break",
        '            trial=np.array([np.asarray(r.value) for r,_,_ in rv])',
        '            if not np.isfinite(trial).all() or not np.isfinite(problem.value):',
        "                status='nonfinite_solution';break",
        '            cert=gt.certify(trial,pairs,deltas)',
        "            record['segment_certified']=bool(cert['seg_certified'])",
        "            if not cert['seg_certified']:",
        '                rejected_certificate=cert',
        '                missing=_violating_pairs(trial,pairs,deltas)-active',
        "                record['added_violating_pairs']=len(missing)",
        '                if not missing:',
        "                    status='segment_check_failed';break",
        '                activate(missing,reference)',
        '                continue',
        '            # Check the actual retained planes too, not merely solver status.',
        '            plane_violation=0.',
        '            for pair in active:',
        '                rel=trial[pair[0]]-trial[pair[1]];d=deltas[pair]',
        '                n=node_parameters[pair].value;s=segment_parameters[pair].value',
        '                plane_violation=max(plane_violation,',
        '                    float(np.max(d-np.sum(n*rel,axis=1),initial=0.)),',
        '                    float(np.max(d-np.sum(s*rel[:-1],axis=1),initial=0.)),',
        '                    float(np.max(d-np.sum(s*rel[1:],axis=1),initial=0.)))',
        "            record['active_plane_violation_m']=plane_violation",
        '            if plane_violation>1e-6:',
        "                status='constraint_check_failed';break",
        '            new=float(problem.value);previous=best',
        '            if previous is None or new<previous:',
        '                best,best_pos=new,trial;history.append(best);checkpoint(cert)',
        '            if previous is not None:',
        '                last_relative_improvement=(previous-new)/max(abs(previous),1e-12)',
        "            record['fuel']=new;record['relative_fuel_improvement']=last_relative_improvement",
        '            completed=True',
        '            if time.perf_counter()-start>=budget:',
        "                capped,status=True,'budget_capped'",
        '            elif last_relative_improvement is not None and last_relative_improvement<relative_fuel_tol:',
        "                status='converged'",
        '            break',
        "        if not completed or capped or status=='converged':break",
        '    return finish()',
    ]),
    'scenario_generation': "\n".join([
        '"""Fresh deterministic scenarios; no archived files are read."""',
        'from time import perf_counter',
        '',
        'def orbital_scenario(scenario,np,layout,m,seed):',
        '    radius=500.*(m/20.)**(1/3)',
        "    sc=scenario.generate('random_seq',M=m,n_points=8,n_agents=3*m,seed=seed,",
        '                         N=30,tf=500.,ring_radius=radius,max_tries=5000,nu_deg=60)',
        "    if layout=='antipodal':",
        '        rng=np.random.default_rng(np.random.SeedSequence([seed,m,91379]))',
        '        goals=[]',
        '        for payload in sc.payloads:',
        '            for _ in range(5000):',
        '                direction=rng.normal(size=3)',
        '                direction/=max(float(np.linalg.norm(direction)),1e-30)',
        '                goal=-payload.x0.r+direction*5.*rng.random()**(1/3)',
        '                if np.linalg.norm(goal)>radius:continue',
        '                if goals and np.min(np.linalg.norm(np.asarray(goals)-goal,axis=1))<sc.delta:continue',
        '                goals.append(goal);break',
        "            else:raise RuntimeError('Could not place near-antipodal goals')",
        '        for p,goal in zip(sc.payloads,goals):p.xf.r=goal.copy()',
        '    # Map the original uniform eccentricity draw into the feasible interval.',
        '    upper=min(.3,1-(6371000.+300001.)/sc.a)',
        "    if upper<.01:raise ValueError('Orbit too low')",
        '    sc.e=.01+(sc.e-.01)/.29*(upper-.01)',
        '    sc.meta.update(layout=layout,seed=seed,ring_radius=radius,',
        '                   perigee_altitude_m=sc.a*(1-sc.e)-6371000.,',
        "                   generation='constant-density-volume-perigee300-v1')",
        '    return sc',
        '',
        'def nonlinear_inputs(vc,np,job,folder):',
        "    layout='random' if job['layout']=='random' else 'sphere'",
        "    M=job['M'];seed=job['seed'];N=30;tf=1000.",
        "    radius=({20:500.,40:630.} if layout=='random' else {20:900.,40:1300.})[M]",
        '    sc,starts,goals,delta,radius=vc.make_scenario(layout,M,seed,N,tf,radius)',
        "    vc.scenario.save(sc,folder/'scenario.json')",
        '    masses=np.array([p.m for p in sc.payloads]);dt=tf/N',
        '    field,stats=vc.make_field(seed+10000)',
        '    t=np.linspace(0,1,N+1)',
        '    straight=starts[:,None]+t[None,:,None]*(goals-starts)[:,None]',
        '    straight[:,1]=starts',
        '    nominals=[];begin=perf_counter();deadline=begin+3600.',
        '    for j in range(M):',
        '        model=vc.PositionSCP(starts[j:j+1],goals[j:j+1],N,dt,masses[j:j+1])',
        '        remaining=deadline-perf_counter()',
        "        if remaining<=0:raise TimeoutError('Initial nonlinear nominal preparation exhausted budget')",
        '        r,info=model.solve(straight[j:j+1],field,budget=remaining,max_iters=300,relative_tol=.001)',
        "        if r is None or not info['converged']:raise RuntimeError(f'Initial nominal {j}: '+info['status'])",
        '        nominals.append(r[0])',
        '    data=dict(nominal=np.asarray(nominals),starts=starts,goals=goals,masses=masses,',
        '              radii=np.array([p.extent for p in sc.payloads]),dt=dt,',
        '              vortex_centers=field.centers,vortex_circulation=field.circulation)',
        "    np.savez_compressed(folder/'initial_inputs.npz',**data)",
        '    return data,perf_counter()-begin',
    ]),
    'campaign': "\n".join([
        '"""Actual orbital and nonlinear simulation workers using Manifold modules."""',
        'from pathlib import Path',
        'from time import perf_counter',
        'from types import SimpleNamespace',
        'import gzip,json',
        'import numpy as np',
        '',
        '',
        'def _scalar(value):',
        '    if isinstance(value,dict):return {str(k):_scalar(v) for k,v in value.items()}',
        '    if isinstance(value,(list,tuple)):return [_scalar(v) for v in value]',
        '    if isinstance(value,np.ndarray):return _scalar(value.tolist())',
        '    if isinstance(value,np.generic):return _scalar(value.item())',
        '    if isinstance(value,float) and not np.isfinite(value):return None',
        '    return value',
        '',
        '',
        'def save(path,value):',
        '    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)',
        "    temporary=path.with_suffix(path.suffix+'.tmp')",
        '    temporary.write_text(json.dumps(_scalar(value),indent=2,allow_nan=False))',
        '    temporary.replace(path)',
        '',
        '',
        'def _orbital(job,folder):',
        '    from multi_payload import scenario,translation',
        '    import gated_tent as gt',
        '    import gaussian_tube_deadline as gaussian',
        '    import benchmark_inflation_vs_groupnlp as bench',
        '    from . import orbital_gt as orbital',
        '    from .segment_alternating_planes import alternate_segments',
        '    bench.SEGMENT_SAFETY=True',
        '    from .scenario_generation import orbital_scenario',
        "    sc=orbital_scenario(scenario,np,job['layout'],job['M'],job['seed'])",
        "    scenario.save(sc,folder/'scenario.json')",
        "    assert sc.M==job['M'] and sc.N==30 and sc.tf==500.",
        "    if sc.a*(1-sc.e)-6371000.<300000.:raise ValueError('Perigee below 300 km')",
        '    extent=np.array([p.extent for p in sc.payloads])',
        '    delta=extent[:,None]+extent[None,:]+sc.delta-2*max(extent)',
        '    bounds=[(np.r_[p.x0.r,p.x0.v],np.r_[p.xf.r,p.xf.v]) for p in sc.payloads]',
        '    masses=np.array([p.m for p in sc.payloads])',
        '    times=np.linspace(0.,sc.tf,sc.N+1);psis=orbital.psi_at(sc,times)',
        '    # Warm compiled geometry/correction outside the measured method budgets.',
        '    gt.warmup_refined()',
        '    sample=np.zeros((2,5,3));sample[1,:,0]=4.;sample[1,2,0]=0.',
        "    if 'gaussian' in job['methods']:",
        '        gaussian.relax(sample,[(0,1)],{(0,1):2.},perf_counter()+60.,',
        '                       masses=[1.,2.],deltas=np.ones((2,2)))',
        '    before=perf_counter()',
        '    weighted,_=orbital.nominals(times,psis,bounds,masses,deadline=perf_counter()+3600.)',
        '    weighted_seconds=perf_counter()-before',
        '    original=None;original_seconds=0.',
        "    if job['seed']<=20 and any(m in job['methods'] for m in ['gaussian','scp']):",
        '        before=perf_counter()',
        '        original=translation.solve_all(sc,psis=psis)',
        "        if not all(r['ok'] for r in original):raise RuntimeError('Original baseline nominal solve failed')",
        '        original_seconds=perf_counter()-before',
        '    records=[]',
        "    opts=SimpleNamespace(budget=3600.,pair_seed=100000,current_seed=job['seed'],",
        '                         kappa=.001,headroom=10.,node_tol=.1,max_refinements=5,',
        '                         max_nodes=2000,max_sweeps=100000,no_segment_pushes=False,cap=150.)',
        "    for method in job['methods']:",
        "        destination=folder/(method+'.json')",
        '        if destination.exists():',
        '            records.append(json.loads(destination.read_text()));continue',
        "        print(job['id']+': starting '+method,flush=True)",
        "        if method in ['gt_balls','gt_planes']:",
        "            kind='balls' if method=='gt_balls' else 'planes'",
        '            raw=orbital.run_gt(opts,sc,delta,bounds,masses,weighted,10,kind,',
        "                               folder/(method+'.npz'))",
        "            record=dict(method='GT + balls' if kind=='balls' else 'GT + split-planes',",
        "                        safe=raw['safe'],seconds=raw['seconds'],gap_pct=raw.get('gap_pct'),",
        "                        fuel_N_s=raw.get('fuel_Ns'),status=raw['status'],details=raw,",
        '                        nominal_preparation_seconds=weighted_seconds)',
        '        else:',
        "            refs=original if original is not None else [dict(ok=True,r=s['r'],v=s['v'],F=s['F']) for s in weighted]",
        "            primal=sum(float(np.linalg.norm(r['F'],axis=1).sum()) for r in refs)",
        "            if method=='gaussian':",
        '                before=perf_counter()',
        '                raw=gaussian.run(sc,psis,refs,delta,lower=primal,budget=1200.,bench=bench,start=before)',
        "                safe=bool(raw.get('safe_tubes') and raw.get('seg_safe_tubes'))",
        "                fuel=raw.get('J_tubes');seconds=raw['t_inflation_tubes_total']",
        "                record=dict(method='Gaussian + balls',safe=safe,seconds=seconds,",
        '                            gap_pct=100*(fuel/primal-1) if safe and fuel is not None else None,',
        '                            fuel_N_s=None if fuel is None else fuel*sc.dt,',
        "                            status=raw['tubes_status'],details=raw,",
        "                            gap_denominator='original primal independent nominal cost')",
        '            else:',
        '                pairs=list(zip(*np.triu_indices(sc.M,1)))',
        '                before=perf_counter()',
        '                raw=alternate_segments(sc,psis,pairs,refs,delta,iters=10000,budget=7200.,',
        '                                        return_details=True,relative_fuel_tol=.001)',
        '                seconds=perf_counter()-before',
        "                positions=raw.pop('positions',None)",
        '                safe=False',
        '                if positions is not None:',
        '                    check=bench.node_check(positions,delta)',
        "                    safe=bool(check['node_safe'] and check['seg_safe'])",
        "                    np.savez_compressed(folder/'scp.npz',positions=positions,times=times,deltas=delta)",
        "                    raw['verification']=check",
        "                fuel=raw.get('fuel')",
        '                # Historical seeds 1-20 use their original primal lower bound;',
        '                # extension seeds 21-40 use the uniform-grid dual certificate.',
        "                lower=primal*sc.dt if job['seed']<=20 else sum(r['lower'] for r in weighted)",
        "                record=dict(method='SCP',safe=safe,seconds=seconds,",
        '                            gap_pct=100*(fuel*sc.dt/lower-1) if safe and fuel is not None else None,',
        '                            fuel_N_s=None if fuel is None else fuel*sc.dt,',
        "                            status=raw['status'],details=raw,",
        "                            gap_denominator='original primal' if job['seed']<=20 else 'uniform-grid dual certificate')",
        "            record['nominal_preparation_seconds']=original_seconds if original is not None else weighted_seconds",
        "        record.update(layout=job['layout'],M=job['M'],seed=job['seed'])",
        '        save(destination,record);records.append(record)',
        "        print(json.dumps({k:record.get(k) for k in ['method','safe','status','gap_pct','seconds']}),flush=True)",
        "    return dict(job=job['id'],scope='orbital',rows=records)",
        '',
        '',
        'def _nonlinear(job,folder):',
        '    import vortical_current as vc',
        '    from .scenario_generation import nonlinear_inputs',
        '    data,nominal_preparation=nonlinear_inputs(vc,np,job,folder)',
        "    row=vc.run_prepared_case(data,folder,seed=job['seed'],budget=3600.,window=10,",
        '                             headroom=10.,relative_tol=.001)',
        '    records=[]',
        "    for key,method in [('gated_tent','GT'),('centralized_scp','SCP')]:",
        '        r=row[key]',
        "        records.append(dict(layout=job['layout'],M=job['M'],seed=job['seed'],method=method,",
        "                             safe=r['safe'],converged=r['converged'],status=r['status'],",
        "                             seconds=r['seconds'],fuel_N_s=r.get('fuel_N_s'),",
        "                             gt_over_scp_fuel=row.get('gt_over_scp_fuel')))",
        "    return dict(job=job['id'],scope='nonlinear',rows=records,",
        "                initial_nominals='fresh straight-line-initialized SCP',",
        '                initial_nominal_preparation_seconds=nominal_preparation)',
        '',
        '',
        'def worker(job):',
        "    folder=Path(job['folder']);folder.mkdir(parents=True,exist_ok=True)",
        "    result=_orbital(job,folder) if job['scope']=='orbital' else _nonlinear(job,folder)",
        "    save(folder/'completed.json',dict(signature=job['signature'],**result))",
    ]),
}
RENDER_SCRIPT="\n".join([
    'from pathlib import Path',
    'import os,sys',
    '_dll_handles=[]',
    "for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):",
    "    os.environ[name]='1'",
    "if os.name=='nt':",
    "    for folder in (Path(sys.prefix)/'Library/bin',Path(sys.prefix)/'DLLs'):",
    '        if folder.exists():',
    '            _dll_handles.append(os.add_dll_directory(str(folder)))',
    "            os.environ['PATH']=str(folder)+os.pathsep+os.environ['PATH']",
    'import json, statistics, csv, math',
    'from datetime import datetime, timezone',
    'import matplotlib',
    "matplotlib.use('Agg')",
    'import matplotlib.pyplot as plt',
    'from matplotlib.lines import Line2D',
    'from matplotlib.ticker import ScalarFormatter, LogLocator, NullFormatter',
    '',
    'ROOT=Path(__file__).resolve().parent',
    "OUT=ROOT/'figures'",
    'OUT.mkdir(exist_ok=True)',
    'counts=[20,40,70,100,150,200,300,500]',
    "snapshot=json.loads((ROOT/'fuel_gap_runtime_data.json').read_text())",
    "summary=snapshot['summary'];rows=snapshot['rows'];skipped=snapshot['skipped']",
    "plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','font.size':10,'axes.labelsize':11,'legend.fontsize':9,'xtick.labelsize':9.5,'ytick.labelsize':9.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})",
    "styles={'GT + balls':('#B33759','o'),'GT + split-planes':('#A47A1E','s'),'Gaussian + balls':('#008F95','^'),'SCP':('#64758B','D')}",
    'fig,axes=plt.subplots(2,1,figsize=(4.6,4.6),sharex=True)',
    'for method,(color,marker) in styles.items():',
    "    for layout,ls in [('random','-'),('antipodal','--')]:",
    "        g=[r for r in summary if r['method']==method and r['layout']==layout]",
    "        for ax,key in zip(axes,['mean_gap_pct','mean_seconds']):",
    '            g2=[r for r in g if r[key] is not None and r[key]>0]',
    "            ax.plot([r['M'] for r in g2],[r[key] for r in g2],color=color,marker=marker,ls=ls,lw=1.25,ms=4)",
    '            for r in g2:',
    "                if r['n']<r['target']:ax.plot(r['M'],r[key],marker=marker,color=color,mfc='white',mew=1.1,ms=5,ls='none')",
    'for ax in axes:',
    "    ax.set_xscale('log');ax.set_yscale('log');ax.set_xticks(counts,labels=[str(m) for m in counts]);ax.tick_params(axis='x',labelrotation=35);ax.grid(axis='y',which='major',alpha=.2);ax.minorticks_off()",
    "axes[0].tick_params(axis='x',which='both',labelbottom=False)",
    "axes[1].set_xlabel(r'Number of payloads, $M$')",
    "axes[0].set_ylabel('Mean fuel gap (%)');axes[0].set_yticks([5,10,20,50,100,200]);axes[0].yaxis.set_major_formatter(ScalarFormatter());axes[0].set_ylim(4,230)",
    'axes[0].yaxis.set_minor_locator(LogLocator(base=10,subs=(2,3,4,5,6,7,8,9)))',
    'axes[0].yaxis.set_minor_formatter(NullFormatter())',
    "axes[0].tick_params(axis='y',which='minor',length=3,width=.7)",
    "axes[1].set_ylabel('Mean method runtime (s)');axes[1].set_ylim(.04,1e4)",
    "axes[0].legend(handles=[Line2D([0],[0],color='#555555',ls='-',label='Random-ball'),Line2D([0],[0],color='#555555',ls='--',label='Near-antipodal')],loc='upper left',frameon=False)",
    "axes[1].legend(handles=[Line2D([0],[0],color=c,marker=m,label=k,lw=1.25,ms=4) for k,(c,m) in styles.items()],loc='upper right',bbox_to_anchor=(1, .995),handlelength=1.1,handletextpad=.5,frameon=False)",
    'fig.subplots_adjust(left=.18,right=.98,bottom=.14,top=.98,hspace=.08)',
    "for ext in ['pdf','png','svg']:fig.savefig(OUT/f'fuel_gap_runtime.{ext}',dpi=260,facecolor='white')",
    'plt.close(fig)',
    "print(json.dumps(dict(output=str(OUT),runs=len(rows),skipped=skipped,partial=[r for r in summary if r['n']<r['target']]),indent=2))",
])

def install_support():
    import types
    package=types.ModuleType('_lcss_runtime');package.__path__=[]
    package.__package__='_lcss_runtime'
    sys.modules['_lcss_runtime']=package
    for name,source in EMBEDDED_MODULES.items():
        qualified='_lcss_runtime.'+name
        module=types.ModuleType(qualified)
        module.__package__='_lcss_runtime'
        module.__file__=str(Path(__file__).resolve())+'::'+name
        sys.modules[qualified]=module
        setattr(package,name,module)
        exec(compile(source,module.__file__,'exec'),module.__dict__)


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configure(repo):
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:
        os.environ[name]='1'
    sys.dont_write_bytecode=True
    if os.name=='nt':
        for directory in [Path(sys.prefix)/'Library/bin',Path(sys.prefix)/'DLLs']:
            if directory.exists():
                _handles.append(os.add_dll_directory(str(directory)))
                os.environ['PATH']=str(directory)+os.pathsep+os.environ.get('PATH','')
    cache=Path(tempfile.gettempdir())/'paper_rerun_numba'
    cache.mkdir(parents=True,exist_ok=True)
    os.environ['NUMBA_CACHE_DIR']=('\\\\?\\' if os.name=='nt' else '')+str(cache.resolve())
    sys.path[:0]=[str(repo/'multi_payload/studies'),str(repo),str(ROOT)]
    expected=['gated_tent','gated_tent_numba','vortical_current','gaussian_tube_deadline',
              'gaussian_segment_correction','gaussian_segment_numba',
              'route2_multi','benchmark_inflation_vs_groupnlp']
    origins={}
    for name in expected:
        module=importlib.import_module(name)
        origin=Path(module.__file__).resolve()
        if not origin.is_relative_to(repo):raise ImportError(f'{name} came from {origin}, outside {repo}')
        origins[name]=str(origin)
    if not hasattr(sys.modules['gated_tent'],'deconflict_refined'):
        raise ImportError('Manifold gated_tent.py does not contain the integrated deconflict_refined API')
    if not hasattr(sys.modules['vortical_current'],'run_prepared_case'):
        raise ImportError('Manifold vortical_current.py does not contain the integrated run_prepared_case API')
    install_support()
    from _lcss_runtime import orbital_gt,segment_alternating_planes
    return origins


def source_hashes(repo):
    sources={}
    for package in ['multi_payload','spacecraft_libraries']:
        for file in sorted((repo/package).rglob('*.py')):
            if any('results' in part.lower() or part=='__pycache__' for part in file.relative_to(repo).parts):continue
            sources[file.relative_to(repo).as_posix()]=digest(file)
    return sources


def inputs_and_plan(args):
    jobs=[]
    for scope in ['orbital','nonlinear']:
        if args.scope not in ['all',scope]:continue
        for layout in args.layouts:
            for M in args.counts:
                if scope=='nonlinear' and M not in [20,40]:continue
                for seed in args.seeds:
                    if scope=='nonlinear' and seed>20:continue
                    recipe=dict(scope=scope,layout=layout,M=M,seed=seed,
                                version='fresh-manifold-lcss-v1')
                    signature=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
                    job=dict(id=f'{scope}_{layout}_M{M}_seed{seed:02d}',scope=scope,
                             layout=layout,M=M,seed=seed,input=dict(recipe=recipe,sha256=signature))
                    if scope=='orbital':
                        job['methods']=[m for m in args.methods if m!='scp' or M<=100]
                        if not job['methods']:continue
                    jobs.append(job)
    return sorted(jobs,key=lambda j:(j['scope'],j['layout'],j['M'],j['seed']))


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)


def write_csv(path,rows):
    if not rows:return
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)


def export(out,jobs,signature,plot=True):
    orbital=[];nonlinear=[];errors=[];completed=0
    for job in jobs:
        file=out/'cases'/job['id']/'completed.json'
        if not file.exists():continue
        result=json.loads(file.read_text())
        if result['signature']!=signature:raise ValueError('Saved case belongs to a different run')
        completed+=1
        if result.get('error'):errors.append(dict(job=job['id'],error=result['error']))
        for row in result.get('rows',[]):
            clean={k:v for k,v in row.items() if k!='details'}
            (orbital if job['scope']=='orbital' else nonlinear).append(clean)
    write_csv(out/'orbital_runs.csv',orbital);write_csv(out/'nonlinear_runs.csv',nonlinear)
    summary=[]
    for layout in ['random','antipodal']:
        for method in ['GT + balls','GT + split-planes','Gaussian + balls','SCP']:
            for M in COUNTS:
                rows=[r for r in orbital if (r['layout'],r['method'],r['M'])==(layout,method,M)]
                if not rows:continue
                safe=[r for r in rows if r['safe'] and r.get('gap_pct') is not None]
                timed=[r['seconds'] for r in rows if r.get('seconds') is not None]
                summary.append(dict(layout=layout,method=method,M=M,n=len(rows),target=40,n_safe=len(safe),
                                    mean_gap_pct=statistics.mean(r['gap_pct'] for r in safe) if safe else None,
                                    mean_seconds=statistics.mean(timed) if timed else None))
    write_csv(out/'orbital_summary.csv',summary)
    save(out/'fuel_gap_runtime_data.json',dict(rows=orbital,summary=summary,skipped=errors,
         note='New Manifold rerun. Partial groups and failures are retained. Runtime excludes initial nominal preparation.'))
    table=[]
    for layout,label,M in [('random','Random',20),('random','Random',40),
                            ('antipodal','Antipodal',20),('antipodal','Antipodal',40)]:
        rows=[r for r in nonlinear if r['layout']==layout and r['M']==M]
        gt=[r for r in rows if r['method']=='GT' and r['safe'] and r.get('gt_over_scp_fuel') is not None]
        scp=[r for r in rows if r['method']=='SCP' and r['safe'] and r.get('gt_over_scp_fuel') is not None]
        if not gt or not scp:continue
        ratios=[r['gt_over_scp_fuel'] for r in gt]
        a=[r['seconds'] for r in gt];b=[r['seconds'] for r in scp]
        table.append(dict(layout=layout,M=M,successful_pairs=len(gt),
                          ratio_min=min(ratios),ratio_max=max(ratios),
                          gt_seconds_min=min(a),gt_seconds_max=max(a),
                          scp_seconds_min=min(b),scp_seconds_max=max(b)))
    write_csv(out/'nonlinear_table_ranges.csv',table)
    if table:
        lines=[r'\begin{table}[t]',r'\centering',
               r'\caption{Drag in a vortical current: GT/SCP fuel and sequential runtimes after initial nominal preparation. Ranges use successful pairs in this rerun.}',
               r'\begin{tabular}{lcccc}',r'\toprule',
               r'Instances & $n$ & GT/SCP fuel & GT [s] & SCP [s] \\',r'\midrule']
        for row in table:
            label='Random' if row['layout']=='random' else 'Antipodal'
            lines.append(f"{label}, $M={row['M']}$ & {row['successful_pairs']} & "
                         f"{row['ratio_min']:.3f}--{row['ratio_max']:.3f} & "
                         f"{row['gt_seconds_min']:.2f}--{row['gt_seconds_max']:.2f} & "
                         f"{row['scp_seconds_min']:.2f}--{row['scp_seconds_max']:.2f}"+r' \\')
        lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
        (out/'table_drag.tex').write_text('\n'.join(lines)+'\n')
    report=dict(planned_cases=len(jobs),completed_cases=completed,
                planned_method_runs=sum(len(j['methods']) if j['scope']=='orbital' else 2 for j in jobs),
                completed_method_runs=len(orbital)+len(nonlinear),
                successful_method_runs=sum(r.get('safe') is True for r in orbital+nonlinear),
                failed_method_runs=sum(r.get('safe') is not True for r in orbital+nonlinear),
                nonlinear_not_converged=sum(r.get('converged') is not True for r in nonlinear),
                worker_errors=errors,complete=completed==len(jobs),
                runtime_matches_original_not_expected=True)
    save(out/'run_summary.json',report)
    if plot and summary:
        script=RENDER_SCRIPT
        destination=out/'render_rerun_figure.py';destination.write_text(script)
        subprocess.run([sys.executable,'-B',str(destination)],check=True)
    return report


def run_locked(out):
    stream=(out/'run.lock').open('a+b')
    if stream.tell()==0:stream.write(b' ');stream.flush()
    stream.seek(0)
    if os.name=='nt':
        import msvcrt
        msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return stream


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    default_repo=SCRIPT_DIR.parent if (SCRIPT_DIR.parent/'multi_payload').is_dir() else Path(r'C:\Users\jpjch\Manifold_Research_COT')
    parser.add_argument('--repo',type=Path,default=default_repo)
    parser.add_argument('--scope',choices=['all','orbital','nonlinear'],default='all')
    parser.add_argument('--counts',nargs='+',type=int,default=COUNTS)
    parser.add_argument('--seeds',nargs='+',type=int,default=list(range(1,41)))
    parser.add_argument('--layouts',nargs='+',choices=['random','antipodal'],default=['random','antipodal'])
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS,help='Orbital methods; nonlinear always runs GT and SCP')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--check',action='store_true',help='Verify repository APIs and the fresh-generation run plan without solving')
    parser.add_argument('--smoke',action='store_true',help='One random M=20 seed=1 case per selected scope')
    parser.add_argument('--no-plot',action='store_true')
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:
        job=json.loads(args.worker.read_text());repo=Path(job['repo']).resolve()
        configure(repo)
        for file,expected in job['source_hashes'].items():
            if digest(repo/file)!=expected:raise ValueError('Repository changed during campaign: '+file)
        recipe_hash=hashlib.sha256(json.dumps(job['input']['recipe'],sort_keys=True).encode()).hexdigest()
        if recipe_hash!=job['input']['sha256']:raise ValueError('Generation recipe changed')
        from _lcss_runtime.campaign import worker
        worker(job);return
    if args.smoke:args.counts=[20];args.seeds=[1];args.layouts=['random']
    if not set(args.counts)<=set(COUNTS) or not all(1<=s<=40 for s in args.seeds):parser.error('Use supported counts and seeds 1-40')
    args.repo=args.repo.resolve()
    origins=configure(args.repo)
    jobs=inputs_and_plan(args)
    if not jobs:parser.error('Filters select no cases')
    hashes=source_hashes(args.repo)
    support_hashes={name:hashlib.sha256(code.encode()).hexdigest() for name,code in EMBEDDED_MODULES.items()}
    settings=dict(repo=str(args.repo),scope=args.scope,counts=args.counts,seeds=args.seeds,
                  layouts=args.layouts,methods=args.methods,
                  input_mode="fresh deterministic scenarios and newly optimized nominals",
                  source_hashes=hashes,support_hashes=support_hashes,
                  launcher_hash=digest(__file__),python=sys.version,
                  inputs=[dict(id=j['id'],sha256=j['input']['sha256']) for j in jobs],
                  budgets=dict(orbital_gt=3600,orbital_gaussian=1200,orbital_scp=7200,nonlinear_pipeline=3600),
                  module_origins=origins)
    signature=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
    planned=sum(len(j['methods']) if j['scope']=='orbital' else 2 for j in jobs)
    print(f'Validated {len(jobs)} cases / {planned} method runs using {args.repo}',flush=True)
    print('Fresh scenarios and initial nominals will be generated; no archived results are required.',flush=True)
    print(json.dumps(dict(module_origins=origins,signature=signature),indent=2),flush=True)
    if args.check:
        print('CHECK PASSED: no optimizers were run.',flush=True);return
    out=(args.out or args.repo/'results'/'LCSS'/datetime.now().strftime('run_%Y%m%d_%H%M%S')).resolve()
    for protected in [args.repo/'scripts',args.repo/'multi_payload',args.repo/'spacecraft_libraries',args.repo/'.git']:
        if out==protected or out.is_relative_to(protected):parser.error('Choose an output outside repository source folders')
    if out==args.repo:parser.error('Use a results subfolder, not the repository root')
    if out.exists() and any(out.iterdir()) and not (out/'settings.json').exists():parser.error('Output is not an empty/new rerun folder')
    out.mkdir(parents=True,exist_ok=True)
    lock=run_locked(out)
    config=out/'settings.json'
    if config.exists():
        old=json.loads(config.read_text())
        if not args.resume:parser.error('Existing rerun: use --resume with the same --out and options')
        if old['signature']!=signature:parser.error('Repository, inputs or options changed; choose a new --out')
    else:save(config,dict(signature=signature,created_utc=datetime.now(timezone.utc).isoformat(),**settings))
    print('Saving new simulation results to '+str(out),flush=True)
    try:
        for number,base in enumerate(jobs,1):
            folder=out/'cases'/base['id'];done=folder/'completed.json'
            if done.exists():
                if json.loads(done.read_text())['signature']!=signature:raise ValueError('Saved case signature mismatch')
                print(f'[{number}/{len(jobs)}] {base["id"]}: retained saved outcome',flush=True);continue
            folder.mkdir(parents=True,exist_ok=True)
            job=dict(base,folder=str(folder),repo=str(args.repo),signature=signature,source_hashes=hashes)
            save(folder/'job.json',job)
            print(f'[{number}/{len(jobs)}] {base["id"]}: running actual solvers',flush=True)
            start=time.monotonic()
            limit=(3600*2+7200+300) if base['scope']=='nonlinear' else (
                sum({'gt_balls':3600,'gt_planes':3600,'gaussian':1200,'scp':7200}[m] for m in base['methods'])+7500)
            with (folder/'process.log').open('w') as log:
                process=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--worker',str(folder/'job.json')],
                    stdout=log,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                try:
                    while True:
                        try:code=process.wait(timeout=30);break
                        except subprocess.TimeoutExpired:
                            elapsed=time.monotonic()-start
                            print(f'  {base["id"]}: {elapsed:.0f} s elapsed; progress in process.log',flush=True)
                            if elapsed>limit:
                                process.terminate();process.wait();code=-1;break
                except KeyboardInterrupt:
                    process.terminate();process.wait();raise
            if code or not done.exists():
                tail=(folder/'process.log').read_text(errors='replace')[-4000:]
                save(done,dict(signature=signature,scope=base['scope'],job=base['id'],rows=[],
                               error=f'Worker exit {code}; inspect process.log',log_tail=tail))
                print('Worker failed; diagnostic saved. Continuing remaining cases.',flush=True)
        report=export(out,jobs,signature,plot=not args.no_plot)
        print(json.dumps(report,indent=2),flush=True)
        print('Finished actual simulations: '+str(out),flush=True)
    except KeyboardInterrupt:
        export(out,jobs,signature,plot=False)
        print('Interrupted; resume with identical options and --resume --out '+str(out),flush=True)
        raise
    finally:lock.close()


if __name__=='__main__':
    try:main();code=0
    except KeyboardInterrupt:code=130
    except Exception:traceback.print_exc();code=1
    sys.stdout.flush();sys.stderr.flush()
    if os.name=='nt':os._exit(code)
    sys.exit(code)
