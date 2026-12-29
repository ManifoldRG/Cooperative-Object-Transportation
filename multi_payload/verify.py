"""Independent verification: rollout of each payload's controls through the
paper's discrete dynamics (same as scripts/csf/baseline_comparison.py
_rollout_verify), pairwise separation, and the fuel certificate."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from spacecraft_libraries.new_opts import state_attitude_to_phi, th_psi_matrix

def rollout(sys_params, bc, U):
    """Returns dict(r (N+1,3), fuel, V) for controls U (agents, N, 3) in the
    body frame. V = ||dr|| + ||dv|| + attitude geodesic error + ||domega||.
    Fuel and energy use dt_k / (tf/N) weights, matching the inner SOCP's
    legacy objective units; on a uniform grid these are unweighted sums.
    """
    N = sys_params.N
    U = np.asarray(U, float)
    if U.shape != (len(sys_params.rs), N, 3) or not np.all(np.isfinite(U)):
        raise ValueError("Controls must be finite with shape (agents, intervals, 3) on the supplied grid")
    nodes = bc.grid(N)
    steps = np.diff(nodes)
    I = np.asarray(sys_params.I, float)
    I_inv = np.linalg.inv(I)
    rs = [np.asarray(x, float) for x in sys_params.rs]
    r = np.asarray(bc.x0.r, float).copy()
    v = np.asarray(bc.x0.v, float).copy()
    R = Rotation.from_rotvec(state_attitude_to_phi(bc.x0)).as_matrix()
    w = np.asarray(bc.x0.omega, float).copy()
    rh = [r.copy()]
    for k in range(N):
        dt = steps[k]
        Uk = U[:, k, :]
        torque = sum(np.cross(rs[i], Uk[i]) for i in range(len(rs)))
        Psi = np.asarray(th_psi_matrix(sys_params.mu, sys_params.a, sys_params.e, nodes[k]))
        r_new = r + dt * v
        v = v + dt * (Psi[3:6, :] @ np.concatenate([r, v]) + (R @ Uk.sum(axis=0)) / sys_params.m)
        R = R @ Rotation.from_rotvec(dt * w).as_matrix()
        w = w + dt * (I_inv @ (torque - np.cross(w, I @ w)))
        r = r_new
        rh.append(r.copy())
        if not (np.isfinite(r).all() and np.isfinite(v).all() and np.isfinite(w).all()):
            return dict(r=np.asarray(rh), times=nodes, impulse=float("nan"), energy_integral=float("nan"),
                        fuel=float("nan"), energy=float("nan"), V=float("inf"))
    Rf = Rotation.from_rotvec(state_attitude_to_phi(bc.xf)).as_matrix()
    att = np.linalg.norm(Rotation.from_matrix(R.T @ Rf).as_rotvec())
    V = (np.linalg.norm(r - bc.xf.r) + np.linalg.norm(v - bc.xf.v) + att
         + np.linalg.norm(w - bc.xf.omega))
    weights = steps / (bc.tf / N)
    norms = np.linalg.norm(U, axis=2)
    return dict(r=np.asarray(rh), times=nodes,
                impulse=float(norms.sum(axis=0) @ steps),
                energy_integral=float((norms ** 2).sum(axis=0) @ steps),
                fuel=float(norms.sum(axis=0) @ weights),
                energy=float((norms ** 2).sum(axis=0) @ weights),
                V=float(V))


def min_separation(paths, substeps=10):
    """Exact closest approach of synchronized piecewise-linear trajectories.

    substeps is retained for caller compatibility; no sampling is used.
    The location is (payload j, payload l, fractional interval index).
    """
    best = (np.inf, None)
    for j in range(len(paths)):
        for l in range(j + 1, len(paths)):
            a, b = np.asarray(paths[j], float), np.asarray(paths[l], float)
            if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or len(a) < 2:
                raise ValueError("Paths must share a grid with shape (nodes, 3)")
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                return float("nan"), None
            d = a - b
            slope = np.diff(d, axis=0)
            ss = np.sum(slope * slope, axis=1)
            alpha = np.clip(np.divide(-np.sum(d[:-1] * slope, axis=1), ss,
                                       out=np.zeros_like(ss), where=ss > 0), 0, 1)
            dist = np.linalg.norm(d[:-1] + alpha[:, None] * slope, axis=1)
            k = int(np.argmin(dist))
            if dist[k] < best[0]:
                best = float(dist[k]), (j, l, float(k + alpha[k]))
    return best


def verify(sc, occupied, oracle_out, lower_bound, J_hat, V_tol=1e-6, objective="fuel"):
    """Certificate in the units of the objective: lower_bound <= J_final <= J_hat."""
    payloads = []
    paths = []
    results = oracle_out["payloads"]
    if len(results) != sc.M or len(occupied) != sc.M or any(r is None for r in results):
        raise ValueError("Expected one solved control history per payload")
    times = oracle_out.get("times")
    if times is None and results:
        times = results[0].get("times")
    times = sc.grid() if times is None else np.asarray(times, float)
    timed_sc = sc.with_grid(times)
    if not np.allclose(times[[0, -1]], sc.grid()[[0, -1]], rtol=0, atol=1e-9):
        raise ValueError("Final grid must preserve the original mission start and finish times")
    same_grid = np.array_equal(times, sc.grid())
    bounds_applicable = same_grid and oracle_out.get("bounds_applicable", True)
    for j, res in enumerate(oracle_out["payloads"]):
        sp, bc = timed_sc.sys_params_for(j, occupied[j])
        if "times" in res and not np.array_equal(np.asarray(res["times"], float), times):
            raise ValueError("All payloads must use the same final grid")
        ro = rollout(sp, bc, res["control"])
        paths.append(ro["r"])
        slack = res.get("slack")
        payloads.append(dict(fuel=ro["fuel"], energy=ro["energy"], impulse=ro["impulse"],
                             energy_integral=ro["energy_integral"], V=ro["V"],
                             max_slack=float(np.max(slack)) if slack is not None else 0.0))
    dmin, where = min_separation(paths)
    J_final = float(sum(p[objective] for p in payloads))
    impulse = float(sum(p["impulse"] for p in payloads))
    energy_integral = float(sum(p["energy_integral"] for p in payloads))
    closest_time = None if where is None else float(np.interp(where[2], np.arange(len(times)), times))
    return dict(
        payloads=payloads, objective=objective, J_final=J_final, times=times,
        total_impulse=impulse, total_energy_integral=energy_integral,
        score=energy_integral if objective == "energy" else impulse,
        score_units="N^2 s" if objective == "energy" else "N s",
        bounds_applicable=bool(bounds_applicable), min_separation_time=closest_time,
        total_fuel=float(sum(p["fuel"] for p in payloads)),
        total_energy=float(sum(p["energy"] for p in payloads)),
        lower_bound=float(lower_bound) if bounds_applicable else None,
        J_hat=float(J_hat) if bounds_applicable else None,
        initial_lower_bound=float(lower_bound), initial_J_hat=float(J_hat), min_separation=dmin, min_separation_at=where,
        delta=sc.delta, collision_free=bool(dmin >= sc.delta),
        all_terminal_ok=bool(all(p["V"] < V_tol for p in payloads)),
        certificate_ok=(bool(lower_bound <= J_final + 1e-6
                             and (not np.isfinite(J_hat) or J_final <= J_hat * (1 + 1e-6) + 1e-6))
                        if bounds_applicable else None),
        paths=paths)
