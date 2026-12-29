"""Exact inner SOCP with ball and obstacle-safe polyhedral corridors.

The ball-corridor solver is a modified copy of
spacecraft_libraries/solvers/socp_inner.py.

Adds, for k = 1..N-1 (the endpoints are pinned),
    ||r_k - rbar_k|| <= eps_k + s_k,   s_k >= 0,
with the penalty rho * sum_k s_k in the objective (elastic corridor; rho=None
makes it a hard corridor with s = 0). Optional position waypoints r_k = w.
objective="fuel" is the paper's sum ||U|| (+ its small L2 term);
objective="energy" is sum ||U||^2 (the paper's pre-2026-09-07 objective).

Gradient: unchanged. The corridor and waypoint rows do not depend on tau, so
by the envelope theorem they contribute no explicit term to dJ/dtau; their
effect reaches the gradient through the duals of the torque and v-dynamics
rows, which envelope_grad_socp already uses. With slack the descended value is
fuel + l2 term + rho * sum s; sol["fuel"] reports sum ||U|| alone.

Obstacle-route functions below build safe regions for static or moving spheres,
select mixed-integer routes, and solve fixed-route thrust allocation. They use
an assembly bounding radius and the same boundary-condition time grid. These
segment certificates assume linear relative motion between state nodes.
"""
from __future__ import annotations

import time
from itertools import product

import cvxpy as cp
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from spacecraft_libraries.solvers.socp_inner import (  # noqa: F401 (re-exports)
    FUEL_L2_REG, attitude_rollout, envelope_grad_socp)
from spacecraft_libraries.new_opts import th_psi_matrix


def solve_inner_socp(sys_params, bc, tau, corridor=None, waypoints=None,
                     solver="CLARABEL", objective="fuel", **solver_kwargs):
    """Exact inner SOCP for a fixed tau, with optional corridor.

    corridor: dict(rbar (N+1,3), eps (N+1,), rho float|None).
      Optional time_offset_s sets the absolute mission time of the first node
      when solving a remaining-horizon recovery problem (default: zero).
    waypoints: {k: r (3,)}.
    Returns the socp_inner dict plus fuel, slack (N+1,).
    """
    t0 = time.perf_counter()
    N = sys_params.N
    A = len(sys_params.rs)
    nodes = bc.grid(N)
    steps = np.diff(nodes)
    time_offset_s = float((corridor or {}).get("time_offset_s", 0.0))
    if not np.isfinite(time_offset_s) or time_offset_s < 0:
        raise ValueError("time_offset_s must be finite and nonnegative")
    tau = np.asarray(tau, float).reshape(N, 3)
    Rs, _ = attitude_rollout(sys_params, bc, tau)
    rs_body = [np.asarray(r, float) for r in sys_params.rs]
    cosnu = float(np.cos(sys_params.nu))

    weights = np.repeat(steps / (bc.tf / N), A)
    U = cp.Variable((A * N, 3))
    r = cp.Variable((N + 1, 3))
    v = cp.Variable((N + 1, 3))
    t = cp.Variable(A * N)
    cons = [r[0] == bc.x0.r, v[0] == bc.x0.v,
            r[N] == bc.xf.r, v[N] == bc.xf.v]
    dyn_cons = []
    torque_cons = []
    for k in range(N):
        dt = steps[k]
        Uk = U[k * A:(k + 1) * A, :]
        Psi = np.asarray(th_psi_matrix(sys_params.mu, sys_params.a,
                                       sys_params.e, time_offset_s + nodes[k]))[3:6, :]
        thrust = cp.sum(Uk, axis=0)
        cons.append(r[k + 1] == r[k] + dt * v[k])
        cd = (v[k + 1] == v[k] + dt * (Psi[:, :3] @ r[k] + Psi[:, 3:] @ v[k]
                                       + (Rs[k] @ thrust) / sys_params.m))
        cons.append(cd)
        dyn_cons.append(cd)
        torque = sum(cp.hstack([
            rs_body[i][1] * Uk[i, 2] - rs_body[i][2] * Uk[i, 1],
            rs_body[i][2] * Uk[i, 0] - rs_body[i][0] * Uk[i, 2],
            rs_body[i][0] * Uk[i, 1] - rs_body[i][1] * Uk[i, 0]])
            for i in range(A))
        ct = (torque == tau[k])
        cons.append(ct)
        torque_cons.append(ct)
        for i in range(A):
            if objective == "fuel":
                cons.append(cp.norm(Uk[i], 2) <= t[k * A + i])
            rho_hat = rs_body[i] / np.linalg.norm(rs_body[i])
            cons.append(cosnu * cp.norm(Uk[i], 2) <= -(rho_hat @ Uk[i]))

    obj_name = objective
    if objective == "fuel":
        objective = (weights @ t) + FUEL_L2_REG * (weights @ cp.sum(cp.square(U), axis=1))
    elif objective == "energy":
        objective = (weights @ cp.sum(cp.square(U), axis=1))
    else:
        raise ValueError(f"unknown objective {objective!r}")
    s = None
    if corridor is not None:
        rbar = np.asarray(corridor["rbar"], float)
        eps = np.asarray(corridor["eps"], float)
        rho = corridor.get("rho")
        ks = range(1, N)
        if rho is None:
            for k in ks:
                cons.append(cp.norm(r[k] - rbar[k], 2) <= eps[k])
        else:
            s = cp.Variable(N + 1, nonneg=True)
            for k in ks:
                cons.append(cp.norm(r[k] - rbar[k], 2) <= eps[k] + s[k])
            objective = objective + rho * cp.sum(s[1:N])
    for k, w in (waypoints or {}).items():
        cons.append(r[k] == np.asarray(w, float))

    prob = cp.Problem(cp.Minimize(objective), cons)
    try:
        prob.solve(solver=solver, verbose=False, **solver_kwargs)
    except Exception:
        return dict(ok=False, wall=time.perf_counter() - t0)
    if prob.status not in ("optimal",):
        return dict(ok=False, status=prob.status, wall=time.perf_counter() - t0)

    U_v = np.transpose(U.value.reshape(N, A, 3), (1, 0, 2))
    thrust_v = U_v.sum(axis=0)
    slack = np.zeros(N + 1) if s is None else np.maximum(np.asarray(s.value), 0.0)
    slack[0] = slack[N] = 0.0
    return dict(
        ok=True, times=nodes, J=float(prob.value), impulse=float(np.linalg.norm(U_v, axis=2).sum(axis=0) @ steps),
        fuel=float(np.linalg.norm(U_v, axis=2).sum(axis=0) @ (steps / (bc.tf / N))),
        cost=float((np.linalg.norm(U_v, axis=2) ** (2 if obj_name == "energy" else 1)).sum(axis=0) @ (steps / (bc.tf / N))),
        slack=slack,
        U=U_v, r=np.asarray(r.value), v=np.asarray(v.value),
        lam_torque=np.asarray([c.dual_value for c in torque_cons]),
        lam_dyn=np.asarray([c.dual_value for c in dyn_cons]),
        Rs=Rs, thrust=thrust_v, status=prob.status,
        wall=time.perf_counter() - t0)


def make_test_obstacle(obstacle_radius=10.0,
                       payload_radius=0.0, clearance=1.0,
                       times=None, obstacle_displacement=(80.0, 0.0, 0.0),
                       obstacle_initial_center=(4.82045937, -77.98729973, 66.89047990)):
    """Test sphere crossing the supplied obstacle-free trajectory at midflight.

    Default motion passes through state_history.csv row 37 of 75 at 50%
    horizon time, assuming the recorded states are uniformly spaced in time.
    Center moves +80 along x from (4.82045937, -77.98729973, 66.89047990).
    Defaults are fixed test data; the CSV is not read at solver runtime.

    Pass bc.grid(sys_params.N) as times. Without times,
    return the start/end centers; solvers interpolate them over their horizon.
    Displacement is total travel, not velocity. Set it to (0, 0, 0) for static.
    Times must be finite, strictly increasing on the solver grid.
    """
    times = np.asarray([0.0, 1.0] if times is None else times, float)
    if (times.ndim != 1 or times.size < 2 or not np.all(np.isfinite(times))
            or np.any(np.diff(times) <= 0)):
        raise ValueError("times must be a finite strictly increasing time grid")
    displacement = np.asarray(obstacle_displacement, float)
    if displacement.shape != (3,) or not np.all(np.isfinite(displacement)):
        raise ValueError("obstacle_displacement must be a finite 3-vector")
    fraction = (times - times[0]) / (times[-1] - times[0])
    center = np.asarray(obstacle_initial_center, float)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError("obstacle_initial_center must be a finite 3-vector")
    return dict(
        obstacle_center=center + fraction[:, None] * displacement,
        obstacle_radius=obstacle_radius,
        workspace_lower=[-30, -210, -30],
        workspace_upper=[90, 30, 160],
        payload_radius=payload_radius,
        clearance=clearance,
    )

def make_test_obstacles(obstacle_radius=10.0,
                        payload_radius=0.0, clearance=1.0, times=None,
                        obstacle_displacements=((80.0, 0.0, 0.0),
                                                (0.0, 80.0, 0.0)),
                        obstacle_initial_centers=(
                            (4.82045937, -77.98729973, 66.89047990),
                            (44.82045937, -117.98729973, 66.89047990))):
    """Two moving test spheres, packaged for build_convex_safe_regions.

    The first sphere retains make_test_obstacle's default motion. The second
    crosses the same midflight point along y. Centers have shape (2, T, 3),
    where T is len(times), or 2 start/end samples when times is omitted.
    obstacle_radius may be a scalar shared by both spheres or two radii.

    Example:
        regions = build_convex_safe_regions(**make_test_obstacles(
            times=bc.grid(sys_params.N)))
        plan = solve_net_force_misocp(sys_params, bc, regions)
    """
    centers = np.asarray(obstacle_initial_centers, float)
    displacements = np.asarray(obstacle_displacements, float)
    if (centers.shape != (2, 3) or displacements.shape != (2, 3)
            or not np.all(np.isfinite(centers))
            or not np.all(np.isfinite(displacements))):
        raise ValueError("two finite initial centers and displacements are required")
    radii = np.asarray(obstacle_radius, float)
    if (radii.shape not in ((), (2,)) or not np.all(np.isfinite(radii))
            or np.any(radii < 0)):
        raise ValueError("obstacle_radius must be a nonnegative scalar or two radii")
    obstacles = [make_test_obstacle(
        payload_radius=payload_radius, clearance=clearance, times=times,
        obstacle_initial_center=center, obstacle_displacement=displacement)
        for center, displacement in zip(centers, displacements)]
    result = obstacles[0].copy()
    result["obstacle_center"] = np.stack([o["obstacle_center"] for o in obstacles])
    result["obstacle_radius"] = radii.copy()
    return result


# For exmaple, this shows one of the safe regions where x >= 2 combined with workspace
# regions[0] = {
#     "A": np.array([
#         [ 1,  0,  0],   # x <= 10
#         [ 0,  1,  0],   # y <= 10
#         [ 0,  0,  1],   # z <= 10
#         [-1,  0,  0],   # x >= -10
#         [ 0, -1,  0],   # y >= -10
#         [ 0,  0, -1],   # z >= -10
#         [-1,  0,  0],   # x >= 2
#     ]),
#     "b": np.array([10, 10, 10, 10, 10, 10, -2]),
#     "normal": np.array([1, 0, 0]),
#     "workspace_lower": np.array([-10, -10, -10]),
#     "workspace_upper": np.array([10, 10, 10]),
# }
def build_convex_safe_regions(obstacle_center, obstacle_radius,
                              workspace_lower, workspace_upper,
                              payload_radius=0.0, clearance=0.0, normals=None):
    """Tangent halfspaces clipped to a fixed workspace box.

    obstacle_center accepts a static (dim,) center, (N+1, dim) centers at
    the supplied state times, or (2, dim) start/end centers interpolated
    over the solver horizon. Normals are fixed; bounds vary with the center.
    Multiple spheres use (M, T, dim) centers: M obstacles and T=1 (static),
    T=2 (start/end), or T=N+1 samples. A 2D input still means ONE moving sphere.
    obstacle_radius may be a shared scalar or an M-vector for multiple spheres.
    Each joint region intersects one tangent halfspace from EVERY sphere.
    With D normals and M spheres this constructs D**M regions; intended for
    small obstacle counts. Existing route indices refer to these joint regions.
    One direction is selected per segment at BOTH corresponding state times.
    This certifies linear relative-position interpolation, not curved motion.
    payload_radius must bound the full assembly over all orientations.
    Empty regions are retained and cannot be selected by the route solver.
    """
    c = np.asarray(obstacle_center, float)
    if c.ndim == 3:
        return _build_multi_obstacle_regions(
            c, obstacle_radius, workspace_lower, workspace_upper,
            payload_radius, clearance, normals)
    lower = np.asarray(workspace_lower, float).reshape(-1)
    upper = np.asarray(workspace_upper, float).reshape(-1)
    dim = lower.size
    if (c.ndim not in (1, 2) or c.shape[-1] != dim
            or (c.ndim == 2 and c.shape[0] < 2)
            or not np.all(np.isfinite(c))):
        raise ValueError("obstacle_center must be a finite center or time-indexed centers")
    if (upper.shape != lower.shape or not np.all(np.isfinite(lower))
            or not np.all(np.isfinite(upper)) or np.any(lower > upper)):
        raise ValueError("workspace bounds must be finite and ordered")
    radii = np.asarray([obstacle_radius, payload_radius, clearance], float)
    if radii.shape != (3,) or not np.all(np.isfinite(radii)) or np.any(radii < 0):
        raise ValueError("radii and clearance must be nonnegative finite scalars")
    radius = radii.sum()
    if normals is None:
        normals = np.vstack((np.eye(dim), -np.eye(dim)))
    normals = np.asarray(normals, float)
    if (normals.ndim != 2 or normals.shape[1] != dim or not len(normals)
            or not np.all(np.isfinite(normals))
            or np.any(np.linalg.norm(normals, axis=1) == 0)):
        raise ValueError("normals must be finite nonzero direction vectors")
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    A_box = np.vstack((np.eye(dim), -np.eye(dim)))
    b_box = np.r_[upper, -lower]
    regions = []
    for n in normals:
        tangent_bound = -c @ n - radius
        if c.ndim == 1:
            bounds = np.r_[b_box, tangent_bound]
        else:
            bounds = np.column_stack((np.broadcast_to(b_box, (len(c), len(b_box))), tangent_bound))
        regions.append(dict(A=np.vstack((A_box, -n)), b=bounds,
                            normal=n.copy(), workspace_lower=lower.copy(),
                            workspace_upper=upper.copy()))
    return regions


def _build_multi_obstacle_regions(centers, obstacle_radius,
                                  workspace_lower, workspace_upper,
                                  payload_radius, clearance, normals):
    """Intersect per-obstacle disjunctions without changing the route API."""
    count, samples, _ = centers.shape
    if count == 0 or samples == 0:
        raise ValueError("at least one obstacle and one center sample are required")
    radii = np.asarray(obstacle_radius, float)
    if radii.ndim == 0:
        radii = np.full(count, radii.item())
    if radii.shape != (count,):
        raise ValueError("obstacle_radius must be a scalar or one radius per obstacle")
    per_obstacle = [build_convex_safe_regions(
        center[0] if samples == 1 else center, radius,
        workspace_lower, workspace_upper, payload_radius, clearance, normals)
        for center, radius in zip(centers, radii)]
    box_rows = 2 * np.asarray(workspace_lower).size
    regions = []
    for combination in product(*[range(len(group)) for group in per_obstacle]):
        selected = [group[index] for group, index in zip(per_obstacle, combination)]
        first = selected[0]
        # Keep the workspace once, then one separating face for each sphere.
        A = np.vstack([first["A"][:box_rows]] + [s["A"][-1:] for s in selected])
        b = np.concatenate([first["b"][..., :box_rows]]
                           + [s["b"][..., -1:] for s in selected], axis=-1)
        regions.append(dict(
            A=A, b=b, normals=np.stack([s["normal"] for s in selected]),
            obstacle_region_indices=combination,
            workspace_lower=first["workspace_lower"].copy(),
            workspace_upper=first["workspace_upper"].copy()))
    return regions


def solve_inner_misocp_route(sys_params, bc, tau, regions,
                             solver='SCIP', fixed_route=None,
                             **solver_kwargs):
    """Function 2: original fixed-tau inner SOCP plus corridor selection.

    Same continuous constraints and objective as the posted solve_inner_socp.
    Added constraints: workspace bounds and one selected safe region per
    segment. Both endpoints satisfy the selected direction using their own
    obstacle positions, so linear relative-position interpolation stays safe. Consecutive segments share their endpoint. No separate graph
    constraints are needed for this segment formulation: a transition can
    occur only where the two selected regions overlap.

    Original forward-Euler dynamics are preserved exactly. Segment safety
    applies to their straight-line position interpolation; it is not a
    continuous-time certificate for a higher-fidelity accelerated rollout.

    fixed_route=None: joint MISOCP, returns region_sequence and binary.
    Empty and disconnected segment/region choices are pruned before solving;
    route_binary_count reports the remaining number of binary variables.
    Original region indices and the N x regions binary output are preserved.
    fixed_route=sequence: no integers, solve same selected corridor using
    e.g. CLARABEL; returns lam_torque and lam_dyn for envelope_grad_socp.
    The corridor here is independent of tau (assembly bounding sphere).

    All supplied regions must have finite identical workspace bounds.
    Assumes valid inputs. Optimal status means optimal to solver tolerances
    for this conservative discretized formulation, not all physical routes.
    """
    t0 = time.perf_counter()
    N = sys_params.N
    A = len(sys_params.rs)
    nodes = bc.grid(N)
    steps = np.diff(nodes)
    tau = np.asarray(tau, float).reshape(N, 3)
    Rs, _ = attitude_rollout(sys_params, bc, tau)
    rs_body = [np.asarray(q, float) for q in sys_params.rs]
    cosnu = float(np.cos(sys_params.nu))

    U = cp.Variable((A * N, 3))
    r = cp.Variable((N + 1, 3))
    v = cp.Variable((N + 1, 3))
    t = cp.Variable(A * N)
    cons = [r[0] == bc.x0.r, v[0] == bc.x0.v,
            r[N] == bc.xf.r, v[N] == bc.xf.v]
    dyn_cons, torque_cons = [], []
    for k in range(N):
        dt = steps[k]
        Uk = U[k * A:(k + 1) * A, :]
        Psi = np.asarray(th_psi_matrix(sys_params.mu, sys_params.a,
                                       sys_params.e, nodes[k]))[3:6, :]
        thrust = cp.sum(Uk, axis=0)
        cons.append(r[k + 1] == r[k] + dt * v[k])
        cd = (v[k + 1] == v[k] + dt * (
            Psi[:, :3] @ r[k] + Psi[:, 3:] @ v[k]
            + (Rs[k] @ thrust) / sys_params.m))
        cons.append(cd)
        dyn_cons.append(cd)
        torque = sum(cp.hstack([
            rs_body[i][1] * Uk[i, 2] - rs_body[i][2] * Uk[i, 1],
            rs_body[i][2] * Uk[i, 0] - rs_body[i][0] * Uk[i, 2],
            rs_body[i][0] * Uk[i, 1] - rs_body[i][1] * Uk[i, 0]])
            for i in range(A))
        ct = (torque == tau[k])
        cons.append(ct)
        torque_cons.append(ct)
        for i in range(A):
            cons.append(cp.norm(Uk[i], 2) <= t[k * A + i])
            rho_hat = rs_body[i] / np.linalg.norm(rs_body[i])
            cons.append(cosnu * cp.norm(Uk[i], 2) <= -(rho_hat @ Uk[i]))

    # Shared static/moving corridor implementation for all three solvers.
    route = (None if fixed_route is None else
             _route_indices(fixed_route, N, len(regions)))
    corridor, collision_cons, z = _corridor_constraints(
        r, regions, route, start=bc.x0.r, finish=bc.xf.r,
        first_step=np.asarray(bc.x0.r) + steps[0] * np.asarray(bc.x0.v),
        times=nodes)
    cons += corridor

    prob = cp.Problem(cp.Minimize(np.repeat(steps / (bc.tf / N), A) @ t
                                + FUEL_L2_REG * (np.repeat(steps / (bc.tf / N), A) @ cp.sum(cp.square(U), axis=1))), cons)
    try:
        prob.solve(solver=solver, verbose=True, **solver_kwargs)
    except Exception as exc:
        return dict(ok=False, error=str(exc), wall=time.perf_counter() - t0)
    if (prob.status not in ("optimal", "optimal_inaccurate", "user_limit")
            or any(x.value is None for x in (U, r, v))
            or (z is not None and z.value is None)):
        return dict(ok=False, status=prob.status, wall=time.perf_counter() - t0)

    if fixed_route is None:
        try:
            route = _route_indices(z.value, N, len(regions))
        except ValueError as exc:
            return dict(ok=False, status=prob.status, error=str(exc),
                        wall=time.perf_counter() - t0)
    binary = np.eye(len(regions), dtype=int)[route]
    U_v = np.transpose(U.value.reshape(N, A, 3), (1, 0, 2))
    continuous = fixed_route is not None
    return dict(
        ok=True, times=nodes, J=float(prob.value), U=U_v,
        impulse=float(np.linalg.norm(U_v, axis=2).sum(axis=0) @ steps),
        r=np.asarray(r.value), v=np.asarray(v.value),
        Rs=Rs, thrust=U_v.sum(axis=0),
        region_sequence=route, binary=binary,
        route_binary_count=sum(x.size for x in z.variables()) if z is not None else 0,
        lam_torque=np.asarray([c.dual_value for c in torque_cons]) if continuous else None,
        lam_dyn=np.asarray([c.dual_value for c in dyn_cons]) if continuous else None,
        lam_collision=[c.dual_value for c in collision_cons] if continuous else None,
        status=prob.status, wall=time.perf_counter() - t0)


# Example: select a route, then refine its continuous thrust allocation.
# regions = build_convex_safe_regions([0, 0, 0], 2, [-10]*3, [10]*3,
#                                    payload_radius=0.5, clearance=0.1)
# selected = solve_inner_misocp_route(sys_params, bc, tau, regions, solver='MOSEK')
# if selected['ok']:
#     continuous = solve_inner_misocp_route(
#         sys_params, bc, tau, regions, solver='CLARABEL',
#         fixed_route=selected['region_sequence'])
#     if continuous['ok']:
#         grad = envelope_grad_socp(sys_params, bc, tau, continuous)

class _CorridorDualView:
    """Expand fixed-route face duals to the original region-row layout.

    Removed box-implied rows receive zero multipliers; the global workspace
    constraints carry their multipliers. This is a valid representation of
    redundant-row duals, not an assertion that dual solutions are unique.
    """
    def __init__(self, constraint, keep, n_rows):
        self.constraint, self.keep, self.n_rows = constraint, keep, n_rows

    @property
    def dual_value(self):
        if self.constraint is None:
            return np.zeros(self.n_rows)
        value = self.constraint.dual_value
        if value is None:
            return None
        expanded = np.zeros(self.n_rows)
        expanded[self.keep] = np.asarray(value).reshape(-1)
        return expanded


def _corridor_time_bounds(region, N, times=None):
    """Validate and expand static/start-end bounds to all state times."""
    Aj = np.asarray(region["A"], float)
    bounds = np.asarray(region["b"], float)
    if Aj.ndim != 2 or not np.all(np.isfinite(Aj)):
        raise ValueError("Region A must be a finite matrix")
    if bounds.ndim == 1:
        if bounds.shape != (Aj.shape[0],):
            raise ValueError("Region bounds must match the number of faces")
        bounds = np.broadcast_to(bounds, (N + 1, Aj.shape[0]))
    elif bounds.shape == (2, Aj.shape[0]):
        fraction = (np.linspace(0.0, 1.0, N + 1) if times is None else
                    (times - times[0]) / (times[-1] - times[0]))[:, None]
        bounds = (1 - fraction) * bounds[0] + fraction * bounds[1]
    if bounds.shape != (N + 1, Aj.shape[0]) or not np.all(np.isfinite(bounds)):
        raise ValueError("Moving region bounds must have 2 or N+1 finite time rows")
    return Aj, bounds


def _connected_corridor_choices(prepared, lower, upper, N,
                                 start=None, finish=None, first_step=None):
    """Keep a conservative superset of start-to-finish geometric routes.

    A candidate must be nonempty at both segment endpoints. Consecutive
    candidates must intersect at their shared state time. Forward/backward
    passes remove candidates on no complete path. This is geometric pruning;
    the optimization still enforces dynamics and actual shared positions.
    Axis-aligned regions use exact box tests. Other normals use LP tests;
    uncertain LP results are retained, never used to discard a candidate.
    """
    R, dim = len(prepared), len(lower)
    lo = np.broadcast_to(lower, (N + 1, R, dim)).copy()
    hi = np.broadcast_to(upper, (N + 1, R, dim)).copy()
    axis_only = []
    tol = 1e-7
    for j, (Aj, bounds) in enumerate(prepared):
        axis_only.append(bool(np.all(np.count_nonzero(Aj, axis=1) <= 1)))
        for row, normal in enumerate(Aj):
            axes = np.flatnonzero(normal)
            if len(axes) == 1:
                d = axes[0]
                limit = bounds[:, row] / normal[d]
                if normal[d] > 0:
                    hi[:, j, d] = np.minimum(hi[:, j, d], limit)
                else:
                    lo[:, j, d] = np.maximum(lo[:, j, d], limit)

    def intersects(k, indices, point=None):
        left = np.max(lo[k, list(indices)], axis=0)
        right = np.min(hi[k, list(indices)], axis=0)
        if np.any(left > right + tol):
            return False
        if point is not None:
            point = np.asarray(point, float)
            return all(np.all(Aj @ point <= bounds[k] + tol)
                       for Aj, bounds in (prepared[j] for j in indices))
        if all(axis_only[j] for j in indices):
            return True
        Aj = np.vstack([prepared[j][0] for j in indices])
        bound = np.concatenate([prepared[j][1][k] for j in indices])
        # Inflate by the pruning tolerance to keep borderline feasible routes.
        result = linprog(np.zeros(dim), A_ub=Aj, b_ub=bound + tol,
                         bounds=list(zip(lower, upper)), method="highs")
        return result.status != 2  # Only a proven infeasible LP permits pruning.

    nonempty = np.all(lo <= hi + tol, axis=2)
    for k, j in np.argwhere(nonempty):
        if not axis_only[j]:
            nonempty[k, j] = intersects(k, (j,))
    allowed = nonempty[:-1] & nonempty[1:]
    for k, point in ((0, start), (1, first_step), (N, finish)):
        if point is not None:
            for j in range(R):
                if not intersects(k, (j,), point):
                    if k > 0:
                        allowed[k - 1, j] = False
                    if k < N:
                        allowed[k, j] = False

    connections = []
    for k in range(1, N):
        overlap = np.all(np.maximum(lo[k, :, None, :], lo[k, None, :, :]) <=
                         np.minimum(hi[k, :, None, :], hi[k, None, :, :]) + tol, axis=2)
        overlap &= allowed[k - 1, :, None] & allowed[k, None, :]
        for i, j in np.argwhere(overlap):
            if not (axis_only[i] and axis_only[j]):
                overlap[i, j] = intersects(k, (i, j))
        connections.append(overlap)
        allowed[k] &= np.any(allowed[k - 1, :, None] & overlap, axis=0)
    for k in range(N - 2, -1, -1):
        allowed[k] &= np.any(connections[k] & allowed[k + 1, None, :], axis=1)
    return allowed


def _corridor_constraints(r, regions, route=None, *, start=None,
                          finish=None, first_step=None, times=None):
    """3D corridor selection without repeated box-implied inequalities.

    One freely selected region per dynamics segment; both endpoints satisfy
    its nonredundant faces. No phase restrictions or 4D regions are needed.
    Static, start/end and N+1-row moving bounds retain their original meaning.
    Fixed-route collision duals retain the original row layout and ordering.
    Integer collision_cons uses one endpoint-pair matrix per segment/region;
    integer solver duals are not available and are not returned by callers.
    Integer choices are created only for nonempty, connected candidates.
    z retains its original N x regions layout, with removed entries fixed to 0.
    """
    N = r.shape[0] - 1
    if not regions:
        raise ValueError("At least one safe region is required")
    lower = np.asarray(regions[0]["workspace_lower"], float)
    upper = np.asarray(regions[0]["workspace_upper"], float)
    if (lower.shape != (r.shape[1],) or upper.shape != lower.shape
            or not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper))
            or np.any(lower > upper)):
        raise ValueError("Workspace bounds must be finite, ordered and match r")
    cons = [r >= lower, r <= upper]
    collision_cons = []
    prepared = []
    for region in regions:
        if (not np.array_equal(region["workspace_lower"], lower)
                or not np.array_equal(region["workspace_upper"], upper)):
            raise ValueError("All regions must use identical workspace bounds")
        Aj, bounds = _corridor_time_bounds(region, N, times)
        if Aj.shape[1] != r.shape[1]:
            raise ValueError("Region A must match position dimension")
        prepared.append((Aj, bounds))
    z = None
    if route is None:
        allowed = _connected_corridor_choices(
            prepared, lower, upper, N, start, finish, first_step)
        rows = np.flatnonzero(allowed.ravel())
        if len(rows):
            choices = cp.Variable(len(rows), boolean=True)
            expand = csr_matrix((np.ones(len(rows)), (rows, np.arange(len(rows)))),
                                shape=(N * len(regions), len(rows)))
            z = cp.reshape(expand @ choices, (N, len(regions)), order="C")
        else:
            z = cp.Constant(np.zeros((N, len(regions))))
        cons.append(cp.sum(z, axis=1) == 1)
    else:
        route = _route_indices(route, N, len(regions))

    for j, (Aj, bounds) in enumerate(prepared):

        # Maximum possible lhs over the GLOBAL workspace, for each face.
        # A face can be omitted only if the box implies it at EVERY state time.
        lhs_max = np.maximum(Aj, 0) @ upper + np.minimum(Aj, 0) @ lower
        keep = np.any(bounds < lhs_max[None, :], axis=0)
        active_A = Aj[keep]
        active_bounds = bounds[:, keep]
        if route is None:
            if not np.any(keep):
                continue
            for k in np.flatnonzero(allowed[:, j]):
                endpoint_bounds = active_bounds[k:k + 2]
                M = np.maximum(lhs_max[keep] - endpoint_bounds, 0)
                cc = (r[k:k + 2] @ active_A.T <=
                      endpoint_bounds + M * (1 - z[k, j]))
                cons.append(cc)
                collision_cons.append(cc)
        else:
            for k in np.flatnonzero(route == j):
                for endpoint in (k, k + 1):
                    cc = None
                    if np.any(keep):
                        cc = (active_A @ r[endpoint] <= active_bounds[endpoint])
                        cons.append(cc)
                    collision_cons.append(_CorridorDualView(cc, keep, Aj.shape[0]))
    return cons, collision_cons, z


def _route_indices(fixed_route, N, n_regions):
    """Accept an N-vector of region indices or an N x n_regions one-hot array.

    Reject fractional relaxation values: argmax of a relaxed route is not a
    certified feasible corridor. The continuous SOCP checks corridor feasibility.
    """
    value = np.asarray(fixed_route)
    if value.shape == (N, n_regions):
        rounded = np.rint(value)
        if (not np.allclose(value, rounded, atol=1e-5, rtol=0)
                or not np.all((rounded == 0) | (rounded == 1))
                or not np.all(rounded.sum(axis=1) == 1)):
            raise ValueError("fixed_route must contain one integer selection per segment")
        return np.argmax(rounded, axis=1)
    if (value.shape != (N,) or not np.all(np.isfinite(value))
            or not np.all(value == np.rint(value))
            or np.any(value < 0) or np.any(value >= n_regions)):
        raise ValueError("fixed_route must be N region indices or an N x regions binary array")
    return value.astype(int)



def solve_net_force_misocp(sys_params, bc, regions, solver="SCIP",
                           net_force_max=None, verbose=False, **solver_kwargs):
    """Simplified route planner: min sum_k ||F_k||_2, with inertial net F.

    Same orbital translation and endpoints as the full SOCP; no attitude,
    torque matching, attachments, agent cones or allocation variables.
    net_force_max is an optional scalar bound on net force magnitude. It is
    NOT a substitute for individual agent limits or wrench feasibility.

    J is a net-force cost, not the original full-agent regularized cost.
    Uses dt_k / (tf/N) weights, matching the full SOCP's objective convention.
    `ok` permits a time-limited integer incumbent; `optimal` is true only
    for solver status 'optimal' (within configured solver tolerances/gap).
    A feasible incumbent's J is NOT a lower bound on the best full cost.
    Empty/disconnected region choices are pruned using endpoint feasibility
    and shared-time overlap. route_binary_count reports retained binaries;
    region_sequence and binary keep the original region numbering/layout.
    """
    t0 = time.perf_counter()
    N = sys_params.N
    nodes = bc.grid(N)
    steps = np.diff(nodes)
    F = cp.Variable((N, 3))
    r = cp.Variable((N + 1, 3))
    v = cp.Variable((N + 1, 3))
    cons = [r[0] == bc.x0.r, v[0] == bc.x0.v,
            r[N] == bc.xf.r, v[N] == bc.xf.v]
    for k in range(N):
        dt = steps[k]
        Psi = np.asarray(th_psi_matrix(sys_params.mu, sys_params.a,
                                       sys_params.e, nodes[k]))[3:6, :]
        cons += [r[k + 1] == r[k] + dt * v[k],
                 v[k + 1] == v[k] + dt * (
                     Psi[:, :3] @ r[k] + Psi[:, 3:] @ v[k]
                     + F[k] / sys_params.m)]
    if net_force_max is not None:
        cons.append(cp.norm(F, 2, axis=1) <= net_force_max)
    corridor, _, z = _corridor_constraints(
        r, regions, start=bc.x0.r, finish=bc.xf.r,
        first_step=np.asarray(bc.x0.r) + steps[0] * np.asarray(bc.x0.v),
        times=nodes)
    prob = cp.Problem(cp.Minimize((steps / (bc.tf / N)) @ cp.norm(F, 2, axis=1)), cons + corridor)
    try:
        prob.solve(solver=solver, verbose=verbose, **solver_kwargs)
    except Exception as exc:
        return dict(ok=False, error=str(exc), wall=time.perf_counter() - t0)
    if (prob.status not in ("optimal", "optimal_inaccurate", "user_limit")
            or any(x.value is None for x in (F, r, v, z))):
        return dict(ok=False, status=prob.status, wall=time.perf_counter() - t0)
    try:
        route = _route_indices(z.value, N, len(regions))
    except ValueError as exc:
        return dict(ok=False, status=prob.status, error=str(exc),
                    wall=time.perf_counter() - t0)
    return dict(ok=True, optimal=prob.status == "optimal", status=prob.status,
                times=nodes, J=float(prob.value), F=np.asarray(F.value),
                impulse=float(np.linalg.norm(F.value, axis=1) @ steps),
                r=np.asarray(r.value), v=np.asarray(v.value),
                region_sequence=route, binary=np.eye(len(regions), dtype=int)[route],
                route_binary_count=sum(x.size for x in z.variables()),
                wall=time.perf_counter() - t0)

def solve_inner_socp_fixed_route(sys_params, bc, tau, regions, fixed_route,
                                  solver="CLARABEL", verbose=False, **solver_kwargs):
    """Original full-agent SOCP plus fixed linear corridor inequalities.

    fixed_route accepts plan['binary'] or plan['region_sequence'].
    No binary decision variables remain. Positions and thrusts are optimized
    afresh, not fixed to the reduced planner's solution or used as hard targets.
    For a tangent region, both endpoints satisfy n @ (p_k - c_k) >= R.
    Existing attitude rollout, torque allocation, cones, boundary conditions
    and objective are retained. Like the supplied original, no u_max is added.

    Returns original sol keys, including the duals for envelope_grad_socp.
    That gradient is for this fixed corridor's value under regularity conditions;
    it does not differentiate discrete route selection or prove global outer
    optimality. Regions have no tau dependence because of the assembly sphere.
    """
    t0 = time.perf_counter()
    N = sys_params.N
    A = len(sys_params.rs)
    nodes = bc.grid(N)
    steps = np.diff(nodes)
    tau = np.asarray(tau, float).reshape(N, 3)
    Rs, _ = attitude_rollout(sys_params, bc, tau)
    rs_body = [np.asarray(q, float) for q in sys_params.rs]
    cosnu = float(np.cos(sys_params.nu))

    U = cp.Variable((A * N, 3))
    r = cp.Variable((N + 1, 3))
    v = cp.Variable((N + 1, 3))
    t = cp.Variable(A * N)
    cons = [r[0] == bc.x0.r, v[0] == bc.x0.v,
            r[N] == bc.xf.r, v[N] == bc.xf.v]
    dyn_cons, torque_cons = [], []
    for k in range(N):
        dt = steps[k]
        Uk = U[k * A:(k + 1) * A, :]
        Psi = np.asarray(th_psi_matrix(sys_params.mu, sys_params.a,
                                       sys_params.e, nodes[k]))[3:6, :]
        thrust = cp.sum(Uk, axis=0)
        cons.append(r[k + 1] == r[k] + dt * v[k])
        cd = (v[k + 1] == v[k] + dt * (
            Psi[:, :3] @ r[k] + Psi[:, 3:] @ v[k]
            + (Rs[k] @ thrust) / sys_params.m))
        cons.append(cd)
        dyn_cons.append(cd)
        torque = sum(cp.hstack([
            rs_body[i][1] * Uk[i, 2] - rs_body[i][2] * Uk[i, 1],
            rs_body[i][2] * Uk[i, 0] - rs_body[i][0] * Uk[i, 2],
            rs_body[i][0] * Uk[i, 1] - rs_body[i][1] * Uk[i, 0]])
            for i in range(A))
        ct = (torque == tau[k])
        cons.append(ct)
        torque_cons.append(ct)
        for i in range(A):
            cons.append(cp.norm(Uk[i], 2) <= t[k * A + i])
            rho_hat = rs_body[i] / np.linalg.norm(rs_body[i])
            cons.append(cosnu * cp.norm(Uk[i], 2) <= -(rho_hat @ Uk[i]))

    route = _route_indices(fixed_route, N, len(regions))
    corridor, collision_cons, _ = _corridor_constraints(
        r, regions, route, start=bc.x0.r, finish=bc.xf.r,
        first_step=np.asarray(bc.x0.r) + steps[0] * np.asarray(bc.x0.v),
        times=nodes)
    cons += corridor
    prob = cp.Problem(cp.Minimize(np.repeat(steps / (bc.tf / N), A) @ t
                                + FUEL_L2_REG * (np.repeat(steps / (bc.tf / N), A) @ cp.sum(cp.square(U), axis=1))), cons)
    try:
        prob.solve(solver=solver, verbose=verbose, **solver_kwargs)
    except Exception as exc:
        return dict(ok=False, error=str(exc), wall=time.perf_counter() - t0)
    # Require a converged continuous optimum for the envelope gradient.
    if prob.status != "optimal" or any(x.value is None for x in (U, r, v)):
        return dict(ok=False, status=prob.status, wall=time.perf_counter() - t0)

    U_v = np.transpose(U.value.reshape(N, A, 3), (1, 0, 2))
    thrust = U_v.sum(axis=0)
    return dict(
        ok=True, times=nodes, J=float(prob.value), U=U_v,
        impulse=float(np.linalg.norm(U_v, axis=2).sum(axis=0) @ steps),
        r=np.asarray(r.value), v=np.asarray(v.value),
        Rs=Rs, thrust=thrust,
        F=np.asarray([Rs[k] @ thrust[k] for k in range(N)]),
        region_sequence=route, binary=np.eye(len(regions), dtype=int)[route],
        lam_torque=np.asarray([c.dual_value for c in torque_cons]),
        lam_dyn=np.asarray([c.dual_value for c in dyn_cons]),
        lam_collision=[c.dual_value for c in collision_cons],
        status=prob.status, wall=time.perf_counter() - t0)

def socp_finalize_fixed_route(
    sys_params, bc, tau, regions, fixed_route,
    solver="CLARABEL", **solver_kwargs,
):
    import numpy as np
    from spacecraft_libraries.data_structures import (
        StateVectorLie, Trajectory, ControlHistory,
    )
    from spacecraft_libraries.new_opts import so3_log

    N = sys_params.N
    tau = np.asarray(tau, dtype=float).reshape(N, 3)

    sol = solve_inner_socp_fixed_route(
        sys_params, bc, tau,
        regions=regions,
        fixed_route=fixed_route,
        solver=solver,
        **solver_kwargs,
    )
    if not sol.get("ok"):
        raise RuntimeError(
            f"Fixed-route finalization failed: "
            f"{sol.get('status')} {sol.get('error', '')}"
        )

    Rs, omegas = attitude_rollout(sys_params, bc, tau)

    states = [
        StateVectorLie(
            r=sol["r"][k],
            v=sol["v"][k],
            phi=so3_log(Rs[k]),
            omega=omegas[k],
        )
        for k in range(N + 1)
    ]
    traj = Trajectory(
        states=states,
        times=bc.grid(N),
    )

    U = sol["U"]
    ctrl = ControlHistory(
        tau=tau,
        U=U,
        force=U.sum(axis=0),
        dt=np.diff(bc.grid(N)) if bc.time_nodes is not None else bc.tf / N,
    )

    q = np.array([
        [
            Rs[k] @ np.asarray(point, dtype=float)
            for k in range(N)
        ]
        for point in sys_params.rs
    ])

    return traj, ctrl, q, float(sol["J"])
