"""Nonuniform-grid regressions for the current open-loop solver stack."""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multi_payload import scenario, socp_corridor as corridor_solvers
from multi_payload.verify import rollout
from multi_payload.socp_corridor import solve_inner_socp as corridor_socp
from spacecraft_libraries.data_structures import BoundaryConditions
from spacecraft_libraries.new_opts import th_psi_matrix, so3_exp
from spacecraft_libraries.solvers import socp_inner


def case():
    sc = scenario.generate('crossing', M=1, n_points=4, n_agents=4,
                           seed=4, N=8, tf=300)
    sp, bc = sc.sys_params_for(0, range(4))
    bc.time_nodes = 41 + 300 * np.linspace(0, 1, sp.N + 1)**1.4
    return sp, bc


@pytest.mark.parametrize('duration', [0, -1, np.nan, np.inf])
def test_invalid_duration(duration):
    with pytest.raises(ValueError):
        BoundaryConditions(None, None, duration).grid(8)


@pytest.mark.parametrize('intervals', [0, -1, 2.5, True])
def test_invalid_interval_count(intervals):
    with pytest.raises(ValueError):
        BoundaryConditions(None, None, 10).grid(intervals)


def test_bad_nodes_and_grid_copy():
    _, bc = case()
    nodes = bc.grid(8)
    nodes[0] = -100
    assert bc.time_nodes[0] == 41
    for grid in ([0, 300], np.zeros(9), np.arange(9),
                 np.r_[np.arange(8), np.nan], np.arange(9)[::-1]):
        with pytest.raises(ValueError):
            replace(bc, time_nodes=grid).grid(8)


def assert_translation(sp, bc, sol):
    y = np.r_[bc.x0.r, bc.x0.v]
    for k, dt in enumerate(np.diff(bc.grid(sp.N))):
        dy = th_psi_matrix(sp.mu, sp.a, sp.e, bc.grid(sp.N)[k]) @ y
        dy[3:] += sol['Rs'][k] @ sol['U'][:, k].sum(axis=0) / sp.m
        y = y + dt * dy
        np.testing.assert_allclose(y, np.r_[sol['r'][k+1], sol['v'][k+1]], atol=2e-6)
    np.testing.assert_allclose(y, np.r_[bc.xf.r, bc.xf.v], atol=2e-6)


def wide_regions():
    return [dict(A=np.vstack([np.eye(3), -np.eye(3)]), b=np.full(6, 1e6),
                 workspace_lower=np.full(3, -1e6), workspace_upper=np.full(3, 1e6))]


def test_uniform_parity_and_nonuniform_socp_gradient():
    sp, bc = case()
    rng = np.random.default_rng(2)
    tau = rng.normal(0, .02, (sp.N, 3))
    implicit = replace(bc, time_nodes=None)
    explicit = replace(bc, time_nodes=np.linspace(0, bc.tf, sp.N+1))
    a = socp_inner.solve_inner_socp(sp, implicit, tau)
    b = socp_inner.solve_inner_socp(sp, explicit, tau)
    assert a['ok'] and b['ok']
    np.testing.assert_allclose(a['U'], b['U'], atol=1e-7)
    sol = socp_inner.solve_inner_socp(sp, bc, tau)
    corridor = corridor_socp(sp, bc, tau)
    assert sol['ok'] and corridor['ok']
    assert_translation(sp, bc, sol)
    replay = rollout(sp, bc, sol['U'])
    np.testing.assert_allclose(replay['r'], sol['r'], atol=2e-6)
    np.testing.assert_array_equal(replay['times'], bc.time_nodes)
    np.testing.assert_allclose(replay['impulse'], sol['impulse'])
    np.testing.assert_allclose(sol['J'], corridor['J'], rtol=1e-7)
    np.testing.assert_allclose(sol['impulse'], np.linalg.norm(sol['U'], axis=2).sum(axis=0) @ np.diff(bc.grid(sp.N)))
    d = rng.normal(size=tau.shape)
    h = 1e-5
    fd = (socp_inner.solve_inner_socp(sp, bc, tau+h*d)['J'] - socp_inner.solve_inner_socp(sp, bc, tau-h*d)['J'])/(2*h)
    np.testing.assert_allclose(fd, np.sum(socp_inner.envelope_grad_socp(sp, bc, tau, sol)*d), rtol=.01)
    traj, ctrl, _, _ = socp_inner.socp_finalize(sp, bc, tau)
    np.testing.assert_array_equal(traj.times, bc.time_nodes)
    np.testing.assert_allclose(ctrl.dt, np.diff(bc.time_nodes))


def test_fixed_and_integer_route_match_base():
    sp, bc = case()
    tau = np.random.default_rng(5).normal(0, .02, (sp.N, 3))
    base = socp_inner.solve_inner_socp(sp, bc, tau)
    for solve in (corridor_solvers.solve_inner_socp_fixed_route,
                  corridor_solvers.solve_inner_misocp_route):
        sol = solve(sp, bc, tau, wide_regions(), fixed_route=np.zeros(sp.N, int), solver='CLARABEL')
        assert sol['ok']
        assert_translation(sp, bc, sol)
        np.testing.assert_allclose(sol['J'], base['J'], rtol=2e-6)
        np.testing.assert_allclose(sol['impulse'], base['impulse'], rtol=2e-6)
        np.testing.assert_allclose(socp_inner.envelope_grad_socp(sp, bc, tau, sol),
                                   socp_inner.envelope_grad_socp(sp, bc, tau, base), rtol=1e-4, atol=1e-3)
    traj, ctrl, _, _ = corridor_solvers.socp_finalize_fixed_route(sp, bc, tau, wide_regions(), np.zeros(sp.N, int))
    np.testing.assert_array_equal(traj.times, bc.time_nodes)
    np.testing.assert_allclose(ctrl.dt, np.diff(bc.time_nodes))


def test_moving_obstacle_uses_time_fraction():
    sp, bc = case()
    nodes = bc.grid(sp.N)
    sampled = corridor_solvers.make_test_obstacle(times=nodes)
    endpoints = corridor_solvers.make_test_obstacle()
    sampled_regions = corridor_solvers.build_convex_safe_regions(**sampled)
    endpoint_regions = corridor_solvers.build_convex_safe_regions(**endpoints)
    for full, short in zip(sampled_regions, endpoint_regions):
        _, bounds = corridor_solvers._corridor_time_bounds(short, sp.N, nodes)
        np.testing.assert_allclose(bounds, full['b'])



def test_current_gd_result_grid_and_impulse():
    from spacecraft_libraries.solvers.gradient_descent import solve_centralized_gd
    from multi_payload.gd_corridor import solve_centralized_gd as corridor_gd
    sp, bc = case()
    bc.xf = replace(bc.xf, phi=bc.x0.phi.copy())
    for solve in (solve_centralized_gd, corridor_gd):
        result = solve(sp, bc, 1e-4, initial_tau=np.zeros((sp.N, 3)),
                       max_restarts=1, max_runtime_s=5)
        np.testing.assert_array_equal(result['times'], bc.time_nodes)
        replay = rollout(sp, bc, result['control'])
        assert replay['V'] < 1e-4
        np.testing.assert_allclose(result['impulse'], replay['impulse'])


def test_net_force_planner_nonuniform_replay():
    import cvxpy as cp
    if 'SCIP' not in cp.installed_solvers():
        pytest.skip('SCIP is required for integer route planning')
    sp, bc = case()
    sol = corridor_solvers.solve_net_force_misocp(sp, bc, wide_regions(), solver='SCIP')
    assert sol['ok'], sol
    y = np.r_[bc.x0.r, bc.x0.v]
    for k, dt in enumerate(np.diff(bc.grid(sp.N))):
        dy = th_psi_matrix(sp.mu, sp.a, sp.e, bc.time_nodes[k]) @ y
        dy[3:] += sol['F'][k] / sp.m
        y = y + dt * dy
        np.testing.assert_allclose(y, np.r_[sol['r'][k+1], sol['v'][k+1]], atol=1e-5)
    np.testing.assert_allclose(sol['J'] * (bc.tf/sp.N), sol['impulse'], rtol=1e-6)


def fast_rate_case(terminal_rate=0.0):
    from spacecraft_libraries.data_structures import StateVectorLie, SystemParams
    rs = np.vstack((np.eye(3), -np.eye(3)))
    sp = SystemParams(mu=3.98e14, a=8e6, e=.2, nu=np.pi/3,
                      I=np.eye(3), m=100, rs=rs, N=3)
    x0 = StateVectorLie(r=np.zeros(3), v=np.zeros(3), phi=np.zeros(3),
                        omega=np.array([1., 0, 0]))
    xf = StateVectorLie(r=np.zeros(3), v=np.zeros(3), phi=np.array([1., 0, 0]),
                        omega=np.array([terminal_rate, 0, 0]))
    bc = BoundaryConditions(x0, xf, 102., np.array([41., 42., 43., 143.]))
    tau = np.array([[-1., 0, 0], [0., 0, 0], [terminal_rate/100, 0, 0]])
    return sp, bc, tau


@pytest.mark.parametrize('terminal_rate', [0.0, 1.0])
def test_fast_rates_on_short_steps_and_terminal_remain_feasible(terminal_rate):
    from spacecraft_libraries.solvers.parametric_oracle import (
        build_projector_parametric, build_inner_parametric)
    sp, bc, tau = fast_rate_case(terminal_rate)
    Rs, omega = socp_inner.attitude_rollout(sp, bc, tau)
    states = np.column_stack((np.array([np.array([0., 0, 0]),
                                        np.array([1., 0, 0]),
                                        np.array([1., 0, 0]),
                                        np.array([1., 0, 0])]), omega))
    solver, lbg, ubg, lbx, ubx, x0 = build_projector_parametric(sp, bc, 1e-4)
    x0[:] = np.r_[tau.ravel(), states.ravel()]
    assert np.all(x0 >= lbx) and np.all(x0 <= ubx)
    sol = solver(x0=x0, p=tau.ravel(), lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
    assert solver.stats()['return_status'] in {'Solve_Succeeded', 'Solved_To_Acceptable_Level'}
    projected = np.asarray(sol['x']).ravel()[:sp.N*3].reshape(sp.N, 3)
    rotations, rates = socp_inner.attitude_rollout(sp, bc, projected)
    np.testing.assert_allclose(rotations[-1], so3_exp(bc.xf.phi), atol=1e-6)
    np.testing.assert_allclose(rates[-1], bc.xf.omega, atol=1e-6)

    exact = socp_inner.solve_inner_socp(sp, bc, tau)
    assert exact['ok']
    inner, _, ilbg, iubg, _, meta = build_inner_parametric(sp, bc, 1e-4)
    U = exact['U']
    inner_guess = np.r_[U.ravel(), exact['r'].ravel(), exact['v'].ravel(),
                        states[:, :3].ravel(), omega.ravel(),
                        np.linalg.norm(U, axis=2).ravel()]
    assert np.all(inner_guess >= meta['lbx']) and np.all(inner_guess <= meta['ubx'])
    result = inner(x0=inner_guess, p=tau.ravel(), lbx=meta['lbx'], ubx=meta['ubx'],
                   lbg=ilbg, ubg=iubg)
    assert inner.stats()['return_status'] in {'Solve_Succeeded', 'Solved_To_Acceptable_Level'}


def test_gd_initializer_handles_nonuniform_grid_without_global_rng_changes():
    from spacecraft_libraries.solvers.parametric_oracle import make_nominal_tau
    sp, bc, _ = fast_rate_case()
    before = np.random.get_state()
    tau = make_nominal_tau(sp, bc, 1e-4, np.random.default_rng(42))
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    rotations, rates = socp_inner.attitude_rollout(sp, bc, tau)
    np.testing.assert_allclose(rotations[-1], so3_exp(bc.xf.phi), atol=1e-6)
    np.testing.assert_allclose(rates[-1], bc.xf.omega, atol=1e-6)



def test_gd_cold_start_replays_without_legacy_initialization(monkeypatch):
    from spacecraft_libraries import genetic_code
    from spacecraft_libraries.solvers import mppi_core
    from spacecraft_libraries.solvers.gradient_descent import solve_centralized_gd
    from multi_payload.gd_corridor import solve_centralized_gd as corridor_gd
    def unexpected(*args, **kwargs):
        raise AssertionError('GD called a legacy initializer')
    monkeypatch.setattr(mppi_core, 'make_nominal_tau', unexpected)
    monkeypatch.setattr(genetic_code, 'multiple_shooting_optimization_new', unexpected)
    sp, bc = case()
    for solve in (solve_centralized_gd, corridor_gd):
        result = solve(sp, bc, 1e-4, max_restarts=1, max_runtime_s=5)
        replay = rollout(sp, bc, result['control'])
        assert replay['V'] < 1e-4
        np.testing.assert_array_equal(result['times'], bc.time_nodes)


@pytest.mark.parametrize('module_name', [
    'spacecraft_libraries.solvers.gradient_descent', 'multi_payload.gd_corridor'])
def test_failed_initial_projection_is_rejected_before_thrust_allocation(monkeypatch, module_name):
    import importlib
    module = importlib.import_module(module_name)
    sp, bc = case()
    monkeypatch.setattr(module.ScenarioOracle, 'project', lambda self, tau: (None, None))
    def unexpected_inner(*args, **kwargs):
        raise AssertionError('Unprojected torque reached thrust allocation')
    monkeypatch.setattr(module, 'solve_inner_socp', unexpected_inner)
    with pytest.raises(RuntimeError, match='every start failed'):
        module.solve_centralized_gd(sp, bc, 1e-4,
            initial_tau=np.zeros((sp.N, 3)), max_restarts=1, max_runtime_s=5)


@pytest.fixture
def crossing_evaluator_case():
    from multi_payload.scenario import MultiPayloadScenario, Payload
    from spacecraft_libraries.data_structures import StateVectorLie
    def state(x):
        return StateVectorLie(np.array([x, 0., 0.]), np.zeros(3), np.zeros(3), np.zeros(3))
    ports = np.vstack((np.eye(3), -np.eye(3)))
    payloads = [Payload(10., np.eye(3), ports, state(-20), state(20)),
                Payload(10., np.eye(3), ports, state(20), state(-20))]
    return MultiPayloadScenario(3.98e14, 8e6, 0., np.pi/3, 60., 6, 1e-5, 2., 12, payloads)


@pytest.mark.parametrize('step5', ['cgd', 'dgd'])
def test_refined_gated_tent_to_bilevel_and_exact_verification(crossing_evaluator_case, monkeypatch, step5):
    from multi_payload import oracles, verify as verification
    sc = crossing_evaluator_case
    original_solve_all = oracles.solve_all
    reference_grids = []
    def uniform_references(sc_, **kwargs):
        reference_grids.append(sc_.grid())
        return original_solve_all(sc_, **kwargs)
    monkeypatch.setattr(oracles, 'solve_all', uniform_references)
    occupied = [list(range(6))] * 2
    # These seeds belong to the old grid and must be regenerated after refinement.
    prob = oracles.OracleProblem(sc, occupied, budget_s=5, seed=4,
                                tau_refs=[np.zeros((6, 3))] * 2)
    method = oracles.GatedTentOracle(h=.5, budget_s=30, max_restarts=1, step5=step5,
                                     gate_kwargs=dict(tol=.05))
    result = method.solve(prob)
    assert result.status == 'ok', result.info
    assert result.info['refinement_levels'] >= 1
    assert len(result.times) > sc.N + 1
    assert not np.allclose(np.diff(result.times), np.diff(result.times)[0])
    np.testing.assert_array_equal(reference_grids[0], np.linspace(0, 60, 7))
    assert sc.N == 6 and sc.time_nodes is None
    for payload in result.payloads:
        assert payload['control'].shape == (6, len(result.times)-1, 3)
        assert payload['tau'].shape == (len(result.times)-1, 3)
        np.testing.assert_array_equal(payload['times'], result.times)
    ver = verification.verify(sc, occupied, dict(payloads=result.payloads, times=result.times),
                              0., float('inf'))
    assert ver['all_terminal_ok'] and ver['collision_free'], ver
    assert not ver['bounds_applicable'] and ver['certificate_ok'] is None
    assert ver['min_separation'] >= sc.delta - 1e-6
    assert ver['score'] == ver['total_impulse'] and ver['score_units'] == 'N s'
    direct = sum(np.linalg.norm(p['control'], axis=2).sum(axis=0) @ np.diff(result.times)
                 for p in result.payloads)
    np.testing.assert_allclose(ver['score'], direct)


@pytest.mark.parametrize('objective', ['fuel', 'energy'])
def test_evaluator_harness_runs_actual_refinement(crossing_evaluator_case, monkeypatch, objective):
    from multi_payload import harness
    monkeypatch.setattr(harness.scenario, 'generate', lambda *args, **kw: crossing_evaluator_case)
    row = harness.run_task(dict(layout='crossing', M=2, points=6, agents=12, nu=60,
        seed=4, oracle='tent_gated', allocation='greedy', objective=objective, budget=5,
        N=6, tf=60, oracle_kwargs=dict(h=.5, max_restarts=1, gate_kwargs=dict(tol=.05))))
    assert row['status'] == 'ok' and row['success'], row
    assert row['initial_N'] == 6 and row['N'] > 6
    assert len(row['time_nodes']) == row['N'] + 1
    assert row['info_refinement_levels'] >= 1
    metric = 'total_impulse' if objective == 'fuel' else 'total_energy_integral'
    assert row['score'] == row[metric]
    assert row['score_units'] == ('N s' if objective == 'fuel' else 'N^2 s')
    assert row['gap_ratio'] is None and row['certificate_ok'] is None


def test_scenario_grid_roundtrip_and_shift(crossing_evaluator_case):
    sc = crossing_evaluator_case
    refined = sc.with_grid(np.array([41., 51., 61., 71., 76., 81., 91., 101.]))
    restored = scenario.from_dict(scenario.to_dict(refined))
    np.testing.assert_array_equal(restored.grid(), refined.grid())
    sp, bc = restored.sys_params_for(0, range(6))
    assert sp.N == 7
    np.testing.assert_array_equal(bc.grid(sp.N), refined.grid())
    assert sc.N == 6 and sc.time_nodes is None
    with pytest.raises(ValueError):
        sc.with_grid([0., 1., 1., 60.])


def test_exact_segment_check_detects_off_sample_crossing():
    from multi_payload.verify import min_separation
    stationary = np.zeros((2, 3))
    crossing = np.array([[-3.7, 0, 0], [6.3, 0, 0]])
    distance, where = min_separation([stationary, crossing])
    assert distance < 1e-12
    np.testing.assert_allclose(where[2], .37)


def test_score_uses_physical_integrals_across_grids(crossing_evaluator_case):
    from multi_payload.verify import verify
    sc = crossing_evaluator_case
    occupied = [[0], [0]]
    scores = []
    for times in (sc.grid(), np.sort(np.r_[sc.grid(), 35.])):
        U = np.zeros((1, len(times)-1, 3)); U[:, :, 0] = 1.
        data = dict(payloads=[dict(control=U, times=times)] * 2, times=times)
        checked = verify(sc, occupied, data, 0., float('inf'))
        scores.append(checked['score'])
        assert checked['score'] == 120.
        energy = verify(sc, occupied, data, 0., float('inf'), objective='energy')
        assert energy['score'] == 120. and energy['score_units'] == 'N^2 s'
    assert scores[0] == scores[1]


def test_verification_rejects_mismatched_controls_and_payload_times(crossing_evaluator_case):
    from multi_payload.verify import verify
    sc = crossing_evaluator_case
    times = np.sort(np.r_[sc.grid(), 35.])
    data = [dict(control=np.zeros((1, 7, 3)), times=times)] * 2
    with pytest.raises(ValueError, match='same final grid'):
        verify(sc, [[0], [0]], dict(payloads=data, times=sc.grid()), 0., float('inf'))
    with pytest.raises(ValueError, match='Controls must'):
        verify(sc, [[0], [0]], dict(payloads=[dict(control=np.zeros((1, 6, 3)))] * 2,
                                  times=times), 0., float('inf'))


def test_refined_oracle_never_falls_back_to_uniform_repair(crossing_evaluator_case, monkeypatch):
    from multi_payload import oracle as module
    sc = crossing_evaluator_case.with_grid([0, 10, 20, 30, 35, 40, 50, 60])
    refs = [dict(r=np.tile(p.x0.r, (8, 1)), v=np.zeros((8, 3))) for p in sc.payloads]
    def impossible_repair(*args, **kw):
        raise AssertionError('Uniform reference repair was called on a refined grid')
    def slacked(sc_, *args, **kw):
        return dict(slack=np.full(sc_.N+1, 1e4), fuel=0., objective_cost=0.)
    monkeypatch.setattr(module, 'repair', impossible_repair)
    monkeypatch.setattr(module, 'solve_payload', slacked)
    result = module.run_oracle(sc, refs, [{}, {}], [[0], [0]], [None, None],
                              [np.zeros(8)] * 2, max_expand=0)
    assert result['status'] == 'failed' and 'disabled' in result['reason']


def test_uncertified_gate_result_never_reaches_bilevel(crossing_evaluator_case, monkeypatch):
    from multi_payload import oracles
    sc = crossing_evaluator_case
    def unexpected(*args, **kw):
        raise AssertionError('Uncertified gate output reached the bi-level solver')
    monkeypatch.setattr(oracles, 'run_oracle', unexpected)
    result = oracles.GatedTentOracle(h=.5, max_refinements=0).solve(
        oracles.OracleProblem(sc, [list(range(6))] * 2))
    assert result.status == 'failed'
    assert result.info['gate']['status'] == 'refinement_limit'
    np.testing.assert_array_equal(result.times, sc.grid())


def test_uniform_reference_planner_rejects_refined_grid(crossing_evaluator_case):
    from multi_payload.translation import solve_reference
    sc = crossing_evaluator_case.with_grid([0, 10, 20, 30, 35, 40, 50, 60])
    with pytest.raises(ValueError, match='uniform grid'):
        solve_reference(sc, 0)


def test_final_grid_cannot_change_mission_epoch(crossing_evaluator_case):
    from multi_payload.verify import verify
    sc = crossing_evaluator_case
    with pytest.raises(ValueError, match='mission start'):
        verify(sc, [[0], [0]], dict(times=sc.grid()+1,
               payloads=[dict(control=np.zeros((1, 6, 3)))]*2), 0., float('inf'))


def test_scenario_loader_rejects_malformed_nodes(crossing_evaluator_case):
    data = scenario.to_dict(crossing_evaluator_case)
    data['time_nodes'] = [0., 60.]
    with pytest.raises(ValueError):
        scenario.from_dict(data)


def test_uniform_reference_duck_type_compatibility():
    from types import SimpleNamespace
    from multi_payload.translation import solve_reference
    sc = SimpleNamespace(N=3, dt=10., payloads=[SimpleNamespace(m=1.,
        x0=SimpleNamespace(r=np.zeros(3), v=np.zeros(3)),
        xf=SimpleNamespace(r=np.ones(3), v=np.zeros(3)))])
    result = solve_reference(sc, 0, psis=[np.zeros((3, 6))] * 3)
    assert result['ok']
    np.testing.assert_allclose(result['r'][-1], np.ones(3), atol=1e-7)


@pytest.mark.parametrize('N,tf', [(3, 17.), (8, 300.), (13, 300.)])
def test_uniform_attitude_bounds_preserve_original_constraints(N, tf):
    from spacecraft_libraries.solvers.parametric_oracle import build_projector_parametric
    sc = scenario.generate('crossing', M=1, n_points=4, n_agents=4, seed=4, N=N, tf=tf)
    sp, bc = sc.sys_params_for(0, range(4))
    expected = np.array([np.pi - 1e-3] * 3 + [2 * (np.pi - 1e-3) / (tf/N)] * 3)
    for nodes in (None, np.linspace(0, tf, N+1)):
        _, _, _, lower, upper, _ = build_projector_parametric(sp, replace(bc, time_nodes=nodes), 1e-4)
        np.testing.assert_allclose(upper[N*3:].reshape(N+1, 6), np.tile(expected, (N+1, 1)), rtol=1e-12)
        np.testing.assert_allclose(lower[N*3:], -upper[N*3:])


@pytest.mark.parametrize('seed,N', [(2, 8), (4, 8), (7, 12), (11, 12)])
def test_uniform_implicit_explicit_parity_across_current_stack(seed, N):
    from spacecraft_libraries.solvers.parametric_oracle import ScenarioOracle
    sc = scenario.generate('crossing', M=1, n_points=4, n_agents=4, seed=seed, N=N, tf=300)
    sp, bc = sc.sys_params_for(0, range(4))
    explicit = replace(bc, time_nodes=np.linspace(0, bc.tf, N+1))
    tau = np.random.default_rng(seed+200).normal(0, .02, (N, 3))
    a, b = socp_inner.solve_inner_socp(sp, bc, tau), socp_inner.solve_inner_socp(sp, explicit, tau)
    assert a['ok'] and b['ok']
    for key in ('J', 'U', 'r', 'v'):
        np.testing.assert_allclose(a[key], b[key], rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(socp_inner.envelope_grad_socp(sp, bc, tau, a),
        socp_inner.envelope_grad_socp(sp, explicit, tau, b), rtol=1e-6, atol=1e-6)
    for objective in ('fuel', 'energy'):
        a = corridor_socp(sp, bc, tau, objective=objective)
        b = corridor_socp(sp, explicit, tau, objective=objective)
        assert a['ok'] and b['ok']
        np.testing.assert_allclose(a['J'], b['J'], rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(a['U'], b['U'], rtol=1e-6, atol=1e-6)
    pa, sa = ScenarioOracle(sp, bc, 1e-4).project(tau)
    pb, sb = ScenarioOracle(sp, explicit, 1e-4).project(tau)
    assert pa is not None and pb is not None
    np.testing.assert_allclose(pa, pb, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(sa, sb, rtol=1e-6, atol=1e-7)


# Frozen costs from origin/main 04aacee (Sidh's December 20 baseline).
# Fixed gradient counts avoid comparing machines by wall-clock budgets.
@pytest.mark.parametrize('seed,N,expected', [
    (2, 8, [13.748584287841863, 9.100030669684497, 13.340797080562204, 13.340797080562204, 24.54409332389799]),
    (4, 8, [18.78068470139087, 15.30993423389528, 17.732155281766527, 17.732155281766527, 27.558149483259733]),
    (7, 12, [25.066942613469088, 10.276626876104089, 30.23369480023436, 30.23369480023436, 57.36585565500763]),
    (11, 12, [85.63812881042885, 71.47202760234498, 89.49967702269312, 89.49967702269312, 500.7871699169102]),
])
def test_uniform_costs_match_sidh_main_baseline(seed, N, expected):
    from multi_payload import translation, gd_corridor
    from spacecraft_libraries.solvers import gradient_descent as gd, mppi_core
    sc = scenario.generate('crossing', M=1, n_points=4, n_agents=4, seed=seed, N=N, tf=300, nu_deg=60)
    sp, bc = sc.sys_params_for(0, range(4))
    tau = np.random.default_rng(seed+200).normal(0, .02, (N, 3))
    actual = [socp_inner.solve_inner_socp(sp, bc, tau)['J'], translation.solve_reference(sc, 0)['cost']]
    common = mppi_core.make_nominal_tau(sp, bc, 1e-4, np.random.default_rng(seed+500))
    for module, options in ((gd, {}), (gd_corridor, dict(objective='fuel')),
                             (gd_corridor, dict(objective='energy'))):
        original = module.envelope_grad_socp
        calls = [0]
        def bounded(*args, **kw):
            calls[0] += 1
            return np.zeros((N, 3)) if calls[0] > 3 else original(*args, **kw)
        module.envelope_grad_socp = bounded
        try:
            result = module.solve_centralized_gd(sp, bc, 1e-4, initial_tau=common,
                restarts=False, max_restarts=1, rel_step=.03, min_rel_step=.015, **options)
            actual.append(result['cost'])
        finally:
            module.envelope_grad_socp = original
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


def _sidh_lab_runner():
    import importlib.util
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'lcss_lab_tests.py'
    spec = importlib.util.spec_from_file_location('sidh_lab_regression', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('variant', ['w10', 'noseg', 'w5', 'w2', 'w1', 'scpcold', 'scpwarm'])
def test_sidh_lab_variants_generate_valid_scripts(tmp_path, variant):
    lab = _sidh_lab_runner()
    path = lab.patched_script(tmp_path, variant)
    source = path.read_text(encoding='utf-8')
    compile(source, str(path), 'exec')
    assert f'masses,weighted,{lab.VARIANTS[variant][0]},kind,' in source
    if variant == 'scpwarm':
        assert "z=np.load(folder/'gt_planes.npz')" in source
        assert 'GT output refined or missing: no common grid' in source
    elif variant == 'scpcold':
        assert 'refs=original if original is not None' in source


def test_sidh_quick_stress_preserves_certification_and_iteration_summary(tmp_path):
    import csv
    lab = _sidh_lab_runner()
    lab.stress(tmp_path, quick=True)
    with (tmp_path/'stress.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 80
    assert all(row['status'] == 'certified' and row['finite'] == 'True' for row in rows)
    assert max(int(row['iterations']) for row in rows) == 506
    assert max(int(row['fallback_steps']) for row in rows) == 56
    assert max(int(row['refinement_levels']) for row in rows) == 4


def test_sidh_speed_analysis_uses_nonuniform_interval_durations(tmp_path):
    import csv, json
    lab = _sidh_lab_runner()
    folder = tmp_path/'w10'/'fixture'
    folder.mkdir(parents=True)
    times = np.array([0., 1., 2., 4.])
    positions = np.zeros((2, 4, 3))
    positions[0, :, 0] = [0., 2., 5., 8.]
    positions[1, :, 0] = 20.
    np.savez(folder/'gt_balls.npz', corrected_reference=positions, times=times,
             deltas=np.array([[0., 1.], [1., 0.]]),
             nominal_positions=positions/2, nominal_times=times)
    (folder/'gt_balls.json').write_text(json.dumps(dict(safe=True, layout='random', M=2,
        seed=1, details=dict(initial_intervals=2, final_intervals=3, refinement_levels=1))))
    lab.speeds(tmp_path)
    with (tmp_path/'speeds.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert float(rows[0]['V']) == 3.
    assert float(rows[0]['V_nominal']) == 1.5
