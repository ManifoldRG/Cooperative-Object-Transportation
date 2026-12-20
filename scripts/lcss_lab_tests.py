"""L-CSS reviewer tests for the gated tent (GT), to run on one machine.

Everything goes through Jowett's scripts/rerun_simulations_for_LCSS.py, so the
scenarios, nominals and solvers are the paper's. Each test is a patched copy of
that script (window W, segment pushes on/off) run on all 640 orbital cases.

Tests, in the order they run (cheapest first):
  hardware  machine and package versions (for the paper's hardware sentence)
  stress    exactly and nearly coincident free nodes, straight into GT
  w10       GT + balls and GT + split planes at W=10 (the paper's setting):
            refinement depth, fallback use, stage timings, runtime quantiles
  noseg     GT + balls at W=10 without segment pushes (node-only sweep)
  w5 w2 w1  GT + balls at W=5, 2, 1 (window study; w1 is the slow one)
  scpcold scpwarm  centralized SCP from the nominals and from the certified GT output
            (M = 20, 40; seeds 1-10), for a paired comparison on the common grid

Usage:
  python scripts/lcss_lab_tests.py run                 # everything, resumable
  python scripts/lcss_lab_tests.py run --quick         # 2 sizes x 2 seeds, minutes
  python scripts/lcss_lab_tests.py run --tests w10 noseg
  python scripts/lcss_lab_tests.py summarize           # writes summary.txt + CSVs
  python scripts/lcss_lab_tests.py speeds              # relative speeds of the W=10 outputs

Stop with Ctrl-C and rerun the same command to resume. Results land in
results/LCSS_lab_tests/ (or --out). Send back summary.txt, all_runs.csv,
stress.csv and hardware.json.
"""
from pathlib import Path
import argparse, csv, json, os, platform, statistics, subprocess, sys, time

REPO = Path(__file__).resolve().parent.parent
BASE = REPO / 'scripts' / 'rerun_simulations_for_LCSS.py'
COUNTS = [20, 40, 70, 100, 150, 200, 300, 500]
LAYOUTS = ['random', 'antipodal']
# name: (window, segment pushes, methods)
VARIANTS = {
    'w10':   (10, True,  ['gt_balls', 'gt_planes']),
    'noseg': (10, False, ['gt_balls']),
    'w5':    (5,  True,  ['gt_balls']),
    'w2':    (2,  True,  ['gt_balls']),
    'w1':    (1,  True,  ['gt_balls']),
    'scpcold': (10, True, ['gt_planes', 'scp']),   # SCP from the colliding nominals (as in the paper)
    'scpwarm': (10, True, ['gt_planes', 'scp']),   # SCP from the certified GT + split-planes output
}
SUBSET = {'scpcold': ([20, 40], list(range(1, 11))), 'scpwarm': ([20, 40], list(range(1, 11)))}
ORDER = ['hardware', 'stress', 'w10', 'noseg', 'w5', 'w2', 'w1', 'scpcold', 'scpwarm']


def say(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str))


# ---------------------------------------------------------------- hardware
def hardware(out):
    info = dict(platform=platform.platform(), machine=platform.machine(),
                processor=platform.processor(), logical_cpus=os.cpu_count(),
                python=sys.version.split()[0])
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                info['cpu_model'] = line.split(':', 1)[1].strip(); break
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemTotal'):
                info['ram_gb'] = round(int(line.split()[1]) / 1e6, 1); break
    except OSError:
        pass
    for name in ['numpy', 'scipy', 'numba', 'cvxpy', 'clarabel']:
        try:
            info[name] = __import__(name).__version__
        except Exception as exc:
            info[name] = 'missing: ' + str(exc)
    try:
        info['git_commit'] = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
                                            capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    save(out / 'hardware.json', info)
    say('hardware:', json.dumps(info))


# ------------------------------------------------------------------ stress
def stress(out, quick):
    """Coincident and nearly coincident free nodes fed straight to GT.

    Starts sit on a circle (pairwise separated), goals are antipodal, and the
    pinned steps are {0, 1, T}. 'coincident' puts every agent at the origin at
    every free step; 'near' perturbs that by eps; 'crossing' uses straight
    lines, which all meet exactly at the origin at the middle step.
    """
    import numpy as np
    sys.path[:0] = [str(REPO / 'multi_payload' / 'studies'), str(REPO)]
    import gated_tent as gt
    gt.warmup_refined()
    T, delta0, rows = 30, 10.0, []
    cases = [('coincident', 0.0), ('near', 1e-12), ('near', 1e-6), ('near', 1e-3), ('crossing', 0.0)]
    sizes = [2, 8] if quick else [2, 8, 32]
    for M in sizes:
        ang = 2 * np.pi * np.arange(M) / M
        start = delta0 * max(M, 4) * np.c_[np.cos(ang), np.sin(ang), np.zeros(M)]
        times = np.linspace(0.0, 500.0, T + 1)
        delta = np.full((M, M), delta0)
        rng = np.random.default_rng(M)
        for masses_kind in ['unit', 'random']:
            masses = np.ones(M) if masses_kind == 'unit' else rng.uniform(1.0, 500.0, M)
            for kind, eps in cases:
                ref = np.zeros((M, T + 1, 3))
                if kind == 'crossing':
                    s = np.clip((np.arange(T + 1) - 1) / (T - 1), 0, 1)
                    ref = start[:, None, :] * (1 - 2 * s)[None, :, None]
                else:
                    ref[:, 2:T] = eps * rng.standard_normal((M, T - 2, 3))
                ref[:, 0] = ref[:, 1] = start
                ref[:, T] = -start
                for window in [1, 10]:
                    for seg in [True, False]:
                        t0 = time.perf_counter()
                        try:
                            X, tt, _, rep = gt.deconflict_refined(ref, times, delta, masses, window=window,
                                                                  segment_pushes=seg, budget_s=600.0)
                            row = dict(status=rep['status'], refinement_levels=rep['refinement_levels'],
                                       final_intervals=rep['final_intervals'],
                                       iterations=sum(l['accepted_iterations'] for l in rep['levels']),
                                       fallback_steps=sum(l['fallback_steps'] for l in rep['levels']),
                                       gate_rejections=sum(l['gate_rejections'] for l in rep['levels']),
                                       node_worst=rep['levels'][-1].get('node_worst'),
                                       min_margin=rep['minimum_clearance_margin'],
                                       finite=bool(np.isfinite(X).all()))
                        except Exception as exc:
                            row = dict(status='error: ' + str(exc)[:120])
                        row = dict(M=M, masses=masses_kind, case=kind, eps=eps, window=window,
                                   segment_pushes=seg, seconds=round(time.perf_counter() - t0, 3), **row)
                        rows.append(row)
                        say('stress', {k: row.get(k) for k in ['M', 'masses', 'case', 'eps', 'window',
                                                               'segment_pushes', 'status', 'iterations',
                                                               'fallback_steps', 'refinement_levels', 'seconds']})
    write_csv(out / 'stress.csv', rows)
    bad = [r for r in rows if r['status'] != 'certified']
    say(f'stress: {len(rows) - len(bad)}/{len(rows)} certified')


# ------------------------------------------------------------- orbital runs
def patched_script(out, name):
    window, seg, _ = VARIANTS[name]
    src = BASE.read_text(encoding='utf-8')
    a, b = 'masses,weighted,10,kind,', 'no_segment_pushes=False'
    if src.count(a) != 1 or src.count(b) != 1:
        raise SystemExit('rerun_simulations_for_LCSS.py changed; update the patch strings in lcss_lab_tests.py')
    src = src.replace(a, f'masses,weighted,{window},kind,').replace(b, f'no_segment_pushes={not seg}')
    if name == 'scpwarm':
        c = '''"            refs=original if original is not None else [dict(ok=True,r=s['r'],v=s['v'],F=s['F']) for s in weighted]",'''
        d = '''"            z=np.load(folder/'gt_planes.npz')",
        "            if len(z['times'])!=sc.N+1 or len(z['positions'])!=sc.M:raise RuntimeError('GT output refined or missing: no common grid')",
        "            refs=[dict(ok=True,r=z['positions'][i],v=z['velocities'][i],F=z['forces'][i]) for i in range(sc.M)]",'''
        if src.count(c) != 1:
            raise SystemExit('rerun_simulations_for_LCSS.py changed; update the scpwarm patch in lcss_lab_tests.py')
        src = src.replace(c, d)
        # The baseline returns at once when its start is already safe; keep iterating from it instead.
        e = '''        "        status = 'converged';checkpoint(cert)",\n        '        return finish()','''
        if src.count(e) != 1:
            raise SystemExit('rerun_simulations_for_LCSS.py changed; update the scpwarm early-return patch')
        src = src.replace(e, '''        "        checkpoint(cert)",''')
    path = out / 'variants' / name / 'rerun_simulations_for_LCSS.py'
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding='utf-8') != src:
        path.write_text(src, encoding='utf-8')
    return path


def run_variant(out, name, workers, counts, seeds):
    _, _, methods = VARIANTS[name]
    script = patched_script(out, name)
    groups = [g for g in (seeds[i::workers] for i in range(workers)) if g]
    total = len(LAYOUTS) * len(counts) * len(seeds)
    weight = {M: M * M for M in counts}
    total_w = len(LAYOUTS) * len(seeds) * sum(weight.values())
    procs = []
    (out / name).mkdir(parents=True, exist_ok=True)
    for i, group in enumerate(groups, 1):
        gout = out / name / f'g{i}'
        cmd = [sys.executable, '-B', str(script), '--repo', str(REPO), '--scope', 'orbital', '--no-plot',
               '--methods', *methods, '--counts', *map(str, counts), '--seeds', *map(str, group),
               '--layouts', *LAYOUTS, '--out', str(gout)]
        if (gout / 'settings.json').exists():
            cmd.append('--resume')
        log = (out / name / f'g{i}.log').open('a')
        procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
    say(f'[{name}] {total} cases, methods {methods}, {len(groups)} parallel groups')
    start = time.monotonic(); first = None
    try:
        while True:
            alive = any(p.poll() is None for p, _ in procs)
            done = list((out / name).glob('g*/cases/*/completed.json'))
            done_w = sum(weight.get(int(f.parent.name.split('_M')[1].split('_')[0]), 0) for f in done)
            if first is None:
                first = (len(done), done_w)
            el = time.monotonic() - start
            rate = (done_w - first[1]) / el if el > 0 else 0
            eta = f'~{(total_w - done_w) / rate / 60:.0f} min left' if rate > 0 else 'estimating'
            say(f'[{name}] {len(done)}/{total} cases, {100 * done_w / total_w:.0f}% of work, '
                f'{el / 60:.0f} min elapsed, {eta if alive else "finished"}')
            if not alive:
                break
            time.sleep(60)
    except KeyboardInterrupt:
        for p, _ in procs:
            p.terminate()
        raise
    finally:
        for _, log in procs:
            log.close()
    codes = [p.returncode for p, _ in procs]
    if any(codes):
        say(f'[{name}] WARNING: group exit codes {codes}; see {out / name}/g*.log')


# ----------------------------------------------------------------- summary
def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def collect(out):
    rows, errors = [], []
    for name in [v for v in VARIANTS if not v.startswith('scp')]:
        for case in sorted((out / name).glob('g*/cases/*')):
            done = case / 'completed.json'
            if done.exists():
                err = json.loads(done.read_text()).get('error')
                if err:
                    errors.append(dict(variant=name, case=case.name, error=err))
            for f in sorted(case.glob('gt_*.json')):
                r = json.loads(f.read_text()); d = r.get('details') or {}
                corr = d.get('correction') or {}; lv = corr.get('levels') or []
                rows.append(dict(
                    variant=name, layout=r.get('layout'), M=r.get('M'), seed=r.get('seed'), method=r.get('method'),
                    status=r.get('status'), safe=r.get('safe'), seconds=r.get('seconds'), gap_pct=r.get('gap_pct'),
                    correction_seconds=d.get('correction_seconds'), corridor_seconds=d.get('corridor_seconds'),
                    final_grid_nominal_seconds=d.get('final_grid_nominal_seconds'),
                    nominal_preparation_seconds=r.get('nominal_preparation_seconds'),
                    refinement_levels=d.get('refinement_levels'), final_intervals=d.get('final_intervals'),
                    node_iterations=d.get('node_iterations'),
                    fallback_steps=sum(l.get('fallback_steps', 0) for l in lv),
                    gate_rejections=sum(l.get('gate_rejections', 0) for l in lv),
                    correction_margin=corr.get('minimum_clearance_margin'),
                    final_margin=d.get('minimum_clearance_margin')))
    return rows, errors


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))] if v else float('nan')


def summarize(out):
    rows, errors = collect(out)
    write_csv(out / 'all_runs.csv', rows); write_csv(out / 'errors.csv', errors)
    L = []
    if (out / 'hardware.json').exists():
        L += ['HARDWARE', (out / 'hardware.json').read_text(), '']
    if (out / 'config.json').exists():
        L += ['CONFIG (timings were taken with this many runs in parallel)', (out / 'config.json').read_text(), '']
    if (out / 'stress.csv').exists():
        st = list(csv.DictReader((out / 'stress.csv').open()))
        ok = [r for r in st if r['status'] == 'certified']
        L += [f'STRESS: {len(ok)}/{len(st)} certified',
              '  max iterations %s, max fallback steps %s, max refinement levels %s' % (
                  max((int(r['iterations']) for r in ok), default='-'),
                  max((int(r['fallback_steps']) for r in ok), default='-'),
                  max((int(r['refinement_levels']) for r in ok), default='-'))]
        L += ['  NOT certified: ' + json.dumps(r) for r in st if r['status'] != 'certified'] + ['']
    for name in [v for v in VARIANTS if not v.startswith('scp')]:
        for method in sorted({r['method'] for r in rows if r['variant'] == name}):
            R = [r for r in rows if r['variant'] == name and r['method'] == method]
            W, seg, _ = VARIANTS[name]
            safe = [r for r in R if r['safe']]
            status = {}
            for r in R:
                status[r['status']] = status.get(r['status'], 0) + 1
            depth = {}
            for r in R:
                depth[r['refinement_levels']] = depth.get(r['refinement_levels'], 0) + 1
            L += [f'{name.upper()}: {method}, W={W}, segment pushes {"on" if seg else "off"}',
                  f'  runs {len(R)}, verified safe {len(safe)}, status {status}',
                  f'  runs that used the fallback: {sum(1 for r in R if r["fallback_steps"])}'
                  f' (total fallback steps {sum(r["fallback_steps"] for r in R)})',
                  f'  refinement depth histogram {dict(sorted(depth.items(), key=lambda kv: str(kv[0])))},'
                  f' largest final grid {max((r["final_intervals"] or 0 for r in R), default=0)} intervals',
                  '  layout     M    n safe  gap%   t_mean  t_med   t_p95   t_max  corr_s corridor_s refined fallback']
            for layout in LAYOUTS:
                for M in COUNTS:
                    G = [r for r in R if r['layout'] == layout and r['M'] == M]
                    if not G:
                        continue
                    t = [r['seconds'] for r in G if r['seconds'] is not None]
                    gaps = [r['gap_pct'] for r in G if r['safe'] and r['gap_pct'] is not None]
                    mean = lambda k: statistics.mean([r[k] for r in G if r[k] is not None] or [float('nan')])
                    L.append('  %-9s %4d %3d %4d %6.2f %7.2f %7.2f %7.2f %7.2f %7.2f %9.2f %7d %8d' % (
                        layout, M, len(G), sum(1 for r in G if r['safe']),
                        statistics.mean(gaps) if gaps else float('nan'),
                        statistics.mean(t), statistics.median(t), q(t, .95), max(t),
                        mean('correction_seconds'), mean('corridor_seconds'),
                        sum(1 for r in G if r['refinement_levels']), sum(1 for r in G if r['fallback_steps'])))
            L.append('')
    scp = {}
    for name in ['scpcold', 'scpwarm']:
        for case in sorted((out / name).glob('g*/cases/*')):
            for f in ['gt_planes.json', 'scp.json']:
                if (case / f).exists():
                    r = json.loads((case / f).read_text()); d = r.get('details') or {}
                    scp[(name, f[:-5], r['layout'], r['M'], r['seed'])] = dict(
                        fuel=r.get('fuel_N_s'), safe=r.get('safe'), seconds=r.get('seconds'),
                        levels=d.get('refinement_levels'), status=r.get('status'))
    rows2 = []
    for (name, m, layout, M, seed), v in scp.items():
        if name != 'scpcold' or m != 'scp':
            continue
        gt = scp.get(('scpcold', 'gt_planes', layout, M, seed)); warm = scp.get(('scpwarm', 'scp', layout, M, seed))
        if gt and warm and v['safe'] and gt['safe'] and warm['safe'] and gt['levels'] == 0:
            rows2.append(dict(layout=layout, M=M, seed=seed, gt_fuel=gt['fuel'], scp_cold_fuel=v['fuel'],
                              scp_warm_fuel=warm['fuel'], gt_over_cold=gt['fuel'] / v['fuel'],
                              warm_over_cold=warm['fuel'] / v['fuel'], gt_over_warm=gt['fuel'] / warm['fuel'],
                              gt_s=gt['seconds'], scp_cold_s=v['seconds'], scp_warm_s=warm['seconds']))
    if scp:
        write_csv(out / 'scp_warm.csv', rows2)
        L += [f'SCP FROM THE GT OUTPUT: {len(rows2)} paired instances on the common T=30 grid '
              f'(of {sum(1 for k in scp if k[0] == "scpcold" and k[1] == "scp")} cold SCP runs)',
              '  layout     M   n  GT/cold  warm/cold  GT/warm   (mean; min-max of warm/cold)   t_cold  t_warm']
        for layout in LAYOUTS:
            for M in COUNTS:
                G = [r for r in rows2 if r['layout'] == layout and r['M'] == M]
                if G:
                    mean = lambda k: statistics.mean(r[k] for r in G)
                    L.append('  %-9s %3d %3d %8.4f %10.4f %8.4f   %.4f-%.4f   %7.1f %7.1f' % (
                        layout, M, len(G), mean('gt_over_cold'), mean('warm_over_cold'), mean('gt_over_warm'),
                        min(r['warm_over_cold'] for r in G), max(r['warm_over_cold'] for r in G),
                        mean('scp_cold_s'), mean('scp_warm_s')))
        L.append('')
    if errors:
        L += [f'WORKER ERRORS: {len(errors)} (see errors.csv)', '']
    text = '\n'.join(L)
    (out / 'summary.txt').write_text(text)
    print(text)
    say('wrote', out / 'summary.txt', 'and', out / 'all_runs.csv')


# ------------------------------------------------------------------ speeds
def speeds(out, headroom=10.0, tol=0.1):
    """Largest relative speed V of each certified GT output (W=10), and the
    refinement-depth bound it implies: a segment of duration D can fail only if
    V*D > l_tun/2, so at most ceil(log2(2*V*D0/l_tun)) halvings of a step D0.
    """
    import numpy as np
    files = sorted((out / 'w10').rglob('gt_balls.npz')) or sorted(out.rglob('gt_balls.npz'))
    rows = []
    for n, f in enumerate(files, 1):
        z = np.load(f)
        X, t, delta = z['corrected_reference'], z['times'], z['deltas']
        N0 = z['nominal_positions']
        if z['nominal_times'].shape != t.shape:      # nominal still on the first grid
            N0 = None
        rec = json.loads(f.with_suffix('.json').read_text())
        det = rec.get('details') or {}
        if not rec.get('safe'):
            continue
        dt = np.diff(t); step0 = t[-1] / det.get('initial_intervals', 30)
        V = Vn = 0.0; pred = 0; ratio = 0.0
        for i in range(len(X) - 1):
            r = delta[i, i + 1:] + headroom - tol
            ltun = 2 * np.sqrt(r * r - delta[i, i + 1:] ** 2)
            sp = np.linalg.norm(np.diff(X[i][None] - X[i + 1:], axis=1), axis=2) / dt
            v = sp.max(axis=1)
            V = max(V, float(v.max()))
            pred = max(pred, int(np.ceil(np.log2(np.maximum(2 * v * step0 / ltun, 1.0))).max()))
            ratio = max(ratio, float((sp * dt / (ltun[:, None] / 2)).max()))
            if N0 is not None:
                Vn = max(Vn, float((np.linalg.norm(np.diff(N0[i][None] - N0[i + 1:], axis=1), axis=2) / dt).max()))
        rows.append(dict(layout=rec['layout'], M=rec['M'], seed=rec['seed'],
                         levels=det.get('refinement_levels'), final_intervals=det.get('final_intervals'),
                         V=round(V, 4), V_nominal=round(Vn, 4) if N0 is not None else None,
                         predicted_max_levels=pred, max_len_over_half_ltun=round(ratio, 3)))
        if n % 20 == 0 or n == len(files):
            say(f'speeds {n}/{len(files)}')
    write_csv(out / 'speeds.csv', rows)
    if not rows:
        return say('speeds: no certified gt_balls.npz files found under', out)
    L = [f'RELATIVE SPEEDS of {len(rows)} certified GT outputs (W=10)',
         '  largest relative speed V: %.2f m/s (median over instances %.2f)' % (
             max(r['V'] for r in rows), statistics.median(r['V'] for r in rows)),
         '  largest V of the nominals: %.2f m/s' % max((r['V_nominal'] or 0) for r in rows),
         '  largest V / V_nominal: %.2f' % max(r['V'] / r['V_nominal'] for r in rows if r['V_nominal']),
         '  refinement levels: actual max %d, bound from V max %d' % (
             max(r['levels'] for r in rows), max(r['predicted_max_levels'] for r in rows)),
         '  instances with actual levels > bound: %d' % sum(1 for r in rows if r['levels'] > r['predicted_max_levels']),
         '  layout     M    n   V_max  Vnom_max  levels_max  bound_max']
    for layout in LAYOUTS:
        for M in COUNTS:
            G = [r for r in rows if r['layout'] == layout and r['M'] == M]
            if G:
                L.append('  %-9s %4d %3d %7.2f %8.2f %10d %10d' % (
                    layout, M, len(G), max(r['V'] for r in G), max((r['V_nominal'] or 0) for r in G),
                    max(r['levels'] for r in G), max(r['predicted_max_levels'] for r in G)))
    text = '\n'.join(L)
    (out / 'speeds.txt').write_text(text)
    print(text)
    say('wrote', out / 'speeds.txt', 'and', out / 'speeds.csv')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['run', 'summarize', 'speeds'])
    ap.add_argument('--out', type=Path, default=REPO / 'results' / 'LCSS_lab_tests')
    ap.add_argument('--tests', nargs='+', choices=ORDER, default=ORDER)
    ap.add_argument('--workers', type=int, help='parallel runs (default: half the logical CPUs, at most 10)')
    ap.add_argument('--quick', action='store_true', help='M in {20, 40}, seeds 1-2: a check that takes minutes')
    args = ap.parse_args()
    out = args.out.resolve() / ('quick' if args.quick else '')
    out.mkdir(parents=True, exist_ok=True)
    if args.command == 'summarize':
        return summarize(out)
    if args.command == 'speeds':
        return speeds(out)
    cfg = out / 'config.json'
    if cfg.exists():                       # resume with the same seed groups
        workers = json.loads(cfg.read_text())['workers']
        if args.workers and args.workers != workers:
            say(f'keeping --workers {workers} from the first run of this folder')
    else:
        workers = args.workers or max(1, min(10, (os.cpu_count() or 2) // 2))
        save(cfg, dict(workers=workers, quick=args.quick))
    counts = [20, 40] if args.quick else COUNTS
    seeds = [1, 2] if args.quick else list(range(1, 41))
    t0 = time.monotonic()
    for test in [t for t in ORDER if t in args.tests]:
        if test == 'hardware':
            hardware(out)
        elif test == 'stress':
            stress(out, args.quick)
        else:
            c, sd = SUBSET.get(test, (counts, seeds))
            if args.quick:
                c, sd = [20], [1]
            run_variant(out, test, workers, c, sd)
        say(f'--- {test} done, {(time.monotonic() - t0) / 60:.0f} min since start')
    summarize(out)


if __name__ == '__main__':
    main()
