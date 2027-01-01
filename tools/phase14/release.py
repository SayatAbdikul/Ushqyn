"""Verify, materialize or replay the timed Phase 14 image without a board."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.bundle import IP, NAME, save
from tools.phase7.release import check, digest, install, read, run, sha, verify_route
from tools.phase14.compare import HZ, RECIPE, evaluate
from tools.phase14.programs import prepare

WORK = ROOT/'work/phase14'
RELEASE = ROOT/'hardware/releases/phase14'
JOBS = ('memory', 'control', 'slow', 'bridge', 'recovery', 'layers', 'diagnostics')


def check_multipliers(resources):
    match = re.search(rb'^\s*--MULT9X9\s*\|\s*(\d+)', resources, re.M)
    check(match and int(match[1]) == 64, 'expected 64 routed 9-bit multipliers')
    wide = re.search(rb'^\s*--MULT36X36\s*\|\s*(\d+)', resources, re.M)
    check(wide and int(wide[1]) == 4, 'expected four routed requantizers')


def check_reports(route, base, reports, hz=HZ):
    verify_route(route, hz)
    check(str(RECIPE.relative_to(ROOT)) in route['inputs'], 'unexpected build recipe')
    check(route['inputs'][IP] == read(ROOT/'hardware/releases/phase7/manifest.json')['controller_sha256'],
          'unexpected SDRAM controller')
    previous = ROOT/'hardware/releases/phase13'
    old = read(previous/'manifest.json')
    check(sha(base/'baseline/programs/manifest.json') ==
          read(ROOT/'hardware/releases/phase11/manifest.json')['inventory_sha256'],
          'changed Phase 11 compiler inputs')
    for report in ('validation/memory.json', 'validation/slow.json'):
        check(sha(previous/report) == old['artifacts'][report], 'changed baseline '+report)
    design = {k: v for k, v in route['inputs'].items() if k.startswith('rtl/')
              and Path(k).name not in ('uart_rx.sv', 'uart_tx.sv')}
    for job in JOBS:
        r = reports[job]
        check(r['physical_board'] is False and r['status'] == 'passed', 'failed '+job)
        check(r['sources'].get('test/phase13/mult9.sv') == sha(ROOT/'test/phase13/mult9.sv'),
              'wrong multiplier simulation model')
        full = job in ('memory', 'control', 'slow', 'diagnostics')
        expected = {k: v for k, v in design.items() if full or Path(k).name not in
                    ('sdram_refresh.sv', 'hs_sdram_burst_port.sv')}
        check(expected == {k: v for k, v in r['sources'].items() if k.startswith('rtl/')},
              'simulator and route differ: '+job)
        if full and job != 'diagnostics':
            check('test/phase10/controller.sv' in r['sources']
                  and r['delayed_ack'] == (job == 'slow')
                  and r['single_line'] == (job == 'control'), 'memory model mismatch')
    diag = reports['diagnostics']
    check(diag['clock_hz'] == hz and diag['long_read']['checked_bytes'] == 2061
          and diag['long_read']['command_bytes'] == 4096 and diag['long_read']['dma_cycles'] > 0
          and diag['dense_lengths'] == [*range(1, 21), 27, 63, 64, 65, 66, 255, 256],
          'incomplete diagnostics')
    pinned = [r for r in reports['memory']['results']
              if r['fixture'].startswith('original-') and r['fixture'].endswith('-pinned')]
    check(len(pinned) == len(diag['results']) == 2, 'missing board client trials')
    for row, ref in zip(diag['results'], pinned, strict=True):
        check(row['name'] == ref['fixture'] and row['scores_hex'] == ref['scores_hex']
              and row['probabilities_hex'] == ref['probabilities_hex']
              and 0 < row['score_cycles'] < row['elapsed_cycles'], 'board client mismatch')
    faults = reports['recovery']
    check(len(faults['results']) == 3 and faults['baseline']['overlap_cycles'] > 0
          and all(r['rerun'] == faults['baseline']
                  for r in faults['results']), 'failed fault recovery')
    check(reports['layers']['inventory_sha256'] == sha(base/'programs/manifest.json'),
          'different layer programs')
    summary = evaluate(base, reports, hz)
    # A valid board candidate must improve both original models. Absolute
    # and stretch targets have separate, explicit checks for performance CI.
    for name, model in summary['models'].items():
        check(model['phase14']['total_ms'] < model['phase13']['total_ms'],
              'latency regression '+name)
    return summary


def package(route_dir, base, dest, hz=HZ):
    """Keep the generated controller private. All other build inputs are hash-bound."""
    route = read(route_dir/'report.json')
    reports = {k: read(base/k/'report.json') for k in JOBS}
    summary = check_reports(route, base, reports, hz)
    sources = {}
    for files in [route['inputs'], *(r['sources'] for r in reports.values())]:
        for path, expected in files.items():
            check(sha(ROOT/path) == expected, 'source changed: '+path)
            if path != IP:
                sources[path] = expected
    local = [f for folder in ('tools/phase14','test/phase14')
             for f in (ROOT/folder).glob('*') if f.suffix in ('.py','.cpp','.sv')]
    for f in local:
        sources[str(f.relative_to(ROOT))] = sha(f)
    for path in ('tools/phase11/layout.py', 'tools/phase11/programs.py', 'tools/phase12/trim.py',
                 'tools/phase12/layout.py', 'tools/phase12/programs.py',
                 'tools/phase13/layout.py', 'tools/phase13/compare.py', 'tools/phase12/compare.py',
                 'tools/phase12/sparse.py', 'tools/phase12/depthwise.py',
                 'tools/phase7/pack_input.py', 'tools/phase7/fixtures.py',
                 'hardware/releases/phase11/manifest.json',
                 'tools/phase9/programs.py', 'tools/phase9/retention.py',
                 'tools/phase9/compare.py', 'tools/phase9/board.py',
                 'tools/phase8/compare.py', 'tools/phase8/programs.py', 'hardware/phase7/route.py',
                 'hardware/releases/phase7/manifest.json', 'hardware/releases/phase13/manifest.json',
                 'hardware/releases/phase13/validation/memory.json',
                 'hardware/releases/phase13/validation/slow.json'):
        sources[path] = sha(ROOT/path)
    pnr = route_dir/NAME/'impl/pnr'
    check_multipliers((pnr/(NAME+'.rpt.txt')).read_bytes())
    image = (pnr/(NAME+'.fs')).read_bytes()
    check(digest(image) == route['bitstream_sha256'], 'bitstream mismatch')
    ev = dest/'validation'
    ev.mkdir(parents=True, exist_ok=False)
    (dest/'ushqyn.fs.gz').write_bytes(gzip.compress(image, compresslevel=6, mtime=0))
    for key, data in dict(reports, route=route, comparison=summary).items():
        save(ev/(key+'.json'), data)
    for name, src in [('timing.html', pnr/(NAME+'_tr_content.html')),
                      ('resources.txt', pnr/(NAME+'.rpt.txt')), ('build.log', route_dir/'build.log')]:
        data = src.read_bytes().replace(str(ROOT).encode(), b'CHECKOUT')
        (ev/(name+'.gz')).write_bytes(gzip.compress(data, mtime=0))
    artifacts = {str(p.relative_to(dest)): sha(p) for p in [dest/'ushqyn.fs.gz', *ev.iterdir()]}
    save(dest/'manifest.json', dict(physical_board=False, timer_hz=hz, baud=750000,
         device='GW2AR-LV18QN88C8/I7 C', bitstream_sha256=digest(image), sources=sources,
         inventory_sha256=sha(base/'programs/manifest.json'), artifacts=artifacts))


def simulate(base, hz=HZ):
    def run_job(job):
        if job in ('layers', 'diagnostics'):
            args = [str(hz)] if job == 'diagnostics' else []
            run(f'test/phase14/{job}.py', base/'programs', base/job, *args)
        else:
            run('test/phase14/simulate.py', job, base/'programs', base/job, str(hz))

    # Each harness has a separate build directory and read-only fixtures.
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run_job, JOBS))


def verify(folder, base, replay=False, hz=HZ):
    manifest = read(folder/'manifest.json')
    check(manifest['timer_hz'] == hz and manifest['physical_board'] is False, 'wrong manifest')
    for parent, key in [(ROOT, 'sources'), (folder, 'artifacts')]:
        for name, expected in manifest[key].items():
            check(sha(parent/name) == expected, 'changed '+name)
    ev = folder/'validation'
    check_multipliers(gzip.decompress((ev/'resources.txt.gz').read_bytes()))
    route = read(ev/'route.json')
    image = gzip.decompress((folder/'ushqyn.fs.gz').read_bytes())
    check(digest(image) == manifest['bitstream_sha256'] == route['bitstream_sha256'],
          'wrong image')
    prepare(base)
    check(sha(base/'programs/manifest.json') == manifest['inventory_sha256'], 'programs changed')
    reports = {job: read(ev/(job+'.json')) for job in JOBS}
    result = check_reports(route, base, reports, hz)
    check(result == read(ev/'comparison.json'), 'latency results changed')
    install(base/'ushqyn.fs', image)
    if replay:
        simulate(base, hz)
        reruns = {job: read(base/job/'report.json') for job in JOBS}
        check(check_reports(route, base, reruns, hz) == result, 'replay changed metrics')
        check(reports['diagnostics']['long_read'] == reruns['diagnostics']['long_read'],
              'long-read diagnostic changed')
        for job, expected in reports.items():
            actual = reruns[job]
            check(actual['status'] == 'passed' and actual['results'] == expected['results'],
                  'different trace: '+job)
    for name, m in result['models'].items():
        target = 'met' if m['within_goal'] else 'missed'
        stretch = 'met' if m['within_stretch'] else 'missed'
        print(f"{name.upper()} {m['phase14']['total_ms']:.4f} ms, "
              f"{m['reduction_percent']:.2f}% lower, absolute goal {target}, 30% target {stretch}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['check', 'extract', 'replay', 'simulate', 'package'])
    ap.add_argument('--route', type=Path)
    ap.add_argument('--require-goals', action='store_true',
                    help='Fail if either original model misses its absolute target')
    ap.add_argument('--require-stretch', action='store_true',
                    help='Fail if either mean latency reduction is below 30 percent')
    ap.add_argument('--work', type=Path, default=WORK)
    ap.add_argument('--release', type=Path, default=RELEASE)
    args = ap.parse_args()
    hz = HZ
    args.work.mkdir(parents=True, exist_ok=True)
    if args.command == 'simulate':
        if args.require_goals or args.require_stretch:
            ap.error('target checks require a timed board package')
        prepare(args.work)
        simulate(args.work, hz)
        reports = {job: read(args.work/job/'report.json') for job in JOBS}
        result = evaluate(args.work, reports, hz)
        save(args.work/'comparison.json', result)
        print('Simulation only. Timing unverified.', args.work/'comparison.json')
        return
    if args.command == 'package':
        if not args.route:
            ap.error('package requires --route')
        package(args.route, args.work, args.release, hz)
    if args.command == 'extract':
        verify(args.release, args.work/'release', hz=hz)
    else:
        with tempfile.TemporaryDirectory(dir=args.work) as tmp:
            verify(args.release, Path(tmp), replay=args.command == 'replay', hz=hz)
    if args.require_goals or args.require_stretch:
        comparison = read(args.release/'validation/comparison.json')
        if args.require_goals:
            check(comparison['goals_met'], '0.38 ms KWS and 0.82 ms VWW targets not both met')
        if args.require_stretch:
            check(comparison['stretch_met'], '30% latency reductions not both met')
    print('Passed', args.command)


if __name__ == '__main__':
    main()
