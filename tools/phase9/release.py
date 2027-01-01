"""Verify, materialize or replay the timed Phase 9 image without a board."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.bundle import IP, NAME, save
from tools.phase7.release import check, digest, install, read, run, sha, verify_route
from tools.phase9.compare import CONTROL_HZ, HZ, evaluate
from tools.phase9.programs import WORK, prepare

RELEASE = ROOT/'hardware/releases/phase9'
JOBS = ('memory', 'control', 'slow', 'bridge', 'recovery', 'layers')


def check_reports(route, base, reports):
    verify_route(route, HZ)
    check('hardware/phase9/build.tcl' in route['inputs'], 'unexpected build recipe')
    check(route['inputs'][IP] == read(ROOT/'hardware/releases/phase7/manifest.json')['controller_sha256'],
          'unexpected SDRAM controller')
    previous = ROOT/'hardware/releases/phase8'
    old = read(previous/'manifest.json')
    check(sha(base/'baseline/programs/manifest.json') == old['inventory_sha256'],
          'changed Phase 8 programs')
    for report in ('validation/memory.json', 'validation/slow8.json'):
        check(sha(previous/report) == old['artifacts'][report], 'changed baseline '+report)
    design = {k: v for k, v in route['inputs'].items() if k.startswith('rtl/')
              and Path(k).name not in ('uart_rx.sv', 'uart_tx.sv')}
    for job in JOBS:
        r = reports[job]
        check(r['physical_board'] is False and r['status'] == 'passed', 'failed '+job)
        full = job in ('memory', 'control', 'slow')
        expected = {k: v for k, v in design.items() if full or Path(k).name not in
                    ('sdram_refresh.sv', 'hs_sdram_burst_port.sv')}
        check(expected == {k: v for k, v in r['sources'].items() if k.startswith('rtl/')},
              'simulator and route differ: '+job)
        if full:
            check(('test/phase8/slow_controller.sv' in r['sources']) == (job == 'slow')
                  and ('test/phase4/sdram_hs_contract_model.sv' in r['sources']) == (job != 'slow'),
                  'memory model mismatch')
    faults = reports['recovery']
    check(len(faults['results']) == 3 and faults['baseline']['overlap_cycles'] > 0
          and all(r['rerun'] == faults['baseline']
                  for r in faults['results']), 'failed fault recovery')
    check(reports['layers']['inventory_sha256'] == sha(base/'programs/manifest.json'),
          'different layer programs')
    summary = evaluate(read(base/'baseline/programs/manifest.json'), read(base/'programs/manifest.json'),
                       reports)
    check(summary['passed'], 'latency goal or 30% reduction missed')
    return summary


def package(route_dir, base, dest):
    """Keep the generated controller private. All other build inputs are hash-bound."""
    route = read(route_dir/'report.json')
    reports = {k: read(base/k/'report.json') for k in JOBS}
    summary = check_reports(route, base, reports)
    sources = {}
    for files in [route['inputs'], *(r['sources'] for r in reports.values())]:
        for path, expected in files.items():
            check(sha(ROOT/path) == expected, 'source changed: '+path)
            if path != IP:
                sources[path] = expected
    for path in ('test/phase9/test_phase9.py', 'tools/phase9/programs.py', 'tools/phase9/compare.py',
                 'tools/phase9/release.py', 'tools/phase9/retention.py', 'tools/phase9/board.py',
                 'tools/phase8/compare.py', 'tools/phase8/programs.py', 'hardware/phase7/route.py',
                 'hardware/releases/phase7/manifest.json', 'hardware/releases/phase8/manifest.json',
                 'hardware/releases/phase8/validation/memory.json',
                 'hardware/releases/phase8/validation/slow8.json'):
        sources[path] = sha(ROOT/path)
    pnr = route_dir/NAME/'impl/pnr'
    image = (pnr/(NAME+'.fs')).read_bytes()
    check(digest(image) == route['bitstream_sha256'], 'bitstream mismatch')
    ev = dest/'validation'
    ev.mkdir(parents=True, exist_ok=False)
    (dest/'ushqyn.fs.gz').write_bytes(gzip.compress(image, mtime=0))
    for key, data in dict(reports, route=route, comparison=summary).items():
        save(ev/(key+'.json'), data)
    for name, src in [('timing.html', pnr/(NAME+'_tr_content.html')),
                      ('resources.txt', pnr/(NAME+'.rpt.txt')), ('build.log', route_dir/'build.log')]:
        data = src.read_bytes().replace(str(ROOT).encode(), b'CHECKOUT')
        (ev/(name+'.gz')).write_bytes(gzip.compress(data, mtime=0))
    artifacts = {str(p.relative_to(dest)): sha(p) for p in [dest/'ushqyn.fs.gz', *ev.iterdir()]}
    save(dest/'manifest.json', dict(physical_board=False, timer_hz=HZ, baud=750000,
         device='GW2AR-LV18QN88C8/I7 C', bitstream_sha256=digest(image), sources=sources,
         inventory_sha256=sha(base/'programs/manifest.json'), artifacts=artifacts))


def simulate(base):
    def run_job(job):
        if job == 'layers':
            run('test/phase9/layers.py', base/'programs', base/job)
        else:
            hz = CONTROL_HZ if job == 'control' else HZ
            run('test/phase9/simulate.py', job, base/'programs', base/job, str(hz))

    # Each harness has a separate build directory and read-only fixtures.
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run_job, JOBS))


def verify(folder, base, replay=False):
    manifest = read(folder/'manifest.json')
    check(manifest['timer_hz'] == HZ and manifest['physical_board'] is False, 'wrong manifest')
    for parent, key in [(ROOT, 'sources'), (folder, 'artifacts')]:
        for name, expected in manifest[key].items():
            check(sha(parent/name) == expected, 'changed '+name)
    ev = folder/'validation'
    route = read(ev/'route.json')
    image = gzip.decompress((folder/'ushqyn.fs.gz').read_bytes())
    check(digest(image) == manifest['bitstream_sha256'] == route['bitstream_sha256'],
          'wrong image')
    prepare(base)
    check(sha(base/'programs/manifest.json') == manifest['inventory_sha256'], 'programs changed')
    reports = {job: read(ev/(job+'.json')) for job in JOBS}
    result = check_reports(route, base, reports)
    check(result == read(ev/'comparison.json'), 'latency results changed')
    install(base/'ushqyn.fs', image)
    if replay:
        simulate(base)
        reruns = {job: read(base/job/'report.json') for job in JOBS}
        check(check_reports(route, base, reruns) == result, 'replay changed metrics')
        for job, expected in reports.items():
            actual = reruns[job]
            check(actual['status'] == 'passed' and actual['results'] == expected['results'],
                  'different trace: '+job)
    for name, m in result['models'].items():
        print(f"{name}: {m['phase9']['total_ms']:.4f} ms, {m['reduction_percent']:.2f}% lower")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['check', 'extract', 'replay', 'simulate', 'package'])
    ap.add_argument('--route', type=Path)
    ap.add_argument('--work', type=Path, default=WORK)
    ap.add_argument('--release', type=Path, default=RELEASE)
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.command == 'simulate':
        prepare(args.work)
        simulate(args.work)
        return
    if args.command == 'package':
        if not args.route:
            ap.error('package requires --route')
        package(args.route, args.work, args.release)
    if args.command == 'extract':
        verify(args.release, args.work/'release')
    else:
        with tempfile.TemporaryDirectory(dir=args.work) as tmp:
            verify(args.release, Path(tmp), replay=args.command == 'replay')
    print('Passed', args.command)


if __name__ == '__main__':
    main()
