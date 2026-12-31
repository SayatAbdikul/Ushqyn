"""Verify, materialize or replay the timed Phase 8 image without a board."""
import argparse
import gzip
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.bundle import IP, NAME, save
from tools.phase7.release import check, digest, install, read, run, sha, verify_route
from tools.phase8.compare import CONTROL_HZ, HZ, evaluate
from tools.phase8.programs import WORK, prepare

RELEASE = ROOT/'hardware/releases/phase8'
JOBS = ('memory', 'control', 'slow7', 'slow8', 'bridge', 'recovery', 'layers')


def check_reports(route, base, reports):
    verify_route(route, HZ)
    check('hardware/phase8/clock54.tcl' in route['inputs'], 'unexpected build recipe')
    design = {k: v for k, v in route['inputs'].items() if k.startswith('rtl/')
              and Path(k).name not in ('uart_rx.sv', 'uart_tx.sv')}
    for job in JOBS:
        r = reports[job]
        check(r['physical_board'] is False and r['status'] == 'passed', 'failed '+job)
        if job in ('memory', 'control', 'slow8'):
            check(design == {k: v for k, v in r['sources'].items() if k.startswith('rtl/')},
                  'simulator and route differ')
        if job in ('memory', 'control', 'slow7', 'slow8'):
            check(('test/phase8/slow_controller.sv' in r['sources']) == job.startswith('slow'),
                  'memory model mismatch')
    faults = reports['recovery']
    check(len(faults['results']) == 3 and all(r['rerun'] == faults['baseline']
          for r in faults['results']), 'failed fault recovery')
    check(reports['layers']['inventory_sha256'] == sha(base/'programs/manifest.json'),
          'different layer programs')
    summary = evaluate(read(base/'baseline/programs/manifest.json'), read(base/'programs/manifest.json'),
                       reports)
    check(summary['passed'], '30% latency target missed')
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
    for path in ('test/phase8/simulate.py', 'tools/phase8/programs.py', 'tools/phase8/compare.py',
                 'tools/phase8/release.py', 'hardware/phase7/route.py', 'hardware/releases/phase7/manifest.json'):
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
    for job, hz in [('memory', HZ), ('control', CONTROL_HZ), ('slow7', CONTROL_HZ), ('slow8', HZ)]:
        src = base/'baseline' if job == 'slow7' else base
        run('test/phase8/simulate.py', job if job.startswith('slow') else 'memory',
            '--fixtures', src/'programs/manifest.json', '--output', base/job, '--clock-hz', str(hz))
    for job in ('bridge', 'recovery'):
        run('test/phase8/simulate.py', job, base/'programs', base/job)
    run('test/phase8/layers.py', base/'programs', base/'layers')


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
        for job, expected in reports.items():
            actual = read(base/job/'report.json')
            check(actual['status'] == 'passed' and actual['results'] == expected['results'],
                  'different trace: '+job)
    for name, m in result['models'].items():
        print(f"{name}: {m['phase8']['total_ms']:.4f} ms, {m['reduction_percent']:.2f}% lower")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['check', 'extract', 'replay', 'package'])
    ap.add_argument('--route', type=Path)
    ap.add_argument('--work', type=Path, default=WORK)
    ap.add_argument('--release', type=Path, default=RELEASE)
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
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
