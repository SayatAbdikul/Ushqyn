"""Verify the unchanged Phase 14 image and the Phase 15 compiler release offline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.bundle import save
from tools.phase7.release import check, install, read, run, sha
from tools.phase14.release import verify as verify_phase14
from tools.phase15.compare import HZ, JOBS, evaluate, print_results
from tools.phase15.programs import MODES, PREVIOUS, load_programs, prepare

WORK = ROOT/'work/phase15'
RELEASE = ROOT/'hardware/releases/phase15'


def compile_all(base):
    # Phase 14 verifies the synthesis files, timing report, image, compiler
    # inputs and previous measurements. Reuse the image byte for byte.
    previous = base/'phase14'
    verify_phase14(PREVIOUS, previous)
    install(base/'ushqyn.fs', (previous/'ushqyn.fs').read_bytes())
    return prepare(previous/'programs', base)


def sources():
    return {str(p.relative_to(ROOT)): sha(p) for prefix in ('tools', 'test')
            for p in (ROOT/prefix/'phase15').glob('*.py')}


def inventories(base):
    return {mode: sha(base/mode/'manifest.json') for mode in MODES}


def read_reports(folder):
    return {job: read(folder/(job+'.json')) for job in JOBS}


def simulate(base):
    def job_run(job):
        run('test/phase15/simulate.py', job, base/'phase14/programs', base, base/job)
        return read(base/job/'report.json')

    with ThreadPoolExecutor(max_workers=2) as pool:
        reports = dict(zip(JOBS, pool.map(job_run, JOBS)))
    result = evaluate(load_programs(base), reports)
    save(base/'comparison.json', result)
    return reports, result


def package(base, folder):
    """Publish only the compiler evidence. The existing FPGA image stays in Phase 14."""
    programs = compile_all(base)
    reports = {job: read(base/job/'report.json') for job in JOBS}
    comparison = evaluate(programs, reports)
    ev = folder/'validation'
    ev.mkdir(parents=True, exist_ok=False)
    artifacts = {}
    for name, report in dict(reports, comparison=comparison).items():
        path = ev/(name+'.json')
        save(path, report)
        artifacts[str(path.relative_to(folder))] = sha(path)
    save(folder/'manifest.json', dict(physical_board=False, timer_hz=HZ, baud=750000,
         bitstream_sha256=sha(base/'ushqyn.fs'), phase14_manifest_sha256=sha(PREVIOUS/'manifest.json'),
         inventories=inventories(base), sources=sources(), artifacts=artifacts))
    return comparison


def check_manifest(folder):
    manifest = read(folder/'manifest.json')
    check(manifest['physical_board'] is False and manifest['timer_hz'] == HZ
          and manifest['baud'] == 750000 and manifest['phase14_manifest_sha256'] == sha(PREVIOUS/'manifest.json')
          and manifest['bitstream_sha256'] == read(PREVIOUS/'manifest.json')['bitstream_sha256'],
          'Phase 14 image or clock mismatch')
    check(manifest['sources'] == sources(), 'Phase 15 sources changed')
    for job in (*JOBS, 'comparison'):
        filename = f'validation/{job}.json'
        check(manifest['artifacts'][filename] == sha(folder/filename), 'changed '+filename)
    return manifest


def verify(folder, base, replay=False):
    manifest = check_manifest(folder)
    programs = compile_all(base)
    check(inventories(base) == manifest['inventories'] and
          sha(base/'ushqyn.fs') == manifest['bitstream_sha256'], 'compiled package differs')
    reports = read_reports(folder/'validation')
    comparison = evaluate(programs, reports)
    check(comparison == read(folder/'validation/comparison.json'), 'changed comparison')
    if replay:
        actual, result = simulate(base)
        for job in JOBS:
            check(actual[job]['results'] == reports[job]['results'], 'replay changed '+job)
        check(result == comparison, 'replay changed metrics')
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('simulate', 'check', 'package', 'extract', 'replay'))
    parser.add_argument('--work', type=Path, default=WORK)
    parser.add_argument('--release', type=Path, default=RELEASE)
    parser.add_argument('--require-goals', action='store_true')
    parser.add_argument('--require-stretch', action='store_true')
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if args.command == 'simulate':
        compile_all(work/'run')
        _, result = simulate(work/'run')
    elif args.command == 'package':
        result = package(work/'run', args.release)
    elif args.command == 'extract':
        result = verify(args.release, work/'release')
    else:
        with TemporaryDirectory(dir=work) as tmp:
            result = verify(args.release, Path(tmp), replay=args.command == 'replay')
    print_results(result)
    if args.require_goals:
        check(result['goals_met'], 'warm targets of 0.400 ms KWS and 0.920 ms VWW not both met')
    if args.require_stretch:
        check(result['stretch_met'], 'warm targets of 0.395 ms KWS and 0.900 ms VWW not both met')
    print('Passed', args.command)


if __name__ == '__main__':
    main()
