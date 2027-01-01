"""Evaluate like-for-like Phase 15 simulations through the final write."""
from statistics import mean

from tools.phase7.release import check, read, sha
from tools.phase14.compare import HZ
from tools.phase15.programs import PREVIOUS, ROOT

GOALS = {'kws': 0.400, 'vww': 0.920}
STRETCH = {'kws': 0.395, 'vww': 0.900}
JOBS = ('memory', 'slow', 'layers')
INPUTS = {m: [f'original-{m}-{i or "pinned"}' for i in range(count)]
          for m, count in (('kws', 5), ('vww', 3))}


def summarize(records):
    cycles = mean(r['elapsed_cycles'] for r in records)
    scores = mean(r['score_cycles'] for r in records)
    engine = mean(r['engine_cycles'] for r in records)
    exposed = mean(r['dma_cycles'] - r['overlap_cycles'] for r in records)
    return dict(runs=len(records), mean_cycles=cycles, score_cycles=scores,
                engine_cycles=engine, exposed_dma_cycles=exposed,
                control_cycles=cycles-engine-exposed, total_ms=cycles*1000/HZ,
                score_ms=scores*1000/HZ, tail_ms=(cycles-scores)*1000/HZ)


def targets(model, stats):
    return dict(goal_ms=GOALS[model], stretch_ms=STRETCH[model],
                within_goal=stats['total_ms'] <= GOALS[model],
                within_stretch=stats['total_ms'] <= STRETCH[model])


def validate_report(job, report, programs):
    evidence = PREVIOUS/'validation'
    old = read(evidence/(job+'.json'))
    timing = read(evidence/'memory.json') if job == 'layers' else old
    baseline = {r['fixture']: r for r in timing['results']}
    check(report['status'] == 'passed' and report['physical_board'] is False
          and report['clock_hz'] == HZ and report['engine'] == 'fast', 'invalid scope '+job)
    sources = dict(old['sources'])
    for f in ('test/phase15/simulate.py', 'test/phase15/observer.py'):
        sources[f] = sha(ROOT/f)
    check(report['sources'] == sources, 'simulation sources differ '+job)
    original = {n for n in baseline if n.startswith('original-')}
    pinned = {n for n in original if n.endswith('-pinned')}
    expected = dict(cold=original, prime=pinned, warm=original)
    if job == 'layers':
        check(report['stall_seed'] == 6063, 'missing stalled layer checks')
    else:
        expected.update(control=set(baseline), cold=set(baseline),
                        repeat_control_prime=pinned, repeat_control=original)
        check(report['delayed_ack'] == (job == 'slow') and not report['single_line']
              and report['refresh_period_cycles'] == HZ//64000, 'memory timing configuration')
    rows = {mode: {} for mode in expected}
    for r in report['results']:
        mode, name = r['mode'], r['fixture']
        check(mode in expected and name in expected[mode] and name not in rows[mode]
              and r['status'] == 'passed', 'duplicate or unexpected result '+name)
        rows[mode][name] = r
        ref = baseline[name]
        meta = programs[mode][name].row if mode in programs else None
        hashes = meta['hashes'] if meta else ref['fixture_files']
        check(r['fixture_files'] == hashes and
              all(hashes[f] == ref['fixture_files'][f]
                  for f in ('input.bin', 'output.bin', 'probabilities.bin')),
              'program or I/O mismatch '+name)
        if job == 'layers':
            check(r['tiles'] == meta['tile_count'] and r['compared_raw_bytes'] > 0
                  and r['compared_write_bytes'] > 0 and len(r['stream_sha256']) == 64,
                  'layer coverage '+name)
            continue
        if mode == 'control':
            check(all(r[k] == ref[k] for k in ref), 'released counter mismatch '+name)
        dma_bytes = meta['dma_bytes'] if meta else 8*ref['read_beats']+ref['strobed_write_bytes']
        check(r['scores_hex'] == ref['scores_hex'] and r['probabilities_hex'] == ref['probabilities_hex']
              and r['tensor_checks'] == 2 and r['read_responses'] == r['read_beats']
              and r['strobed_write_bytes'] == ref['strobed_write_bytes']
              and 8*r['read_beats'] + r['strobed_write_bytes'] == dma_bytes,
              'invalid output or DMA count '+name)
        engine, dma, overlap = r['engine_cycles'], r['dma_cycles'], r['overlap_cycles']
        total, accept = r['elapsed_cycles'], r['final_write_accept_cycle']
        check(0 < overlap <= min(dma, engine) and engine+dma-overlap <= total
              and 0 < r['score_cycles'] < accept < accept+r['final_write_hold_cycles'] <= total
              and r['refresh_commands'] > 0, 'invalid timing '+name)
    check(all(set(rows[mode]) == names for mode, names in expected.items()), 'incomplete '+job)
    return rows


def evaluate(programs, reports):
    validated = {job: validate_report(job, reports[job], programs) for job in JOBS}
    models = {}
    for model, names in INPUTS.items():
        result = dict(inputs=names)
        for job in ('memory', 'slow'):
            modes = validated[job]
            data = {}
            for mode, records in modes.items():
                cases = names[:1] if mode.endswith('prime') else names
                data[mode] = summarize([records[n] for n in cases])
            for mode, control in [('cold', 'control'), ('warm', 'repeat_control')]:
                stats = data[mode]
                before = data[control]['mean_cycles']
                stats.update(targets(model, stats), reduction_percent=100*(1-stats['mean_cycles']/before))
                check(stats['mean_cycles'] < before, f'{job} {model} {mode} latency regression')
            result[job] = data
        models[model] = result
    return dict(physical_board=False, clock_hz=HZ, models=models,
                scope='Device launch through the score checkpoint, hardware Softmax and final write drain',
                goals_met=all(m['memory']['warm']['within_goal'] for m in models.values()),
                stretch_met=all(m['memory']['warm']['within_stretch'] for m in models.values()),
                cold_goals_met=all(m['memory']['cold']['within_goal'] for m in models.values()),
                cold_stretch_met=all(m['memory']['cold']['within_stretch'] for m in models.values()))


def print_results(result):
    for model, data in result['models'].items():
        for mode in ('cold', 'warm'):
            row = data['memory'][mode]
            goal = 'met' if row['within_goal'] else 'missed'
            stretch = 'met' if row['within_stretch'] else 'missed'
            print(f"{model.upper()} {mode} {row['total_ms']:.6f} ms "
                  f"({row['reduction_percent']:.2f}% lower), goal {goal}, stretch {stretch}")
