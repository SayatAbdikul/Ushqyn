"""Compare identical logical inputs through the last SDRAM write."""
from statistics import mean

from tools.phase7.release import EVIDENCE, ROOT, check, digest, read
from tools.phase8.compare import reduction, summarize
from tools.phase9.compare import checked_rows
from tools.phase12.compare import HZ as OLD_HZ
from tools.phase13.layout import expand_kws, expand_rgb

HZ = 75_000_000
RECIPE = ROOT/'hardware/phase13/windows75.tcl'
GOALS = {'kws': 0.4, 'vww': 0.85}
PREVIOUS = ROOT/'hardware/releases/phase12/validation'


def input_references(folder, inventory, old):
    """Require byte-for-byte recovery of each Phase 12 input."""
    refs = {}
    for item in inventory:
        name = item['name']
        row = old[name]
        packed = (folder/name/'input.bin').read_bytes()
        if item['model'] == 'vww':
            original = expand_rgb(packed)
        elif item['source']['kind'] == 'upstream':
            original = expand_kws(packed)
        else:
            original = packed
        check(digest(original) == row['fixture_files']['input.bin']
              and digest(packed) == item['hashes']['input.bin'], 'changed input '+name)
        refs[name] = dict(row, fixture_files={**row['fixture_files'], 'input.bin': digest(packed)})
    return refs


def evaluate(base, reports, timer_hz=HZ):
    folder = base/'programs'
    inventory = read(folder/'manifest.json')
    baseline = read(PREVIOUS/'memory.json')
    old_inventory = [dict(name=r['fixture'], hashes=r['fixture_files'],
                          dma_bytes=8*r['read_beats']+r['strobed_write_bytes'])
                     for r in baseline['results']]
    old = checked_rows(baseline, old_inventory,
                       {r['fixture']: r for r in baseline['results']}, hz=OLD_HZ)
    delayed = checked_rows(read(PREVIOUS/'slow.json'), old_inventory, old, hz=OLD_HZ)
    refs = input_references(folder, inventory, old)
    new = checked_rows(reports['memory'], inventory, refs, hz=timer_hz)
    short = checked_rows(reports['control'], inventory, refs, hz=timer_hz)
    slow = checked_rows(reports['slow'], inventory, refs, hz=timer_hz)
    for name, row in new.items():
        check(row['read_bursts'] < short[name]['read_bursts']
              and row['elapsed_cycles'] < short[name]['elapsed_cycles'], 'read burst control '+name)
        for field in ('engine_cycles', 'read_beats', 'write_beats', 'strobed_write_bytes'):
            check(row[field] == short[name][field] == slow[name][field], 'changed work '+name)
    bridge = reports['bridge']
    check(len(bridge['results']) == 28 and bridge['aborted_prefetch_beats'] == [1, 37],
          'missing bridge coverage')
    for seed in (0, 6063):
        checked_rows(bridge, inventory, refs, seed=seed)
    layers = reports['layers']['results']
    for row, ref in zip(layers, read(EVIDENCE/'layers.json')['results'], strict=True):
        name = ref['fixture']
        tiles = read(folder/name/'tiles.json')
        size = sum(t['output'] for t in tiles[:-1]) + tiles[-1]['output']//4
        check(row['fixture'] == name and row['output_sha256'] == ref['expected_sha256']
              and row['tiles'] == len(tiles) and row['write_bytes'] == size
              and row['pool_padding_bytes'] == tiles[-2]['output']*3//4
              and 0 < row['engine_cycles'] < new[name]['engine_cycles'], 'layer mismatch '+name)
    models = {}
    for model, count in [('kws', 5), ('vww', 3)]:
        names = [f'original-{model}-{i or "pinned"}' for i in range(count)]

        def stats(rows, hz=timer_hz):
            result = summarize(rows, names, hz)
            for key in ('overlap_cycles', 'read_bursts'):
                result[key] = mean(rows[n][key] for n in names)
            # Subtract concurrent work once so these three components
            # (engine, exposed transfers, control) sum to the total time.
            exposed = result['dma_cycles'] - result['overlap_cycles']
            result['exposed_dma_cycles'] = exposed
            result['control_cycles'] = result['mean_cycles'] - result['engine_cycles'] - exposed
            return result

        before, control, after = stats(old, OLD_HZ), stats(short), stats(new)
        slow_before, slow_after = stats(delayed, OLD_HZ), stats(slow)
        goal = GOALS[model]
        limit = before['total_ms'] * 0.70
        models[model] = dict(inputs=names, phase12=before, single_line=control, phase13=after,
                             goal_ms=goal, stretch_ms=limit, within_goal=after['total_ms'] <= goal,
                             within_stretch=after['total_ms'] <= limit,
                             reduction_percent=reduction(before, after),
                             delayed_phase12=slow_before, delayed_phase13=slow_after,
                             delayed_reduction_percent=reduction(slow_before, slow_after))
    return dict(physical_board=False, scope='Burst SDRAM simulation through Softmax and write drain',
                control='Phase 13 with DMA read hint masked to force 64-byte reads',
                delayed_case='Extra 80 clocks per ACT and 10 per refresh',
                tiles=sum(r['tiles'] for r in layers), write_bytes=sum(r['write_bytes'] for r in layers),
                models=models, goals_met=all(m['within_goal'] for m in models.values()),
                stretch_met=all(m['within_stretch'] for m in models.values()))
