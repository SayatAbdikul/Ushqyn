"""Check the original-model latency gates and estimate memory sensitivity."""
import argparse
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.fixtures import limit

# Published peer cycles, trials, unique inputs. Old board DMA bytes and ms.
BASE = {'kws': (4991800, 15, 5, 37446, 1.448),
        'vww': (5674394, 6, 3, 212558, 8.314)}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def compare(inventory, fixed_stalled, memory, reference, hz):
    """Match by source hash. Keep the HS contract separate from the seed gate."""
    check(hz > 0 and memory['clock_hz'] == hz, 'wrong memory clock')
    info = {f['name']: f for f in inventory}
    cases = {r['input_sha256']: r for r in reference['cases']}
    check(len(info) == len(inventory) == 14 and len(cases) == 8, 'fixture set')
    for report in (fixed_stalled, memory):
        check(report['status']=='passed' and report['engine']=='fast' and
              report['physical_board'] is False, 'unexpected simulation scope')
    runs = {}
    for r in fixed_stalled['results'] + memory['results']:
        name = r['fixture']
        mode = str(r.get('stall_seed','sdram'))
        key = (name,mode)
        f = info[name]
        check(key not in runs and r['status']=='passed' and r['fixture_files']==f['hashes'],
              f'{key} duplicate or changed fixture')
        check(0 < r['score_cycles'] < r['elapsed_cycles'] and r['overlap_cycles']==0 and
              0 < r['dma_cycles']+r['engine_cycles'] <= r['elapsed_cycles'] and
              r['final_write_hold_cycles']>0, f'{key} invalid timing')
        if mode=='sdram':
            check(8*r['read_beats']+r['strobed_write_bytes']==f['dma_bytes'] and
                  r['refresh_commands']>0, f'{key} incorrect bus traffic')
        if name.startswith('original-') and not name.endswith('-stress'):
            oracle = cases[f['source']['input_sha256']]
            check(oracle['model_sha256']==f['source']['sha256'] and oracle['p7_output_match'] and
                  oracle['probabilities']==r['probabilities_hex'] and oracle['logits']==r['scores_hex'],
                  f'{key} mismatch against independent oracle')
        runs[key] = r
    modes = ('0','6063','sdram')
    check(set(runs)=={(key,mode) for key in info for mode in modes}, 'missing run')
    models = {}
    for model,(cycles,trials,count,old_bytes,old_ms) in BASE.items():
        names = [n for n in info if n.startswith('original-'+model+'-') and not n.endswith('-stress')]
        inputs = {info[n]['source']['input_sha256'] for n in names}
        check(len(names)==len(inputs)==count and sum(cases[k]['p7_trials'] for k in inputs)==trials,
              'incomplete P7 comparison')
        peer_ms = cycles / trials / 54000
        budget = limit(model,hz)
        settings = {}
        for mode in modes:
            rows = [runs[n,mode] for n in names]
            total = mean(r['elapsed_cycles'] for r in rows)
            mark = mean(r['score_cycles'] for r in rows)
            dma = mean(r['dma_cycles'] for r in rows)
            settings[mode] = dict(inputs=names, score_cycles=mark, total_cycles=total,
                                  post_score_cycles=total-mark, dma_cycles=dma,
                                  worst_total_cycles=max(r['elapsed_cycles'] for r in rows),
                                  score_ms=mark*1000/hz, total_ms=total*1000/hz,
                                  reduction_percent=100*(1-total*1000/hz/peer_ms),
                                  margin_cycles=budget-total, within_budget=total<=budget)
        slower = max(modes[:2], key=lambda k: settings[k]['total_cycles'])
        worst = settings[slower]
        # Drop simulated DMA entirely before substituting the old board time.
        # Do not assume the physical transfer time scales with the new clock.
        data, = {info[n]['dma_bytes'] for n in names}
        non_dma = (worst['total_cycles']-worst['dma_cycles'])*1000/hz
        substitute = old_ms*data/old_bytes
        stress = dict(old_dma_ms=old_ms,old_bytes=old_bytes,new_bytes=data,non_dma_ms=non_dma,
                      substituted_dma_ms=substitute, total_ms=non_dma+substitute,
                      available_dma_ms=budget*1000/hz-non_dma,
                      within_budget=non_dma+substitute <= budget*1000/hz)
        models[model] = dict(peer_cycles=cycles, peer_trials=trials, peer_hz=54000000,
                             peer_ms=peer_ms,target_ms=.9*peer_ms,target_cycles=budget,
                             settings=settings, slower_seed=slower, historical_sensitivity=stress,
                             simulated_pass=worst['within_budget'] and settings['sdram']['within_budget'])
    return dict(scope='Device simulation through final probability write. Excludes host work.',
                physical_board=False, timer_hz=hz, models=models,
                simulated_pass=all(m['simulated_pass'] for m in models.values()))


def read(path):
    return json.loads(path.read_bytes())


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inventory','bridge','memory','reference','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    memory = read(args.memory)
    result = compare(read(args.inventory),read(args.bridge),memory,read(args.reference),memory['clock_hz'])
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    for key, row in result['models'].items():
        print(key, 'target',row['target_ms'],'ms, SDRAM simulation',row['settings']['sdram']['total_ms'],'ms')
    if not result['simulated_pass']:
        raise SystemExit('Latency target missed')
