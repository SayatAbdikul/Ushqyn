"""Execute all weighted layers and global pooling on the Phase 7 tile RTL.

This is a data-path experiment. Python models the scheduler, formats VWW
strips and first-layer patches, and stages reference inputs for each layer.
There is no assumption that the board can load the banks at this rate.
"""
from pathlib import Path
import argparse
import json
import struct
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.fixtures import models, WORK
from quantization import multiplier_shift


def packed_x(x, zp):
    # Each 16-byte group is four 32-bit words in pixel bank order.
    n, c = x.shape
    x = np.pad(x, ((0, -n % 4), (0, -c % 4)), constant_values=zp)
    return x.reshape(len(x)//4, 4, -1, 4).transpose(0, 2, 1, 3).tobytes()


def packed_w(w):
    n, k = w.shape
    w = np.pad(w, ((0, -n % 4), (0, k % 2)))
    return w.reshape(len(w)//4, 4, -1).transpose(0, 2, 1).tobytes()


def tiles(graph, values):
    for number, layer in enumerate(graph.layers):
        if layer.op in ('Reshape','Transpose','Relu','Clip'):
            continue
        src, dst = layer.inputs[0], layer.output
        x, y = values[src], values[dst]
        iq, oq = graph.tensors[src].quantization, graph.tensors[dst].quantization
        a, p = layer.attributes, layer.parameters
        sh, sw = a.get('strides', (1, 1))
        pt, pl, pb, pr = a.get('pads', (0, 0, 0, 0))
        depth = a.get('group', 1) != 1
        if layer.op == 'Gemm':
            x, y = x[:, :, None, None], y[:, :, None, None]
        _, cin, ih, iw = x.shape
        _, cout, oh, ow = y.shape
        if layer.op == 'AveragePool':
            if (oh,ow) != (1,1) or (ih,iw) != tuple(a['kernel_shape']):
                raise ValueError('only global pooling is supported')
            depth = True
            m, s = multiplier_shift(iq.scale / (oq.scale * ih * iw))
            p = dict(weight=np.ones((cout,1,ih,iw),np.int8),
                     corrected_bias=np.full(cout,-iq.zero_point*ih*iw),
                     multiplier=np.full(cout,m),shift=np.full(cout,s))
        elif layer.op not in ('Conv','Gemm'):
            raise ValueError(f'unsupported layer {layer.op}')
        w = p['weight']
        kh, kw = w.shape[2:] if w.ndim == 4 else (1, 1)
        if not depth and (kh,kw) != (1,1):
            # Fold each overlapping patch in C,H,W order. The benchmark
            # must include the time for a real patch builder once integrated.
            x = np.pad(x, ((0,0),(0,0),(pt,pb),(pl,pr)), constant_values=iq.zero_point)
            windows = np.lib.stride_tricks.sliding_window_view(x, (kh,kw), axis=(2,3))
            x = windows[:,:,::sh,::sw].transpose(0,1,4,5,2,3).reshape(1,-1,oh,ow)
            _,cin,ih,iw = x.shape
            kh = kw = sh = sw = 1
            pt = pl = 0
        x = x[0].transpose(1,2,0)
        y = y[0].transpose(1,2,0)
        w = w.reshape(cout,-1)
        k = w.shape[1]
        if k != (kh*kw if depth else cin):
            raise ValueError('unsupported reduction')
        bound = np.abs(w.astype(np.int64)).sum(axis=1)*128
        if max(bound + np.abs(np.asarray(p['corrected_bias'], np.int64))) > 2**31-1:
            raise ValueError('uncertified bias range')
        # Split output groups over the weight banks if required.
        ocstep = (16384 // (k + k%2)) // 4 * 4
        if not ocstep:
            raise ValueError('weight row cannot fit')
        for oc in range(0, cout, ocstep):
            end = min(cout, oc+ocstep)
            weights = packed_w(w[oc:end])
            params = b''.join(struct.pack('<iiBb',int(p['corrected_bias'][i]),
                          int(p['multiplier'][i]),int(p['shift'][i]),oq.zero_point)
                          for i in range(oc,end))
            if len(weights)>16384:
                raise ValueError('physical weight overflow')
            lo = 0
            while lo < oh:
                start = max(0,lo*sh-pt)
                for hi in range(oh,lo,-1):
                    stop = min(ih,(hi-1)*sh-pt+kh)
                    rows = x[start:stop]
                    if depth:
                        rows = rows[:,:,oc:end]
                    group = (rows.shape[2]+3)//4
                    in_bytes = ((stop-start)*iw+3)//4 * 16 * group
                    out_bytes = ((hi-lo)*ow+3)//4 * 16 * ((end-oc+3)//4)
                    if in_bytes+out_bytes <= 32768:
                        break
                else:
                    raise ValueError('no feasible spatial strip')
                inputs = packed_x(rows.reshape(-1,rows.shape[2]),iq.zero_point)
                if len(inputs)!=in_bytes:
                    raise ValueError('layout mismatch')
                outputs = y[lo:hi,:,oc:end].tobytes()
                yield (number, int(depth), group, stop-start, iw, hi-lo, ow,
                       kh, kw, sh, sw, pt+start-lo*sh, pl, end-oc, k, iq.zero_point,
                       int(max(bound[oc:end])), out_bytes, inputs, weights, params, outputs)
                lo = hi


def generate(model, sample, dest):
    _, graph, values, source = models(model, sample)
    rows = []
    with dest.open('wb') as stream:
        for tile in tiles(graph, values):
            desc, records = tile[:-4], tile[-4:]
            sizes = [len(r) for r in records]
            stream.write(struct.pack('<22i', *desc, *sizes))
            for data in records:
                stream.write(data)
            rows.append(dict(layer=desc[0], depthwise=bool(desc[1]), k=desc[14],
                             input_bytes=sizes[0], weight_bytes=sizes[1], params_bytes=sizes[2],
                             output_bytes=sizes[3], live_bytes=sizes[0]+desc[-1],
                             max_raw_magnitude=desc[-2]))
    return dict(source=source, tiles=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=WORK/'tile-replay')
    ap.add_argument('--sample', default='pinned')
    ap.add_argument('--generate-only', action='store_true')
    ap.add_argument('--lanes', nargs='+', type=int, choices=[1,2], default=[1,2])
    ap.add_argument('--bits', type=int, default=21, choices=range(21,33))
    args = ap.parse_args()
    dest = args.output
    dest.mkdir(exist_ok=True, parents=True)
    report = dict(scope='Independent tile replay, excludes DMA, controller, patch preparation and Softmax',
                  models={},variants={},bit_width=args.bits)
    for m in ['kws','vww']:
        record = generate(m, args.sample, dest/(m+'.bin'))
        report['models'][m] = record
        bound = max(x['max_raw_magnitude'] for x in record['tiles'])
        if bound >= 1 << (args.bits-1):
            raise ValueError(f'{m} requires a wider accumulator: {bound}')
        print(m, len(record['tiles']), 'tiles, raw absolute bound',bound,flush=True)
    if not args.generate_only:
        for lanes in args.lanes:
            build = dest/f'build-{lanes}'
            with (dest/f'compile-{lanes}.log').open('w') as log:
                subprocess.run(['verilator','--cc','--exe','--build','-j','2',
                    '--top-module','phase7_tile', '--Mdir',build.resolve(),
                    f'-GK_LANES={lanes}',f'-GACC_BITS={args.bits}','-CFLAGS',f'-DLANES={lanes}',
                    *[ROOT/'rtl/phase7'/f for f in ('array.sv','post.sv','banks.sv')],
                    ROOT/'test/phase7/replay.cpp'],check=True,stdout=log,stderr=subprocess.STDOUT)
            variant = {}
            for m in report['models']:
                lines = subprocess.check_output([build/'Vphase7_tile',dest/(m+'.bin')],text=True)
                rows = [json.loads(line) for line in lines.splitlines()]
                if len(rows) != len(report['models'][m]['tiles']):
                    raise ValueError('missing trace')
                counts = {key:sum(r[key] for r in rows) for key in ('loads','cycles','blocks','outputs','stalls')}
                print(m, lanes, counts)
                variant[m] = dict(**counts, traces=rows)
            report['variants'][lanes] = variant
    (dest/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
