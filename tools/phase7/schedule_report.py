"""Audit the Phase 7 fast binaries without synthesis, simulation or board access.

Read the actual command stream and parameter bytes. Independently check the
packed host patches, tile coverage, branch-free linear lifetimes, and the
arithmetic bounds against each source graph. Count requested DMA payload only.
"""
from collections import Counter, defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.fixtures import models, WORK
from tools.phase7.local_models import local_model
from tools.phase7.board import load_fixtures
from integer_reference import coefficients, rounded

SLOT = 131072
LIMITS = dict(activation=32768, weights=8192, coefficients=2048, shifts=512,
              activation_lut=256, descriptor=24, commands=16384, external=8 << 20)
BASES = {0x8000: 'weights', 0xa000: 'coefficients', 0xa800: 'shifts',
         0xb000: 'activation_lut', 0xc000: 'descriptor'}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def groups(n):
    return (n+3)//4


def check_patches(graph, values, index, data):
    """Map every logical feature or border into its physical input byte."""
    first = graph.layers[index]
    attr = first.attributes
    st, sw = attr['strides']
    top, left = attr['pads'][:2]
    _, _, oh, ow = graph.tensors[first.output].shape
    _, cin, kh, kw = first.parameters['weight'].shape
    inp = values[first.inputs[0]][0]
    zp = graph.tensors[first.inputs[0]].quantization.zero_point
    _, ih, iw = inp.shape
    k = cin*kh*kw
    expected = np.full(groups(oh*ow)*groups(k)*16, zp, dtype=np.int8)
    for pixel in range(oh*ow):
        y, x = divmod(pixel, ow)
        for term in range(k):
            c, tap = divmod(term, kh*kw)
            r, col = y*st-top+tap//kw, x*sw-left+tap%kw
            if 0 <= r < ih and 0 <= col < iw:
                addr = (pixel//4*groups(k)+term//4)*16 + pixel%4*4 + term%4
                expected[addr] = inp[c, r, col]
    check(expected.tobytes() == data, 'packed input differs from source patches')
    return dict(logical_input_bytes=inp.size, expanded_bytes=oh*ow*k,
                packed_bytes=len(data), alignment_bytes=len(data)-oh*ow*k)


def decode(files):
    """Group actual DMA commands into RUNs. Check all non-activation regions."""
    cmds = list(struct.iter_unpack('<4I', files['commands.bin']))
    cursor = 2*SLOT
    payload = files['payload.bin']
    check(not any(payload[:cursor]), 'prefilled activation slots')
    records = []
    n = 0
    while n < len(cmds)-6:
        parts, source = {}, None
        while cmds[n][0] == 257:
            _, ext, ram, length = cmds[n]
            if ram < LIMITS['activation']:
                check(source is None, 'multiple inputs per tile')
                source = (ext, ram, length)
            else:
                kind = BASES[ram]
                check(ext == cursor and kind not in parts and length <= LIMITS[kind],
                      'parameter address, count or capacity')
                parts[kind] = payload[ext:ext+length]
                cursor += length
            n += 1
        check(cmds[n:n+2] == [(2, 0, 0x80000000, 0), (259, 0, 0, 0)], 'missing RUN/WAIT')
        n += 2
        store = None
        if cmds[n][0] == 1:
            store = cmds[n][1:]
            n += 1
        desc = parts.pop('descriptor')
        check(len(desc) == 24 and not any(desc[20:]) and desc[15] == 0, 'invalid geometry')
        records.append((parts, source, store, desc))
    # load_fixtures also checked the full Softmax tail, table and result bytes.
    check(n == len(cmds)-6 and cursor == cmds[n+1][1] and len(payload) == cursor+1024,
          'descriptor or Softmax extent')
    return records


def verify_parameters(parts, graph, index, k, oc, pool):
    """Decode the uploaded words, independently of compile_fast.coefficients."""
    layer = graph.layers[index]
    iq = graph.tensors[layer.inputs[0]].quantization
    oq = graph.tensors[layer.output].quantization
    p = layer.parameters
    n = groups(oc)*4
    q = np.frombuffer(parts['coefficients'], '<i4').reshape(n, 2).astype(np.int64)
    shifts = np.frombuffer(parts['shifts'], np.uint8).reshape(n//4, 8)
    s = shifts[:, :4].flatten()
    w = np.frombuffer(parts['weights'], np.int8).reshape(n//4, k+k%2, 4)
    w = w.transpose(0, 2, 1).reshape(n, k+k%2)
    check(not (w[oc:].any() or w[:, k:].any() or q[oc:].any() or s[oc:].any() or shifts[:, 4:].any()),
          'nonzero parameter tail')
    if pool:
        mul, shift = coefficients(iq.scale/(oq.scale*k))
        check(np.all(w[:oc, :k] == 1) and np.all(q[:oc, 0] == -iq.zero_point*k)
              and np.all(q[:oc, 1] == mul) and np.all(s[:oc] == shift), 'pool parameters')
    else:
        check(np.array_equal(w[:oc, :k], p['weight'].reshape(oc,k))
              and np.array_equal(q[:oc, 0], p['corrected_bias'])
              and np.array_equal(q[:oc, 1], p['multiplier'])
              and np.array_equal(s[:oc], p['shift']), 'source parameter mismatch')
    # All raw partial sums are bounded even when every operand is -128.
    raw = 128*np.abs(w.astype(np.int64)).sum(axis=1)
    corrected = raw + np.abs(q[:, 0])
    check(raw.max() < 2**20 and corrected.max() < 2**31 and s.max() <= 62
          and q[:oc, 1].min() > 0, 'arithmetic range')
    after = graph.layers[index+1] if index+1 < len(graph.layers) else None
    if after and after.op in ('Relu', 'Clip'):
        lo, hi = (oq.zero_point, 127) if after.op == 'Relu' else after.parameters['clip_bounds']
        aq = graph.tensors[after.output].quantization
        mul, shift = coefficients(oq.scale/aq.scale)
        x = np.arange(256, dtype=np.uint8).view(np.int8).astype(np.int64)
        lut = rounded((np.clip(x, lo, hi)-oq.zero_point)*mul, shift, aq.zero_point)
        check(parts.get('activation_lut') == lut.tobytes(), 'activation table mismatch')
    else:
        check('activation_lut' not in parts, 'unexpected activation table')
    return int(raw.max()), int(corrected.max()), int((corrected*q[:, 1]).max())


def strip_order(graph, indices, records, trace):
    """Validate strip-major execution before grouping totals by operator.

    Only the last layer of each chain partitions its output without overlaps.
    Work backwards from that partition to obtain each exact halo. Check the
    register addresses of adjacent producer/consumer runs before reordering.
    """
    ordered = [[] for _ in range(8)]
    cursor = 0
    for first in (0, 4):
        end_layer = graph.layers[indices[first+3]]
        h = graph.tensors[end_layer.output].shape[2]
        start = 0
        while start < h:
            top = start
            end = start+records[cursor+3][3][8]
            check(start < end <= h, 'invalid chain output partition')
            start = end
            for j in reversed(range(4)):
                step, pos = first+j, cursor+j
                layer = graph.layers[indices[step]]
                check(layer.op=='Conv', 'chain requires four convolutions')
                _,source,store,desc = records[pos]
                info = trace[pos]
                width = graph.tensors[layer.output].shape[3]
                check(desc[8]==end-top and info['first']==top*width and
                      info['layer']==indices[step], 'non-minimal halo or incorrect strip coordinates')
                check((source is not None)==(j==0) and (store is not None)==(j==3),
                      'unexpected strip spill, reload or missing boundary transfer')
                if j:
                    prev = trace[pos-1]
                    check((prev['oa'],prev['output'])==(info['ia'],info['input']),
                          'resident strip address or size changed')
                ordered[step].append(pos)
                if j:
                    attrs = layer.attributes
                    stride = attrs['strides'][0]
                    pad = attrs.get('pads',[0]*4)[0]
                    kernel = layer.parameters['weight'].shape[2]
                    rows = graph.tensors[layer.inputs[0]].shape[2]
                    top, end = max(0,top*stride-pad), min(rows,(end-1)*stride-pad+kernel)
            cursor += 4
    order = [pos for layer in ordered for pos in layer]+list(range(cursor,len(records)))
    return [records[i] for i in order], [trace[i] for i in order], list(map(len,ordered))


def audit(graph, records, trace, meta):
    """Validate coordinates and identify the preceding write for every read."""
    indices = [i for i, layer in enumerate(graph.layers) if layer.op in ('Conv','AveragePool','Gemm')]
    check(len(records) == len(trace), 'trace count')
    chain_counts = []
    if meta['source'].get('strip_handoff'):
        check(meta['model']=='vww' and meta['source']['strip_handoff'] is True, 'unexpected strip mode')
        records, trace, chain_counts = strip_order(graph, indices, records, trace)
    partial = None
    previous_extent = meta['input_bytes']
    layers, traffic = [], defaultdict(Counter)
    peak = Counter(commands=meta['command_bytes'], external=meta['probability_ext']+meta['classes'])
    cursor = 0
    for step, index in enumerate(indices):
        layer = graph.layers[index]
        inp, out = graph.tensors[layer.inputs[0]], graph.tensors[layer.output]
        final = layer.op == 'Gemm'
        pool = layer.op == 'AveragePool'
        dw = layer.attributes.get('group', 1) > 1
        kind = ('first_conv' if not step else 'classifier' if final else 'pool' if pool
                else 'depthwise' if dw else 'pointwise')
        oc = out.shape[1]
        h, w = (1, 1) if final else out.shape[2:]
        rows, cols = (1, 1) if final else inp.shape[2:]
        k = rows*cols if pool else layer.parameters['weight'][0].size
        ng = groups(oc if (dw or pool) else k)
        stride = layer.attributes['strides'][0] if dw else 1
        pad, left = layer.attributes.get('pads', [0]*4)[:2] if dw else (0, 0)
        if not step:
            rows, cols = h, w
        chained = step < len(chain_counts)
        src_slot = (step//4 if chained else step%2)*SLOT
        dst_slot = SLOT-src_slot
        totals = Counter(repeated_input=0)
        first = end_read = count = 0
        while count < chain_counts[step] if chained else first < h*w:
            parts, source, store, desc = records[cursor]
            info = trace[cursor]
            cursor += 1
            if chained:
                # strip_order has established exact output starts and heights.
                first = info['first']
            if not count or chained:
                raw, corrected, product = verify_parameters(parts, graph, index, k, oc, pool)
                for key, data in parts.items():
                    totals[key] += len(data)
                    peak[key] = max(peak[key], len(data))
                    if count:
                        totals['reloaded_parameters'] += len(data)
                lut = 'activation_lut' in parts
            else:
                check(not parts, 'parameters reloaded between strips')
            mode, sh, pt, pl, g, n, ih, iw, oh, ow, inner, zp, ia, _, oa, out_zp, flags = \
                struct.unpack('<BBbb6BHbHBHbB4x', desc)
            ia, oa = ia*16, oa*16
            start = first//w*stride-pad
            first_row = max(0, start)
            stop = min(rows, start+(oh-1)*stride+(3 if dw else rows if pool else 1))
            check(1 <= k <= 256 and 1 <= n <= 64 and oh and first+oh*w <= h*w
                  and first%4 == 0 and first_row*cols%4 == 0 and
                  (mode,sh,pt,pl,g,n,ih,iw,ow,inner,zp,out_zp,flags) ==
                  (2 if pool else int(dw),stride,first_row-start,left,ng,groups(oc),
                   stop-first_row,cols,w,k,inp.quantization.zero_point,out.quantization.zero_point,
                   int(lut)+2*final), 'descriptor does not match graph geometry')
            size = groups(ih*iw)*ng*16
            result = groups(oh*ow)*n*16
            check(ia+size <= 32768 and oa+result <= 32768 and
                  (ia+size <= oa or oa+result <= ia), 'overlapping or oversized activation regions')
            check(info == dict(layer=index, first=first, mode=mode, k=k, bound=raw, ia=ia, oa=oa,
                               input=size, output=result, weights=n*4*(k+k%2), retained=store is None,
                               config=desc.hex()), 'unverified tile trace')
            peak['activation'] = max(peak['activation'], size+result)
            peak['descriptor'] = len(desc)
            totals['descriptor'] += len(desc)
            offset = first_row*cols*ng*4
            if chained and step%4:
                check(source is None and offset <= end_read and offset+size <= previous_extent,
                      'invalid resident strip coverage')
                totals['avoided_read'] += size
                end_read = offset+size
            elif partial is not None:
                check(source is None and partial == (ia,size) and first == 0 and oh == h and offset == 0,
                      'resident input does not match producer')
                totals['avoided_read'] += size
            else:
                check(source == (src_slot+offset,ia,size) and offset <= end_read
                      and offset+size <= previous_extent, 'read from missing or wrong producer')
                totals['input_read'] += size
                totals['repeated_input'] += max(0, end_read-offset)
                end_read = offset+size
            partial = None
            if store is None:
                if not chained:
                    check(not final and first == 0 and oh == h, 'partial resident tensor')
                    partial = (oa,result)
                totals['avoided_write'] += result
            else:
                length = oc if final else result
                dest = first*n*4
                check(store == (dst_slot+dest,oa,length) and dest+length <= SLOT, 'incorrect store')
                totals['output_write'] += length
            blocks = groups(oh*ow)*n
            totals['issue_beats'] += blocks*(k if (pool or dw) else (k+1)//2)
            totals['output_beats'] += blocks*16
            if chained:
                totals['computed_pixels'] += oh*ow
            first += oh*ow
            count += 1
        if chained:
            check(end_read == previous_extent and first == h*w, 'incomplete chain coverage')
            totals['recomputed_pixels'] = totals['computed_pixels']-h*w
            totals['recomputed_macs'] = totals['recomputed_pixels']*oc*k
        else:
            check(end_read == previous_extent or totals['avoided_read'] == previous_extent, 'input coverage')
        previous_extent = groups(h*w)*groups(oc)*16
        totals['strips'] = count
        totals['extra_descriptors'] = (count-1)*24
        totals['dma'] = sum(totals[x] for x in (*BASES.values(), 'input_read','output_write'))
        totals['without_retention'] = totals['dma']+totals['avoided_read']+totals['avoided_write']
        traffic[kind].update(totals)
        layers.append(dict(index=index, operator=kind, raw_bound=raw, corrected_bound=corrected,
                           product_bound=product, **totals))
    check(cursor == len(records) and partial is None, 'extra tile or missing classifier output')
    traffic['softmax'].update(dict(table=1024, output_write=meta['classes'], dma=1024+meta['classes'],
                                   without_retention=1024+meta['classes']))
    total = sum(traffic.values(), Counter())
    for field in ('repeated_input','extra_descriptors','activation_lut'):
        total.setdefault(field, 0)
    check(total['dma'] == meta['dma_bytes'] and total['avoided_read'] == total['avoided_write'],
          'transfer count mismatch')
    check(all(0 < peak[key] <= LIMITS[key] for key in peak), 'storage overflow')
    saved = total['without_retention']-total['dma']
    result = dict(peak_bytes={key:peak[key] for key in LIMITS}, traffic=dict(traffic),
                totals=dict(total), layers=layers, saved_dma_bytes=saved,
                saved_dma_percent=round(100*saved/total['without_retention'], 4),
                retained_boundaries=sum(bool(t.get('avoided_write')) for t in layers),
                max_raw_bound=max(t['raw_bound'] for t in layers),
                max_corrected_bound=max(t['corrected_bound'] for t in layers))
    if chain_counts:
        result['strip_handoff'] = dict(strips_per_chain=chain_counts[::4],
            retained_tiles=sum(t['strips'] for t in layers if t.get('avoided_write')),
            description='Recomputed pixels and MACs count extra chain halos. Reloaded parameters '
                        'exclude descriptors. Without retention is a byte accounting scenario '
                        'that spills and reloads every retained tile, including duplicated halos.')
    return result


def run(folder):
    fixtures = load_fixtures(folder, fast=True)
    expected = {f'{kind}-{model}-{sample}' for model in ('kws','vww') for kind in ('original','local')
                for sample in (['pinned','stress'] + ([str(i) for i in range(1,5 if model=='kws' else 3)]
                                                     if kind == 'original' else []))}
    check({f.row['name'] for f in fixtures} == expected, 'incomplete fixture set')
    schedules, cases = {}, []
    for fixture in fixtures:
        row, files = fixture.row, fixture.files
        kind, model, sample = row['name'].split('-')
        key = f'{kind}-{model}'
        _, graph, values, source = (models if kind == 'original' else local_model)(model,sample)
        check(all(row['source'].get(k) == v for k,v in source.items()), 'source identity')
        check(values[graph.outputs[0]].tobytes() == files['output.bin'], 'classifier oracle')
        trace_data = (folder/row['name']/'tiles.json').read_bytes()
        records = decode(files)
        result = audit(graph,records,json.loads(trace_data),row)
        result['packing'] = check_patches(graph,values,result['layers'][0]['index'],files['input.bin'])
        result['binary_hashes'] = dict(commands=digest(files['commands.bin']),
                                       payload=digest(files['payload.bin']), tiles=digest(trace_data))
        check(schedules.setdefault(key,result) == result, 'input-dependent command or parameter bytes')
        cases.append(dict(name=row['name'], source_sha256=source['input_sha256'],
                          packed_sha256=digest(files['input.bin']), logits=files['output.bin'].hex(),
                          probabilities=files['probabilities.bin'].hex()))
    return dict(scope='Offline binary schedule and source checks. No FPGA timing, accuracy or power result.',
                units='Bytes per inference, except counts, arithmetic bounds and accepted stream beats.',
                method='DMA counts requested payload, excluding host and command RAM. Without retention adds '
                       'one write and one read of every resident boundary with the same strip layout. '
                       'Repeated input counts overlapping strip reads. Extra descriptors cost 24 bytes each. '
                       'Both are already included in DMA. Activation peak includes allocated padding.',
                capacity_bytes=LIMITS, inventory_sha256=digest((folder/'manifest.json').read_bytes()),
                schedules=schedules,cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--programs',type=Path,default=WORK/'release-programs')
    parser.add_argument('--output',type=Path,default=WORK/'schedule.json')
    args = parser.parse_args()
    report = run(args.programs)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    for key, result in report['schedules'].items():
        print(key, result['totals'], result['peak_bytes'])
    print(len(report['cases']), 'verified fixtures')
