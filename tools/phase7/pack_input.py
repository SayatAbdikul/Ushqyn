"""Pack one raw INT8 input for an existing Phase 7 fast program.

    python tools/phase7/pack_input.py pack kws features.bin packed.bin
    python tools/phase7/pack_input.py pack vww frame.bin packed.bin --kind local
    python tools/phase7/pack_input.py verify

Original inputs use NHWC order. Local inputs use the Phase 6 release's NCHW
order. Supply 490 quantized KWS feature bytes or 27,648 quantized VWW image
bytes. Packing does not perform feature extraction, quantization or upload.
Only the verify command needs the repository manifests and release files.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import struct
from time import perf_counter_ns
from typing import NamedTuple

import numpy as np


class Layout(NamedTuple):
    height: int
    width: int
    channels: int
    kh: int
    kw: int
    top: int
    left: int
    zero: int

    @property
    def size(self):
        return self.height*self.width*self.channels


# Both networks use stride two and SAME_UPPER padding in the first layer.
LAYOUTS = {
    ('original', 'kws'): Layout(49,10,1,10,4,4,1,83),
    ('local', 'kws'): Layout(49,10,1,10,4,4,1,87),
    ('original', 'vww'): Layout(96,96,3,3,3,0,0,-128),
    ('local', 'vww'): Layout(96,96,3,3,3,0,0,-128),
}
ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT/'work/phase7'


@lru_cache(maxsize=4)
def _mapping(kind, model):
    """Map each byte of the banked window stream to a source byte or pad."""
    if (kind,model) not in LAYOUTS:
        raise ValueError('expected original or local, with model kws or vww')
    layout = LAYOUTS[kind,model]
    h,w,c,kh,kw,top,left,zero = layout
    oh, ow = (h+1)//2, (w+1)//2
    k = c*kh*kw
    # Bank order is [group of 4 pixels, group of 4 terms, pixel, term].
    p = np.arange((oh*ow+3)//4*4).reshape(-1,1,4,1)
    t = np.arange((k+3)//4*4).reshape(1,-1,1,4)
    ch, tap = divmod(t, kh*kw)
    y = (p//ow)*2 + tap//kw - top
    x = (p%ow)*2 + tap%kw - left
    valid = (p < oh*ow) & (t < k) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    source = (y*w+x)*c+ch if kind=='original' else (ch*h+y)*w+x
    return np.where(valid,source,layout.size).ravel(), bytes([zero & 255])


def pack_input(data: bytes, model: str, kind: str = 'original') -> bytes:
    """Convert a single signed-byte tensor to first-layer activation bank order."""
    indices, border = _mapping(kind,model)
    expected = LAYOUTS[kind,model].size
    if not isinstance(data, (bytes, bytearray, memoryview)) or memoryview(data).nbytes != expected:
        raise ValueError(f'{kind} {model} requires {expected} raw INT8 bytes')
    # Append exactly one copy of the quantized zero for padding and tails.
    return np.frombuffer(bytes(data)+border, np.uint8)[indices].tobytes()


def _check(cond, message):
    if not cond:
        raise ValueError(message)


def _geometry(kind, model):
    """Verify the static layout against the model inventory and quantizer."""
    folder = ROOT/'benchmarks/manifests'
    h,w,c,kh,kw,top,left,z = LAYOUTS[kind,model]
    oh,ow = (h+1)//2,(w+1)//2
    if kind == 'original':
        inv = json.loads((folder/f'{model}.inventory.json').read_bytes())
        op = inv['operators'][0]
        src, filt = (inv['tensors'][i] for i in op['inputs'][:2])
        out = inv['tensors'][op['outputs'][0]]
        cfg = op['attributes']['fields']
        _check(op['op']=='CONV_2D' and cfg['Padding']==0 and
               (cfg['StrideH'],cfg['StrideW'],cfg['DilationHFactor'],cfg['DilationWFactor'])==(2,2,1,1)
               and src['shape']==[1,h,w,c] and src['quantization']['zero_points']==[z]
               and filt['shape'][1:]==[kh,kw,c] and out['shape']==[1,oh,ow,filt['shape'][0]]
               and (top,left)==(((oh-1)*2+kh-h)//2,((ow-1)*2+kw-w)//2), 'TFLite geometry')
    else:
        inv = json.loads((folder/f'{model}.canonical-inventory.json').read_bytes())
        cal = json.loads((folder/f'{model}.calibration.json').read_bytes())
        alias, op = inv['operators'][:2]
        shapes = {t['name']:t['shape'] for t in inv['tensors']}
        cfg = op['attributes']
        lo,hi = cal['ranges'][alias['inputs'][0]]
        raw_zero = -128 - min(lo,0)*255/(max(0,hi)-min(lo,0))
        _check(op['op']=='Conv' and cfg['strides']==[2,2] and cfg['dilations']==[1,1]
               and cfg['kernel_shape']==[kh,kw] and cfg['pads']==[
                   top,left,(oh-1)*2+kh-h-top,(ow-1)*2+kw-w-left]
               and shapes[op['inputs'][0]]==[1,c,h,w] and shapes[op['outputs'][0]][2:]==[oh,ow]
               and math.copysign(math.floor(abs(raw_zero)+.5),raw_zero)==z, 'local geometry')


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _check_chained(commands, payload, row, layout):
    """Check the first chain's actual input reads, including overlapping rows."""
    _check(row['model']=='vww' and row['source']['strip_handoff'] is True, 'invalid strip mode')
    h,w,c,kh,kw,_,_,z = layout
    k = c*kh*kw
    height,width = (h+1)//2,(w+1)//2
    pitch = width*((k+3)//4)*4
    _check(row['input_bytes']==pitch*height, 'packed VWW geometry')
    consumed = completed = 0
    reads, configs = [], []
    for opcode,ext,base,length in struct.iter_unpack('<4I',commands):
        if opcode==257 and base<0x8000:
            reads.append((ext,base,length))
        if opcode==257 and base==0xc000:
            _check(length==24, 'invalid first-chain descriptor length')
            configs.append(struct.unpack_from('<BBbb6BHbHB',payload,ext))
        if opcode!=1:
            continue
        _check(len(configs)==4 and len(reads)==1, 'incomplete VWW strip')
        # The first four spatial stages are packed windows, 3x3 stride 1
        # with top pad 1, pointwise, then 3x3 stride 2 with top pad 0.
        # Back-project the last stage's ordered output rows onto the patches.
        rows = configs[-1][8]
        next_row = completed+rows
        first = max(0, completed*2-1)
        stop = min(height, next_row*2+2)
        _check(rows>0 and next_row<=height//2 and first*pitch<=consumed and
               reads[0]==(first*pitch,0,(stop-first)*pitch), 'incorrect patch halo read')
        mode,step,pt,pl,g,_,ih,iw,oh,ow,inner,pad,ia,_ = configs[0]
        _check((mode,step,pt,pl,inner,g,pad,ia)==(0,1,0,0,k,(k+3)//4,z,0) and
               (ih,iw)==(oh,ow)==(stop-first,width), 'incorrect first-layer strip')
        _check([(d[0],d[1]) for d in configs[1:]]==[(1,1),(0,1),(1,2)],
               'unexpected first-chain layer sequence')
        _check(ext==131072+completed*(width//2)*16 and length==rows*(width//2)*16,
               'unexpected chain result order')
        consumed, completed = stop*pitch,next_row
        if completed==height//2:
            break
        reads.clear()
        configs.clear()
    _check(completed==height//2 and consumed==row['input_bytes'],'incomplete chained coverage')


def _check_program(folder, row, layout):
    """Check the real DMA segments and packed first-layer tile descriptors."""
    commands, payload = [(folder/name).read_bytes() for name in ('commands.bin','payload.bin')]
    _check(_sha(commands)==row['hashes']['commands.bin'] and _sha(payload)==row['hashes']['payload.bin'],
           'program identity mismatch')
    if row['source'].get('strip_handoff'):
        return _check_chained(commands,payload,row,layout)
    h,w,c,kh,kw,_,_,z = layout
    k = c*kh*kw
    transferred = strips = rows = 0
    for opcode,ext,base,length in struct.iter_unpack('<4I',commands):
        if opcode != 257:
            continue
        if base == 0x8000 and strips:
            break
        if base < 0x8000:
            _check(ext==transferred and base==0, 'unexpected first input DMA offset')
            transferred += length
        if base == 0xc000:
            mode,step,pt,pl,g,_,ih,iw,oh,ow,inner,pad,ia,_ = struct.unpack_from('<BBbb6BHbHB',payload,ext)
            _check((mode,step,pt,pl,inner,g,pad,ia)==(0,1,0,0,k,(k+3)//4,z,0)
                   and (ih,iw)==(oh,ow) and ow==(w+1)//2 and rows*ow%4==0
                   and transferred==((rows+oh)*ow+3)//4*g*16, 'first tile geometry mismatch')
            rows += oh
            strips += 1
    _check(rows==(h+1)//2 and transferred==row['input_bytes'],'first input coverage')


def verify(programs, warmup, count):
    _check(warmup>=0 and count>0,'invalid timing count')
    inventory = (programs/'manifest.json').read_bytes()
    rows = json.loads(inventory)
    cases, setup = [], {}
    expected = set()
    for (kind,model),layout in LAYOUTS.items():
        _geometry(kind,model)
        start = perf_counter_ns()
        _mapping(kind,model)
        setup[f'{kind}-{model}'] = (perf_counter_ns()-start)/1000
        samples = ['pinned','stress']
        if kind=='original':
            samples += [str(i) for i in range(1,5 if model=='kws' else 3)]
        expected.update(f'{kind}-{model}-{s}' for s in samples)
    _check(len(rows)==len(expected) and {r['name'] for r in rows}==expected, 'missing release cases')
    for row in rows:
        kind, model, sample = row['name'].split('-')
        folder = programs/row['name']
        layout = LAYOUTS[kind,model]
        _check_program(folder,row,layout)
        if kind=='local':
            data = (ROOT/'hardware/releases/phase6/selected/fixtures'/f'{model}-{sample}'/'input.bin').read_bytes()
        elif sample=='stress':
            data = np.random.default_rng(6062).integers(-128,128,layout.size,dtype=np.int8).tobytes()
        else:
            data = (WORK/'inputs'/f"{model}-{0 if sample=='pinned' else sample}.bin").read_bytes()
        target = (folder/'input.bin').read_bytes()
        _check(_sha(data)==row['source']['input_sha256'] and _sha(target)==row['hashes']['input.bin']
               and pack_input(data,model,kind)==target, f"{row['name']}: input mismatch")
        for _ in range(warmup):
            pack_input(data,model,kind)
        elapsed = []
        for _ in range(count):
            start = perf_counter_ns()
            result = pack_input(data,model,kind)
            elapsed.append(perf_counter_ns()-start)
        _check(result==target,'non-reproducible packing')
        cases.append(dict(name=row['name'],layout='NHWC' if kind=='original' else 'NCHW',
                          source_bytes=len(data),source_sha256=_sha(data),packed_bytes=len(result),
                          packed_sha256=_sha(result),exact=True,median_us=statistics.median(elapsed)/1000))
    return dict(scope='Host packing from quantized bytes to packed bytes in memory. '
                'Excludes feature preparation, map setup, file I/O, upload and device execution.',
                clock='perf_counter_ns',warmup_per_input=warmup,repetitions_per_input=count,
                machine=platform.machine(),os=platform.system(),python=platform.python_version(),
                numpy=np.__version__,script_sha256=_sha(Path(__file__).read_bytes()),
                inventory_sha256=_sha(inventory),mapping_setup_us=setup,cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    pack = commands.add_parser('pack')
    pack.add_argument('model',choices=['kws','vww'])
    pack.add_argument('input',type=Path)
    pack.add_argument('output',type=Path)
    pack.add_argument('--kind',choices=['original','local'],default='original')
    test = commands.add_parser('verify')
    test.add_argument('--programs',type=Path,default=WORK/'release-programs')
    test.add_argument('--report',type=Path,default=WORK/'packing.json')
    test.add_argument('--warmup',type=int,default=20)
    test.add_argument('--count',type=int,default=300)
    args = parser.parse_args()
    if args.command=='pack':
        output = pack_input(args.input.read_bytes(),args.model,args.kind)
        if args.output.resolve()==args.input.resolve():
            parser.error('choose a separate output file')
        args.output.write_bytes(output)
    else:
        report = verify(args.programs,args.warmup,args.count)
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2)+'\n')
        for case in report['cases']:
            print(case['name'],case['packed_bytes'],'bytes, median',case['median_us'],'us')
