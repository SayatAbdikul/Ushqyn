"""Lower linear INT8 classifiers into phase7_fast_engine tile programs.

The host packs the first layer's windows. Later activations are computed
on the device. A layer boundary stays in the activation banks when both
schedules can keep the complete tensor. Other boundaries spill in bank order.
"""
import argparse
import itertools
import json
from pathlib import Path
import struct
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.phase7.fixtures import finish, models, WORK, CMD
from tools.phase7.local_models import local_model
from tools.phase7.tile_replay import tiles
from quantization import requantize, multiplier_shift

ACT = 32768
W = 8192
SLOT = 131072


def lut_for(graph, i):
    """Fold a following scalar activation, preserving both rounding steps."""
    if i+1 == len(graph.layers):
        return b''
    layer = graph.layers[i+1]
    if layer.op not in ('Relu', 'Clip'):
        return b''
    iq = graph.tensors[layer.inputs[0]].quantization
    oq = graph.tensors[layer.output].quantization
    low, high = (iq.zero_point,127) if layer.op=='Relu' else layer.parameters['clip_bounds']
    x = np.arange(256,dtype=np.uint8).view(np.int8).astype(np.int64)
    m,s = multiplier_shift(iq.scale/oq.scale)
    return requantize(np.clip(x,low,high)-iq.zero_point,m,s,oq.zero_point).tobytes()


def coefficients(params):
    q = list(struct.iter_unpack('<iiBb',params))
    q.extend([(0,0,0,0)]*(-len(q)%4))
    if len(q)>256 or any(m<0 or s>62 for _,m,s,_ in q):
        raise ValueError('invalid multiplier or shift')
    coeff = b''.join(struct.pack('<ii',b,m) for b,m,_,_ in q)
    shifts = b''.join(bytes(x[2] for x in q[i:i+4])+bytes(4) for i in range(0,len(q),4))
    return coeff, shifts


def chains(graph, groups):
    """Propagate a strip's required rows backwards through four VWW layers.

    Each internal edge stays in the banks. A strip recomputes the boundary
    rows it needs. Only the end of the chain is stored to external memory.
    """
    for start,strip in ((0,7),(4,6)):
        end = start+3
        height = graph.tensors[graph.layers[groups[end][0]].output].shape[2]
        for first in range(0,height,strip):
            lo,hi = first,min(height,first+strip)
            plans = []
            for step in range(end,start-1,-1):
                index,rows = groups[step]
                layer = graph.layers[index]
                t = list(rows[0])
                _,_,ng,_,iw,_,ow,kh,_,sh,_,pt,_,oc = t[:14]
                full_h = graph.tensors[layer.inputs[0]].shape[2] if step else 48
                if (layer.op!='Conv' or not 0<=lo<hi<=graph.tensors[layer.output].shape[2]
                        or iw%4 or ow%4 or not step and (iw,ow,kh,sh,pt)!=(48,48,1,1,0)):
                    raise ValueError('incompatible VWW strip geometry')
                left = max(0,lo*sh-pt)
                right = min(full_h,(hi-1)*sh-pt+kh)
                t[3],t[5],t[11] = right-left,hi-lo,pt+left-lo*sh
                t[17] = (hi-lo)*ow*((oc+3)//4)*4
                # The consumer uses only the length of the input region.
                # Host data always comes from the unmodified packed image.
                t[18] = range((right-left)*iw*ng*4)
                plans.append((index,[tuple(t)],SLOT if start else 0,lo*ow,step!=end))
                lo,hi = left,right
            yield from reversed(plans)


def compile_program(graph, values, *, retain=True, handoff=False):
    groups = [(n,list(rows)) for n,rows in itertools.groupby(tiles(graph,values), key=lambda t:t[0])]
    # Only the first layer's input crosses the host boundary. No computed
    # intermediate or expected output is included in the payload.
    data = b''.join(t[-4] for t in groups[0][1])
    if len(data)>SLOT:
        raise ValueError('first layer exceeds input slot')
    payload = bytearray(2*SLOT)
    commands = bytearray()
    def emit(*args):
        commands.extend(CMD.pack(*args))
    def copyin(data, addr):
        if len(data)%8:
            raise ValueError('unaligned parameter transfer')
        emit(257,len(payload),addr,len(data))
        payload.extend(data)

    resident = None
    trace = []
    plans = list(chains(graph,groups)) if handoff else []
    for step in range(8 if handoff else 0,len(groups)):
        index,rows = groups[step]
        next_rows = groups[step+1][1] if step+1<len(groups) else []
        plans.append((index,rows,(step%2)*SLOT,0,retain and len(rows)==len(next_rows)==1))
    for step,(index,rows,src,first_pixel,retain_out) in enumerate(plans):
        layer = graph.layers[index]
        act = lut_for(graph,index)
        final = layer.op == 'Gemm'
        dst = SLOT-src
        if final != (step==len(plans)-1):
            raise ValueError('expected terminal classifier')
        weights, params = rows[0][-3:-1]
        if len(weights)>W or any(t[-3:-1]!=(weights,params) for t in rows):
            raise ValueError('requires a second weight tile')
        copyin(weights,0x8000)
        coeff, shifts = coefficients(params)
        copyin(coeff,0xa000)
        copyin(shifts,0xa800)
        if act:
            copyin(act,0xb000)
        for tile in rows:
            (_,dw,ng,ih,iw,oh,ow,kh,kw,sh,sw,pt,pl,oc,k,pad,bound,
             out_bytes,x,_,_,y) = tile
            mode = 2 if layer.op=='AveragePool' else dw
            if (bound>=1<<20 or len(x)+out_bytes>ACT or not 1<=k<=256 or
                    (mode==1 and (kh!=3 or kw!=3 or sh!=sw or sh not in (1,2)))):
                raise ValueError('unsupported geometry or accumulator bound')
            if mode==2:
                sh=sw=1
            if index==groups[0][0]:
                first_input = first_pixel
            else:
                # pt equals the remaining top padding relative to this strip.
                initial_pt = layer.attributes.get('pads',(0,0,0,0))[0]
                first_input = (first_pixel//ow*sh + pt - initial_pt)*iw
            if first_input%4 or first_pixel%4:
                raise ValueError('strip boundary not aligned to bank groups')
            if resident is None:
                ia = 0
                emit(257,src+first_input*ng*4,ia,len(x))
            else:
                ia, nbytes, origin = resident
                if first_input!=origin or nbytes!=len(x):
                    raise ValueError('resident layout changed')
            # Alternating ends permits the next tensor to use all spare bytes.
            oa = ACT-out_bytes if ia==0 else 0
            if not (ia+len(x)<=oa or oa+out_bytes<=ia):
                raise ValueError('overlapping live tensors')
            oq = graph.tensors[layer.output].quantization
            desc = struct.pack('<BBbb6BHbHB',mode,sh,pt,pl,ng,(oc+3)//4,ih,iw,oh,ow,k,pad,ia//16,0)
            desc += struct.pack('<HbB4x',oa//16,oq.zero_point,bool(act)+2*final)
            copyin(desc,0xc000)
            emit(2,0,0x80000000,0)
            emit(0x103,0,0,0)
            resident = (oa,out_bytes,first_pixel) if retain_out else None
            if resident is None:
                ext = dst+first_pixel*((oc+3)//4)*4
                n = oc if final else out_bytes
                if ext+n>dst+SLOT:
                    raise ValueError('slot overflow')
                emit(1,ext,oa,n)
            trace.append(dict(layer=index,first=first_pixel,mode=mode,k=k,bound=int(bound),
                              ia=ia,oa=oa,input=len(x),output=out_bytes,weights=len(weights),
                              retained=retain_out,config=desc.hex()))
            first_pixel+=oh*ow
    emit(0,0,0,0)
    return bytes(commands),bytes(payload),data,trace


def build(out,model,kind,sample,retain=True,handoff=True):
    _, graph, values, source = (models if kind=='original' else local_model)(model,sample)
    use_chain = handoff and retain and model=='vww'
    code, payload, data, trace = compile_program(graph,values,retain=retain,handoff=use_chain)
    if use_chain:
        source['strip_handoff']=True
    score = graph.outputs[0]
    scale = graph.tensors[score].quantization.scale
    source['input_format']='host-packed first convolution windows'
    source['retention']=retain
    name=f'{kind}-{model}-{sample}'
    info=finish(out,name,model,code,payload,data,values[score].tobytes(),scale,source,fast=True)
    (out/name/'tiles.json').write_text(json.dumps(trace,indent=2)+'\n')
    print(name,info['command_count'],'commands',info['dma_bytes'],'DMA bytes',flush=True)
    return info


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=WORK/'fast-programs')
    parser.add_argument('--all-inputs',action='store_true')
    parser.add_argument('--no-retain',action='store_true')
    parser.add_argument('--no-handoff',action='store_true',help='spill between VWW strip layers')
    args=parser.parse_args()
    results=[]
    for model in ('kws','vww'):
        for kind in ('original','local'):
            samples=['pinned']
            if args.all_inputs:
                if kind=='original':
                    samples.extend(str(i) for i in range(1,5 if model=='kws' else 3))
                samples.append('stress')
            for sample in samples:
                results.append(build(args.output,model,kind,sample,not args.no_retain,not args.no_handoff))
    (args.output/'manifest.json').write_text(json.dumps(results,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    main()
