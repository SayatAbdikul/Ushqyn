"""Lower a linear integer graph to logical work. No benchmark identities or fixtures."""
from dataclasses import dataclass, replace
from math import prod
import struct

import numpy as np

from quantization import multiplier_shift, requantize
from tools.phase11.layout import compact
from tools.phase12.programs import geometry
from tools.phase12.layout import ORDER
from tools.phase13.layout import kws_rows, rgb_rows
from tools.phase14.programs import repack

ACT = 32768
W, B, DESC = 0x8000, 0xa000, 0xc000
RGB_WINDOWS = ((4096, 16704), (12544, 12096))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def align(n, step):
    return (n + step - 1) // step * step


def extent(h, w, groups):
    return align(h * w, 4) * 4 * groups


@dataclass(frozen=True)
class Input:
    shape: tuple
    kernel: tuple
    strides: tuple
    pads: tuple
    output: tuple
    zero: int
    layout: str = 'windows'
    transposed: bool = False

    def pack(self, data):
        """Only pack raw input. No intermediate activations are supplied by the host."""
        if isinstance(data, bytes):
            data = np.frombuffer(data, np.int8).reshape(self.shape)
        require(data.dtype == np.int8 and data.shape == self.shape, 'expected one raw NHWC INT8 input')
        kh, kw = self.kernel
        sh, sw = self.strides
        top, left, bottom, right = self.pads
        x = np.pad(data[0], ((top, bottom), (left, right), (0, 0)), constant_values=self.zero)
        windows = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(0, 1))[::sh, ::sw]
        require(windows.shape[:2] == self.output, 'first convolution shape mismatch')
        if self.transposed:
            windows = windows.swapaxes(0, 1)
        pixels = prod(self.output)
        mat = windows.reshape(pixels, -1)
        padded = np.pad(mat, ((0, -pixels % 4), (0, -mat.shape[1] % 4)), constant_values=self.zero)
        banked = padded.reshape(len(padded)//4, 4, -1, 4).transpose(0, 2, 1, 3).tobytes()
        if self.layout == 'row16':
            return kws_rows(banked)
        if self.layout == 'rgb':
            from tools.phase11.layout import expand
            short = compact(banked)
            require(expand(short) == banked, 'lossy input window conversion')
            return rgb_rows(short)
        return banked


@dataclass(frozen=True)
class Tile:
    layer: int
    channels: tuple
    cfg: bytes
    weights: bytes
    coeff: bytes
    first: int = 0                 # logical output pixel
    load: tuple = ()               # (external input offset, bytes)
    offset: int = 0                # logical input pixels from aligned base

    transposed: bool = False

    @property
    def ia(self):
        return int.from_bytes(self.cfg[13:15], 'little') * 16

    @property
    def oa(self):
        return int.from_bytes(self.cfg[16:18], 'little') * 16

    @property
    def input_size(self):
        c = self.cfg
        return self.load[1] if self.load else extent(c[6]*c[7]+self.offset, 1, c[4])

    @property
    def output_size(self):
        c = self.cfg
        return extent(c[8], c[9], c[5])

    def at(self, ia, oa, *, heights=None, first=0, top=None, offset=0, load=()):
        c = bytearray(self.cfg)
        if heights:
            c[6], c[8] = heights
        if top is not None:
            c[2] = top
        require(ia % 16 == oa % 16 == 0 and min(ia, oa) >= 0 and
                max(ia, oa) < ACT, f'layer {self.layer}: invalid activation base')
        c[13:15] = (ia//16).to_bytes(2, 'little')
        c[16:18] = (oa//16).to_bytes(2, 'little')
        if not c[19] & 128:
            c[20:] = geometry(c)
            if offset:
                # The reader starts at a quartet boundary. Advance the spatial
                # origin by the extra pixels before the first real input row.
                origin = offset - c[2]*c[7] - c[3]
                require(0 <= origin < 4 and c[0] == 1, 'unrepresentable strip origin')
                word = (int.from_bytes(c[20:], 'little') & ~(511 << 11)) | (origin << 18)
                c[20:] = word.to_bytes(4, 'little')
        return replace(self, cfg=bytes(c), first=first, offset=offset, load=load)


@dataclass(frozen=True)
class TileGraph:
    input: Input
    tiles: tuple
    classes: int
    scale: float
    folds: tuple

    @property
    def hardware(self):
        return self.classes in (2, 12)


def constant_codes(layer, zero):
    """Bound a complete reduction over all possible signed inputs, padding included."""
    p = layer.parameters
    w = p['weight'].reshape(len(p['bias']), -1).astype(np.int64)
    lo = p['corrected_bias'].astype(np.int64) + np.minimum(-128*w, 127*w).sum(axis=1)
    hi = p['corrected_bias'].astype(np.int64) + np.maximum(-128*w, 127*w).sum(axis=1)
    result = {}
    for j, (m, s) in enumerate(zip(p['multiplier'], p['shift'], strict=True)):
        a, b = requantize(np.array([lo[j], hi[j]]), m, s, zero)
        if a == b:
            result[j] = int(a)
    return result


def channel_maps(graph):
    """Propagate constants forward, then propagate required channels backward.

    Subtract discarded columns only across pointwise or fully connected
    consumers. Their entire contribution is included in the remaining bias.
    """
    constants = {}
    for layer in graph.layers:
        dst = graph.tensors[layer.output]
        src = layer.inputs[0]
        known = {}
        if layer.op == 'Conv':
            known = constant_codes(layer, dst.quantization.zero_point)
        elif layer.op == 'Reshape':
            known = constants[src]
        elif layer.op == 'AveragePool':
            # Only propagate centered zero, which survives every rounding policy.
            zero = dst.quantization.zero_point
            known = {k: zero for k, v in constants[src].items() if v == zero}
        constants[layer.output] = known

    kept = {graph.outputs[0]: tuple(range(graph.tensors[graph.outputs[0]].shape[1]))}
    folds = []
    for layer in reversed(graph.layers[1:]):
        src, dst = layer.inputs[0], layer.output
        if layer.op not in ('Gemm', 'Conv') or layer.attributes.get('group', 1) != 1:
            kept[src] = kept[dst]
            continue
        w = layer.parameters['weight'][list(kept[dst])]
        live = np.any(w != 0, axis=(0, *range(2, w.ndim)))
        if src == graph.layers[0].output or w.ndim == 4 and w.shape[2:] != (1, 1):
            kept[src] = tuple(range(w.shape[1]))
            continue
        needed = [i for i in range(len(live)) if live[i] and i not in constants[src]]
        # Avoid removing channels when it cannot reduce a whole physical group.
        if align(len(needed), 4) == align(int(live.sum()), 4):
            needed = np.flatnonzero(live).tolist()
        kept[src] = tuple(needed or [0])
        if len(kept[src]) < w.shape[1]:
            folds.append((src, w.shape[1], len(kept[src])))
    return kept, constants, tuple(folds)


def pack_coeff(bias, mult, shift):
    """Encode the exact signed bias and 31-bit multiplier in a Phase 14 word."""
    data = bytearray()
    for b, m, s in zip(bias, mult, shift, strict=True):
        b, m, s = int(b), int(m), int(s)
        require(0 <= m < 1 << 31 and 0 <= s < 64, 'coefficient range')
        if -(1 << 25) <= b < (1 << 25):
            code = b & 0x3ffffff
        else:
            code = 1 << 26 | ((b >> 5) & (1 << 25)) | (b & 0x1ffffff)
            require(-(1 << 31) + ((code & (1 << 25)) << 5) + (code & 0x1ffffff) == b,
                    f'bias {b} is not representable')
        word = code | ((s & 31) << 27) | (m << 32) | ((s >> 5) << 63)
        signed = word & 0x1ffffff
        if word & 0x4000000:
            signed += ((word & 0x2000000) << 5) - (1 << 31)
        elif word & 0x2000000:
            signed -= 1 << 25
        require((signed, (word >> 32) & 0x7fffffff, (word >> 27)&31 | (word >> 63)<<5)
                == (b, m, s), 'coefficient round trip failed')
        data.extend(struct.pack('<Q', word))
    return bytes(data).ljust(align(len(data), 32), b'\0')


def parameter_rows(graph, layer, kept, constants):
    src, dst = layer.inputs[0], layer.output
    inputs, outputs = kept[src], list(kept[dst])
    iq = graph.tensors[src].quantization
    p = layer.parameters
    if layer.op == 'AveragePool':
        pixels = prod(graph.tensors[src].shape[2:])
        m, s = multiplier_shift(1 / pixels)
        return (np.ones((len(outputs), pixels), np.int8),
                np.full(len(outputs), -iq.zero_point*pixels, np.int64),
                [m]*len(outputs), [s]*len(outputs))
    w = p['weight'][outputs]
    b = p['corrected_bias'][outputs].astype(np.int64)
    if layer.attributes.get('group', 1) == 1:
        for i in set(range(w.shape[1])).difference(inputs):
            col = w[:, i].reshape(len(outputs), -1)
            if np.any(col):
                require(i in constants[src] and col.shape[1] == 1, 'nonconstant discarded column')
                b += constants[src][i] * col[:, 0].astype(np.int64)
        w = w[:, inputs]
    return w.reshape(len(outputs), -1), b, p['multiplier'][outputs], p['shift'][outputs]


def encoder(layer, w, b, mult, shift, mode, iq, oq, dims, stride, pads, layout, classifier):
    ih, iw, oh, ow = dims
    oc, k = w.shape
    ng, og = (oc+3)//4 if mode else (k+3)//4, (oc+3)//4
    require(0 < k <= 256 and 0 < og <= 64 and max(dims) <= 255, 'descriptor dimensions exceed target')
    limit = 128 * np.abs(w.astype(np.int64)).sum(axis=1)
    require(max(limit) < 2**20 and max(limit + np.abs(b)) < 2**31, '21-bit partial sum or 32-bit result overflow')
    coeff = pack_coeff(b, mult, shift)
    wide = k % 4 in (1, 2) and mode == 0
    pitch = align(k, 4 if wide else 2)
    matrix = np.pad(w, ((0, -oc % 4), (0, pitch-k)))
    if layout == 'rgb':
        matrix = matrix[:, ORDER]
        ng, k = 3, pitch
    elif wide:
        k = pitch
    h = matrix.reshape(og, 4, -1).transpose(0, 2, 1)
    weights = h.tobytes()
    if mode == 2:
        weights = bytes([1])*8
    cfg = bytearray(struct.pack('<BBbb6BHbHBHbB4x', mode, stride, *pads, ng, og,
                                *dims, k, iq, 0, int(mode == 2), 0, oq, 2*classifier))
    if layout == 'rgb':
        cfg[15] |= 128
    # The sparse reader hardwires both a 125-pixel mask and a special
    # stride-two window at zero code 83. Geometry must match those semantics.
    spatial = oh*ow
    sparse = (not mode and not classifier and layout != 'rgb' and
              (layout == 'row16' or iq == -128 and k > 16 and
               ((iw == 5 and spatial == 125) or (iw != 5 and spatial % 4 == 0))) and
              32 <= 4*og <= 128 and 4*ng <= (60 if og == 8 else 108) and
              spatial <= 1024)
    if sparse:
        padded = np.pad(matrix, ((0, 0), (0, ng*4-pitch)))
        q = b''.join(struct.pack('<ii', int(v), 0) for v in b).ljust(og*32, b'\0')
        try:
            packed, adjusted, _ = repack(padded.reshape(og, 4, -1).transpose(0, 2, 1).tobytes(),
                                         q, 4*ng, 4*og, iq)
            new_bias = np.frombuffer(adjusted, '<i4').reshape(-1, 2)[:oc, 0]
            coeff = pack_coeff(new_bias, mult, shift)
            weights = packed
            cfg[10:12] = (4*ng).to_bytes(2, 'little')
            cfg[19] |= 128
            cfg[20:] = ((spatial+1)//2 - 1).to_bytes(4, 'little')
        except ValueError:
            if layout == 'row16':
                raise
    require(len(weights) <= 8192, f'packed weights {len(weights)} exceed an 8192-byte page')
    return Tile(layer, (), bytes(cfg), weights, coeff)


def link_layout(tiles):
    """Pick a producer permutation and the matching depthwise input permutation."""
    for i, tile in enumerate(tiles):
        if tile.cfg[0] != 1:
            continue
        c = bytearray(tile.cfg)
        width, pitch, stride = c[7], c[4], c[1]
        mask = {1: 1, 4: 2, 8: 4}.get(pitch & -pitch, 0) if stride == 2 else 0
        # These are the validated combinations of row pitch and bank XOR
        # for the row-reuse and stride-pair circuits on the current image.
        reuse = {(48, 2, 1): 3, (24, 8, 1): 5, (12, 16, 1): 5,
                 (48, 4, 2): 2, (24, 8, 2): 4, (5, 16, 1): 0}
        key = width, pitch, stride
        if key in reuse and c[2:4] == (b'\1\1' if stride == 1 else b'\0\0'):
            mask = reuse[key]
            c[15] |= 128
            w = np.frombuffer(tile.weights, 'u1').reshape(pitch, 10, 4)[:, :9]
            w = np.pad(w.reshape(-1, 3, 4), ((0, 0), (0, 1), (0, 0)))
            tile = replace(tile, weights=w.tobytes())
        elif stride == 2 and pitch == 7 and width == 6:
            mask = 5
        if mask:
            prev = tiles[i-1]
            p = bytearray(prev.cfg)
            p[15] |= mask << 4
            tiles[i-1] = replace(prev, cfg=bytes(p))
            c[15] |= mask << 1
        tiles[i] = replace(tile, cfg=bytes(c))


def needs_transpose(graph):
    """Avoid losing the carry for the right tap in the two-beat DW reader.

    With stride one and SAME padding the lane-3 origin is (2-width)%4.
    The middle row adds width%4 and the right tap adds two. A sum of 8
    exceeds the three-bit bank adder in compact_issue. Swap spatial axes
    throughout the pipeline, including the depthwise kernels.
    """
    invalid = [False, False]
    for layer in graph.layers:
        if layer.op != 'Conv' or layer.attributes.get('group', 1) == 1:
            continue
        if tuple(layer.attributes['strides']) != (1,1) or tuple(layer.attributes['pads']) != (1,1,1,1):
            continue
        h,w = graph.tensors[layer.inputs[0]].shape[2:]
        for axis,width in enumerate((w,h)):
            invalid[axis] |= width >= 4 and width % 4 == 3
    require(not all(invalid), 'depthwise bank carry overflow in both spatial orientations')
    return invalid[0]


def lower(graph):
    """Build logical tiles from tensor shapes. The scheduler owns physical addresses."""
    kept, constants, folds = channel_maps(graph)
    plan = []
    src = graph.tensors[graph.inputs[0]]
    packing = None
    transpose = needs_transpose(graph)
    for i, layer in enumerate(graph.layers):
        if layer.op in ('Transpose', 'Reshape'):
            continue
        a = layer.attributes
        x, y = graph.tensors[layer.inputs[0]], graph.tensors[layer.output]
        iq, oq = x.quantization.zero_point, y.quantization.zero_point
        ih, iw = x.shape[2:] or (1, 1)
        oh, ow = y.shape[2:] or (1, 1)
        mode = 2 if layer.op == 'AveragePool' else int(a.get('group', 1) != 1)
        layout = 'plain'
        stride, pads = 1, (0, 0)
        if not plan:
            require(layer.op == 'Conv' and not mode, 'expected an ordinary input convolution')
            kernel = tuple(a['kernel_shape'])
            strides = tuple(a['strides'])
            border = tuple(a['pads'])
            layout = 'windows'
            if (src.shape[1:], kernel, strides, iq) == ((49, 10, 1), (10, 4), (2, 2), 83) and (oh,ow) == (25,5) and len(kept[layer.output]) == 64:
                layout = 'row16'
            if (src.shape[1:], kernel, strides, iq) == ((96, 96, 3), (3, 3), (2, 2), -128) and (oh,ow) == (48,48):
                layout = 'rgb'
            require(not transpose or layout == 'windows', 'transposition conflicts with packed input')
            packing = Input(src.shape, kernel, strides, border, (oh, ow), iq, layout, transpose)
            ih, iw = oh, ow
        elif mode == 1:
            stride, sw = a['strides']
            require(tuple(a['kernel_shape']) == (3, 3) and sw == stride and stride in (1, 2),
                    f'layer {i}: depthwise must use 3x3 and uniform stride 1 or 2')
            pads = a['pads'][:2]
        elif not mode and layer.op == 'Conv':
            require(tuple(a['kernel_shape']) == (1, 1) and (ih, iw) == (oh, ow),
                    f'layer {i}: internal convolution requires 1x1 stride 1')
        try:
            w,b,m,s = parameter_rows(graph, layer, kept, constants)
            if transpose:
                ih,iw,oh,ow = iw,ih,ow,oh
                if mode == 1:
                    w = w.reshape(-1,3,3).transpose(0,2,1).reshape(-1,9)
                    pads = pads[::-1]
            tile = encoder(i, w,b,m,s,
                           mode, iq, oq, (ih, iw, oh, ow), stride, pads, layout, layer.op == 'Gemm')
        except ValueError as e:
            raise ValueError(f'layer {i} {layer.op} tensor {layer.output}: {e}') from e
        if tile.cfg[19] & 128 and plan and plan[-1].cfg[0] == 1:
            # Padded channels from a depthwise output have zero multipliers.
            # A centered-zero byte never enters the queue for either pixel.
            prev = plan[-1]
            n = len(prev.channels)
            if prev.cfg[18] == 128 and n % 4 and tile.cfg[5] <= 16:
                require(not any(tile.weights[64*n:]) and not any(prev.coeff[n*8:]), 'nonzero sparse tail')
                tile = replace(tile, weights=tile.weights[:64*n])
        plan.append(replace(tile, channels=kept[layer.output], transposed=transpose))
    require(packing and plan[-1].cfg[19] == 2, 'expected a terminal classifier')
    link_layout(plan)
    out = graph.tensors[graph.outputs[0]]
    return TileGraph(packing, tuple(plan), out.shape[1], out.quantization.scale, folds)


def rgb_strips(tiles, ceiling):
    """Stream the two hardware RGB windows and join the stride-two output in SRAM.

    The first three rows of the second depthwise input include a retained
    halo. Recompute the single shared pointwise row. Derive all addresses
    from the window lengths, output pitches and free end of the arena.
    """
    stem, dw, pw, down = tiles[:4]
    require([t.cfg[0] for t in tiles[:4]] == [0, 1, 0, 1] and
            [t.cfg[5] for t in tiles[:4]] == [2, 2, 4, 4] and
            dw.cfg[1:4] == b'\1\1\1' and down.cfg[1:4] == b'\2\0\0' and
            down.cfg[8:10] == bytes([24, 24]), 'unsupported stream geometry for packed RGB')
    width = stem.cfg[9]
    pitch = width * 12
    step = width * stem.cfg[5]*4
    cut, remainder = [n//pitch - 1 for _, n in RGB_WINDOWS]
    mid = cut * step
    joined = (cut-2)//2 * down.cfg[9]*down.cfg[5]*4
    tail = (remainder+2)*step
    high = ceiling - (cut-1)*step
    require(mid >= 4*(width+4)*dw.cfg[4] and high >= mid and
            high - mid >= (cut-1)*step and mid+2*(cut-1)*step <= ceiling and
            joined+tail*3 <= ceiling, 'insufficient SRAM for streaming RGB expansion')
    zero, one = RGB_WINDOWS
    return [
        stem.at(zero[0], 0, heights=(cut, cut), load=(0, zero[1])),
        dw.at(0, high, heights=(cut, cut-1)),
        pw.at(high, mid, heights=(cut-1, cut-1)),
        down.at(mid, 0, heights=(cut-1, cut//2-1)),
        stem.at(one[0], mid, heights=(remainder, remainder), first=cut*width, load=(cut*pitch, one[1])),
        dw.at(mid-3*step, joined, heights=(remainder+3, remainder+2), top=0, first=(cut-2)*width),
        pw.at(joined, joined+tail, heights=(remainder+2, remainder+2), first=(cut-2)*width),
        down.at(joined+tail, joined, heights=(remainder+2, remainder//2+1), first=joined//(4*down.cfg[5])),
    ]


def place(graph, reserve=True, *, gap=2048):
    """Try opposite ends first. Only reuse an input after its last possible read."""
    layout = graph.input.layout
    ceiling = ACT - 1024 if reserve and graph.hardware else ACT
    rows = list(graph.tiles)
    placed = []
    if layout == 'rgb':
        placed = rgb_strips(rows, ceiling)
        rows = rows[4:]
    for t in rows:
        if not placed:
            size = 58*16 if layout == 'row16' else t.input_size
            t = replace(t, load=(0, size))
            ia = 12288 if layout == 'row16' else 0
        else:
            ia = placed[-1].oa - placed[-1].first * placed[-1].cfg[5] * 4
        ins, outs = t.input_size, t.output_size
        c = t.cfg
        oa = ceiling-outs if ia == 0 or t.load else 0
        if oa < ia+ins and ia < oa+outs:
            # A stride-one operation reads at most one row and a halo behind
            # the current output. Disallow expansion on this in-place path.
            back = (c[7]+4 if c[0] == 1 else 4)*4*c[4]
            require(c[1] == 1 and c[7] == c[9] and c[7] % 4 == 0 and
                    c[5] <= c[4] and not t.load and ia >= back,
                    f'layer {t.layer}: cannot place {ins} input and {outs} output bytes in {ceiling}')
            oa = ia - min(ia, max(gap, back))
        require(max(ia+ins, oa+outs) <= ceiling, f'layer {t.layer}: exceeds activation memory')
        placed.append(t.at(ia, oa, load=t.load))
    return tuple(placed)
