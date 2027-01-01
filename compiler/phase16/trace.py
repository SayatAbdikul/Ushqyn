"""Check both RTL output streams against logical INT8 layer outputs."""
from hashlib import sha256
from math import prod

import numpy as np

from .lower import align, channel_maps, require


def _unpack(block, pixels, groups, width, where):
    """Undo the engine issue order [step, channel group, pixel, channel]."""
    size = pixels * groups * 4
    require(len(block) == size, f'{where}: expected {size} bytes, observed {len(block)}')
    words = np.frombuffer(block, np.int8).reshape(-1, groups, width, 4)
    return words.transpose(0, 2, 1, 3).reshape(pixels, 4*groups)


def check_trace(graph, tiles, values, observed):
    """Check each RUN and every live code, including recomputed halo rows.

    A dense tile emits spatial quartets. Sparse tiles emit pixel pairs,
    one pixel at a time when the channel count exceeds 32. Classifier writes
    select only the first pixel of every quartet. The last incomplete group
    of four output channels and unused spatial slots have no logical value.
    """
    require(len(tiles) == len(observed),
            f'expected {len(tiles)} launches, observed {len(observed)}')
    kept, _, _ = channel_maps(graph)
    orientations = {}
    for tile in tiles:
        require(orientations.setdefault(tile.layer, tile.transposed) == tile.transposed,
                f'layer {tile.layer}: inconsistent spatial order across strips')
    expected, covered = {}, {}
    for i, layer in enumerate(graph.layers):
        if layer.op in ('Transpose', 'Reshape'):
            continue
        name = layer.output
        shape = graph.tensors[name].shape
        y = values[name]
        require(y.shape == shape and y.dtype == np.int8, f'{name}: invalid logical tensor')
        # The reference always evaluates the original model. A spatial
        # transpose changes the order of pixels in the trace and strip offsets.
        if y.ndim == 4 and orientations.get(i, False):
            y = y.swapaxes(2, 3)
        expected[i] = np.moveaxis(y, 1, -1).reshape(prod(shape[2:]), shape[1])
        covered[i] = np.zeros(expected[i].shape, dtype=bool)

    digest = sha256()
    compared = raw_size = write_size = 0
    for j, (tile, trace) in enumerate(zip(tiles, observed, strict=True)):
        i, cfg = tile.layer, tile.cfg
        where = f'tile {j} layer {i}'
        require(i in expected and len(cfg) == 24 and trace.get('config') == cfg.hex(),
                f'{where}: unexpected layer or descriptor')
        layer = graph.layers[i]
        mode = 2 if layer.op == 'AveragePool' else int(layer.attributes.get('group', 1) != 1)
        sparse, classifier = bool(cfg[19] & 128), layer.op == 'Gemm'
        require(cfg[0] == mode and (not sparse or not (mode or classifier))
                and cfg[19] == 128*sparse + 2*classifier, f'{where}: incompatible mode')
        channels = tile.channels
        groups = cfg[5]
        pixels = cfg[8] * cfg[9]
        start, end = tile.first, tile.first + pixels
        require(0 <= start < end <= len(expected[i]), f'{where}: invalid spatial extent')
        require(groups > 0 and groups*4 == align(len(channels), 4)
                and len(set(channels)) == len(channels) and set(channels) <= set(kept[layer.output]),
                f'{where}: invalid channel map')
        gold = expected[i][start:end, channels]
        covered[i][start:end, channels] = True
        compared += gold.size
        slots = align(pixels, 2 if sparse else 4)
        width = (1 if groups > 8 else 2) if sparse else 4
        for field in ('raw_hex', 'write_hex'):
            writing = field == 'write_hex'
            squeeze = writing and classifier
            try:
                data = bytes.fromhex(trace[field])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'{where}: missing or invalid {field}') from exc
            digest.update(data)
            if writing:
                write_size += len(data)
            else:
                raw_size += len(data)
            full = _unpack(data, 1 if squeeze else slots, groups,
                           1 if squeeze else width, f'{where} {field}')
            actual = full[:pixels, :len(channels)]
            if not np.array_equal(gold, actual):
                p, c = np.argwhere(gold != actual)[0]
                raise ValueError(f'{where} {field} {layer.output} pixel {start+p} channel {channels[c]}: '
                                 f'expected {gold[p,c]}, observed {actual[p,c]}')

    logical = 0
    for i, mask in covered.items():
        name = graph.layers[i].output
        live = mask[:, kept[name]]
        require(live.all(), f'layer {i} {name}: {live.size-live.sum()} live codes missing')
        logical += live.size
    return dict(layers=len(covered), tiles=len(tiles), logical_codes=logical,
                compared_raw_bytes=compared, compared_write_bytes=compared,
                padding_raw_bytes=raw_size-compared, padding_write_bytes=write_size-compared,
                stream_sha256=digest.hexdigest())
