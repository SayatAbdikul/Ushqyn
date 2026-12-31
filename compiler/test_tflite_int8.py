"""Run the integration cases after fetching the two published INT8 models."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools/phase6')]
from phase4_compile import compile_tiled
from quantization import Quantization, requantize
from static_pipeline import run
from tflite_int8 import _coefficient, _parameters, load
from tools.phase7.reference import model_path, verify, WORK


def _model(model):
    pytest.importorskip('tflite')
    path = model_path(model)
    if not path.is_file():
        pytest.skip(f'fetch the pinned model under work/upstream ({model})')
    return load(path)


def test_all_int32_underflow():
    # At the exact boundary INT32_MIN rounds away from zero. Ratios below
    # the boundary can never reach a half unit, even for INT32_MIN.
    x = np.array([-2**31, -1, 0, 1, 2**31-1], np.int64)
    for ratio in (2.0**-36, 2.0**-32 * .99):
        assert _coefficient(ratio) == (1, 62)
        assert np.all(requantize(x, *_coefficient(ratio), -23) == -23)
    assert requantize(x, *_coefficient(2.0**-32)).tolist() == [-1, 0, 0, 0, 0]
    with pytest.raises(ValueError):
        _coefficient(0)


def test_bias_correction_and_reject_overflow():
    q = Quantization(.25, -128)
    w = np.array([[7, -3]], np.int8)
    scales = np.array([.125])
    p = _parameters(w, np.array([5], np.int32), scales, q, q)
    assert p['corrected_bias'].tolist() == [517]
    with pytest.raises(ValueError, match='overflow'):
        _parameters(w, np.array([2**31-1], np.int32), scales, q, q)


def test_model_identity(tmp_path):
    pytest.importorskip('tflite')
    path = tmp_path/'not-the-pinned-model.tflite'
    path.write_bytes(b'wrong')
    with pytest.raises(ValueError, match='pinned'):
        load(path)


@pytest.mark.parametrize('model,layers,underflow,pads', [
    ('kws', 13, 0, [4, 1, 5, 1]),
    ('vww', 31, 20, [0, 0, 1, 1]),
])
def test_imported_tensors_and_tile_image(model, layers, underflow, pads):
    program = _model(model)
    assert len(program.layers) == layers
    assert program.layers[0].op == 'Transpose'
    assert program.layers[1].attributes['pads'] == pads
    assert program.layers[-1].op == 'Gemm'
    assert program.provenance['underflow_channels'] == underflow
    plan, image = compile_tiled(program)
    assert len(image) == plan['parameter_end']
    shape = program.tensors[program.inputs[0]].shape
    x = np.random.default_rng(6062).integers(-128, 128, shape, dtype=np.int8)
    expected = verify(model, model_path(model), program, x)
    actual = run(program, {program.inputs[0]: x}, quantized=True)
    assert actual[program.outputs[0]].tobytes().hex() == expected['logits']


def test_vww_recompile_after_weight_changes():
    """Change model data in memory only. Check compaction and command replay."""
    from channel_compaction import check_oracles, compact_channels, compile_graph
    from followup_graph import group_channels
    from scheduler.resident_verify import replay_resident

    path = WORK/'inputs/vww-0.bin'
    if not path.is_file():
        pytest.skip('prepare the Penn-Fudan inputs with tools/phase7/peer_inputs.py')
    x = np.fromfile(path, np.int8).reshape(1, 96, 96, 3)
    for variant, expected in [('original', 'b548'), ('weight', 'b44a'), ('filter', 'b84c')]:
        graph = _model('vww')
        layer = graph.layers[27]
        params = layer.parameters
        assert not params['weight'][0].any()
        assert not params['weight'][:, 118].any()
        if variant == 'weight':
            # Exactly one source weight changes. Restoring this connection
            # must also restore the discarded upstream channel.
            params['weight'][56, 118, 0, 0] = 127
            zp = graph.tensors[layer.inputs[0]].quantization.zero_point
            params['corrected_bias'][56] -= zp*127
        elif variant == 'filter':
            # A zero filter has a tiny scale. Replace it with a complete
            # nonzero filter, including its own scale and bias.
            assert params['weight'][239].any()
            for field in params.values():
                field[0] = field[239]
        grouped, permutation, _ = group_channels(graph)
        reduced, kept, _, _ = compact_channels(grouped)
        maps = {k: tuple(permutation[k][j] for j in indices) for k, indices in kept.items()}
        assert (118 in maps[layer.inputs[0]]) == (variant == 'weight')
        oracle = check_oracles(graph, reduced, maps, x)
        assert oracle[graph.outputs[0]].tobytes().hex() == expected
        commands, payload, schedule = compile_graph(reduced)
        result = replay_resident(reduced, commands, payload, {graph.inputs[0]: x},
                                 run_contracts=schedule['run_contracts'],
                                 constant_contracts=schedule['constant_contracts'],
                                 final_output=schedule['final_output'],
                                 snapshot_regions=schedule['snapshot_regions'], oracle=oracle)
        assert result['status'] == 'passed'
