"""Properties of the emitted program, independent of any RTL simulator."""
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from compiler.phase16.api import compile_model
from compiler.phase16.emit import emit
from compiler.phase16.lower import lower, pack_coeff, place
from compiler.phase16.reference import residual_pair
from compiler.phase16.scheduler import Plan, choose, cuts, rank, search, stage
from compiler.phase16.verify import verify
from tools.phase7.softmax import COMMAND
from tools.phase16.compile import tune
from tools.phase16.models import load_examples, model_path
from tools.phase16.regression import path_for


def change(bundle, transform, mode='cold'):
    ops = list(COMMAND.iter_unpack(bundle.programs[mode]))
    code = b''.join(COMMAND.pack(*op) for op in transform(ops))
    return replace(bundle, programs={**bundle.programs, mode:code})


class ScheduleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g,cls.b,_ = compile_model(model_path('sonar'))
        cls.v = compile_model(path_for('vww'))[1]
        cls.k = compile_model(path_for('kws'))[1]

    def test_file_name_and_recompile(self):
        with TemporaryDirectory() as tmp:
            f = Path(tmp)/'unrecognized.file'
            f.write_bytes(model_path('sonar').read_bytes())
            self.assertEqual(compile_model(f)[1].digest(),self.b.digest())

    def test_coefficient_limits(self):
        for n in (-2**31,-2**30,-2**25,2**25-1):
            self.assertEqual(len(pack_coeff([n],[2**31-1],[63])),32)
        for args in ((2**25,1,1),(0,1,64),(0,2**31,3)):
            with self.assertRaises(ValueError):
                pack_coeff(*[[v] for v in args])

    def test_bank_and_command_limits(self):
        for op in [(257,0,0xa800,8),(257,1024,0xa7f8,16),(257,1024,0x9ff8,16)]:
            with self.assertRaises(ValueError):
                verify(change(self.b,lambda ops: [op]+ops))
        with self.assertRaisesRegex(ValueError,'command SRAM'):
            verify(replace(self.b,programs={**self.b.programs,'cold':bytes(4112)}))
        with self.assertRaisesRegex(ValueError,'aliases'):
            verify(replace(self.b,output=0))

    def test_unknown_is_not_zero(self):
        def truncate(ops):
            idx = next(i for i,(cmd,a,b,n) in enumerate(ops) if cmd == 257 and b == 32768)
            cmd,a,b,n = ops[idx]
            ops[idx] = cmd,a,b,n-8
            return ops
        with self.assertRaisesRegex(ValueError,'parameter'):
            verify(change(self.b,truncate))

    def test_bad_descriptor_and_fence(self):
        offset = next(a for cmd,a,b,n in COMMAND.iter_unpack(self.b.programs['cold']) if b == 49152)
        data = bytearray(self.b.payload)
        data[offset+17] ^= 1
        with self.assertRaisesRegex(ValueError,'descriptor'):
            verify(replace(self.b,payload=bytes(data)))
        with self.assertRaisesRegex(ValueError,'fence'):
            verify(change(self.b,lambda ops:[o for o in ops if o[0]!=515]))

    def test_staged_suffix_and_missing_prime(self):
        def drop_suffix(ops):
            idx = next(i for i,op in enumerate(ops) if op[0]==257 and op[2:] == (32768,7680))
            ops[idx] = (*ops[idx][:3],7672)
            return ops
        with self.assertRaisesRegex(ValueError,'parameter'):
            verify(change(self.v,drop_suffix))
        with self.assertRaises(ValueError):
            verify(replace(self.k,programs={**self.k.programs,'prime':self.k.programs['cold']}))
        for b in (self.k,self.v,self.b):
            verify(b)

    def test_bounded_search_against_enumeration(self):
        tg = self.v.graph
        # The complete set of legal cuts fits in memory for this graph.
        choices = []
        for gap in (2048,4096):
            origin = place(tg,gap=gap)
            for seq in product(*[[(0,(t,)),*list(cuts(t))] for t in origin]):
                tiles = tuple(v for _,pair in seq for v in pair)
                split = tuple((pair[0].layer,r) for r,pair in seq if r)
                choices.append(Plan(tiles,stage(tiles),split,gap,'full'))
        self.assertGreater(len(choices),2)
        best = min(rank(tg,p,1) for p in choices)
        self.assertEqual(rank(tg,search(tg)[0],1),best)

    def test_seven_column_carry(self):
        g,b,_ = compile_model(model_path('ionosphere'))
        self.assertTrue(b.graph.input.transposed)
        self.assertEqual(b.plan.tiles[1].cfg[6:10], bytes([7,3,7,3]))
        x = load_examples('ionosphere',limit=1)[0]
        inp = b.graph.input
        ordinary = replace(inp,transposed=False)
        def unpack(data):
            words = np.frombuffer(data, np.int8).reshape(-1,3,4,4)
            return words.transpose(0,2,1,3).reshape(-1,12)[:21]
        flat = unpack(ordinary.pack(x)).reshape(3,7,12)
        np.testing.assert_array_equal(unpack(inp.pack(x)).reshape(7,3,12),flat.swapaxes(0,1))

    def test_fixture_sequence(self):
        from tools.phase16.run import prepare
        from tools.phase16.board import run
        with TemporaryDirectory() as folder:
            examples = load_examples('sonar',limit=4)[0]
            g,decision,paths = prepare(model_path('sonar'),examples,folder)
            self.assertEqual(decision['selected'],'retained')
            rows = run(paths, session=True)
            self.assertEqual([r['mode'] for r in rows],['prime','warm','warm','warm'])

    def test_early_load_and_split(self):
        tg = self.v.graph
        fast = search(tg)[0]
        self.assertEqual(len(fast.cuts),2)
        self.assertLess(fast.estimate(tg,'cold')['total'],
                        search(tg,policy='prefetch')[0].estimate(tg,'cold')['total'])
        self.assertLess(search(tg,policy='prefetch')[0].estimate(tg,'cold')['total'],
                        search(tg,policy='double')[0].estimate(tg,'cold')['total'])
        self.assertTrue(any(len(p.cuts)>2 for p in search(tg)))
        self.assertEqual(self.k.plan.cuts,())
        self.assertLess(self.k.plan.estimate(self.k.graph,'warm')['total'],
                        self.k.plan.estimate(self.k.graph,'cold')['total'])

    def test_run_selection(self):
        cost = dict(cold=10,prime=20,warm=6)
        for n in (1,2,3):
            self.assertEqual(choose(cost,n)['selected'],'cold')
        self.assertEqual(choose(cost,4)['cycles'],38)
        self.assertEqual(choose(cost,'stream')['cycles'],6)
        self.assertEqual(choose(cost,24,False)['selected'],'cold')
        for invalid in (0,-1,1.5,True):
            with self.assertRaises(ValueError):
                choose(cost,invalid)

    def test_residual_boundaries(self):
        for n in (4,12,16):
            tg=lower(residual_pair(n))
            self.assertEqual(tg.input.shape[-1],2*n)
            verify(emit(tg,search(tg)[0]))

    def test_tuning_is_separate(self):
        raw = load_examples('sonar','calibration',2)[0]
        def simulate(paths,session):
            return [dict(elapsed_cycles=100 if session else 110,status='passed') for p in paths]
        with TemporaryDirectory() as tmp:
            self.assertIs(tune(self.g,self.b,2,None,tmp)[0],self.b)
            a = tune(self.g,self.b,2,raw,tmp,simulate=simulate)
            b = tune(self.g,self.b,2,raw,tmp,simulate=simulate)
            self.assertEqual(a[0].digest(),b[0].digest())
            self.assertEqual(a[1]['decision']['cycles'],200)
            with self.assertRaisesRegex(ValueError,'duplicate'):
                tune(self.g,self.b,2,np.repeat(raw[:1],2,axis=0),tmp,simulate=simulate)
