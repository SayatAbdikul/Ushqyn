"""Decode the emitted bytes. Treat all SRAM as unknown until a producer defines it."""
import numpy as np

from .lower import W, B, DESC, ACT, require
from tools.phase7.softmax import COMMAND, SDRAM, table_bytes


def addresses(start, n):
    return np.arange(start, start+n, dtype=np.int32)


class Device:
    def __init__(self, bundle):
        self.bundle = bundle
        self.logical = {t.layer:(i,t) for i,t in enumerate(bundle.graph.tiles)}
        self.page = 0
        self.pages = np.full((2, 10240), -1, dtype=np.int16)
        self.memory = np.full(ACT, -1, dtype=np.int32)
        self.input_limit = max(t.load[0]+t.load[1] for t in bundle.plan.tiles if t.load)
        self.epoch = 0

    def launch(self, tile, descriptor):
        i, ref = self.logical[tile.layer]
        c = tile.cfg
        require(descriptor == c and len(c) == 24, 'missing or different descriptor')
        for k in set(range(20)) - {2,6,8,13,14,16,17}:
            require(c[k] == ref.cfg[k], f'layer {i}: changed descriptor field {k}')
        require(tile.channels == ref.channels, 'changed channel order')
        page = self.pages[self.page]
        for off, limit, blob in ((0,8192,ref.weights),(8192,2048,ref.coeff)):
            require(len(blob) <= limit and np.array_equal(page[off:off+len(blob)], np.frombuffer(blob,'u1')),
                    f'layer {i}: wrong or undefined parameter bytes on page {self.page} offset {off}')
        self.page ^= 1
        ins, outs = tile.input_size, tile.output_size
        require(tile.ia+ins <= ACT and tile.oa+outs <= ACT, 'activation memory overrun')
        if not i:
            off, n = tile.load
            expected = addresses(0,n) + off + self.epoch
            if self.bundle.graph.input.layout == 'row16':
                expected[-80:] = -2
            require(np.array_equal(self.memory[tile.ia:tile.ia+n], expected), 'undefined input or missing padding')
        else:
            # Address tags describe bytes in logical spatial order. The matching
            # producer and consumer apply the same bijective bank permutation.
            prev = self.bundle.graph.tiles[i-1]
            require((prev.cfg[15]>>4)&7 == (c[15]>>1)&7 and prev.cfg[5] == c[4],
                    f'layer {i}: incompatible input banking or groups')
            start = tile.first
            if c[0] == 1:
                start = (tile.first//c[9]*c[1] + c[2] - ref.cfg[2])*c[7]
            start -= tile.offset
            addr = i*65536 + start*c[4]*4
            require(start >= 0 and np.array_equal(self.memory[tile.ia:tile.ia+ins], addresses(addr,ins)),
                    f'layer {i}: activation read before production or after overwrite')
        if tile.ia < tile.oa+outs and tile.oa < tile.ia+ins:
            # Streaming RGB has the fixed 12-byte packed pitch. A second
            # strip expands into its own source at a lower address.
            stream = (not i and self.bundle.graph.input.layout == 'rgb' and
                      tile.oa+48*12 <= tile.ia and 4*c[5] <= 12)
            lag = (c[7]+4 if c[0] == 1 else 4)*4*c[4]
            safe = c[1] == 1 and tile.oa+lag+max(0,outs-ins) <= tile.ia
            require(stream or safe, 'read/write lifetime conflict')
        addr = (i+1)*65536 + tile.first*c[5]*4
        self.memory[tile.oa:tile.oa+outs] = addresses(addr, outs)

    def execute(self, mode):
        b = self.bundle
        data = b.programs[mode]
        require(0 < len(data) <= 4096 and len(data)%16 == 0, 'command SRAM size')
        require(self.input_limit <= len(b.payload) <= SDRAM, 'invalid external memory size')
        self.epoch -= 100000
        # Retain only fixed padding and the lookup table. No prior activations.
        self.memory[self.memory >= 0] = -1
        tiles = b.plan.tiles
        desc = None
        cursor = 0
        n = b.graph.classes
        require(b.output >= len(b.payload) and b.output%8 == 0 and b.output+n <= SDRAM, 'score store aliases payload')
        ops = iter(COMMAND.iter_unpack(data))
        for op, src, dst, size in ops:
            if op == 1:
                require(cursor == len(tiles) and (src,dst,size) == (b.output,tiles[-1].oa,n)
                        and np.array_equal(self.memory[dst:dst+n], addresses(65536*len(self.logical), n)),
                        'premature or invalid score store')
                break
            if op == 2:
                require((src,dst,size) == (0,1<<31,0) and cursor < len(tiles), 'invalid launch')
                self.launch(tiles[cursor], desc)
                cursor += 1
                desc = None
                continue
            require(op == 257 and not (src|dst|size)%8 and size and src+size <= len(b.payload),
                    'invalid DMA transfer')
            if dst < ACT:
                require(src+size <= self.input_limit and dst+size <= ACT, 'invalid input DMA')
                self.memory[dst:dst+size] = addresses(self.epoch+src,size)
                if b.graph.input.layout == 'row16':
                    require(src == 0 and size in (848,928), 'incorrect row input extent')
                    self.memory[dst+848:dst+size] = -2
                continue
            require(src >= self.input_limit, 'parameter aliases variable input')
            blob = b.payload[src:src+size]
            if dst == DESC:
                require(size == 24 and desc is None, 'invalid descriptor load')
                desc = blob
            else:
                require((W <= dst and dst+size <= B) or (B <= dst and dst+size <= B+2048),
                        'illegal parameter page write')
                self.pages[self.page,dst-W:dst-W+size] = np.frombuffer(blob,'u1')
        else:
            raise ValueError('missing score store')
        require(next(ops,None) == (4,0,0,0), 'missing score checkpoint')
        if b.graph.hardware:
            tail = next(ops,None)
            a,p = b.table,b.result
            require(a%8 == p%8 == 0 and a+1024 <= ACT and p+n <= ACT and
                    (a+1024 <= p or p+n <= a), 'invalid Softmax buffers')
            if tail and tail[0] == 257:
                src = tail[1]
                require(tail[2:] == (a,1024) and src%8 == 0 and self.input_limit <= src and
                        b.payload[src:src+1024] == table_bytes(b.graph.scale), 'invalid Softmax table')
                self.memory[a:a+1024] = -3
                tail = next(ops,None)
            require(np.all(self.memory[a:a+1024] == -3) and
                    np.array_equal(self.memory[dst:dst+n], addresses(65536*len(self.logical),n)) and
                    tail == (5|n<<8,dst,a,p), 'missing table or stale scores')
            self.memory[p:p+n] = -1
            require(b.probability is not None and b.probability%8 == 0 and
                    b.output+n <= b.probability <= SDRAM-n and
                    next(ops,None) == (1,b.probability,p,n) and next(ops,None) == (515,0,0,0),
                    'invalid probability store or missing write fence')
        require(list(ops) == [(0,0,0,0)], 'missing HALT or extra commands')


def verify(bundle):
    Device(bundle).execute('cold')
    dev = Device(bundle)
    dev.execute('prime')
    # Each warm invocation must be valid with both possible page parities.
    for _ in range(3):
        dev.execute('warm')
    return bundle
