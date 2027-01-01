"""Deterministic beam search for Phase 14. All costs are predictions in device cycles."""
from dataclasses import dataclass
from math import ceil

from .lower import align, place, require

POLICIES = ('double', 'prefetch', 'full')


def engine(t):
    c = t.cfg
    pixels = c[8]*c[9]
    groups = ceil(pixels/4)*c[5]
    k = int.from_bytes(c[10:12], 'little')
    if c[19] & 128:
        # Paired queues share a nonzero issue slot. Use a fixed occupancy
        # estimate, never activation counts from the inference being compiled.
        lanes = 1 if c[5] == 8 else 2*ceil(c[5]/16)
        active = 0.76 if c[12] != 128 else 0.47
        return 36 + ceil(ceil(pixels/2)*lanes*max(16, k*active))
    if c[0] == 1:
        if c[15] & 128:
            issue = 4 if c[1] == 1 else 7 - 2/c[9]
        else:
            issue = (9 + 2.5*(c[4] % 2)) if c[1] == 2 else (9 if c[7] < 4 else 6)
        return 25 + ceil(groups*issue)
    if c[15] & 128:
        return max(20 + groups*ceil(k/4), transfer(t.input_size)+160)
    return 20 + groups*max(4, ceil(k/4))


def transfer(n, delayed=False):
    if not n:
        return 0
    # Each 64-byte burst carries 8 beats. Include queue and row overhead.
    return 13 + ceil(n/4) + 11*ceil(n/1024) + (5*ceil(n/64) if delayed else 0)


def setup(tile, n, delayed=False, skip=0):
    return transfer(n, delayed) + transfer(len(tile.coeff)-skip+24, delayed) + 11


def stage(tiles, enabled=True):
    """Move suffixes into slack on earlier uses of the SAME inactive page.

    A transfer always starts at byte zero. Each intervening launch on this
    page must preserve the suffix, including its own previously staged data.
    """
    loads = [t.weights for t in tiles]
    if enabled:
        compute = [0]+[engine(t) for t in tiles]
        def exposed(i, size):
            return max(0, setup(tiles[i], size)-compute[i])
        for j in range(2, len(tiles)):
            size = len(loads[j])
            cost = exposed(j, size)
            if not cost:
                continue
            choices = []
            prefix = 0
            for i in range(j-2, 0, -2):
                prefix = max(prefix, len(loads[i]), len(tiles[i].weights))
                if prefix >= size:
                    break
                if len(loads[i]) < len(tiles[i].weights):
                    continue
                delta = exposed(j, prefix)-cost + exposed(i, size)-exposed(i, len(loads[i]))
                if delta < 0:
                    choices.append((delta, prefix-len(loads[i]), -i, prefix))
            if choices:
                _, _, neg, cut = min(choices)
                i = -neg
                loads[i] = loads[i].ljust(cut, b'\0') + loads[j][cut:]
                loads[j] = loads[j][:cut]
    return tuple(loads)


def cuts(t):
    c = t.cfg
    if (c[:4] != b'\1\1\1\1' or c[15] or c[6:8] != c[8:10] or
        (t.ia < t.oa+t.output_size and t.oa < t.ia+t.input_size)):
        return
    h, w = c[8:10]
    for r in range(h-1, 0, -1):
        off = (r-1)*w % 4
        if r*w % 4 or off < c[3]:
            continue
        a = t.at(t.ia, t.oa, heights=(r+1, r))
        b = t.at(t.ia + ((r-1)*w-off)*4*c[4], t.oa+r*w*4*c[5],
                 heights=(h-r+1, h-r), top=0, first=r*w, offset=off)
        yield r, (a, b)


@dataclass(frozen=True)
class Plan:
    tiles: tuple
    loads: tuple
    cuts: tuple
    gap: int
    policy: str
    reserve: bool = True

    @property
    def preload(self):
        # The global reduction uses eight ones. The following classifier
        # toggles pages again, so the remainder survives until next call.
        return (self.reserve and self.policy != 'double' and len(self.tiles) >= 3
                and self.tiles[-2].cfg[0] == 2 and len(self.loads[-2]) == 8)

    @property
    def bias_head(self):
        return 32 if self.preload and engine(self.tiles[-1]) >= 60 and len(self.tiles[0].coeff) > 32 else 0

    def input_size(self, graph, warm):
        first = self.tiles[0]
        size = first.input_size
        if warm and graph.input.layout == 'row16' and self.reserve:
            # Last five packed rows are fixed padding. Test all device writes.
            lo, hi = first.ia+size-80, first.ia+size
            if all(t.oa+t.output_size <= lo or t.oa >= hi for t in self.tiles):
                return size-80
        return size

    def weights(self, i, mode):
        if self.preload and mode != 'cold':
            if i == 0 and mode == 'warm':
                return b''
            if i == len(self.tiles)-2:
                return self.loads[i]+self.loads[0][8:]
        return self.loads[i]

    def estimate(self, graph, mode, delayed=False):
        prev = work = dma = hidden = 0
        warm = mode == 'warm'
        for i, t in enumerate(self.tiles):
            n = len(self.weights(i, mode))
            cost = setup(t, n, delayed, self.bias_head if not i and warm else 0)
            if not i and graph.input.layout != 'rgb':
                cost += transfer(self.input_size(graph, warm), delayed)
            dma += cost
            hidden += min(prev, cost)
            prev = engine(t)
            work += prev
        if self.preload and mode != 'cold':
            restore = transfer(8, delayed) + (22 if self.bias_head else 0)
            dma += restore
            hidden += min(prev, restore)
        # Refresh stalls affect only the visible part of the DMA timeline.
        refresh = ceil((dma-hidden)/1100)*8
        score = work + dma - hidden + 12*len(self.tiles) + 60 + refresh
        tail = 0
        if graph.hardware:
            tail = 109+21*graph.classes + (0 if warm and self.reserve else transfer(1024, delayed))
        return dict(engine=work, setup=dma, overlap=hidden, refresh=refresh, score=score, drain_and_softmax=tail, total=score+tail)

    def decision(self, graph, runs):
        return choose({m:self.estimate(graph, m)['total'] for m in ('cold','prime','warm')}, runs, self.reserve)


def choose(cost, runs, reuse=True):
    require(runs == 'stream' or type(runs) is int and runs > 0, 'runs must be positive or stream')
    continuous = runs == 'stream'
    cold = cost['cold']*(1 if continuous else runs)
    retained = cost['warm'] if continuous else cost['prime']+(runs-1)*cost['warm']
    keep = reuse and runs != 1 and retained < cold
    return dict(runs=runs, cold=cold, retained=retained if reuse else None,
                selected='retained' if keep else 'cold', cycles=retained if keep else cold)


def rank(graph, plan, runs):
    return (plan.decision(graph, runs)['cycles'], len(plan.tiles),
            sum(map(len, plan.loads)), plan.gap, tuple(-r for _, r in plan.cuts))


def search(graph, *, runs=1, policy='full', beam=32):
    require(policy in POLICIES and type(beam) is int and 1 <= beam <= 256, 'invalid policy or beam width')
    variants = []
    for gap in (2048, 4096):
        try:
            tiles = place(graph, gap=gap)
            reserve = True
        except ValueError:
            tiles = place(graph, reserve=False, gap=gap)
            reserve = False
        if not any(p.tiles == tiles for p in variants):
            variants.append(Plan(tiles, stage(tiles, policy != 'double'), (), gap, policy, reserve))
    order = lambda p: rank(graph, p, runs)
    base = min(variants, key=order)
    if policy == 'full':
        for idx, t in enumerate(base.tiles):
            if not any(cuts(t)):
                continue
            branches = list(variants)
            for p in variants:
                j = idx+len(p.cuts)
                for cut, pair in cuts(p.tiles[j]):
                    tiles = p.tiles[:j]+pair+p.tiles[j+1:]
                    if 4*len(tiles)+12 <= 256:
                        branches.append(Plan(tiles, stage(tiles), p.cuts+((t.layer,cut),), p.gap, policy, p.reserve))
            variants = sorted(branches, key=order)[:beam]
    if base not in variants:
        variants.append(base)
    if policy != 'double':
        fallback = Plan(base.tiles, stage(base.tiles, False), (), base.gap, 'double', base.reserve)
        if fallback.loads != base.loads:
            variants.append(fallback)
    return sorted(variants, key=order)
