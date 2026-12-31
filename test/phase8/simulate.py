"""Run the frozen UART tests with the Phase 8 source list. Each job is a fresh process."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'test/phase7')]
from tools.phase7 import simulate_bridge
from tools.phase7.release import read
import run_memory
import run_recovery

RECIPE = ROOT/'hardware/phase8/clock54.tcl'


def design():
    """Take all internal RTL from the exact synthesis recipe, in dependency order."""
    return re.findall(r'^    (rtl/\S+\.sv)$', RECIPE.read_text(), re.M)


def bridge_sources():
    extra = {'sdram_refresh.sv', 'hs_sdram_burst_port.sv', 'uart_rx.sv', 'uart_tx.sv'}
    return [f for f in design() if Path(f).name not in extra]


def main():
    if len(sys.argv) < 2:
        raise SystemExit('Specify memory, recovery or bridge')
    job = sys.argv.pop(1)
    # The memory harness drives UART bytes. It replaces the board's serial
    # pins and PLL, and drives the real burst adapter with the HS model.
    bridge = bridge_sources() + [run_memory.CLIENT]
    if job in ('slow7', 'slow8'):
        model = run_memory.EXTRA.index('test/phase4/sdram_hs_contract_model.sv')
        run_memory.EXTRA[model] = 'test/phase8/slow_controller.sv'
    if job == 'slow7':
        run_memory.main()
    elif job in ('memory', 'slow8'):
        run_memory.FAST_SOURCES = bridge
        run_memory.EXTRA = [f for f in design() if Path(f).name in
                            {'sdram_refresh.sv', 'hs_sdram_burst_port.sv'}] + [
                            f for f in run_memory.EXTRA if f.startswith('test/')]
        run_memory.main()
    elif job in ('bridge', 'recovery'):
        base, out = map(Path, sys.argv[1:])
        if job == 'bridge':
            simulate_bridge.FAST_SOURCES = bridge
            folders = [base/r['name'] for r in read(base/'manifest.json')]
            simulate_bridge.simulate(folders, out, fast=True)
        else:
            run_recovery.FAST_SOURCES = bridge
            run_recovery.simulate(base/'original-kws-pinned', out)
    else:
        raise SystemExit('Unknown job '+job)


if __name__ == '__main__':
    main()
