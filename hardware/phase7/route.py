"""Route a reproducible phase 7 build. No cable or board operations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
GOWIN = Path('/Applications/GowinIDE.app/Contents/Resources/Gowin_EDA/IDE')
NAME = 'phase7_uart_burst'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(gowin, recipe):
    base = ROOT / 'work/phase7'
    base.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=base, prefix=recipe.stem+'-'))
    print(root, flush=True)
    sources = re.findall(r'^    ((?:hardware|rtl)/\S+)$', recipe.read_text(), re.M)
    sources += ['hardware/phase4_sdram/tiled_host.cst', 'hardware/phase4_sdram/bist.sdc',
                'work/phase4/ip-generated/sdram_controller_hs.v', str(recipe.relative_to(ROOT))]
    hashes = {name: sha(ROOT/name) for name in sources}
    report = dict(board_tested=False, status='failed', inputs=hashes)
    env = dict(os.environ, DYLD_FRAMEWORK_PATH=str(gowin/'lib'), DYLD_LIBRARY_PATH=str(gowin/'lib'))
    with (root/'build.log').open('w') as log:
        result = subprocess.run([gowin/'bin/gw_sh', recipe], cwd=root, env=env,
                                stdout=log, stderr=subprocess.STDOUT)
    path = root/NAME/'impl/pnr'
    image = path/(NAME+'.fs')
    report['exit_code'] = result.returncode
    if result.returncode == 0 and image.is_file():
        resources = (path/(NAME+'.rpt.txt')).read_text()
        timing = (path/(NAME+'_tr_content.html')).read_text()
        report['resources'] = {key:[float(x),float(y)] for key,x,y in
            re.findall(r'^\s*(CLS|Logic|Register|DSP|BSRAM)\s*\|\s*([\d.]+)/([\d.]+)', resources,re.M)}
        report['clocks_mhz'] = re.findall(r'<td>([\d.]+)\(MHz\)</td>\s*<td[^>]*>([\d.]+)\(MHz\)</td>',timing)
        for kind in ('Setup','Hold'):
            m = re.search(rf'Numbers of {kind} Violated Endpoints</td>\s*<td[^>]*>(\d+)</td>',timing)
            report[kind] = int(m[1]) if m else None
        report['bitstream_sha256'] = sha(image)
        if any(sha(ROOT/name) != expected for name, expected in hashes.items()):
            report['status'] = 'source_changed'
        elif (report['Setup'] == report['Hold'] == 0 and report['clocks_mhz']
              and all(float(actual) >= float(goal) for goal, actual in report['clocks_mhz'])):
            report['status'] = 'routed'
        else:
            report['status'] = 'timing_unverified_or_failed'
    (root/'report.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print({k:v for k,v in report.items() if k!='inputs'})
    if report['status']!='routed':
        raise SystemExit('Inspect '+str(root/'build.log'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gowin', type=Path, default=GOWIN)
    ap.add_argument('--recipe', type=Path, default=Path(__file__).with_name('build.tcl'))
    args = ap.parse_args()
    build(args.gowin.resolve(), args.recipe.resolve())
