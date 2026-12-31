"""Verify and replay the Phase 7 release. This tool never opens a serial port."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.compare import check, compare, read
from tools.phase7.board import load_fixtures
from tools.phase7.pack_input import pack_input
from tools.phase7.simulate_bridge import simulate

RELEASE = ROOT/'hardware/releases/phase7'
WORK = ROOT/'work/phase7'
FILES = RELEASE/'manifest.json'
EVIDENCE = RELEASE/'validation'
IMAGE = 'ushqyn.fs'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def install(path, data):
    """Keep mismatched work products intact."""
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        check(path.read_bytes()==data, f'existing file differs: {path}')
    else:
        with path.open('xb') as out:
            out.write(data)


def verify_route(report, hz):
    check(report['status']=='routed' and report['board_tested'] is False and
          report['Setup']==report['Hold']==0 and report['exit_code']==0, 'timing or route')
    clocks = report['clocks_mhz']
    check(len(clocks)==1 and round(float(clocks[0][0])*1e6)==hz and
          float(clocks[0][1])*1e6>=hz, 'unexpected elapsed clock')
    for key,limit in (('CLS',10368),('BSRAM',46),('DSP',24)):
        used,capacity = report['resources'][key]
        check(capacity==limit and 0<used<=capacity, key+' capacity')


def verify():
    manifest = read(FILES)
    check(manifest['schema']==1 and manifest['physical_board'] is False, 'unexpected release')
    for base,group in ((ROOT,'sources'),(RELEASE,'artifacts')):
        for name,target in manifest[group].items():
            check(sha(base/name)==target, f'changed {name}')
    route = read(EVIDENCE/'route.json')
    hz = manifest['timer_hz']
    verify_route(route,hz)
    check(manifest['bitstream_sha256']==route['bitstream_sha256']==
          digest(gzip.decompress((RELEASE/(IMAGE+'.gz')).read_bytes())), 'image mismatch')
    if 'diagnostic_27mhz_sha256' in manifest:
        diagnostic = read(EVIDENCE/'route-27.json')
        verify_route(diagnostic,27000000)
        check(manifest['diagnostic_27mhz_sha256']==diagnostic['bitstream_sha256']==
              digest(gzip.decompress((RELEASE/'ushqyn-27.fs.gz').read_bytes())), 'diagnostic mismatch')
    with zipfile.ZipFile(RELEASE/'programs.zip') as archive:
        raw = archive.read('programs/manifest.json')
        check(digest(raw)==manifest['inventory_sha256'], 'inventory changed')
        inventory = json.loads(raw)
        for item in inventory:
            for name,target in item['hashes'].items():
                check(digest(archive.read('programs/'+item['name']+'/'+name))==target,
                      'program differs from manifest')
    for name in ('route','bridge','memory','recovery'):
        report = read(EVIDENCE/(name+'.json'))
        hashes = report['inputs' if name=='route' else 'sources']
        for file,target in hashes.items():
            if file.startswith('work/'):
                check(file=='work/phase4/ip-generated/sdram_controller_hs.v' and
                      target==manifest['controller_sha256'], 'unexpected vendor file')
            else:
                check(manifest['sources'][file]==target, 'test source changed: '+file)
    comparison = compare(inventory, read(EVIDENCE/'bridge.json'), read(EVIDENCE/'memory.json'),
                         read(EVIDENCE/'reference.json'),hz)
    check(comparison==read(EVIDENCE/'comparison.json') and comparison['simulated_pass'],
          'latency regression')
    for model,n,target in (('kws',4890,.9),('vww',10961,.8)):
        for prefix in ('','local-'):
            audit = read(EVIDENCE/'quality'/(prefix+model+'.json'))
            check(audit['checked_features']==audit['population']==n and
                  audit['probability_correct']/n>=target, 'accuracy regression')
    return manifest


def materialize(out):
    manifest = verify()
    with zipfile.ZipFile(RELEASE/'programs.zip') as archive:
        for member in archive.namelist():
            name = Path(member)
            check(not name.is_absolute() and '..' not in name.parts and
                  name.parts[0] in ('programs','inputs'), 'invalid archive path')
            install(out/name,archive.read(member))
    install(out/IMAGE,gzip.decompress((RELEASE/(IMAGE+'.gz')).read_bytes()))
    if 'diagnostic_27mhz_sha256' in manifest:
        install(out/'ushqyn-27.fs',gzip.decompress((RELEASE/'ushqyn-27.fs.gz').read_bytes()))
    fixtures = load_fixtures(out/'programs',fast=True)
    check(len(fixtures)==14,'incomplete release')
    for fixture in fixtures:
        row = fixture.row
        if row['source']['kind']=='upstream' and not row['name'].endswith('-stress'):
            raw = (out/'inputs'/row['source']['input']).read_bytes()
            check(digest(raw)==row['source']['input_sha256'] and
                  pack_input(raw,row['model'])==fixture.files['input.bin'], 'input packing changed')
    return manifest


def run(python_file, *args):
    subprocess.run([sys.executable,ROOT/python_file,*args],check=True,cwd=ROOT)


def replay(out):
    m = materialize(out)
    run('tools/phase7/board.py','--fast','--fixtures',out/'programs','--output',out/'offline',
        '--timer-hz',str(m['timer_hz']),'--bitstream',out/IMAGE,'--release',FILES)
    inventory = read(out/'programs/manifest.json')
    fixtures = [out/'programs'/x['name'] for x in inventory]
    bridge = simulate(fixtures,out/'bridge',fast=True)
    run('test/phase7/run_memory.py','--fixtures',out/'programs/manifest.json',
        '--output',out/'memory','--clock-hz',str(m['timer_hz']))
    memory = read(out/'memory/report.json')
    for name,report in (('memory',memory),('bridge',bridge)):
        check(report['results']==read(EVIDENCE/(name+'.json'))['results'],name+' traces changed')
    result = compare(inventory,bridge,memory,read(EVIDENCE/'reference.json'),m['timer_hz'])
    check(result==read(EVIDENCE/'comparison.json'),'comparison changed')
    (out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('verify','materialize','replay'))
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.action=='verify':
        report = verify()
    else:
        WORK.mkdir(exist_ok=True,parents=True)
        out = (args.output.resolve() if args.output else WORK/'release' if args.action=='materialize'
               else Path(tempfile.mkdtemp(prefix='replay-',dir=WORK)))
        print(out,flush=True)
        report = materialize(out) if args.action=='materialize' else replay(out)
    print('Passed',args.action,report['timer_hz'],'Hz',report['bitstream_sha256'])


if __name__=='__main__':
    main()
