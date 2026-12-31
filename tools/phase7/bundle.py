"""Assemble a candidate from validated Phase 7 results into a fresh folder."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.compare import read, check, compare
from tools.phase7.release import WORK, sha, verify_route
from tools.phase7.board import load_fixtures

NAME = 'phase7_uart_burst'
IP = 'work/phase4/ip-generated/sdram_controller_hs.v'


def save(path, obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')


def archive(folder, pairs):
    with zipfile.ZipFile(folder,'x') as target:
        for name,path in sorted(pairs):
            target.writestr(zipfile.ZipInfo(name),path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)


def package(args):
    out = args.output
    ev = out/'validation'
    ev.mkdir(parents=True,exist_ok=False)
    (ev/'quality').mkdir()
    metadata = dict(schema=1, physical_board=False, device='GW2AR-LV18QN88C8/I7 C',
                    base_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    revision_scope='Base plus files in the source hash inventory',
                    timer_hz=40500000, baud=750000, controller_sha256=sha(ROOT/IP))
    hashes = {}

    def add(file,expect=None):
        actual = sha(ROOT/file)
        check(expect is None or actual==expect,'changed source '+file)
        if file!=IP:
            hashes[file] = actual

    def route(path,hz,tag):
        report = read(path/'report.json')
        verify_route(report,hz)
        for file,expected in report['inputs'].items():
            add(file,expected)
        resources = path/NAME/'impl/pnr'
        image = resources/(NAME+'.fs')
        check(sha(image)==report['bitstream_sha256'],'routed image changed')
        (out/('ushqyn'+tag+'.fs.gz')).write_bytes(gzip.compress(image.read_bytes(),mtime=0))
        (ev/('route'+tag+'.json')).write_bytes((path/'report.json').read_bytes())
        for title,src in (('resources.txt',resources/(NAME+'.rpt.txt')),
                          ('timing.html',resources/(NAME+'_tr_content.html')),('build.log',path/'build.log')):
            # Remove the workstation prefix, retain vendor messages and timing paths.
            data = src.read_bytes().replace(str(ROOT).encode(),b'CHECKOUT')
            (ev/(title+tag+'.gz')).write_bytes(gzip.compress(data,mtime=0))
        return report['bitstream_sha256']

    metadata['bitstream_sha256']=route(args.route,40500000,'')
    if args.diagnostic:
        metadata['diagnostic_27mhz_sha256']=route(args.diagnostic,27000000,'-27')
    programs = args.programs
    load_fixtures(programs,fast=True)
    inventory = read(programs/'manifest.json')
    metadata['inventory_sha256']=sha(programs/'manifest.json')
    contents = [('programs/manifest.json',programs/'manifest.json')]
    for row in inventory:
        for filename in [*row['hashes'],'manifest.json','tiles.json']:
            path = programs/row['name']/filename
            contents.append(('programs/'+row['name']+'/'+filename,path))
    samples = args.work/'inputs'
    contents.extend(('inputs/'+p.name,p) for p in samples.glob('*.bin'))
    contents.append(('inputs/manifest.json',samples/'manifest.json'))
    archive(out/'programs.zip',contents)
    reports = {'bridge':args.bridge,'memory':args.memory,'packing':args.packing,
               'schedule':args.schedule}
    if args.diagnostic:
        reports['memory-27'] = args.work/'chained-27/report.json'
    for name in ('reference','control','ablation','recovery','layers'):
        reports[name]=args.work/('recovery/report.json' if name=='recovery' else name+'.json')
    for label in ('kws','vww','kws.tflite','vww.tflite','vww.differences','local-kws','local-vww'):
        reports['quality/'+label]=args.work/('quality/'+label+'.json')
    for name,path in reports.items():
        record = read(path)
        if name in ('schedule','packing'):
            check(record['inventory_sha256']==metadata['inventory_sha256'],name+' input inventory changed')
        if name in ('recovery','bridge','memory','memory-27','layers'):
            check(record['status']=='passed',name+' regression')
        if name=='control':
            check(record['completed']==8 and record['status']=='passed-selected-release-native','control regression')
        if name != 'control':
            for file,expected in record.get('sources',{}).items():
                add(file,expected)
        (ev/(name+'.json')).write_bytes(path.read_bytes())
    layers = read(reports['layers'])
    check(layers['manifest_sha256']==metadata['inventory_sha256'] and layers['fixtures']==14,
          'incorrect layer inventory')
    traces = []
    for name,expected in layers['captured'].items():
        path = args.work/'layers'/name
        check(sha(path)==expected,'changed layer trace')
        traces.append((name,path))
    archive(ev/'tensors.zip',traces)
    for name in ('memory','memory-27'):
        if name not in reports:
            continue
        memory = read(reports[name])
        comparison = compare(inventory,read(args.bridge),memory,read(reports['reference']),memory['clock_hz'])
        if name=='memory':
            check(comparison['simulated_pass'],'candidate does not meet both targets')
        save(ev/('comparison'+name[6:]+'.json'),comparison)
    if args.relocation:
        target = args.relocation
        check(sha(target/'ushqyn.fs')==metadata['bitstream_sha256'],'different relocated image')
        check(sha(target/'programs/manifest.json')==metadata['inventory_sha256'],'different relocated inventory')
        check(read(target/'comparison.json')==read(ev/'comparison.json'),'different relocated comparison')
        check(read(target/'offline/summary.json')['status']=='verified-offline','host preflight failed')
        repeat = dict(scope='Separate checkout, same FPGA image, models and inputs',
                      physical_board=False, bitstream_sha256=metadata['bitstream_sha256'],
                      inventory_sha256=metadata['inventory_sha256'], runs={})
        for key in ('bridge','memory'):
            independent = read(target/key/'report.json')
            baseline = read(reports[key])
            for field in ('status','sources','results'):
                check(independent[field]==baseline[field], 'different relocated '+key+' '+field)
            repeat['runs'][key]=dict(matched_runs=len(baseline['results']),
                                     executable_sha256=independent['executable_sha256'],
                                     verilator=independent['verilator'])
        save(ev/'relocation.json',repeat)
    for prefix in ('tools/phase7','test/phase7','hardware/phase7','rtl/phase7'):
        for f in (ROOT/prefix).iterdir():
            if f.is_file() and f.suffix in ('.py','.cpp','.sv','.v','.tcl'):
                add(str(f.relative_to(ROOT)))
    for file in ('compiler/tflite_int8.py','compiler/test_tflite_int8.py','tools/phase2/host.py',
                 'tools/phase4/tiled_host.py','tools/phase6/uart_burst.py','tools/phase6/selected_release.py'):
        add(file)
    metadata['sources'] = hashes
    metadata['artifacts']={str(p.relative_to(out)):sha(p) for p in out.rglob('*')
                           if p.is_file() and p.name!='README.md'}
    save(out/'manifest.json',metadata)
    print(out,metadata['bitstream_sha256'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--route',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--diagnostic',type=Path)
    parser.add_argument('--relocation',type=Path,help='independent release.py replay output folder')
    parser.add_argument('--work',type=Path,default=WORK)
    for arg,sub in (('programs','chained'),('bridge','chained-bridge/report.json'),
                    ('memory','chained-405/report.json'),('packing','chained-packing.json'),
                    ('schedule','chained-schedule.json')):
        parser.add_argument('--'+arg,type=Path,default=WORK/sub)
    package(parser.parse_args())
