#!/usr/bin/env python3
"""Recreate the eight P7 board inputs from pinned public data.

Outputs are logical NHWC INT8 tensors. TinyNPU packs KWS into 2x2 groups
and pads VWW to RGBx. Recreate those layouts only to verify every trial's
input CRC. These are a small engineering screen, not an accuracy dataset.

Sources at lc-may/tiny_npu @ PEER:
  sdk/app/u55_models/tools/{kws_board,public_board}.py
  dv/p7_kws.py, tools/tinynpu/p7_input.py
  evaluation/npu/reports/{npu_p7_board,npu_u55_public_classifiers_lite_compare}.csv

The complete Penn-Fudan ZIP is slow to transfer. Request the three ZIP
members by byte range. Verify each raw member, each derived 224x224
RGBx SHA-256, and all final P7 input CRCs. No full-ZIP hash is claimed.
Use --offline to check the cached source bytes without network access.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import struct
from urllib.request import Request, urlopen
import zlib

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "work/phase7/inputs"
PEER = "10052ef84931581ac69cb9e91b2f5b489ada8de2"
BOARD = "evaluation/npu/reports/npu_p7_board.csv"
BOARD_SHA = "820c368f4008c787b986bed14e18172d42c7e400aee8852daefe19ee26f1aa67"
FEATURE_COMMIT = "cf7c2f2634608a7c0ea7458ab7cb3379f2863424"
FEATURE_URL = f"https://raw.githubusercontent.com/eembc/energyrunner/{FEATURE_COMMIT}/datasets/kws01"
KWS = [
    ("tst_000000_Stop_7", "78c0d2457fe9d26d3461efa2283b05273b43bd74"),
    ("tst_000001_Left_2", "10f2c2a1c327755179a874d2432dfe16b5d863c4"),
    ("tst_000002_Right_6", "bf51d3860ac0f564f2fcd79ea9a5af09411355d2"),
    ("tst_000003_Up_8", "e04575aeed4236be46a479345207c9c897ee5496"),
    ("tst_000004_On_5", "17b3e208bf64edbd086de780e0c20d5368ab8c2b"),
]
PHOTOS = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"
# ZIP local header bounds (inclusive), raw PNG SHA-256 and TinyNPU RGBx SHA-256.
VWW = [
    ("FudanPed00001",521032,1018128,
     "130e9f9121b88ab69105f1685ce17625e97d0ef590adb9b9f076f62fc08b3343",
     "c627cc5fe83c8076b8ade7d98cce43225b70fc863697d94f3c6f2073cef9d033"),
    ("FudanPed00006",2092273,2385276,
     "bb8100d15bf8b02471d92857749884e5d629f44143a3a5e44d2b267a9417cb3f",
     "cc85400d9e096c6ed34b05403a1b1cc63a7843b0d929769b9828172e18d16ab8"),
    ("PennPed00002",24428567,24872197,
     "f592a20cdb786a09d1ee2ba8fcfed7adb80fc9d9ff40069f75400b7dcd94f55c",
     "a976a26d47c52a5066eba1dc38f5d48de4ed92e5c0b11e18f5ee92c3f856cf38"),
]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def fetch(url, offline, bounds=None):
    if offline:
        raise FileNotFoundError(f"missing cached source for {url}")
    headers = {} if bounds is None else {"Range":f"bytes={bounds[0]}-{bounds[1]}"}
    with urlopen(Request(url,headers=headers),timeout=90) as response:
        if bounds is None:
            return response.read(2_000_000)
        start, last = bounds
        if response.status!=206 or response.headers.get("Content-Range")!=f"bytes {start}-{last}/53723336":
            raise ValueError("Penn-Fudan server did not return the requested archive range")
        return response.read(last-start+2)


def unzip_member(raw, name):
    """Read just one fixed, deflated member. Never extract paths to disk."""
    magic,_,flags,method,_,_,crc,size,length,n,k = struct.unpack_from("<4s5H3I2H",raw)
    filename = f"PennFudanPed/PNGImages/{name}.png".encode()
    if (magic!=b"PK\x03\x04" or flags or method!=8 or raw[30:30+n]!=filename or
            30+n+k+size!=len(raw) or length>1_000_000):
        raise ValueError(f"{name} unexpected ZIP header")
    inflate = zlib.decompressobj(-15)
    data = inflate.decompress(raw[30+n+k:],length+1)
    if not inflate.eof or len(data)!=length or zlib.crc32(data)!=crc:
        raise ValueError(f"{name} corrupt ZIP member")
    return data


def kws_wire(logical):
    # SAME padding (4,5,1,1) leaves odd borders (0,1,1,1). The remaining
    # padding pairs stay in hardware. Input zero point is 83.
    x = np.frombuffer(logical,np.int8).reshape(49,10)
    padded = np.pad(x,((0,1),(1,1)),constant_values=83)
    return padded.reshape(25,2,6,2).transpose(0,2,1,3).tobytes()


def vww_tensors(raw, expected_224):
    # Reproduce the 224 letterbox exactly, including centered gray padding.
    with Image.open(io.BytesIO(raw)) as png:
        im = png.convert("RGB")
    ratio = 224/max(im.size)
    w,h = (round(size*ratio) for size in im.size)
    canvas = Image.new("RGB",(224,224),(114,114,114))
    canvas.paste(im.resize((w,h),Image.Resampling.BILINEAR),((224-w)//2,(224-h)//2))
    data = np.zeros((224,224,4),dtype=np.int8)
    data[:,:,:3] = np.asarray(canvas,dtype=np.int16)-128
    if sha(data.tobytes())!=expected_224:
        raise ValueError("224x224 RGBx does not match TinyNPU")
    s = ((2*np.arange(96)+1)*224)//192
    tensor = data[s[:,None],s[None,:],:]
    return tensor[:,:,:3].tobytes(),tensor.tobytes()


def prepare(output=DEFAULT, peer_root=None, offline=False):
    cache = output / "sources"
    cache.mkdir(exist_ok=True,parents=True)
    csv_file = cache / "npu_p7_board.csv"
    if peer_root:
        board = (peer_root / BOARD).read_bytes()
    elif csv_file.exists():
        board = csv_file.read_bytes()
    else:
        board = fetch(f"https://raw.githubusercontent.com/lc-may/tiny_npu/{PEER}/{BOARD}",offline)
    if sha(board)!=BOARD_SHA:
        raise ValueError("TinyNPU P7 board report hash mismatch")
    csv_file.write_bytes(board)
    rows = list(csv.DictReader(board.decode().splitlines()))
    records = []
    def record(model,index,case,logical,wire,source):
        trials = [r for r in rows if r["case"]==case and r["suite"]=="p7_"+model]
        crc = f"{zlib.crc32(wire):08X}"
        expected = 3 if model=="kws" else 2
        if (sorted(int(r["trial"]) for r in trials)!=list(range(1,expected+1)) or
                any(r["result"]!="PASS" or int(r["input_bytes"])!=len(wire)
                    or r["input_crc32"]!=crc for r in trials)):
            raise ValueError(f"{case} missing trial or P7 input mismatch")
        filename = f"{model}-{index}.bin"
        (output / filename).write_bytes(logical)
        records.append(dict(file=filename,case=case,model=model,source=source,layout="NHWC INT8",
                            bytes=len(logical),sha256=sha(logical),p7_bytes=len(wire),
                            p7_sha256=sha(wire),p7_crc32=crc,p7_trials=len(trials)))
    for i,(name,digest) in enumerate(KWS):
        url = f"{FEATURE_URL}/{name}.bin"
        path = cache / (name+".bin")
        data = path.read_bytes() if path.exists() else fetch(url,offline)
        if len(data)!=490 or hashlib.sha1(b"blob 490\0"+data).hexdigest()!=digest:
            raise ValueError(f"{name} KWS source blob mismatch")
        path.write_bytes(data)
        record("kws",i,name+"__p7",data,kws_wire(data),dict(url=url,git_blob=digest))
    for i,(name,first,last,digest,rgbx) in enumerate(VWW):
        path = cache / (name+".png")
        raw = path.read_bytes() if path.exists() else unzip_member(fetch(PHOTOS,offline,(first,last)),name)
        if sha(raw)!=digest:
            raise ValueError(f"{name} PNG source hash mismatch")
        path.write_bytes(raw)
        logical,wire = vww_tensors(raw,rgbx)
        record("vww",i,f"vww__{name}__p7",logical,wire,
               dict(url=PHOTOS,member=name+".png",png_sha256=digest,rgbx224_sha256=rgbx))
    result = dict(peer_revision=PEER,board_csv_sha256=BOARD_SHA,inputs=records,
                  scope="P7 short board screen, no accuracy claim")
    (output / "manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEFAULT)
    parser.add_argument("--peer-root",type=Path,help="local TinyNPU checkout with the pinned board CSV")
    parser.add_argument("--offline",action="store_true")
    args=parser.parse_args()
    for row in prepare(args.output,args.peer_root,args.offline)["inputs"]:
        print(row["file"],row["case"],row["p7_crc32"],row["p7_trials"],"trials verified")
