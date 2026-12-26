"""Paired RawLens regression. Only read RAWs. Use isolated settings and temporary pixel references."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile

def run():
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path, help="previous build directory")
    p.add_argument("candidate", type=Path, help="new build directory")
    p.add_argument("photos", type=Path, nargs="+")
    p.add_argument("--texture", action="store_true", help="also require CUDA shared texture readback")
    p.add_argument("--stage", action="store_true", help="require CUDA background upload after a warm-up frame")
    p.add_argument("--flip", type=Path, help="first photo in a separate test folder of copies")
    args = p.parse_args()
    photos = [str(photo.resolve(strict=True)) for photo in args.photos]
    roots = [args.baseline.resolve(), args.candidate.resolve()]
    env = dict(os.environ, RAWLENS_TEST_COPIES="1")
    for key in ("TEST_CRX","NO_SHARP","ALT_CURVE","RAWLENS_TEST_SEEK","RAWLENS_CHECK_TEXTURE","RAWLENS_CHECK_STAGE","RAWLENS_NO_STAGE"):
        env.pop(key, None)
    if args.stage:
        env["RAWLENS_CHECK_STAGE"]="1"
    if args.texture or args.stage:
        env["RAWLENS_CHECK_TEXTURE"] = "1"
    with tempfile.TemporaryDirectory(prefix="rawlens-") as td:
        tmp = Path(td)
        def invoke(v, tool, *params):
            binary = tmp / (str(v)+tool+".exe")
            if not binary.exists():
                shutil.copyfile(roots[v]/(tool+".exe"), binary)
            (tmp/"rawlens.ini").write_bytes(b"[decode]\nversion=2\ndemosaicQuality=11\n")
            (tmp/"rawlens_tags.tsv").write_bytes(b"")
            return subprocess.check_output([binary,*params], cwd=tmp, env=env, timeout=900)
        audits = []
        for version in range(2):
            rows = invoke(version, "unpack_audit", *photos).splitlines()
            if len(rows)!=len(photos) or any(b" e=0 " not in r or b" bayer=1 " not in r for r in rows):
                raise RuntimeError("Expected a Bayer plane for every input")
            audits.append([r.rsplit(b" ",1)[0] for r in rows])
        if audits[0]!=audits[1]:
            raise RuntimeError("Bayer audit mismatch")
        # Batches limit temporary disk space on high-resolution test sets.
        for start in range(0,len(photos),6):
            batch = photos[start:start+6]
            if args.stage: batch.insert(0,batch[0])
            for v, mode in enumerate(("save","check")):
                invoke(v,"compare","11",mode,"ref",*batch)
            for i in range(len(batch)):
                (tmp/f"ref{i}.bin").unlink()
        result = dict(bayer_matches=len(photos), pixel_matches=len(photos), texture=args.texture or args.stage, staged=args.stage)
        if args.flip:
            first = str(args.flip.resolve(strict=True))
            rows = [[],[]]
            for v in (0,1,1,0):
                data=invoke(v,"flip_test",first).decode("ascii").splitlines()
                rows[v].extend(csv.DictReader(data))
            if not rows[0] or len(rows[0])!=len(rows[1]):
                raise RuntimeError("Unequal flip samples")
            for v,label in enumerate(("baseline","candidate")):
                t=sorted(float(r["ms"]) for r in rows[v])
                result[label] = dict(n=len(t), mean=statistics.mean(t), median=statistics.median(t),
                    p95=t[math.ceil(.95*len(t))-1], p99=t[math.ceil(.99*len(t))-1],
                    fps=1000/statistics.mean(t),shared=sum(int(r["shared"]) for r in rows[v]))
            env["RAWLENS_TEST_SEEK"]="1"
            seek=invoke(1,"flip_test",first)
            result["seek_ms"]=[float(x) for x in re.findall(rb"settled=([\d.]+)",seek)]
            if len(result["seek_ms"])!=8:
                raise RuntimeError("Seek test unavailable")
        print(json.dumps(result,indent=2))

if __name__ == "__main__":
    run()
