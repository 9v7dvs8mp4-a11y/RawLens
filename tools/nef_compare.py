"""Windows only. Compare two versions of the sensor-plane probe."""
import argparse
import mmap
import subprocess
import uuid

parser = argparse.ArgumentParser()
parser.add_argument("reference")
parser.add_argument("candidate")
parser.add_argument("photos", nargs="+")
args = parser.parse_args()
tag = "Local\\RawLens-" + uuid.uuid4().hex
with mmap.mmap(-1, 134217728, tagname=tag) as mapping:
    for photo in args.photos:
        ref = subprocess.check_output([args.reference, "6", photo, "write", tag])
        for threads in ("2", "6", "16"):
            size = subprocess.check_output([args.candidate, threads, photo, "read", tag])
            if ref != size:
                raise ValueError(f"Sensor size changed for {photo}")
            print(photo, threads, int(size), "identical")
