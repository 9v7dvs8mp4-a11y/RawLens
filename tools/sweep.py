import os
import subprocess
import sys
from pathlib import Path

tools = Path(__file__).resolve().parent
for phase in range(4):
    subprocess.run([sys.executable, tools/'chart2.py', str(phase)], check=True)
    for mode in ['11','13','14','dx']:
        env = dict(os.environ, RAWLENS_GPU='directcompute' if mode=='dx' else 'auto')
        q = '11' if mode=='dx' else mode
        run = subprocess.check_output(['../quality.exe', q, 'chart'+mode+'-', 'chart.dng'], env=env)
        if (b'dx1' if mode=='dx' else b'cuda1') not in run:
            raise RuntimeError(f'Unexpected backend for {mode}: {run}')
    data = subprocess.check_output(['./score.exe'], text=True)
    Path(f'result{phase}.txt').write_text(data)
    print(phase, [v.split()[-1] for v in data.splitlines()[-7::2]])
