"""Run the NVSHMEM-style FIFO audit serially on two otherwise idle GH200s."""
import argparse
import csv
from pathlib import Path
import subprocess

p=argparse.ArgumentParser()
p.add_argument('--output',type=Path,default=Path('03-fifo-audit.csv'))
p.add_argument('--hosts',nargs='+',default=['gh200_0','gh200_1'])
a=p.parse_args()
a.output.parent.mkdir(parents=True,exist_ok=True)
with a.output.open('w') as f:
    w=csv.writer(f)
    w.writerow(['host','consumer','warps','iterations_per_warp','consumer_delay_ms',
                'consumed_commands','issued_bytes','credited_bytes','gpu_ms','wall_ms',
                'consumer_ms','mops','validation','repetition'])
    for host in a.hosts:
        cases=[(m,64,65536,0) for m in ['light','fenced','decode']]
        cases += [('light',64,65536,200),('light',64,131072,0),('decode',64,131072,0)]
        for mode,warps,iterations,delay in cases:
            for rep in range(4):
                r=subprocess.run(['ssh',host,f'timeout 45s /tmp/distml-ibgda/nvshmem-fifo-audit {mode} {warps} {iterations} {delay}'],capture_output=True,text=True,timeout=55)
                if r.returncode or 'verified' not in r.stdout:
                    raise RuntimeError(r.stdout+r.stderr)
                if rep:
                    row=next(csv.reader([r.stdout.strip()]))
                    w.writerow([host,*row,rep]);f.flush()
                    print(host,r.stdout.strip(),flush=True)
