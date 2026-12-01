"""One persistent host inode and ownership-checked Docker lifecycle for B60 experiments."""
import contextlib
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import requests

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / 'runtime/phase3b'
LABEL = 'org.jr.project=JR-ComfyUI-XPU-Phase3B'
GPU_LOCK = ROOT / 'runtime/benchmark.lock'


class Busy(RuntimeError):
    pass


class Interrupted(Exception):
    pass


def interrupt(signum, frame):
    raise Interrupted(signal.Signals(signum).name)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


@contextlib.contextmanager
def exclusive(path, *, managed_service=False):
    # Never unlink, truncate or replace a lock file, even after a crash.
    with path.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Busy(f'Busy: {path}; work remains queued') from exc
        if not os.path.samestat(os.fstat(handle.fileno()), path.stat()):
            raise RuntimeError(f'Lock inode changed: {path}')
        if path == ROOT/'runtime/phase3b-scheduler.lock' and not managed_service:
            # A campaign must not enter between stopping 8191 and starting the next lease holder.
            with (ROOT/'runtime/upstream-handoff.lock').open('a') as reservation:
                try:
                    fcntl.flock(reservation, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise Busy('B60 reserved for the upstream maintenance window') from exc
                yield handle
        else:
            yield handle


def require_lease():
    try:
        fd = int(os.environ['JR_GPU_LEASE_FD'])
        if not os.path.samestat(os.fstat(fd), GPU_LOCK.stat()):
            raise ValueError('wrong inode')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (KeyError, OSError, ValueError) as exc:
        raise RuntimeError('Use scripts/phase3b/campaign.py for GPU tests') from exc


def docker(*args, timeout=20):
    p = subprocess.run(['docker', *args], capture_output=True, text=True, timeout=timeout)
    if p.returncode:
        raise RuntimeError(f'Docker {args[0]} exit {p.returncode}: {p.stderr.strip()[:1200]}')
    return p.stdout.strip()


def workers():
    return docker('ps', '-aq', '--no-trunc', '--filter', 'label='+LABEL).split()


def identity(cid):
    desc = json.loads(docker('inspect', cid))[0]
    labels = desc['Config']['Labels']
    if desc['Id'] != cid or labels.get('org.jr.project') != LABEL.split('=', 1)[1]:
        raise RuntimeError('Worker ownership mismatch')
    run = labels.get('org.jr.run_id')
    private = next((Path(m['Source']).resolve() for m in desc['Mounts'] if m['Destination'] == '/jr/runtime'), None)
    if not run or private != PRIVATE / run or private.parent != PRIVATE or desc['Name'] != '/'+worker_name(run):
        raise RuntimeError(f'Unrecognized worker {cid}; manual ownership check required')
    return desc, private


def worker_name(run):
    return 'jr-comfyui-xpu-p3b-'+run.lower()


def journal(run, event, **fields):
    path = ROOT / 'benchmarks/phase3b' / run / 'lifecycle.jsonl'
    with path.open('a') as log:
        log.write(json.dumps(dict(at=now(), pid=os.getpid(), event=event, **fields))+'\n')
        log.flush()
        os.fsync(log.fileno())


def preserve_history(private, history):
    from PIL import Image, ImageStat
    from lab import OUTPUT, RUNS, save
    save(private/'orphan-history.json',history)
    for pid,row in history.items():
        if not row.get('status',{}).get('completed'):continue
        graph=row['prompt'][2]
        if '9' not in graph:continue
        prefix=Path(graph['9']['inputs'].get('filename_prefix',''))
        if prefix.parent!=Path('JR-ComfyUI-XPU/phase3b')/private.name:continue
        label=prefix.name
        receipt=RUNS/private.name/(label+'.json')
        if receipt.exists():continue
        images=row['outputs'].get('9',{}).get('images',[])
        checks=row['outputs'].get('90',{}).get('evidence',[])
        if len(images)!=1 or not checks or not all(v.get('finite') for v in checks):continue
        entry=images[0]
        path=(OUTPUT.parent/entry['subfolder']/entry['filename']).resolve()
        if entry['type']!='output' or path.parent!=OUTPUT/'phase3b'/private.name or not path.is_file():continue
        dims=graph['4' if graph['4']['class_type']=='MiniMaxH3ImageConditioning' else '6']['inputs']
        with Image.open(path) as image:
            if image.size!=(dims['width'],dims['height']):continue
            stats=ImageStat.Stat(image.convert('RGB'))
            avg=sum(stats.mean)/3
            std=(sum(v+(m-avg)**2 for v,m in zip(stats.var,stats.mean))/3)**.5
        if std<1:continue
        save(receipt,dict(prompt_id=pid,label=label,submitted_graph=graph,validation=checks,
                          image=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rgb_std=std,
                          seed=graph['7']['inputs']['seed'],source='Recovered API history; client timing unavailable'))


def remove(cid, run, *, orphan=False, interrupted=False):
    desc, private = identity(cid)
    if private.name != run:
        raise RuntimeError('Worker run label mismatch')
    if (orphan or interrupted) and desc['State']['Running']:
        published=desc['NetworkSettings']['Ports'].get('8188/tcp')
        if not published and orphan:
            raise Busy(f'Owned diagnostic {run} still running; defer recovery')
        if published:
            url='http://127.0.0.1:'+published[0]['HostPort']
            try:
                # A signalled client can leave a still-finishing image in the API.
                # Bound the grace period; never cancel a live orphan during startup recovery.
                deadline=time.monotonic()+65
                while True:
                    q=requests.get(url+'/queue',timeout=4);q.raise_for_status()
                    if not any(q.json()[k] for k in ('queue_running','queue_pending')):break
                    if orphan:raise Busy(f'Owned orphan still processing {run}; defer recovery')
                    if time.monotonic()>=deadline:break
                    time.sleep(.5)
                hist=requests.get(url+'/history',timeout=8);hist.raise_for_status()
                preserve_history(private,hist.json())
            except requests.RequestException as exc:
                if orphan:raise
                journal(run,'history_unavailable',detail=str(exc))
    if desc['State']['Running']:
        docker('stop', '--timeout', '5', cid, timeout=20)
    with (private/'service.log').open('wb') as log:
        subprocess.run(['docker', 'logs', cid], stdout=log, stderr=subprocess.STDOUT, timeout=25, check=True)
    docker('rm', cid)
    if cid in workers() or docker('ps','-aq','--no-trunc','--filter','id='+cid):
        raise RuntimeError(f'Worker removal unconfirmed {cid}')
    journal(run,'removed',container=cid,orphan=orphan)


def recover():
    for cid in workers():
        _, private = identity(cid)
        remove(cid, private.name, orphan=True)


@contextlib.contextmanager
def lifecycle(out, args):
    require_lease()
    finished=False
    try:
        cid = docker('create', *args, timeout=80)
        journal(out.name,'created',container=cid,name=worker_name(out.name),inode=GPU_LOCK.stat().st_ino)
        docker('start', cid, timeout=80)
        yield cid
        finished=True
    finally:
        # Lookup by daemon label even if the docker client timed out before returning an ID.
        for cid in docker('ps','-aq','--no-trunc','--filter','label='+LABEL,
                          '--filter','label=org.jr.run_id='+out.name).split():
            remove(cid,out.name,interrupted=not finished)
