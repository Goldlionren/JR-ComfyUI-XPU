"""Verify a private backup or restore into a NEW, empty replacement location."""
import argparse
import hashlib
import shutil
from pathlib import Path
from release_profile import call,read

def restore(source, target=None):
    source=source.resolve(strict=True)
    manifest=read(source/'backup.json')
    for name,expected in manifest['sha256'].items():
        p=(source/name).resolve(strict=True)
        if not p.is_relative_to(source):raise ValueError('越界备份条目')
        with p.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=expected:raise ValueError('校验失败 '+name)
    if target is not None:
        if target.exists():raise ValueError('恢复目录必须尚未存在')
        call('git','clone','--no-checkout',source/'project.bundle',target,timeout=180)
        call('git','-C',target,'checkout','--detach',manifest['commit'])
        shutil.copytree(source/'runtime',target/'runtime',symlinks=True,dirs_exist_ok=True)
    return manifest['commit']
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('backup',type=Path)
    p.add_argument('--into',type=Path)
    a=p.parse_args()
    print(restore(a.backup,a.into))
