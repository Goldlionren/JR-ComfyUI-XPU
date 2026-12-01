"""Run inside the candidate image, as an unprivileged user, without GPU."""
import importlib.metadata as md
import json
from pathlib import Path
import subprocess
import sys
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name as normal

def pip(*args):
    result=subprocess.run([sys.executable,'-m','pip','--disable-pip-version-check',*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=500)
    if result.returncode:
        print(result.stdout[-4500:],file=sys.stderr)
        raise RuntimeError('依赖解析或安装失败，详见上方 pip 冲突信息')

def protected(name):
    return normal(name).startswith(('torch','intel','oneapi','onemkl','dpcpp','tcmlib','umf','triton','nvidia','cupy','cuda','omni','comfy-kitchen','comfy-aimdo','jr-'))

def main():
    root=Path('/work')
    application='--application' in sys.argv
    mutable={'comfyui-frontend-package','comfyui-workflow-templates','comfyui-embedded-docs'} if application else set()
    installed={normal(d.metadata['Name']):d.version for d in md.distributions() if d.metadata.get('Name')}
    if application:
        mutable.update(name for name in installed if name.startswith('comfyui-workflow-templates-'))
    reqs=(root/'requirements.txt').read_text().splitlines()
    for line in reqs:
        req=Requirement(line)
        if req.url or (protected(req.name) and (normal(req.name) not in installed or installed[normal(req.name)] not in req.specifier)):
            raise ValueError('核心依赖冲突或直接 URL '+line)
    (root/'constraints.txt').write_text('\n'.join(f'{name}=={v}' for name,v in installed.items() if name not in mutable)+'\n')
    pip('install','--only-binary=:all:','--dry-run','--report','/work/plan.json','-c','/work/constraints.txt','-r','/work/requirements.txt')
    pins=[]
    for pkg in json.loads((root/'plan.json').read_text())['install']:
        name=normal(pkg['metadata']['name'])
        if protected(name) or (name in installed and name not in mutable):raise ValueError('会覆盖核心或既有依赖 '+name)
        sha=pkg['download_info']['archive_info']['hashes']['sha256']
        pins.append(f"{name}=={pkg['metadata']['version']} --hash=sha256:{sha}")
    (root/'wheels.lock').write_text('\n'.join(pins)+'\n')
    if pins:
        pip('download','--only-binary=:all:','--no-deps','--require-hashes','-r','/work/wheels.lock','-d','/work/wheels')
        if application:return
        pip('install','--no-deps','--no-index','--no-compile','--find-links=/work/wheels','--require-hashes','--target=/work/site','-r','/work/wheels.lock')
        for p in (root/'site').iterdir():
            if p.suffix=='.pth' or p.name in ('sitecustomize.py','usercustomize.py') or any((Path(base)/p.name).exists() for base in sys.path if base and p.name not in ('bin','share','__pycache__')):
                raise ValueError('依赖会覆盖已有 Python 路径 '+p.name)
if __name__=='__main__':main()
