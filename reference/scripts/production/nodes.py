"""Persist node sources and dependency wheels, stage changes in the candidate slot."""
import ast
from pathlib import Path
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
from packaging.requirements import Requirement
from release_profile import ROOT, STATE, LOCK, call, node_dir, profile, read, write
from stage import digest_tree, stage


EDITIONS={
    'ComfyUI-KJNodes':'https://github.com/kijai/ComfyUI-KJNodes',
    'ComfyUI_UltimateSDUpscale':'https://github.com/ssitu/ComfyUI_UltimateSDUpscale',
}
USDU_SUB='repositories/ultimate_sd_upscale'
USDU_URL='https://github.com/Coyote-A/ultimate-upscale-for-automatic1111'

def reserved():
    names=set(LOCK['custom_nodes']) | set(read(ROOT/'manifests/workflow-compat-lock.json')['plugins'])
    names.update(p.name for p in (ROOT/'custom_nodes').iterdir())
    return {n.casefold() for n in names}

def scan(directory, allow_usdu=False):
    requirements=[]
    excluded={'.git'}
    for p in directory.rglob('*'):
        relative=p.relative_to(directory)
        if excluded.intersection(relative.parts):continue
        if allow_usdu and relative.as_posix()=='.gitmodules':continue
        if p.is_symlink() or p.name in ('install.py','setup.py','prestartup_script.py','.gitmodules') or p.suffix in ('.so','.cu','.cuh','.pyd','.dll','.pth'):
            raise ValueError('需要单独审核安装钩子、符号链接或原生扩展 '+str(relative))
        if p.name=='requirements.txt':
            requirements.extend(x.split('#')[0].strip() for x in p.read_text().splitlines())
        if p.name=='pyproject.toml':
            doc=tomllib.loads(p.read_text())
            requirements.extend(doc.get('project',{}).get('dependencies',[]))
            if doc.get('project',{}).get('dynamic') or any(k in doc.get('build-system',{}).get('build-backend','') for k in ('maturin','meson','scikit_build')):
                raise ValueError('需要人工审核动态依赖或原生构建')
        if p.suffix=='.py':
            s=p.read_text(errors='replace')
            for expr in ast.walk(ast.parse(s,filename=str(relative))):
                if isinstance(expr,(ast.Import,ast.ImportFrom)):
                    code=ast.unparse(expr)
                    if re.search(r'\b(cupy|flash_attn|cpp_extension)\b',code):
                        raise ValueError('需要人工审核 CUDA 或编译依赖 '+str(relative))
                if isinstance(expr,ast.Call):
                    name=ast.unparse(expr.func).split('.')[-1]
                    args=ast.unparse(expr).lower()
                    if (name=='pip_install' or
                        name in ('run','call','Popen','check_call','check_output','system') and 'pip' in args and 'install' in args or
                        name in ('rmtree','copytree') and 'custom_nodes' in args):
                        raise ValueError('需要人工审核安装行为或跨节点写入 '+str(relative))
    for line in filter(None,requirements):
        req=Requirement(line)
        if req.url or re.search(r'cuda|nvidia|flash-attn|cupy',req.name,re.I):
            raise ValueError('外部 URL 或 CUDA 依赖 '+line)
    return sorted(set(filter(None,requirements)))


def fetch(url,ref=None,edition=False):
    m=re.fullmatch(r'https://github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?/?',url)
    if not m or m[2] in ('.','..') or m[2].startswith('.'):raise ValueError('需要公开的 HTTPS GitHub 仓库地址')
    name=m[2]
    if name.casefold() in reserved() and not (edition and EDITIONS.get(name)==url):raise ValueError('生产核心节点受保护 '+name)
    store=STATE/'sources'
    store.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=store) as temp:
        path=Path(temp)/'node'
        call('git','-c','core.hooksPath=/dev/null','clone','--depth=1','--',url,str(path),timeout=120)
        if ref:
            if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,99}',ref):raise ValueError('节点 ref 无效')
            call('git','-C',path,'fetch','--depth=1','origin',ref,timeout=120)
            call('git','-c','core.hooksPath=/dev/null','-C',path,'checkout','--detach','FETCH_HEAD')
        commit=call('git','-C',path,'rev-parse','HEAD')
        sub=edition and name=='ComfyUI_UltimateSDUpscale' and (path/'.gitmodules').exists()
        if sub:
            values=call('git','-C',path,'config','--file','.gitmodules','--list').splitlines()
            base='submodule.'+USDU_SUB
            if set(values)!={base+'.path='+USDU_SUB,base+'.url='+USDU_URL}:
                raise ValueError('USDU 子模块来源发生变化，需单独审核')
            call('git','-C',path,'-c','protocol.allow=never','-c','protocol.https.allow=always','submodule','update','--init','--depth=1','--',USDU_SUB,timeout=180)
        deps=scan(path,sub)
        if not (path/'__init__.py').is_file():raise ValueError('仓库根目录缺少 ComfyUI 节点入口')
        if not (store/commit).exists():path.rename(store/commit)
    return name,dict(url=url,commit=commit,enabled=True,requirements=deps)


def resolve(value):
    reqs=sorted({req for i in value['nodes'].values() if i['enabled'] for req in i['requirements']})
    if not reqs:
        value['wheels']=None
        return
    store=STATE/'sites';store.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=STATE) as temp:
        tmp=Path(temp)
        (tmp/'requirements.txt').write_text('\n'.join(reqs)+'\n')
        (tmp/'site').mkdir()
        call('docker','run','--rm','--label','org.jr.project=JR-ComfyUI-XPU-maintenance','--cpus=4','--memory=4g','--cap-drop=ALL','--security-opt=no-new-privileges','--read-only',
             '--tmpfs','/tmp','--user',f'{os.getuid()}:{os.getgid()}','-e','HOME=/tmp','-e','PYTHONPATH=/jr/site',
             '-v',f'{stage()}/site:/jr/site:ro','-v',f'{tmp}:/work:rw','-v',f'{ROOT}/scripts/production/dependencies.py:/check.py:ro',
             value['image'],'python','/check.py',timeout=1100)
        sha=digest_tree(tmp/'site')
        if not (store/sha).exists():shutil.copytree(tmp/'site',store/sha)
        archive=STATE/'wheelhouse'/sha
        archive.mkdir(parents=True,exist_ok=True)
        for file in ('requirements.txt','wheels.lock','plan.json'):shutil.copyfile(tmp/file,archive/file)
        if (tmp/'wheels').exists():shutil.copytree(tmp/'wheels',archive/'wheels',dirs_exist_ok=True)
        value['wheels']=sha

def manage(op,arg=None,ref=None):
    value=profile('candidate') if (STATE/'candidate.json').exists() else profile('active')
    if op=='list':
        return dict(builtin=LOCK['custom_nodes'],frozen=read(ROOT/'manifests/workflow-compat-lock.json')['plugins'],
                    active=profile('active')['nodes'],candidate=value['nodes'])
    if op=='install':
        name,item=fetch(arg,ref)
        if name in value['nodes']:raise ValueError('已安装，请用 update')
    else:
        name=arg
        if name not in value['nodes'] and op!='rollback' and not (op=='update' and name in EDITIONS):raise ValueError('不属于可管理的扩展节点 '+name)
    history=STATE/'node-history.json'
    old=read(history) if history.exists() else {}
    previous=value['nodes'].get(name)
    if op=='update':
        url=EDITIONS[name] if name in EDITIONS else previous['url']
        _,item=fetch(url,ref,edition=name in EDITIONS)
        item['enabled']=previous['enabled'] if previous else True
    if op in ('install','update'):value['nodes'][name]=item
    elif op in ('enable','disable'):
        value['nodes'][name]={**previous,'enabled':op=='enable'}
    elif op=='remove':del value['nodes'][name]
    elif op=='rollback':
        if name not in old:raise ValueError('缺少上个节点版本')
        if old[name] is None:value['nodes'].pop(name,None)
        else:value['nodes'][name]=old[name]
    else:raise ValueError(op)
    resolve(value)
    old[name]=previous;write(history,old);write(STATE/'candidate.json',value)
    return dict(candidate=name,operation=op,next='upgrade test')
