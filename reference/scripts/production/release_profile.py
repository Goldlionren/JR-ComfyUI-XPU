"""Content-addressed production and maintenance profiles."""
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / 'runtime/production'
STATE.mkdir(parents=True, exist_ok=True)
LOCK = json.loads((ROOT/'manifests/runtime-lock.json').read_text())
BASE = dict(image=LOCK['manifest'], upstream=LOCK['manifest'], comfy=LOCK['comfyui_commit'], nodes={}, wheels=None)
URL = 'http://127.0.0.1:8191'


def call(*args, timeout=30):
    return subprocess.check_output(args, text=True, timeout=timeout).strip()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def profile(slot):
    path = STATE/(slot+'.json')
    if path.exists():
        return read(path)
    if slot == 'active':
        return {**copy.deepcopy(BASE),'residency':read(ROOT/'configs/production/worker-resources.json')['default_residency']}
    raise ValueError('缺少配置 '+slot)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def node_dir(item):
    if not re.fullmatch(r'[0-9a-f]{40}',item['commit']):
        raise ValueError('节点版本无效')
    return STATE/'sources'/item['commit']


def mounts(value, binds, env):
    if value.get('yue2_decode_graph') is True and value.get('yue2_native_xpu') is not True:
        raise ValueError('YuE2 decode graph requires the pinned YuE2 adapter')
    if value.get('yue2_native_xpu') is True:
        env['JR_YUE2_NATIVE_XPU'] = '1'
        if value.get('yue2_decode_graph') is True:
            env['JR_YUE2_XPU_DECODE_GRAPH'] = '1'
    for name in value.get('builtin_enabled', []):
        if name not in LOCK['custom_nodes']:
            raise ValueError('Unknown builtin node: ' + name)
        if name in value['nodes']:
            raise ValueError('Duplicate builtin node: ' + name)
        if name not in env['JR_COMPAT_NODES'].split(','):
            env['JR_COMPAT_NODES'] += ',' + name
    for name,item in value['nodes'].items():
        if not item['enabled']:
            continue
        location=node_dir(item)
        if not re.fullmatch('[A-Za-z0-9_.-]+',name) or call('git','-C',location,'rev-parse','HEAD')!=item['commit'] or call('git','-C',location,'status','--porcelain','--ignored'):
            raise ValueError('节点文件变更 '+name)
        dest='/llm/ComfyUI/custom_nodes/'+name
        for original,mount in list(binds.items()):
            if mount[0]==dest:
                if name not in ('ComfyUI-KJNodes','ComfyUI_UltimateSDUpscale'):
                    raise ValueError('节点与核心目录冲突 '+name)
                del binds[original]
        binds[location]=(dest,'ro')
        if name not in env['JR_COMPAT_NODES'].split(','):
            env['JR_COMPAT_NODES']+=','+name
    if value['wheels']:
        from stage import digest_tree
        site=STATE/'sites'/value['wheels']
        if digest_tree(site)!=value['wheels']:
            raise ValueError('节点依赖校验失败')
        binds[site]=('/jr/node-site','ro')
        env['PYTHONPATH']+=':/jr/node-site'


def runtime_revision():
    paths=[]
    for group in ('scripts/production','scripts/compat','scripts/phase3b','custom_nodes','configs','workflows'):
        paths.extend(p for p in (ROOT/group).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc')
    paths.extend(ROOT/name for name in ('scripts/serve.py','scripts/phase4/service.py','manifests/runtime-lock.json','manifests/workflow-compat-lock.json','manifests/int8-convrot-assets.json','manifests/phase3b/moss-workgroup.json','manifests/phase3b/moss-size-gates.json'))
    return fingerprint({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)})
