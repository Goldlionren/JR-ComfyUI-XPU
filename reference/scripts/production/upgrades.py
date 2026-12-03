"""Prepare immutable candidate images and validate them while the production GPU is drained."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import shutil
import tempfile
import uuid
import requests
from release_profile import BASE, LOCK, ROOT, STATE, call, fingerprint, runtime_revision, profile, read, write
import operations as ops
from nodes import resolve
from smoke import suite

REPO='https://github.com/Comfy-Org/ComfyUI.git'
IMAGE='intel/llm-scaler-omni'

def draft():return profile('candidate') if (STATE/'candidate.json').exists() else profile('active')

def check(kind):
    if kind=='image':
        r=requests.get('https://hub.docker.com/v2/repositories/intel/llm-scaler-omni/tags',params={'page_size':12},timeout=15)
        r.raise_for_status()
        return dict(pinned=profile('active')['upstream'],tags=[x['name'] for x in r.json()['results']])
    return dict(installed=profile('active')['comfy'],upstream_head=call('git','ls-remote',REPO,'HEAD',timeout=45).split()[0])

def registry_details(ref, *, metadata=False):
    token=requests.get('https://auth.docker.io/token',params={'service':'registry.docker.io','scope':'repository:'+IMAGE+':pull'},timeout=15)
    token.raise_for_status()
    headers={'Authorization':'Bearer '+token.json()['token'],'Accept':', '.join((
        'application/vnd.oci.image.index.v1+json','application/vnd.docker.distribution.manifest.list.v2+json',
        'application/vnd.oci.image.manifest.v1+json','application/vnd.docker.distribution.manifest.v2+json'))}
    endpoint='https://registry-1.docker.io/v2/'+IMAGE+'/manifests/'
    def get(name):
        response=requests.get(endpoint+name,headers=headers,timeout=20)
        response.raise_for_status()
        digest='sha256:'+hashlib.sha256(response.content).hexdigest()
        if response.headers.get('Docker-Content-Digest')!=digest or (name.startswith('sha256:') and name!=digest):
            raise ValueError('Registry manifest 校验失败')
        return digest,response.json()
    digest,manifest=get(ref)
    index=digest
    descriptors=manifest.get('manifests',[])
    if 'manifests' in manifest:
        child=next(it for it in manifest['manifests'] if it.get('platform',{}).get('os')=='linux' and it['platform'].get('architecture')=='amd64')
        digest,manifest=get(child['digest'])
    layers={layer['digest']:layer['size'] for layer in manifest['layers']}
    attestations=[it['digest'] for it in descriptors if
                  it.get('annotations',{}).get('vnd.docker.reference.type')=='attestation-manifest'
                  and it['annotations'].get('vnd.docker.reference.digest')==digest]
    result=dict(digest=digest,index=index,layers=layers,attestations=attestations)
    # OCI digests bind the statement to the selected image. This alone authenticates no signer.
    if metadata:
        provenance=[]
        for attestation in attestations:
            _,att=get(attestation)
            for layer in att['layers']:
                kind=layer.get('annotations',{}).get('in-toto.io/predicate-type','')
                if not kind.startswith('https://slsa.dev/provenance/'):continue
                if layer['size']>4*1024**2:raise ValueError('Provenance 超过本地校验容量')
                blob=layer['digest']
                resp=requests.get(endpoint.replace('/manifests/','/blobs/')+blob,headers=headers,timeout=20)
                resp.raise_for_status()
                if len(resp.content)!=layer['size'] or 'sha256:'+hashlib.sha256(resp.content).hexdigest()!=blob:
                    raise ValueError('Provenance 内容摘要不符')
                stmt=resp.json()
                if stmt.get('predicateType')!=kind or not any(s.get('digest',{}).get('sha256')==digest[7:] for s in stmt.get('subject',[])):
                    raise ValueError('Provenance 未绑定当前平台镜像')
                provenance.append(dict(statement=blob,subject=digest,predicate=kind,
                                       builder=stmt['predicate'].get('builder'),status='CONTENT_AND_SUBJECT_VERIFIED'))
        result['provenance']=provenance
    if metadata:
        blob=manifest['config']['digest']
        response=requests.get(endpoint.replace('/manifests/','/blobs/')+blob,headers=headers,timeout=20)
        response.raise_for_status()
        if 'sha256:'+hashlib.sha256(response.content).hexdigest()!=blob:raise ValueError('OCI config hash mismatch')
        cfg=response.json()
        result.update(labels=cfg.get('config',{}).get('Labels') or {},created=cfg.get('created'))
    return result


def registry_manifest(ref):
    data=registry_details(ref)
    return data['digest'],data['layers']


def pull(tag):
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9._-]{0,100}',tag) or tag=='latest':raise ValueError('指定确切 Intel Omni 发布标签')
    v=draft()
    if IMAGE+':'+tag==LOCK['tag']:
        digest=LOCK['manifest']
    else:
        target,layers=registry_manifest(tag)
        digest=IMAGE+'@'+target
        if subprocess.run(['docker','image','inspect',digest],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=15).returncode:
            _,existing=registry_manifest(profile('active')['upstream'].split('@')[1])
            delta_bytes=sum(size for layer,size in layers.items() if layer not in existing)
            docker_dir=Path(call('docker','info','--format','{{.DockerRootDir}}'))
            if shutil.disk_usage(docker_dir).free < 3*delta_bytes+2*1024**3:
                raise ValueError(f'Docker 数据盘空间不足。新压缩层 {delta_bytes} 字节，需预留下载、解包及运行空间')
            call('docker','pull','--platform','linux/amd64',digest,timeout=1800)
    labels=json.loads(call('docker','image','inspect',digest,'--format','{{json .Config.Labels}}'))
    if labels.get('com.intel.omni.image-flavor')!='comfyui' or not labels.get('com.intel.omni.comfyui.revision'):raise ValueError('需要 Intel ComfyUI 构建标签')
    v.update(image=digest,upstream=digest,comfy=labels['com.intel.omni.comfyui.revision'])
    resolve(v);write(STATE/'candidate.json',v)
    return v

def build_core(upstream, build, commit):
    # The running Docker engine already has the base unpacked. A second BuildKit
    # snapshot of the entire Omni image can exhaust the NUC system partition.
    base=json.loads(call('docker','image','inspect',upstream))[0]
    root=call('docker','info','--format','{{.DockerRootDir}}')
    disk=Path(root)
    if not os.access(disk,os.X_OK):disk=disk.parent
    wheel_bytes=sum(p.stat().st_size for p in (build/'wheels').glob('*.whl'))
    if shutil.disk_usage(disk).free < 2*1024**3 + 5*wheel_bytes:
        raise ValueError('Docker 数据盘缺少写入应用差异和 wheel 的维护空间')
    recipe=build/'apply.sh'
    recipe.write_text('set -eu\ncd /llm/ComfyUI\ngit apply --check /jr-build/core.patch\ngit apply /jr-build/core.patch\npython -m pip install --no-cache-dir --no-index --no-deps --find-links=/jr-build/wheels --require-hashes -r /jr-build/wheels.lock\npython -m pip check\n')
    name='jr-comfyui-core-'+uuid.uuid4().hex
    label='org.jr.core-build='+name
    try:
        cid=call('docker','create','--name',name,'--label',label,'--network=none','--cap-drop=ALL','--security-opt=no-new-privileges',
                 '--memory=4g','--cpus=4','-v',f'{build}:/jr-build:ro',upstream,'/bin/sh','/jr-build/apply.sh')
        call('docker','start','-a',cid,timeout=900)
        if call('docker','inspect','-f','{{.State.ExitCode}}',cid)!='0':raise ValueError('候选构建失败 '+str(build))
        change=['--change','LABEL org.jr.comfy-commit='+commit]
        if base['Config'].get('Cmd'):change+=['--change','CMD '+json.dumps(base['Config']['Cmd'])]
        return call('docker','commit',*change,cid,timeout=600)
    finally:
        owned=call('docker','ps','-aq','--no-trunc','--filter','label='+label).split()
        for cid in owned:
            if call('docker','inspect','-f','{{.Name}}',cid)!='/'+name:raise ValueError('构建容器归属异常')
            call('docker','rm','-f',cid)


def core(ref):
    if not re.fullmatch(r'[a-zA-Z0-9][\w.-]{0,79}',ref):raise ValueError('需要 ComfyUI 提交或发布标签')
    v=draft()
    labels=json.loads(call('docker','image','inspect',v['upstream'],'--format','{{json .Config.Labels}}'))
    origin=labels['com.intel.omni.comfyui.revision']
    if ref==origin or ref=='v'+labels['com.intel.omni.comfyui.version']:
        v.update(image=v['upstream'],comfy=origin)
    else:
        with tempfile.TemporaryDirectory(dir=STATE) as tmp:
            repo=Path(tmp)/'git';repo.mkdir()
            call('git','-C',repo,'init','-q')
            for rev in (origin,ref):call('git','-C',repo,'fetch','--depth=1',REPO,rev,timeout=240)
            dest=call('git','-C',repo,'rev-parse','FETCH_HEAD^{commit}')
            build=STATE/'core-builds'/fingerprint([v['upstream'],dest])
            build.mkdir(parents=True,exist_ok=True)
            with (build/'core.patch').open('wb') as out:
                subprocess.run(['git','-C',repo,'diff','--binary',origin,dest],stdout=out,check=True,timeout=60)
            changed=call('git','-C',repo,'diff','--name-only',origin,dest).splitlines()
            write(build/'change-review.json',dict(source=REPO,base=origin,target=dest,changed=changed))
            requirements=call('git','-C',repo,'show',dest+':requirements.txt')
            lines=[line.split('#',1)[0].strip() for line in requirements.splitlines()]
            (build/'requirements.txt').write_text('\n'.join(filter(None,lines))+'\n')
            (build/'wheels').mkdir(exist_ok=True)
            call('docker','run','--rm','--label','org.jr.project=JR-ComfyUI-XPU-maintenance','--cpus=4','--memory=4g','--cap-drop=ALL','--security-opt=no-new-privileges','--read-only','--tmpfs','/tmp',
                 '--user',f'{os.getuid()}:{os.getgid()}','-e','HOME=/tmp','-v',f'{build}:/work:rw',
                 '-v',f'{ROOT}/scripts/production/dependencies.py:/check.py:ro',
                 v['upstream'],'python','/check.py','--application',timeout=1100)
            v.update(image=build_core(v['upstream'],build,dest),comfy=dest)
    resolve(v);write(STATE/'candidate.json',v)
    return v

def test():
    v=profile('candidate')
    revision=runtime_revision()
    if ops.active(ops.TEST):raise ValueError('已有候选服务')
    was=ops.active()
    run='test-'+uuid.uuid4().hex
    out=STATE/'tests'/run
    marker=STATE/'tested.json'
    marker.unlink(missing_ok=True)
    if was:ops.stop()
    try:
        call('systemd-run','--user','--collect','--unit='+ops.TEST,'--property=Type=notify','--property=TimeoutStartSec=240',
             '--property=RuntimeMaxSec=2400','--property=TimeoutStopSec=360','--working-directory='+str(ROOT),
             '/usr/bin/python3','-u','scripts/production/server.py','candidate',timeout=260)
        d,p,r=ops.owned('candidate')
        info=requests.get(r['url']+'/object_info',timeout=15).json()
        modules={n.get('python_module','') for n in info.values()}
        for name,item in v['nodes'].items():
            if item['enabled'] and 'custom_nodes.'+name not in modules:raise ValueError('未检测到节点注册 '+name)
        result=suite(r['url'],out)
        if v.get('yue2_native_xpu'):
            from upstream_yue2 import regression
            write(out/'yue2.json', regression(r['url'], v, d))
        with tempfile.TemporaryFile(mode='w+') as logs:
            subprocess.run(['docker','logs',d['Id']],check=True,stdout=logs,stderr=logs,timeout=40)
            logs.seek(0)
            sample=next((line.strip() for line in logs if all(x in line for x in ('primitive,exec,gpu,matmul','src:s8','wei:s8','dst:bf16'))),None)
        if not sample:raise ValueError('缺少原生 s8 GEMM 调用证据')
        base=read(ROOT/'benchmarks/production/v1-release/results.json')['rows']
        ratios={k:round(vv['seconds']/base[k]['seconds'],3) for k,vv in result['rows'].items() if k in ('krea-0.8','creative','moss','qwen-image-2.1','anima','minimax-h3-image')}
        # A verbose diagnostic can distort timing. Flag large changes for evaluation before promotion.
        if revision!=runtime_revision():raise ValueError('验收期间工程实现发生变更')
        passed=all(n<=1.5 for n in ratios.values())
        proof=dict(profile=fingerprint(v),source=call('git','rev-parse','HEAD'),runtime_revision=runtime_revision(),ratios=ratios,passed=passed,run=run,native_matmul=sample)
        write(out/'gate.json',proof)
        if not passed:raise ValueError('出现超过 50% 的耗时变化，请核查 '+str(out))
        write(marker,proof)
        return proof
    finally:
        try:
            if ops.active(ops.TEST):ops.ctl('stop',ops.TEST,timeout=400)
        finally:
            if was:ops.start()

def promote():
    v=profile('candidate')
    gate=read(STATE/'tested.json')
    if not gate['passed'] or gate['profile']!=fingerprint(v) or gate['runtime_revision']!=runtime_revision():
        raise ValueError('该候选缺少匹配的验收记录')
    if v==profile('active'):
        (STATE/'candidate.json').unlink()
        return '验收通过；批准的配置已在运行。'
    ops.backup()
    result=ops.switch(v)
    (STATE/'candidate.json').unlink()
    return result
