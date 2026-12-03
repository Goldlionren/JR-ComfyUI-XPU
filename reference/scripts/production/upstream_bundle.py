"""Immutable per-candidate extension snapshot, separate from independent upgrades."""

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import subprocess
import uuid

from release_profile import ROOT, STATE, call, fingerprint, mounts, read, write
from stage import stage, digest_tree

STORE = STATE / "upstream"
REPORTS = ROOT / "reports/upstream"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def location(cid):
    if not re.fullmatch(r"omni-[a-z0-9.-]+-[a-f0-9]{12}", cid):
        raise ValueError("无效 Candidate ID")
    return STORE / "bundles" / cid


def user_root(p):
    return (
        STATE / "upstream/users" / p["extension_id"]
        if p.get("extension_id")
        else ROOT / "runtime/compat-user"
    )


def settings_hash(value):
    directory = user_root(value)
    inputs = {
        str(p.relative_to(directory)): sha(p)
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in (".json", ".yaml", ".yml", ".toml", ".ini")
    }
    return fingerprint(inputs)


def copy_user(source, target):
    # Comfy may use SQLite. Snapshot live databases via its read transaction.
    import sqlite3

    import time

    # Keep references inside the candidate's own user tree. Never follow a user link into a model store.
    links = {}
    for path in source.rglob("*"):
        if not path.is_symlink():
            continue
        resolved = path.resolve()
        if resolved.is_relative_to(source.resolve()):
            links[path.relative_to(source)] = os.path.relpath(
                target / resolved.relative_to(source.resolve()), (target / path.relative_to(source)).parent
            )
            continue
        for host, container in (
            (Path("/data/ComfyUI/models"), Path("/models/host")),
            (Path("/data/ComfyUI/input"), Path("/data/input")),
        ):
            if resolved.is_relative_to(container):
                links[path.relative_to(source)] = str(resolved)
                break
            if resolved.is_relative_to(host):
                links[path.relative_to(source)] = str(container / resolved.relative_to(host))
                break
        else:
            raise ValueError(f"用户配置链接 {path} 指向候选隔离目录以外的 {resolved}")
    shutil.copytree(source, target, symlinks=True, ignore=shutil.ignore_patterns("*-wal", "*-shm"))
    for rel, dest in links.items():
        copy = target / rel
        copy.unlink()
        copy.symlink_to(dest)
    for db in source.rglob("*.db"):
        if db.is_symlink():
            continue
        deadline = time.monotonic() + 60

        def progress(status, remaining, total):
            if time.monotonic() > deadline:
                raise TimeoutError(f"复制用户数据库超时 {db}")

        with (
            sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=8) as src,
            sqlite3.connect(target / db.relative_to(source), timeout=8) as dst,
        ):
            src.backup(dst, pages=256, progress=progress, sleep=0.05)


def cpu(image, args, volumes, *, log, timeout=600):
    name = "jr-upstream-" + uuid.uuid4().hex
    label = "org.jr.upstream-build=" + name
    cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--label",
        label,
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--memory=6g",
        "--cpus=4",
        "--tmpfs",
        "/tmp",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "HOME=/tmp",
    ]
    for src, dst, mode in volumes:
        cmd += ["-v", f"{src}:{dst}:{mode}"]
    try:
        with log.open("w") as out:
            subprocess.run(
                cmd + [image, *args], stdout=out, stderr=subprocess.STDOUT, check=True, timeout=timeout
            )
    except subprocess.CalledProcessError as exc:
        raise ValueError("候选 CPU 构建失败 " + str(log) + " " + log.read_text()[-1200:]) from exc
    finally:
        for cid in call("docker", "ps", "-aq", "--no-trunc", "--filter", "label=" + label).split():
            if call("docker", "inspect", "-f", "{{.Name}}", cid) == "/" + name:
                call("docker", "rm", "-f", cid)


def compile_kernel(root, image):
    binary = root / "native"
    binary.mkdir(exist_ok=True)
    cpu(
        image,
        ["python", "/build_situ.py"],
        [
            (root / "source/scripts/phase3b/build_situ.py", "/build_situ.py", "ro"),
            (binary, "/jr/runtime", "rw"),
        ],
        log=root / "compile.log",
    )
    kernel = read(binary / "build.json")
    if sha(binary / kernel["so"]) != kernel["sha256"]:
        raise ValueError("原生扩展哈希不符")
    return kernel


def describe(value):
    layer = stage()
    active_nodes = value["nodes"]
    env = {"PYTHONPATH": "", "JR_COMPAT_NODES": ""}
    mounts(value, {}, env)
    legacy = read(ROOT / "manifests/production/v1.json")
    return dict(
        frozen_tree=layer.name,
        frozen=read(ROOT / "manifests/workflow-compat-lock.json"),
        provenance=legacy["node_provenance"],
        official=legacy["official_enabled"],
        project=legacy["project_nodes"],
        user_nodes=active_nodes,
        user_wheels=value["wheels"],
    )


def build(root, info, active):
    base = "intel/llm-scaler-omni@" + info["digest"]
    if (
        active["image"] != active["upstream"]
        and active["comfy"] != info["labels"]["com.intel.omni.comfyui.revision"]
    ):
        raise ValueError("生产含独立 ComfyUI 覆盖，需审核与新镜像的源码差异")
    if call(
        "git",
        "status",
        "--porcelain",
        "--untracked-files=no",
        "--",
        "scripts",
        "configs",
        "workflows",
        "custom_nodes",
        "manifests/workflow-compat-lock.json",
    ) or call(
        "git", "ls-files", "--others", "--exclude-standard", "--", "configs", "custom_nodes", "workflows",
        "scripts/production", "scripts/compat", "scripts/phase3b", "scripts/phase4", "scripts/yue2",
        ":(glob)scripts/*",
    ):
        raise ValueError("迁移实现存在未提交修改，请先固化工程提交")
    revision = call("git", "rev-parse", "HEAD")
    source = root / "source"
    if revision != read(root / "plan.json")["revision"]:
        raise ValueError("项目提交在 pull 和 build 之间发生变化，请重新选择候选")
    archive = root / "snapshot.tar"
    paths = [
        "scripts",
        "configs",
        "workflows",
        "custom_nodes",
        "manifests/phase3b/moss-size-gates.json",
        "manifests/phase3b/moss-workgroup.json",
        "manifests/workflow-compat-lock.json",
        "manifests/int8-convrot-assets.json",
    ]
    call("git", "archive", "--format=tar", "-o", archive, revision, "--", *paths, timeout=90)
    with tarfile.open(archive) as tree:
        tree.extractall(source, filter="data")
    archive.unlink()
    try:
        kernel = compile_kernel(root, base)
    except Exception as exc:
        write(root / "extensions.json", dict(moss_situ_512="COMPATIBILITY_BLOCKED", reason=str(exc)))
        raise
    nodes = describe(active)
    layer = stage()
    # Reuse locked wheels. Verify all active requirements inside the new interpreter.
    volumes = [(layer / "site", "/jr/compat-site", "ro"), (root, "/jr/bundle", "ro")]
    if active["wheels"]:
        volumes.append((STATE / "sites" / active["wheels"], "/jr/node-site", "ro"))
    reqs = sorted({q for n in active["nodes"].values() if n["enabled"] for q in n["requirements"]})
    write(root / "requirements.json", reqs)
    cpu(
        base,
        ["python", "/jr/bundle/source/scripts/production/upstream_packages.py"],
        volumes,
        log=root / "packages.log",
    )
    packages = json.loads((root / "packages.log").read_text().splitlines()[-1])
    write(root / "packages.json", packages)
    write(root / "nodes.json", nodes)
    extensions = dict(
        moss_situ_512="REBUILT",
        model_dispatch="APPLIED",
        qwen_shared_qkv="APPLIED",
        krea_float_residual="APPLIED",
        rgthree_windows_paths="ADAPTED",
        anima_stable="APPLIED",
        h3_dynamic="APPLIED",
        gpu_lease="APPLIED",
        historical_experiments="NOT_APPLICABLE",
    )
    if active.get("yue2_native_xpu") is True:
        extensions["yue2_native_xpu"] = "BUNDLED_ABI_AND_WORKFLOW_CHECK_REQUIRED"
        if active.get("yue2_decode_graph") is True:
            extensions["yue2_decode_graph"] = "TORCH_GRAPH_ABI_AND_EXECUTED_REPLAY_REQUIRED"
    write(root / "extensions.json", extensions)
    candidate = {
        **copy.deepcopy(active),
        "omni_tag": info["selected"],
        "residency": "dynamic",
        "extension_id": root.name,
        "upstream": base,
        "image": base,
        "comfy": info["labels"]["com.intel.omni.comfyui.revision"],
    }
    candidate.pop("extension_seal", None)
    manifest = dict(
        candidate=root.name,
        profile=candidate,
        baseline=active,
        jr_commit=revision,
        image_id=call("docker", "image", "inspect", "-f", "{{.Id}}", base),
        source_tree=digest_tree(source),
        kernel=kernel,
        config_tree=digest_tree(source / "configs"),
        files={
            n: sha(root / n)
            for n in (
                "plan.json",
                "extensions.json",
                "nodes.json",
                "packages.json",
                "requirements.json",
                "native/build.json",
            )
        },
    )
    write(root / "manifest.json", manifest)
    return manifest


def verify(cid, seal):
    root = location(cid)
    manifest = read(root / "manifest.json")
    if fingerprint(manifest) != seal or manifest["candidate"] != cid:
        raise ValueError("候选封存凭据不匹配")
    if (
        digest_tree(root / "source") != manifest["source_tree"]
        or sha(root / "native/jr_moss_wg512.so") != manifest["kernel"]["sha256"]
    ):
        raise ValueError("候选扩展内容变化")
    if any(sha(root / n) != v for n, v in manifest["files"].items()):
        raise ValueError("候选清单变化")
    if describe(manifest["profile"]) != read(root / "nodes.json"):
        raise ValueError("节点迁移清单变化")
    if (
        call("docker", "image", "inspect", "-f", "{{.Id}}", manifest["profile"]["image"])
        != manifest["image_id"]
    ):
        raise ValueError("镜像内容变化")
    return manifest
