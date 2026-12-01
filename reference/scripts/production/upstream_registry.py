"""Discovery from Intel's published documentation, Hub and the OCI platform manifest."""

from pathlib import Path
import re
import shutil
import subprocess
import requests
from packaging.version import Version
from release_profile import ROOT, STATE, LOCK, profile, call, read
from upgrades import IMAGE, registry_details

HUB = "https://hub.docker.com/v2/repositories/intel/llm-scaler-omni/tags"
SOURCE = "https://raw.githubusercontent.com/intel/llm-scaler/main"
NA = "NOT_AVAILABLE"


def kind(tag):
    if "nightly" in tag.lower():
        return "nightly"
    match = re.fullmatch(r"(\d+\.\d+\.\d+)(?:[-.]?(b|beta|rc)(\d+))?", tag, re.I)
    if not match:
        return "alias" if tag == "latest" else "development"
    return {"b": "beta", "beta": "beta", "rc": "rc", None: "stable"}[match[2].lower() if match[2] else None]


def classify(current, old_digest, latest, digest, current_digest):
    if old_digest != current_digest:
        return "UPSTREAM_REPACKED"
    if Version(latest) > Version(current):
        return "UPDATE_AVAILABLE"
    return "UP_TO_DATE"


def text_at(path):
    r = requests.get(SOURCE + "/" + path, timeout=15)
    r.raise_for_status()
    return r.text


def release_delta(previous, current, same_digest):
    """Report upstream source changes independently of registry publication and repacks."""
    if same_digest:
        return {"status": "SAME_IMAGE", "changes": []}
    key = "org.opencontainers.image.revision"
    a, b = previous.get(key, ""), current.get(key, "")
    if not all(re.fullmatch(r"[0-9a-f]{40}", rev or "") for rev in (a, b)):
        return {"status": "SOURCE_REVISION_UNAVAILABLE", "changes": []}
    if a == b:
        return {"status": "IMAGE_CHANGED_WITH_SAME_SOURCE_REVISION", "changes": []}
    refs = a + "..." + b
    link = "https://github.com/intel/llm-scaler/compare/" + refs
    try:
        answer = requests.get(
            "https://api.github.com/repos/intel/llm-scaler/compare/" + refs,
            params={"per_page": 100},
            timeout=15,
        )
        answer.raise_for_status()
        detail = answer.json()
        items = [
            {"subject": item["commit"]["message"].splitlines()[0], "commit": item["sha"]}
            for item in detail["commits"]
        ]
        files = [f["filename"] for f in detail.get("files", []) if f["filename"].startswith("omni/")]
        return {
            "status": "PUBLISHED_COMPARE",
            "link": link,
            "changes": items,
            "omni_files": files,
            "total_commits": detail["total_commits"],
            "file_list_may_be_partial": len(detail.get("files", [])) >= 300,
        }
    except (requests.RequestException, ValueError, KeyError) as exc:
        return {"status": "NOT_AVAILABLE", "link": link, "changes": [], "reason": str(exc)}


def discover():
    p = profile("active")
    current = p.get("omni_tag") or LOCK["tag"].split(":")[-1]
    old = p["upstream"].split("@")[1]
    import json

    data = dict(production=current, production_digest=old, repository=IMAGE)
    data["production_labels"] = json.loads(
        call("docker", "image", "inspect", "-f", "{{json .Config.Labels}}", p["image"])
    )
    try:
        doc = text_at("omni/README.md")
        if IMAGE + ":" not in doc:
            raise ValueError("Intel 官方 README 未列出该镜像仓库")
        notes = text_at("Releases.md")
        tags = {}
        for page in range(1, 21):
            r = requests.get(HUB, params={"page_size": 100, "page": page}, timeout=15)
            r.raise_for_status()
            body = r.json()
            tags.update({i["name"]: i for i in body["results"]})
            if not body.get("next"):
                break
        else:
            raise ValueError("Hub 分页未完成")
        eligible = [t for t in tags if kind(t) in ("stable", "rc", "beta")]
        latest = max(eligible, key=Version)
        latest_data = registry_details(latest, metadata=True)
        current_data = latest_data if current == latest else registry_details(current, metadata=True)
        status = classify(current, old, latest, latest_data["digest"], current_data["digest"])
        selected = current if status == "UPSTREAM_REPACKED" else latest
        item = current_data if selected == current else latest_data
        labels = item["labels"]
        data["source_comparison"] = release_delta(data["production_labels"], labels, item["digest"] == old)
        lkey = "com.intel.omni."
        source_rev = labels.get("org.opencontainers.image.revision")
        data.update(
            status=status,
            latest=latest,
            latest_digest=latest_data["digest"],
            selected=selected,
            digest=item["digest"],
            index=item["index"],
            layers=item["layers"],
            compressed_bytes=sum(item["layers"].values()),
            published=tags[selected].get("tag_last_pushed") or tags[selected].get("last_updated"),
            classification={t: kind(t) for t in tags},
            labels=labels,
            components={
                k: labels.get(lkey + k, NA)
                for k in (
                    "comfyui.version",
                    "torch.version",
                    "comfy-kitchen.version",
                    "comfy-aimdo.version",
                    "xpu-target",
                )
            },
            omni_build=source_rev,
            native_kernel=labels.get(lkey + "omni-xpu-kernel.version", NA),
            notes="https://github.com/intel/llm-scaler/blob/main/Releases.md",
            release_notes=[
                line[:1000] for line in (doc + "\n" + notes).splitlines() if IMAGE + ":" + selected in line
            ][:5],
            source="https://github.com/intel/llm-scaler/tree/main/omni",
            attestations=item["attestations"],
            provenance=item.get("provenance", []),
            signature="NOT_VERIFIED",
            b60="BMG 标签，需 B60 实机认证" if labels.get(lkey + "xpu-target") == "bmg" else NA,
            limitations="Intel Hub 将镜像定位为演示用途；特定版本兼容性见认证报告",
        )
        if data["native_kernel"] == NA and IMAGE + "@" + item["digest"] == LOCK["manifest"]:
            packages = read(ROOT / "manifests/production/v1-python-native.json")["distributions"]
            data["native_kernel"] = packages.get("omni_xpu_kernel", NA)
            data["native_kernel_source"] = "V1 runtime lock, matching platform digest"
        if labels.get(lkey + "image-flavor") != "comfyui" or not labels.get(lkey + "comfyui.revision"):
            data.update(status="UPDATE_BLOCKED", reason="平台配置缺少 Intel ComfyUI 构建标识")
        if re.search(r"cosign verify|notation verify", doc, re.I):
            data.update(status="UPDATE_BLOCKED", reason="上游公布签名校验步骤，须先接入官方验证方法")
    except requests.RequestException as exc:
        data.update(status="UPSTREAM_UNAVAILABLE", reason=str(exc))
    except (ValueError, KeyError, StopIteration) as exc:
        data.update(status="UPDATE_BLOCKED", reason=str(exc))
    return data


def capacity(info, *, docker_free=None, data_free=None):
    base = IMAGE + "@" + info["digest"]
    local = (
        subprocess.run(
            ["docker", "image", "inspect", base],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        ).returncode
        == 0
    )
    old = {} if local else registry_details(info["production_digest"])["layers"]
    download = 0 if local else sum(n for k, n in info["layers"].items() if k not in old)
    root = Path(call("docker", "info", "--format", "{{.DockerRootDir}}"))
    docker_free = shutil.disk_usage(root).free if docker_free is None else docker_free
    data_free = shutil.disk_usage(STATE).free if data_free is None else data_free
    # Only new layers consume additional storage. Use measured local layer/asset footprints.
    layer = ROOT / "runtime/workflow-compat" / read(ROOT / "manifests/workflow-compat-lock.json")["sha256"]
    cache = int(call("du", "-sb", layer).split()[0])
    kernel = 128 * 1024**2
    retained_size = int(call("docker", "image", "inspect", "-f", "{{.Size}}", profile("active")["upstream"]))
    factor = max(2.0, 1.25 * retained_size / sum(old.values())) if old else 2.0
    unpack = int(download * factor)
    docker_need = download + unpack + 2 * 1024**3
    data_need = cache * 2 + kernel + 1024**3
    retained = [profile("active")["image"]]
    if (STATE / "previous.json").exists():
        retained.append(profile("previous")["image"])
    return dict(
        ok=docker_free >= docker_need and data_free >= data_need,
        docker_root=str(root),
        docker_free=docker_free,
        data_free=data_free,
        download=download,
        unpack_estimate=unpack,
        build_reserve=2 * 1024**3,
        python_cache_estimate=cache,
        native_cache_reserve=kernel,
        docker_required=docker_need,
        data_required=data_need,
        retained=retained,
        retained_additional_bytes=0,
        reviewable=[
            {"path": str(p), "bytes": int(call("du", "-sb", p).split()[0]), "filesystem": "project"}
            for p in (STATE / "tests").glob("test-*")
        ],
        docker_reviewable=call(
            "docker",
            "ps",
            "-a",
            "--filter",
            "status=exited",
            "--filter",
            "label=org.jr.project=JR-ComfyUI-XPU-Phase3B",
            "--format",
            "{{.ID}} {{.Names}}",
        ).splitlines(),
        local=local,
    )
