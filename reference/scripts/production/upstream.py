"""Manage Intel-only, digest-pinned candidates under the ordinary management lock."""

import contextlib
import datetime
import json
from pathlib import Path
import signal
import subprocess
import uuid

import requests
import lease
import operations as ops
from release_profile import ROOT, URL, call, fingerprint, profile, read, write, runtime_revision
from upstream_registry import discover, capacity
from upstream_bundle import STORE, REPORTS, build, location, sha, verify, copy_user, user_root, settings_hash
from upgrades import IMAGE
import upstream_cert

POINTER = STORE / "selected.json"
CHECK = STORE / "check.json"


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def selected(cid=None):
    identity = cid or read(POINTER)["id"]
    return location(identity)


def check():
    info = discover()
    info["checked"] = now()
    write(CHECK, info)
    return info


def start_plan(info, rehearse, force=False):
    if info["status"] not in ("UPDATE_AVAILABLE", "UPSTREAM_REPACKED", "UP_TO_DATE"):
        raise ValueError(info.get("reason", info["status"]))
    if info["status"] == "UP_TO_DATE" and not rehearse:
        return None
    active = profile("active")
    if POINTER.exists() and not force:
        existing = selected()
        plan = read(existing / "plan.json")
        if (
            plan["info"]["digest"] == info["digest"]
            and plan["baseline"] == active
            and plan["rehearsal"] == rehearse
            and plan["revision"] == call("git", "rev-parse", "HEAD")
        ):
            return existing
    cid = "omni-" + info["selected"] + "-" + uuid.uuid4().hex[:12]
    directory = location(cid)
    directory.mkdir(parents=True)
    write(
        directory / "plan.json",
        dict(
            id=cid, info=info, baseline=active, rehearsal=rehearse, revision=call("git", "rev-parse", "HEAD")
        ),
    )
    write(POINTER, {"id": cid})
    return directory


def fetch(root):
    plan = read(root / "plan.json")
    if plan["baseline"] != profile("active"):
        raise ValueError("生产配置自选择后已变化")
    estimate = capacity(plan["info"])
    write(root / "capacity.json", estimate)
    if not estimate["ok"]:
        raise ValueError(
            f"UPDATE_BLOCKED Docker 需要 {estimate.get('docker_required')} / 可用 {estimate.get('docker_free')} 字节；"
            f"项目盘需要 {estimate.get('data_required')} / 可用 {estimate.get('data_free')} 字节。详见 {root / 'capacity.json'}"
        )
    image = IMAGE + "@" + plan["info"]["digest"]
    if not estimate["local"]:
        call("docker", "pull", "--platform", "linux/amd64", image, timeout=1800)
    desc = json.loads(call("docker", "image", "inspect", image))[0]
    if image not in desc.get("RepoDigests", []) or desc["Architecture"] != "amd64" or desc["Os"] != "linux":
        raise ValueError("本地镜像仓库或平台 Digest 不符")
    write(root / "pulled.json", dict(image=image, id=desc["Id"]))
    return image


def assemble(root):
    if (root / "seal.json").exists():
        return verify(root.name, read(root / "seal.json")["sha256"])
    plan = read(root / "plan.json")
    if plan["baseline"] != profile("active"):
        raise ValueError("候选基线已变化")
    if read(root / "pulled.json")["image"] != IMAGE + "@" + plan["info"]["digest"]:
        raise ValueError("Pull 收据不符")
    if (root / "source").exists():
        raise ValueError("先前构建未完成，请使用 prepare --new 创建独立尝试")
    manifest = build(root, plan["info"], plan["baseline"])
    write(root / "seal.json", dict(sha256=fingerprint(manifest)))
    return manifest


def candidate(root):
    seal = read(root / "seal.json")["sha256"]
    return {**verify(root.name, seal)["profile"], "extension_seal": seal}


def others():
    ids = call("docker", "ps", "-q", "--no-trunc").split()
    if not ids:
        return {}
    return {
        d["Name"]: d["State"]["StartedAt"]
        for d in json.loads(call("docker", "inspect", *ids))
        if not d["Name"].startswith("/jr-comfyui-")
        and d["Config"]["Labels"].get("org.jr.project") != "JR-ComfyUI-XPU-maintenance"
    }


@contextlib.contextmanager
def protected_window():
    if not ops.active() or ops.active(ops.TEST):
        raise ValueError("需要健康的正式服务和空闲候选单元")
    ops.doctor()
    before = others()
    try:
        ops.stop()
        yield
    finally:
        try:
            stop_trial()
        finally:
            ops.start()
            ops.doctor()
            requests.get(URL + "/queue", timeout=5).raise_for_status()
            if before != others():
                raise RuntimeError("其他服务状态在认证窗口发生变化")


def stop_trial():
    if ops.ctl("show", ops.TEST, "-p", "LoadState", "--value") == "loaded":
        ops.ctl("stop", ops.TEST, timeout=410)


@contextlib.contextmanager
def trial(root, value):
    write(root / "session.json", value)
    try:
        call(
            "systemd-run",
            "--user",
            "--collect",
            "--unit=" + ops.TEST,
            "--property=Type=notify",
            "--property=TimeoutStartSec=240",
            "--property=RuntimeMaxSec=3600",
            "--property=TimeoutStopSec=360",
            "--working-directory=" + str(ROOT),
            "/usr/bin/python3",
            "-u",
            "scripts/production/server.py",
            "candidate",
            root.name,
            timeout=265,
        )
        d, p, r = ops.owned("candidate")
        locks = ops.snapshot()
        pid = int(ops.ctl("show", ops.TEST, "-p", "MainPID", "--value"))
        if (
            locks["lock_holders"] != [pid]
            or len(lease.workers()) != 1
            or r["profile"] != fingerprint(value)
            or d["Config"]["Image"] != value["image"]
            or [i["PathOnHost"] for i in d["HostConfig"]["Devices"]] != [ops.preflight()["render"]]
        ):
            raise ValueError("认证 Worker 身份或设备锁不符")
        try:
            yield d, p, r
        except Exception as exc:
            if isinstance(exc, InterruptedError):
                raise
            reason = container_failure(d, exc)
            if reason != str(exc):
                raise RuntimeError(reason) from exc
            raise
    finally:
        stop_trial()


def container_failure(desc, error):
    # The lease owner may remove a failed container before the observer sees the disconnect.
    # The bounded daemon event query still names this exact container and distinguishes a cgroup OOM.
    try:
        events = call(
            "docker",
            "events",
            "--since",
            desc["State"]["StartedAt"],
            "--until",
            now(),
            "--filter",
            "container=" + desc["Id"],
            "--filter",
            "event=oom",
            "--format",
            "{{.Action}}",
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return str(error)
    if "oom" in events.splitlines():
        return f"Docker cgroup OOM，容器内存上限 {desc['HostConfig']['Memory']} 字节；{error}"
    return str(error)


def summarize(root, status, **extra):
    report = REPORTS / root.name
    report.mkdir(parents=True, exist_ok=True)
    plan = read(root / "plan.json")
    record = dict(
        id=root.name,
        status=status,
        time=now(),
        tag=plan["info"]["selected"],
        image=plan["info"]["digest"],
        production=plan["baseline"],
        rehearsal=plan["rehearsal"],
        source_notes=plan["info"]["notes"],
        release_notes=plan["info"]["release_notes"],
        signature=plan["info"]["signature"],
        upstream_changes=plan["info"].get("source_comparison", {}),
        **extra,
    )
    if (root / "manifest.json").exists():
        m = read(root / "manifest.json")
        record.update(
            candidate=m["profile"],
            seal=fingerprint(m),
            jr_commit=m["jr_commit"],
            kernel=m["kernel"]["sha256"],
            extensions=read(root / "extensions.json"),
            node_manifest=str(root / "nodes.json"),
            package_manifest=str(root / "packages.json"),
        )
    write(report / "report.json", record)
    render(root, record)
    return record


def render(root, record):
    report = REPORTS / root.name
    plan = read(root / "plan.json")
    status = record["status"]
    lines = [
        "# Intel Omni 候选认证",
        "",
        f"候选 `{root.name}` · {status}",
        "",
        "| 项目 | 当前生产 | 候选 |",
        "|---|---|---|",
        f"| 镜像 | {plan['baseline']['image']} | {record['image']} |",
        f"| Intel Omni | {plan['info']['production']} | {record['tag']} |",
    ]
    for field, key in [
        ("ComfyUI", "comfyui.version"),
        ("PyTorch", "torch.version"),
        ("Kitchen", "comfy-kitchen.version"),
        ("AIMDO", "comfy-aimdo.version"),
    ]:
        labels = plan["info"].get(
            "production_labels",
            plan["info"]["labels"] if plan["baseline"]["upstream"] == IMAGE + "@" + record["image"] else {},
        )
        lines.append(
            f"| {field} | {labels.get('com.intel.omni.' + key, 'NOT_AVAILABLE')} | {plan['info']['components'][key]} |"
        )
    changes = record.get("upstream_changes", {})
    if changes.get("changes"):
        lines.extend(["", "## 上游发行改动", ""])
        for change in changes["changes"]:
            lines.append("- " + change["subject"] + " (`" + change["commit"][:12] + "`)")
        lines.append(f"完整改动见 [Intel 提交比较]({changes['link']})。")
    if "extensions" in record:
        nodes = read(root / "nodes.json")
        packages = read(root / "packages.json")
        lines.extend(
            [
                f"| JR 源码 | {plan['revision'][:12]} | {record['jr_commit'][:12]} |",
                f"| Native Kernel | 当前正式库 | {packages.get('omni_xpu_kernel', 'NOT_AVAILABLE')}，SiTU {record['kernel']} |",
                f"| Custom Nodes | {nodes['frozen_tree']} | 同一锁定树，另含 {len(nodes['user_nodes'])} 个登记节点 |",
            ]
        )
        lines.extend(
            ["", "| JR 功能 | 迁移状态 |", "|---|---|"]
            + [f"| {k} | {v} |" for k, v in record["extensions"].items()]
        )
    if record.get("yue2"):
        lines.extend(["", "| YuE2 Worker | ABC tok/s | Music tok/s | ABC / Music 图回放 | 实际音频秒 |",
                      "|---|---:|---:|---:|---:|"])
        for role, music in record["yue2"].items():
            rates = music["tokens_per_second"]
            phases = music["phases"]
            lines.append(f"| {role} | {rates['abc']:.2f} | {rates['semantic']:.2f} | "
                         f"{phases['abc'].get('graph_replays', 0)} / {phases['semantic'].get('graph_replays', 0)} "
                         f"| {music['audio_seconds']:.2f} |")
    if "comparisons" in record:
        lines.extend(
            [
                "",
                "| 工作负载 | 对照秒 | 候选秒 | 耗时比 | 候选采样秒 | 候选显存峰值 GiB¹ |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for k, v in record["comparisons"].items():
            lines.append(
                f"| {k} | {v['base']} | {v['candidate']} | {v['ratio']} | {v['sampling']:.2f} | {v['peak'] / 2**30:.2f} |"
            )
        lines.append(
            "\n¹ PyTorch XPU 进程到该任务结束的累计分配峰值。每项一次配对，单次超过 10% 供人工复核。"
        )
    if record.get("comparisons"):
        attempt = Path(record["attempt"])
        data = read(attempt / "candidate/results.json")
        baseline = read(attempt / "baseline/results.json")
        forward = read(attempt / "candidate/person-forward.json")
        lines.extend(
            [
                "",
                "| 实机任务 | 原生 s8 GEMM（生产 / 候选） | 候选模型专用调用 | 已执行采样步数 |",
                "|---|---:|---|---:|",
            ]
        )
        for label in ("krea-0.8", "moss", "qwen-image-2.1", "minimax-h3-image", "anima"):
            left = baseline["rows"][label]
            right = data["rows"][label]
            dispatch = ", ".join(f"{k}={v}" for k, v in right["dispatch"].items() if v) or "通用 ConvRot"
            lines.append(
                f"| {label} | {left['native_gemm']} / {right['native_gemm']} | {dispatch} | {right['sampler_steps']} |"
            )
        out = read(attempt / "candidate-worker.json")["outputs"]
        lines.extend(
            [
                "",
                f"候选人物 LoRA 在 {len(forward['actual_layer_calls'])} 层实际运行。三层与浮点参考的逐层误差见 person-forward.json。",
                f"强度 0 与 0.8 的 RGB 平均绝对差为 {data['paired_rgb_mae']:.3f}。负责人可在以下目录核对人物身份和 Creative Upscale 原图。",
                "",
                f"`{out}`",
                "",
                "同一镜像重建的上游功能差异为零。"
                if record["rehearsal"] and plan["baseline"]["upstream"] == IMAGE + "@" + record["image"]
                else "上游发布说明保存在 plan.json 中；功能替代只以本次认证通过的路径为准。",
            ]
        )
    if record.get("review"):
        lines.extend(["", "超过单对 10% 复核阈值的工作负载：" + ", ".join(record["review"]) + "。"])
    lines.extend(
        [
            "",
            record.get(
                "reason",
                "五模型、人物 Forward、节点和生成图片证据见对应运行目录。人物身份须由负责人目视确认。",
            ),
            "",
            f"上游发行记录及已知边界见 [Intel Releases]({record['source_notes']})。签名状态 {record['signature']}。",
            "",
            "生产提升须另行批准。当前版本演练仅用于认证。",
        ]
    )
    (report / "CERTIFICATION_REPORT_CN.md").write_text("\n".join(lines) + "\n")
    return record


def certify(root, drill=False):
    value = candidate(root)
    plan = read(root / "plan.json")
    if profile("active") != plan["baseline"]:
        raise ValueError("认证基线变化")
    if drill and not plan["rehearsal"]:
        raise ValueError("请选择显式演练候选进行故障注入")
    existing = root / "certified.json"
    if drill and existing.exists():
        raise ValueError("候选已经认证，故障注入请使用独立演练候选")
    if existing.exists():
        return certified(root)
    attempt = root / ("cert-" + uuid.uuid4().hex[:12])
    attempt.mkdir()
    records = {}
    checked_settings = settings_hash(plan["baseline"])
    tested_tools = runtime_revision()
    try:
        with protected_window():
            # Run both from a process-cold, isolated copy with identical instrumentation.
            for role, configuration in [("candidate", value), ("baseline", plan["baseline"])]:
                with trial(root, configuration) as (d, p, r):
                    if drill:
                        raise RuntimeError("主动注入认证故障，用于验证恢复")
                    info = requests.get(r["url"] + "/object_info", timeout=15).json()
                    modules = {n.get("python_module") for n in info.values()}
                    for name, it in configuration["nodes"].items():
                        if it["enabled"] and "custom_nodes." + name not in modules:
                            raise ValueError("节点注册失败 " + name)
                    if role == "candidate":
                        # Independent stock and FP64 reference on the freshly compiled binary.
                        call(
                            "docker",
                            "exec",
                            "-e",
                            "JR_PHASE3B=1",
                            "-e",
                            "JR_DISPATCHED_PROBE=1",
                            d["Id"],
                            "python",
                            "/jr/scripts/phase3b/moss_sizes.py",
                            timeout=180,
                        )
                        write(attempt / "numeric.json", read(p / "size-gates.json"))
                    if d["HostConfig"]["Memory"] != 0 or d["HostConfig"]["MemorySwap"] not in (0, -1):
                        raise ValueError("配对认证要求两组均继承宿主机可用内存及交换空间")
                    records[role] = upstream_cert.run(r["url"], attempt / role, d, p)
                    if configuration.get("yue2_native_xpu") is True:
                        from upstream_yue2 import regression
                        music = regression(r["url"], configuration, d)
                        write(attempt / role / "yue2.json", music)
                        records[role]["yue2"] = music
                    write(
                        attempt / (role + "-worker.json"),
                        dict(
                            run=p.name,
                            profile=r["profile"],
                            image=d["Config"]["Image"],
                            memory=d["HostConfig"]["Memory"],
                            memory_swap=d["HostConfig"]["MemorySwap"],
                            health=json.loads(call("docker", "inspect", d["Id"]))[0]["State"]["Health"][
                                "Status"
                            ],
                            outputs=str(
                                ROOT.parent.parent / "ComfyUI/output/JR-ComfyUI-XPU/upstream" / p.name
                            ),
                        ),
                    )
        if tested_tools != runtime_revision():
            raise ValueError("认证期间维护代码变化，请核对后重新验收")
        settings = settings_hash(plan["baseline"])
        if settings != checked_settings:
            raise ValueError("认证期间用户设置或工作流发生变化")
        comparisons = {}
        for label, row in records["candidate"]["rows"].items():
            if "sampler_seconds" not in row:
                continue
            base = records["baseline"]["rows"][label]
            if row["graph_sha256"] != base["graph_sha256"]:
                raise ValueError("配对工作流不同 " + label)
            comparisons[label] = dict(
                base=base["seconds"],
                candidate=row["seconds"],
                ratio=round(row["seconds"] / base["seconds"], 3),
                sampling=row["sampler_seconds"],
                peak=row["peak_allocated"],
            )
        review = [k for k, v in comparisons.items() if v["ratio"] > 1.1]
        if value.get("yue2_native_xpu") is True:
            from upstream_yue2 import compare
            if "yue2" in records["baseline"]:
                review.extend(compare(records["baseline"]["yue2"], records["candidate"]["yue2"]))
            else:
                review.append("yue2-initial-enablement-without-paired-upgrade-baseline")
        result = summarize(
            root,
            "OWNER_REVIEW_REQUIRED" if review else "CERTIFICATION_PASSED",
            comparisons=comparisons,
            yue2={role: record["yue2"] for role, record in records.items() if "yue2" in record},
            review=review,
            attempt=str(attempt),
            production_restored=True,
        )
        write(
            existing,
            dict(
                report=fingerprint(result),
                seal=value["extension_seal"],
                evidence=evidence_hash(attempt),
                tools=tested_tools,
                settings=settings,
            ),
        )
        return result
    except BaseException as exc:
        try:
            restored = ops.active() and ops.doctor()["health"] == "healthy"
        except Exception:
            restored = False
        result = summarize(
            root, "CERTIFICATION_FAILED", reason=str(exc), attempt=str(attempt), production_restored=restored
        )
        if drill:
            write(root / "failure-drill.json", result)
        raise


def evidence_hash(attempt):
    files = {str(f.relative_to(attempt)): sha(f) for f in sorted(attempt.rglob("*.json"))}
    # Re-read each saved image before promotion. Comfy's output names are relative to the worker mount.
    for role in ("candidate", "baseline"):
        worker = read(attempt / (role + "-worker.json"))
        output = Path(worker["outputs"]).resolve(strict=True)
        music = attempt / role / "yue2.json"
        if music.exists():
            data = read(music)
            audio = (output / data["file"]).resolve(strict=True)
            if not audio.is_relative_to(output) or sha(audio) != data["sha256"]:
                raise ValueError("YuE2 认证音频和回执不符")
        for row in read(attempt / role / "results.json")["rows"].values():
            item = row["output"]
            path = (output / item["subfolder"] / item["filename"]).resolve(strict=True)
            if not path.is_relative_to(output) or sha(path) != row["sha256"]:
                raise ValueError("认证图像与回执不符 " + str(path))
    return fingerprint(files)


def certified(root):
    value = candidate(root)
    gate = read(root / "certified.json")
    r = read(REPORTS / root.name / "report.json")
    if (
        gate["seal"] != value["extension_seal"]
        or gate["report"] != fingerprint(r)
        or gate["evidence"] != evidence_hash(Path(r["attempt"]))
        or r["status"] not in ("OWNER_REVIEW_REQUIRED", "CERTIFICATION_PASSED")
    ):
        raise ValueError("候选或认证证据发生变化")
    return r


def post_switch():
    from phase_validate import verify_image

    ops.doctor()
    return verify_image(URL)


def promote(root):
    r = certified(root)
    old = profile("active")
    if r["rehearsal"] or old != r["production"]:
        raise ValueError("演练或过期候选不可提升")
    value = candidate(root)
    commit = r["jr_commit"]
    tag = "jr-comfyui-xpu-b60-int8-" + root.name
    if call("git", "tag", "--list", tag):
        raise ValueError("发布标签已存在")
    if runtime_revision() != read(root / "certified.json")["tools"]:
        raise ValueError("认证后维护实现发生变化")
    if settings_hash(old) != read(root / "certified.json")["settings"]:
        raise ValueError("用户工作流或设置自认证后改变，请创建新候选以复验")
    backup = ops.backup()
    previous_path = ops.STATE / "previous.json"
    old_previous = read(previous_path) if previous_path.is_file() else None
    ops.stop()
    try:
        if settings_hash(old) != read(root / "certified.json")["settings"]:
            raise ValueError("排空期间用户设置发生变化")
        dest = user_root(value)
        if dest.exists():
            raise ValueError("目标用户目录已存在，保留原数据")
        dest.parent.mkdir(parents=True, exist_ok=True)
        copy_user(user_root(old), dest)
        ops.switch(value)
        proof = post_switch()
        if value.get("yue2_native_xpu"):
            from upstream_yue2 import regression
            audio = regression(URL, value, ops.owned()[0])
            write(root / "production-yue2.json", audio)
        transaction = dict(
            candidate=root.name, tag=tag, previous=old, approved=value, backup=backup, image=proof
        )
        write(root / "release.json", transaction)
        call("git", "tag", "-a", tag, commit, "-F", root / "release.json")
        write(STORE / "rollback.json", transaction)
    except BaseException:
        if profile("active") != old:
            ops.switch(old)
        else:
            ops.start()
        if old_previous is not None:
            write(previous_path, old_previous)
        else:
            previous_path.unlink(missing_ok=True)
        raise
    return transaction


def rollback():
    txn = read(STORE / "rollback.json")
    if profile("active") != txn["approved"]:
        raise ValueError("当前版本与回退凭据不符")
    ops.switch(txn["previous"])
    return dict(address=URL, restored=ops.doctor()["profile"])


def execute(args):
    op = args.op
    if op == "check":
        return check()
    if op == "status":
        data = dict(
            check=read(CHECK) if CHECK.exists() else None, selected=None, production=profile("active")
        )
        if POINTER.exists():
            root = selected()
            data["selected"] = root.name
            data["receipts"] = [
                name
                for name in ("pulled", "seal", "failure-drill", "certified", "release")
                if (root / (name + ".json")).is_file()
            ]
            data["report"] = str(REPORTS / root.name / "CERTIFICATION_REPORT_CN.md")
        return data
    if op == "rollback":
        return rollback()
    if op in ("prepare", "pull"):
        info = check()
        root = start_plan(info, args.rehearse, getattr(args, "new", False))
        if not root:
            return dict(status="UP_TO_DATE", selected=None, production=info["production"])
    else:
        root = selected(args.id)
    if op == "report":
        return read(REPORTS / root.name / "report.json")
    if op == "certify" and getattr(args, "complete_evidence", False):
        from upstream_followup import collect

        return collect(root)
    if op == "upgrade":
        if not args.owner_approved or not args.id:
            raise ValueError("需要负责人批准并指定候选 ID")
        return promote(root)
    try:
        if op in ("pull", "prepare"):
            fetch(root)
        if op in ("build", "prepare"):
            assemble(root)
    except Exception as exc:
        summarize(root, "CERTIFICATION_BLOCKED", reason=str(exc))
        raise
    if op in ("certify", "prepare"):
        return certify(root, getattr(args, "recovery_drill", False))
    return dict(id=root.name, operation=op)


def command(args):
    def terminate(*_):
        raise InterruptedError("SIGTERM")

    old = signal.signal(signal.SIGTERM, terminate)
    try:
        return execute(args)
    finally:
        signal.signal(signal.SIGTERM, old)
