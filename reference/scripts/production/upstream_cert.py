"""Evidence collection for one isolated serial certification worker."""

import copy
import datetime
import json
import os
import subprocess
import tempfile
import time
import uuid

import websocket
import requests
from release_profile import fingerprint, read, write
from smoke import suite


def workflow_evidence(history):
    """Bind the actual API graph, excluding only the destination directory."""
    graph = copy.deepcopy(history["prompt"][2])
    for node in graph.values():
        if node["class_type"] == "SaveImage":
            node["inputs"].pop("filename_prefix", None)
    seeds = {
        k: v["inputs"].get("seed", v["inputs"].get("noise_seed"))
        for k, v in graph.items()
        if "seed" in v["inputs"] or "noise_seed" in v["inputs"]
    }
    return dict(graph_sha256=fingerprint(graph), seeds=seeds)


def runtime_evidence(url):
    def get(path):
        response = requests.get(url + path, timeout=10)
        response.raise_for_status()
        return response.json()

    system = get("/system_stats")
    policy = get("/jr/v1/status")
    if (
        len(system["devices"]) != 1
        or "B60" not in system["devices"][0]["name"]
        or system["devices"][0]["type"] != "xpu"
        or policy["pci"] != os.environ["B60_PCI"]
        or policy["policies"].get("anima") != "stable-attention"
        or policy["policies"].get("minimax-h3-image")
        != {"normal": "normal-vram", "dynamic": "dynamic-vram"}.get(policy["memory"])
    ):
        raise ValueError("候选运行设备或模型策略不符")
    return dict(
        device=system["devices"][0]["name"],
        pci=policy["pci"],
        policies=policy["policies"],
        memory_runtime=policy.get("memory_runtime"),
        pytorch=system["system"]["pytorch_version"],
        comfyui=system["system"]["comfyui_version"],
    )


class Observer:
    def __init__(self, url, out, container, private):
        self.url = url
        self.out = out
        self.container = container
        self.private = private
        self.client = uuid.uuid4().hex
        self.ws = websocket.create_connection(
            url.replace("http:", "ws:") + "/ws?clientId=" + self.client, timeout=8
        )
        self.rows = {}

    def begin(self, label, graph, expect):
        self.start = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.sampler = "599" if "599" in graph else "7"
        if not expect:
            return
        save = next(n for n in graph.values() if n["class_type"] == "SaveImage")
        latent = next(n["inputs"]["samples"] for n in graph.values() if n["class_type"] == "VAEDecode")
        graph["jr-check"] = {
            "class_type": "JRValidateImage",
            "inputs": {"image": save["inputs"]["images"], "latent": latent},
        }
        save["inputs"]["images"] = ["jr-check", 0]
        if label == "krea-0.8":
            graph["jr-person"] = {
                "class_type": "JRKreaPersonProbe",
                "inputs": {"model": graph["599"]["inputs"]["model"]},
            }
            graph["599"]["inputs"]["model"] = ["jr-person", 0]
        if label == "creative":
            graph["649"]["inputs"]["seed"] += 30
        self.steps = graph[self.sampler]["inputs"]["steps"]

    def watch(self, pid, expect):
        deadline = time.monotonic() + 590
        progress = set()
        start = end = None
        while time.monotonic() < deadline:
            self.ws.settimeout(min(10, max(0.1, deadline - time.monotonic())))
            try:
                raw = self.ws.recv()
            except websocket.WebSocketTimeoutException:
                continue
            if not isinstance(raw, str):
                continue
            msg = json.loads(raw)
            data = msg.get("data", {})
            if data.get("prompt_id") != pid:
                continue
            event = msg["type"]
            node = str(data.get("node"))
            if event == "execution_error":
                raise ValueError(str(data.get("exception_message", ""))[:800])
            if event == "executing":
                if node == self.sampler:
                    start = time.monotonic()
                elif start and end is None:
                    end = time.monotonic()
            if event == "progress" and node == self.sampler:
                progress.add(data["value"])
            if event == "execution_success":
                break
        else:
            raise TimeoutError(pid)
        if expect and (not start or not end or not set(range(1, self.steps + 1)).issubset(progress)):
            raise ValueError(f"采样步骤不足 {pid} {self.sampler} {sorted(progress)} / {self.steps}")
        return dict(sampler_steps=len(progress), sampler_seconds=end - start if start and end else None)

    def evidence(self, label, expect, graph, h, row, timing):
        row.update(workflow_evidence(h))
        if not expect:
            return
        ev = h["outputs"]["jr-check"]["evidence"][0]
        provider = ev["provider_state"]["providers"]["comfy_kitchen.xpu"]["status"]
        if not ev["finite"] or provider != "active":
            raise ValueError("张量有限性或 Kitchen Provider 验证失败")
        for key, v in row["dispatch"].items():
            if v and (key, expect) not in (("moss_situ", "moss"), ("qwen_shared", "qwen-image-2.1")):
                raise ValueError("专用算子命中错误模型")
        with tempfile.TemporaryFile(mode="w+") as stream:
            subprocess.run(
                ["docker", "logs", "--since", self.start, self.container],
                stdout=stream,
                stderr=stream,
                check=True,
                timeout=35,
            )
            stream.seek(0)
            count = 0
            example = None
            for line in stream:
                if all(k in line for k in ("primitive,exec,gpu,matmul", "src:s8", "wei:s8", "dst:bf16")):
                    count += 1
                    example = line.strip()
                if "falling back to cpu" in line.lower() or "fallback to cpu" in line.lower():
                    raise ValueError("CPU fallback: " + line[:240])
        if not count:
            raise ValueError("本次采样未见原生 s8 GEMM " + label)
        row.update(
            timing,
            provider=provider,
            finite=True,
            peak_allocated=ev["process_peak_allocated_bytes"],
            native_gemm=count,
            matmul_example=example,
            resident=ev["models_after_decode"],
        )
        if label == "krea-0.8":
            person = read(self.private / "person-forward-0.8.json")
            if len(person["actual_layer_calls"]) != 256 or any(
                not v["finite"] or v["forward_add_max_abs"] != 0 or v["double_residual_rmse"] <= 0
                for v in person["layers"].values()
            ):
                raise ValueError("人物实际 Forward 验证失败")
            write(self.out / "person-forward.json", person)
        if expect == "minimax-h3-image":
            state = requests.get(self.url + "/jr/v1/status", timeout=6).json()
            if state["memory"] == "dynamic":
                row["encoder_at_sampling"] = state["observed"]["h3_encoder_at_sampling"]
                row["memory_runtime"] = state["memory_runtime"]
                if any(e["loaded_bytes"] for e in row["encoder_at_sampling"]["after"]["text_encoders"]):
                    raise ValueError("H3 编码器在采样开始时仍占据显存")
        self.rows[label] = row

    def warm(self, label, g, send, expect):
        for i, case in enumerate(("same", "different")):
            graph = copy.deepcopy(g)
            if "649" in graph:
                graph["649"]["inputs"]["seed"] += i + 1
                prompt = graph["627"]["inputs"]
            else:
                graph["7"]["inputs"]["seed"] += i + 1
                prompt = graph["4"]["inputs"]
            if case == "different":
                key = "prompt" if "prompt" in prompt else "text"
                prompt[key] += os.environ["JR_CERT_PROMPT_SUFFIX"]
            send(label + "-" + case, graph, expect)


def run(url, out, d, p, section=None):
    out.mkdir(parents=True, exist_ok=True)
    write(out / "runtime.json", runtime_evidence(url))
    obs = Observer(url, out, d["Id"], p)
    try:
        results = suite(url, out, audit=obs, section=section)
        if section is None:
            from upstream_lora import check

            write(out / "missing-lora.json", check(url))
        return results
    finally:
        obs.ws.close()
