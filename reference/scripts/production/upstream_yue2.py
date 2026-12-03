"""Qualify an approved YuE2 extension in the upgrade pipeline's existing serial worker."""
from array import array
import hashlib
import json
from pathlib import Path
import subprocess
import time

import requests
def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def measure(graph, history, policy, output):
    if history["status"]["status_str"] != "success" or not history["status"]["completed"]:
        raise ValueError("YuE2 workflow failed")
    stamps = dict(history["status"]["messages"])
    if stamps["execution_cached"]["nodes"] or graph != history["prompt"][2]:
        raise ValueError("YuE2 qualification requires the complete submitted graph")
    score = history["outputs"]["33:14"]["text"][0]
    if not score.strip():
        raise ValueError("Missing generated ABC")
    if policy["strategy"] != "phase_resident_int8":
        raise ValueError("YuE2 ABI or adapter unavailable")
    rates = {}
    for name in ("abc", "semantic"):
        phase = policy["phases"][name]
        if (phase["route"] != "resident" or phase["emitted_tokens"] <= 0
                or phase.get("fallback_calls") != 0
                or phase["int8_gemm_calls"] <= 0 or (phase["native_attention_calls"] or 0) <= 0
                or not phase["emitted_tokens_per_second"] > 0):
            raise ValueError("Missing native YuE2 generation evidence for " + name)
        if policy.get("decode_graph_requested") and (phase.get("graph_captures") != 1
                or phase.get("graph_replays", 0) < 1 or phase.get("graph_fallback")):
            raise ValueError("Missing native XPU graph replay for " + name)
        rates[name] = phase["emitted_tokens_per_second"]
    entry, = history["outputs"]["10"]["audio"]
    root = output.resolve(strict=True)
    audio = (root / entry["subfolder"] / entry["filename"]).resolve(strict=True)
    if entry["type"] != "output" or not audio.is_relative_to(root):
        raise ValueError("Unexpected YuE2 output")
    stream, = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "stream=codec_name,channels,sample_rate,duration_ts,time_base",
        "-of", "json", audio], timeout=30))["streams"]
    if (stream["codec_name"], stream["channels"], stream["sample_rate"], stream["time_base"]) != (
            "flac", 2, "48000", "1/48000"):
        raise ValueError("Unexpected YuE2 audio format")
    samples = array("h", subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", audio, "-f", "s16le", "pipe:1"], timeout=60))
    frames = len(samples) // 2
    if not frames or frames != stream["duration_ts"] or not any(samples):
        raise ValueError("Empty or incomplete YuE2 audio")
    seconds = (stamps["execution_success"]["timestamp"] - stamps["execution_start"]["timestamp"]) / 1000
    return dict(file=str(audio.relative_to(root)), sha256=hashlib.sha256(audio.read_bytes()).hexdigest(),
                prompt_id=history["prompt"][1], graph_sha256=fingerprint(graph),
                score_sha256=hashlib.sha256(score.encode()).hexdigest(), phases=policy["phases"],
                tokens_per_second=rates, audio_seconds=frames/48000, seconds=seconds, rtf=seconds/(frames/48000))


def qualify(url, graph, output, manifest, *, models=None, require_graph=None):
    expected = manifest["qualification_checkpoint"]
    name = graph["33:15"]["inputs"]["ckpt_name"]
    if name != Path(name).name or name != expected["filename"]:
        raise ValueError("Unexpected YuE2 certification checkpoint")
    models = Path("/data/ComfyUI/models") if models is None else models
    weight = models / "checkpoints" / name
    with weight.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if weight.stat().st_size != expected["bytes"] or digest != expected["sha256"]:
        raise ValueError("YuE2 checkpoint differs from its qualification manifest")
    submitted = requests.post(url + "/prompt", json={"prompt": graph}, timeout=15)
    submitted.raise_for_status()
    pid = submitted.json()["prompt_id"]
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        response = requests.get(url + "/history/" + pid, timeout=10)
        response.raise_for_status()
        row = response.json().get(pid)
        if row:
            status = requests.get(url + "/jr/v1/status", timeout=10)
            status.raise_for_status()
            policy = status.json()["yue2"]
            if require_graph is not None and bool(policy.get("decode_graph_requested")) != require_graph:
                raise ValueError("Observed mode differs from the requested qualification")
            return {**measure(graph, row, policy, output), "weight_sha256": digest}
        time.sleep(1)
    raise TimeoutError("YuE2 certification " + pid)


def regression(url, configuration, container):
    """Use the worker's actual read-only workflow tree and its own output directory."""
    from release_profile import read
    mounts = {item['Destination']: Path(item['Source']) for item in container['Mounts']}
    status = requests.get(url + '/jr/v1/status', timeout=10)
    status.raise_for_status()
    if bool(status.json()['yue2'].get('decode_graph_requested')) != bool(configuration.get('yue2_decode_graph')):
        raise ValueError('YuE2 Graph Replay 配置与运行时不符')
    graph = read(mounts['/jr/workflows'] / 'yue2/15s-api.json')
    manifest = read(mounts['/llm/ComfyUI/custom_nodes/jr_runtime'] / 'yue2-manifest.json')
    return qualify(url, graph, mounts['/data/output'], manifest, models=mounts['/models/host'],
                   require_graph=bool(configuration.get('yue2_decode_graph')))


def compare(baseline, candidate):
    if any(baseline[key] != candidate[key] for key in ("graph_sha256", "weight_sha256")):
        raise ValueError("YuE2 certification graph or weight changed between workers")
    return ["yue2-" + phase for phase in ("abc", "semantic")
            if baseline["tokens_per_second"][phase] / candidate["tokens_per_second"][phase] > 1.1]

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Qualify a process-cold YuE2 workflow on a dedicated worker.")
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run")
    run.add_argument("--url", default="http://127.0.0.1:8191")
    run.add_argument("--models", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True, help="Host directory mounted at /data/output")
    run.add_argument("--workflow", type=Path, required=True, help="Local API-format 15-second official workflow")
    run.add_argument("--mode", choices=("rc1", "rc2"), default="rc2")
    pair = commands.add_parser("compare")
    pair.add_argument("baseline", type=Path)
    pair.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        review = compare(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()))
        print(json.dumps({"review": review}))
        return 1 if review else 0
    manifest = Path(__file__).resolve().parents[3] / "custom_nodes/jr_runtime/yue2-manifest.json"
    result = qualify(args.url.rstrip("/"), json.loads(args.workflow.read_text()), args.output,
                     json.loads(manifest.read_text()), models=args.models, require_graph=args.mode == "rc2")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
