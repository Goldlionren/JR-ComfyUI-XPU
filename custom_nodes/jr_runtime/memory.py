"""Report the live Comfy patcher and release only the H3 image text encoder before diffusion."""

import os
import sys
from pathlib import Path

from comfy import memory_management, model_management, model_patcher
from comfy.text_encoders.minimax import MiniMaxH3TEModel


def runtime():
    bootstrap = sys.modules.get("_comfyui_omnixpu_runtime_bootstrap")
    providers = bootstrap.get_state().get("providers", {}) if bootstrap else {}
    aimdo = providers.get("comfy_aimdo.xpu", {})
    return {
        "requested": os.environ.get("JR_RESIDENCY", "normal"),
        "aimdo_enabled": bool(getattr(memory_management, "aimdo_enabled", False)),
        "core_patcher": model_patcher.CoreModelPatcher.__name__,
        "allocator": os.environ.get("AIMDO_XPU_ALLOCATOR_MODE"),
        "provider": aimdo.get("status"),
    }


def snapshot():
    encoders = []
    for entry in list(model_management.current_loaded_models):
        patcher = entry.model
        if patcher is not None and isinstance(patcher.model, MiniMaxH3TEModel):
            encoders.append(
                {
                    "class": type(patcher.model).__name__,
                    "loaded_bytes": entry.model_loaded_memory(),
                    "model_bytes": entry.model_memory(),
                    "patcher": type(patcher).__name__,
                }
            )
    status = Path("/proc/self/status").read_text().splitlines()
    return {
        "text_encoders": encoders,
        "host_kib": {
            line.split(":")[0]: int(line.split()[1])
            for line in status
            if line.startswith(("VmRSS:", "VmSwap:"))
        },
    }


def release_h3_encoder():
    # The sampler already has the encoded conditioning. Leave cached CLIP objects and other models intact.
    before = snapshot()
    targets = [
        entry.model
        for entry in list(model_management.current_loaded_models)
        if entry.model is not None and isinstance(entry.model.model, MiniMaxH3TEModel)
    ]
    for patcher in targets:
        model_management.unload_model_and_clones(patcher, unload_additional_models=False)
    after = snapshot()
    if any(e["loaded_bytes"] for e in after["text_encoders"]):
        raise RuntimeError("H3 Text Encoder still resident at diffusion entry")
    return {"before": before, "after": after, "target_count": len(targets)}
