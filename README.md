# JR-ComfyUI-XPU — Intel Arc Battlemage Optimized ComfyUI Runtime

Run YuE2 music generation and five INT8 ConvRot image models behind one ComfyUI Web UI and native API on an Intel Arc Pro B60 24 GB. V1.1.0 is the operator-approved production configuration of Intel LLM Scaler Omni 0.2.0-b3, ComfyUI 0.45.0 and PyTorch 2.14.0+xpu. The public release packages the model-aware runtime, a configurable Linux deployment example and selected production engineering source. [中文说明](docs/README_CN.md) · [Installation and operations](docs/INSTALL.md) · [Release manifest](release.json)

## Hardware and architecture

A single Linux x86-64 worker sees one B60 render device, selected by PCI identity. ComfyUI runs the graph and sampler. Intel Omni provides XPU provider integration, native INT8 GEMM, optimized attention including CUTE on eligible shapes, and the XPU path for Kitchen and AIMDO. JR selects model-specific paths and manages the transition from text encoding to sampling. Measurements and production approval apply to the B60 configuration listed here.

| Model used in production | Dispatch and memory policy |
|---|---|
| YuE2 3 B INT8 ConvRot | JR pins AR weights by phase and replays eligible ABC and Music decode steps on XPU. The official workflow supplies the sampler, CFG, acoustic generator and Audio VAE. |
| Krea 2 Turbo INT8 ConvRot | Intel base GEMM plus a floating character-LoRA residual using ComfyUI's model-only bypass loader. JR validated actual forwards, strength and Windows/Linux path handling. |
| Moody-Moss-Mix V3.3, MOSS-Image family | JR builds a 512-thread variant of Intel's fused SiTU gating and quantization kernel. A model and shape guard selects it. Other shapes use Intel's original implementation. |
| Qwen-Image 2.1 UC derivative | JR enables and counts Intel Omni's shared-QKV path, which reuses the quantized activation across projections. The derivative's independent weight provenance is unconfirmed. |
| MiniMax H3 Image, pruned INT8 ConvRot | The 32B text encoder runs first. JR explicitly unloads that encoder before diffusion while retaining its conditioning. |
| Anima Preview 3 Base | Stable attention with the model's required precision. The experimental CFG batch split stays outside the production profile. |

**Native INT8 XMX.** Intel supplies the XMX kernels and ConvRot-compatible activation quantization. Production traces established native signed INT8 GEMM and DPAS execution. Normalization, softmax, VAE, text encoders and the LoRA residual retain their required precision. CUTE eligibility depends on shape, mask and layout. Six model asset descriptions are supplied in [configs/models](configs/models).

**DynamicVRAM.** AIMDO preloads its native XPU allocator before the serving interpreter starts. Read `/jr/v1/status` to check `aimdo_enabled=true`, `ModelPatcherDynamic`, `allocator=native_hook` and `provider=active`. During a production H3 generation the manager reported 23,623,623,240 bytes of loaded encoder weights before unloading and an empty encoder list at sampling entry. [Lifecycle hook](custom_nodes/jr_runtime/memory.py)

## Performance

For the same 30 seconds of generated audio, YuE2 RC1 → RC2 increased Music Decode from **37.15 to 78.85 tokens/s** and ABC Decode from **32.52 to 55.47 tokens/s**. End-to-end time fell from **41.094 to 26.329 seconds**. The operator accepted the audio after listening. Fixed-seed semantic tokens can differ, and long-song Audio VAE decode still requires memory headroom. [Test conditions and RTX 3060 comparison](docs/YUE2_PERFORMANCE.md) · [JR and upstream responsibilities](docs/ARCHITECTURE.md)

MiniMax H3 Image, pruned INT8 ConvRot DiT, 32B INT8 ConvRot encoder, FP16 VAE, 1024 × 1024, batch 1, six sampling steps. These are individual warm requests from the **DynamicVRAM validation run used to qualify V1.0.1**, on one Arc Pro B60. Latency includes the full request. The seed changed so sampling ran again.

| Warm request | Text conditioning | End to end | Native INT8 GEMM calls |
|---|---|---:|---:|
| Same prompt | Cached conditioning reused | 3.103 s | 1,200 |
| Changed prompt | Fresh text encoding required | 16.351 s | 1,200 |

These observations describe the cost of changing the prompt in this workflow. They provide neither a throughput distribution nor a same-weight speedup over BF16 or FP8. The public package contains aggregate figures only.

## Installation and quick start

Use a dedicated B60, Docker Engine with Compose, Python 3 and a working Intel render node. Clone the tagged release. Set your three absolute data paths and B60 PCI address in `.env`. The wrapper resolves the current render node at each launch. On the prepared host:

```bash
cp .env.example .env
# Edit .env, then check mounts and device mapping:
./scripts/public-compose config
./scripts/public-compose build
./scripts/public-compose start
./scripts/public-compose status
./scripts/public-compose logs
# Stop after the ComfyUI queue drains:
./scripts/public-compose stop
```

The default UI and API listen at `http://127.0.0.1:8191`. The install guide covers image pull, writable subdirectories, a pinned custom-node installation, disabling nodes, candidate upgrades, and rollback. [Install and operate](docs/INSTALL.md)

## Certification and upstream upgrades

The managed production installation discovers official Intel registry releases, checks disk capacity, pins the digest, builds the SiTU extension, restores locked nodes and runs a serialized B60 certification window. It restores the production worker after the test. Promotion requires a reviewed candidate ID, an intact image and configuration, and owner approval. Rollback restores the retained release. The V1.1.0 production freeze passed 46 automated tests, real YuE2, five image models, H3 Video and backup restoration. Paired upgrade qualification checks both YuE2 phases, actual graph replays and decoded audio. [Orchestration source](reference/scripts/production/upstream.py) · [Worker lease](reference/scripts/phase3b/lease.py) · [Operator guide](docs/INSTALL.md)

## Known limitations, licensing and credits

The production receipt and the public packaging have different scopes. Public Compose configuration and source checks were exercised without starting a second GPU worker. Private models, prompts, identity checks, node snapshots, workflows, images and host backups stay with the operator. A new installation must provision its own licensed assets and qualify its own workflows. Identity quality needs human review. Use one terminal character bypass when stacking style LoRAs. Dedicated B60 testing is required for any new upstream digest.

The project owner has not selected an open-source license for JR-authored code. Third-party code retains its original terms. Intel, ComfyUI, model authors and custom-node maintainers are credited separately. [Third-party notices](THIRD_PARTY_NOTICES.md) · [Acknowledgements](ACKNOWLEDGEMENTS.md) · [Troubleshooting](docs/INSTALL.md#troubleshooting)
