# V1.1.0 · YuE2 Native XPU on Intel Arc Pro B60

The operator approved YuE2 RC2 after generating and listening to music with the official ComfyUI workflow. The production source is `495e04f569e31c456ca97e84aa700a0caa53000a`. This public tag descends from the audited V1.0.1 public repository.

- JR's phase-local AR residency and device graph scheduling use Intel Omni's native INT8 XMX operators, AIMDO and PyTorch XPU. ABC replays 14 blocks and Music replays the Transformer body.
- On a matched 30-second song, RC1 → RC2 raised ABC from **32.52 to 55.47 tokens/s**, Music from **37.15 to 78.85 tokens/s**, and reduced end-to-end time from **41.094 to 26.329 s**. The separately reported B60 / RTX 3060 Music Decode rates were **77 / 113 tokens/s**.
- The same seed can produce different semantic tokens. Listening acceptance passed. Long-song Audio VAE memory pressure remains.
- The portable deployment enables residency and replay by default. The managed upgrade references now migrate the adapter and check real replay, dispatch, audio and paired performance. Operators can use the public verifier with their own licensed assets.
- Production checks covered five image models, H3 Video, registered node types and backup restoration. A standard production stop/start subsequently rebuilt the worker and generated 15 s of music with both graphs active. The portable packaging underwent CPU-side checks.

[English guide](https://github.com/Goldlionren/JR-ComfyUI-XPU/blob/jr-comfyui-xpu-b60-int8-v1.1.0/README.md) · [中文说明](https://github.com/Goldlionren/JR-ComfyUI-XPU/blob/jr-comfyui-xpu-b60-int8-v1.1.0/docs/README_CN.md) · [Measurement conditions](https://github.com/Goldlionren/JR-ComfyUI-XPU/blob/jr-comfyui-xpu-b60-int8-v1.1.0/docs/YUE2_PERFORMANCE.md) · [Attribution](https://github.com/Goldlionren/JR-ComfyUI-XPU/blob/jr-comfyui-xpu-b60-int8-v1.1.0/THIRD_PARTY_NOTICES.md)
