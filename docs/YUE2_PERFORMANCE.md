# YuE2 RC1 and RC2 on Intel Arc Pro B60

The production comparison used one 24 GB B60, Intel Omni 0.2.0-b3, ComfyUI 0.45.0, PyTorch 2.14.0+xpu and AIMDO DynamicVRAM. Both runs used the same 3 B INT8 ConvRot checkpoint and official vocal Text-to-Music API graph, style, lyrics, token budgets and seed input (0). Each produced 1,440,000 stereo frames at 48 kHz. RC1 used phase-local AR residency. RC2 used the same residency plus XPU graph replay. [Pinned model fingerprint](../custom_nodes/jr_runtime/yue2-manifest.json)

ABC used temperature 0.7, top-k 30, top-p 0.9 and repetition penalty 1.005. Music used temperature 1.0, top-k 100, top-p 0.95, repetition penalty 1.2 and CFG 1.0. NAR used 32 steps, DPM2, SGM Uniform and denoise 1.0. The table uses the final 14-block ABC prefix implementation.

| Matched 30 s output | RC1 | RC2 | Speedup |
|---|---:|---:|---:|
| Emitted ABC / Music tokens | 322 / 750 | 322 / 750 | |
| ABC decode, tokens/s | 32.52 | 55.47 | 1.71× |
| Music decode, tokens/s | 37.15 | 78.85 | 2.12× |
| ABC / Music decode, s | 9.893 / 20.185 | 5.787 / 9.509 | |
| NAR sampler / Audio VAE, s | 3.673 / 4.024 | 3.667 / 4.033 | |
| End-to-end wall time, s | 41.094 | 26.329 | 1.56× |
| Real-time factor (wall time / actual audio duration) | 1.370 | 0.878 | |

These are individual paired observations. A separate RC2 request with a **180 s limit** ended naturally after **107.88 s** of audio, taking **75.503 s** (RTF 0.700). The production release check generated **15.00 s** with ABC at **64.35 tokens/s** and Music at **77.67 tokens/s**. ABC and Music captured one graph each, with 973 and 372 device replays respectively and zero monitored fallbacks.

The operator separately measured Music Decode at **77 tokens/s** on B60 and **113 tokens/s** on RTX 3060. B60 delivered **68.1%** of the reported RTX decode throughput. The cross-device observation covers Music Decode only. A paired RTX graph-on/off measurement and a matched whole-song RTX comparison are unavailable.

At the same seed the ABC sequence matched in the paired 30 s example. The semantic sequence first differed at token 228. The operator accepted the generated music after listening. Long songs can still put the Audio VAE under memory pressure. The qualified target is this B60 stack and INT8 checkpoint. A new image digest requires new certification.
