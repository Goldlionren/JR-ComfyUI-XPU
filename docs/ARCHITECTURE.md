# How YuE2 runs on the B60

The official Text-to-Music workflow calls ComfyUI's YuE2 ABC planner, semantic music generator, acoustic conditioning, NAR flow matching and Audio VAE. JR installs its adapter when the runtime node loads. The pinned ComfyUI source hashes, package versions and supported model/device shape gate the optimization. Operators can keep using the official UI graph and native ComfyUI API. [Adapter and ABI manifest](../custom_nodes/jr_runtime/yue2-manifest.json)

| Component | Implementation and responsibility |
|---|---|
| YuE2 model, music tokens and acoustic generator | The YuE2 authors supply the architecture and weights. ComfyUI supplies the workflow, generation loop, sampling and model integration. |
| INT8 and attention | Intel Omni/Kitchen provide ConvRot-compatible activation quantization, native INT8 linear operators and supported attention paths. oneDNN and Intel GPU hardware execute eligible INT8 work on XMX. |
| Memory and graph primitives | AIMDO provides DynamicVRAM and the native allocator hook. PyTorch XPU provides graph capture and replay on Intel's device runtime. |
| JR AR residency | Inspect the YuE2 layout and memory budget. Pin eligible embedding, Transformer and output-projection weights for one AR phase, then release them back to the model manager. The observed supported path pinned 114 modules per phase. |
| JR ABC graph | After warm-up on eligible single-row decode, capture the first 14 of 28 blocks and retain the eager tail. Check live tensor and KV identities before replay. |
| JR Music graph | Capture the deterministic Transformer body with fixed decode buffers and KV storage. Check input addresses and advance the upstream cache indices across replays. The LM head and official sampling loop remain eager. |
| JR qualification | Check actual emitted tokens, native dispatch, device graph replay, fallback counts, an ABC score and decoded FLAC. Compare baseline and candidate on the same B60 in separate serial runs. |

The adapter scopes graph and pin state to the current generation. Changes in supported buffers or shapes can select the upstream eager path. KV precision, CFG, random sampling, stop conditions, NAR steps and Audio VAE semantics follow the official workflow. Read the phase counters after a completed request. Host INT8 primitive visits include capture. Device submissions have their own `graph_replays` counter. [Residency](../custom_nodes/jr_runtime/yue2_adapter.py) · [ABC graph](../custom_nodes/jr_runtime/yue2_prefix.py) · [Music graph](../custom_nodes/jr_runtime/yue2_decode.py)
