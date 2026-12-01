V1.0.1 publishes the production release record and a privacy-reviewed source distribution for Intel Arc Pro B60 24 GB. Production source commit: `8cbcbcc6058cc77e78be72c72d275d5f69f491bb`. The public tag points to an independent clean-history export.

- Intel LLM Scaler Omni 0.2.0-b3, ComfyUI 0.45.0, PyTorch 2.14.0+xpu and native INT8 ConvRot execution for Krea 2 Turbo, MOSS-Image, Qwen-Image 2.1, MiniMax H3 Image and Anima.
- JR model-aware routing for the MOSS SiTU 512 variant and integration of Intel's Qwen Shared QKV. Anima uses stable attention.
- Krea character LoRA uses a floating residual with the native INT8 base. Path handling accommodates workflows imported from Windows and reports missing enabled LoRAs.
- AIMDO DynamicVRAM is active in production. The H3 image text encoder is released before sampling.
- The managed installation includes persistent custom nodes, certified upstream Docker upgrade preparation, owner-approved promotion, production rollback and cold power-cycle recovery.
- The production freeze passed 34 automated tests. The service's H3 output was read back and verified, and its backup was restored into an independent directory.

**Distribution limits:** Linux/B60 is the qualified target. The public Compose packaging is separate from the site-certified installation. Real inference was validated on the production stack. Bring your own licensed weights, LoRAs and workflow fixtures. Site-specific automated certification requires these inputs. JR original code has no selected open-source license.

[Quick start](https://github.com/Goldlionren/JR-ComfyUI-XPU/blob/jr-comfyui-xpu-b60-int8-v1.0.1/README.md) · [中文说明](https://github.com/Goldlionren/JR-ComfyUI-XPU/blob/jr-comfyui-xpu-b60-int8-v1.0.1/docs/README_CN.md)
