# Acknowledgements

Intel developed the LLM Scaler Omni integration and XPU native paths used here. PyTorch and oneDNN provide tensor execution and optimized primitives. ComfyUI provides graph execution, sampling, model patching, LoRA adapters, Kitchen and AIMDO integration. Intel's Qwen projection path and upstream CUTE attention implementation retain their upstream attribution.

JR's contributions include shape-guarded MOSS SiTU workgroup selection and validation, model-aware dispatch, integration and verification of shared QKV, character LoRA workflow repair and path checks, H3 encoder lifecycle management, B60 isolation, serial worker management, persistent node handling, upgrade certification, cold-boot recovery and rollback.

Thanks to the model developers and maintainers of the weights and adaptations used for qualification. [Krea](https://github.com/krea-ai/krea-2) · [OpenMOSS](https://github.com/OpenMOSS/MOSS-Image) · [Qwen](https://huggingface.co/Qwen/Qwen-Image-2.1) · [MiniMax](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) · [CircleStone Labs](https://huggingface.co/circlestone-labs/Anima)

The Krea conditioning maintainers, rgthree, KJNodes, Ultimate SD Upscale, Impact Pack and other node authors maintain their own projects. JR's integration and local qualification do not imply their endorsement. [Notices and source links](THIRD_PARTY_NOTICES.md)

YuE2 is the work of the YuE2 authors. Comfy Org provides the ComfyUI model integration, packaged models and workflow. JR integrates AR residency and PyTorch XPU graph replay with Intel Omni on B60. [YuE2 authors](https://huggingface.co/m-a-p/YuE2-3B) · [Comfy Org distribution](https://huggingface.co/Comfy-Org/YuE2)
