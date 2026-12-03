# Third-party notices

The owner has not granted an open-source license for original JR material in this release. An upstream license applies to the corresponding upstream material. Please contact the repository owner about reuse of JR code. No project-wide LICENSE has been assigned.

## Code redistributed in this source tree

The Krea 2 conditioning node retains its upstream headers, attribution to Hu White and the original Rebalance implementation, and the complete Apache License 2.0. It is a separate component from the JR character LoRA workflow fix. [Bundled license](custom_nodes/comfyui-krea2-conditioning/LICENSE) · [Upstream fork](https://github.com/Goldlionren/comfyui-krea2-conditioning) · [Original project](https://github.com/nova452/Rebalance-Pack)

The SiTU build recipe reads the operator source from the user's installed Intel image, verifies its hash and builds a workgroup variant locally. This distribution contains the JR build and routing code. Intel's C++ implementation, compiled objects, wheels and container layers are obtained separately. The optional rgthree adaptation operates on a user-provided checkout, whose license and copyright headers must be retained.

## Runtime and integration dependencies

| Component | License or redistribution information | Upstream |
|---|---|---|
| Intel LLM Scaler / Omni orchestration | Apache-2.0 at the repository root. Individual image components have their own terms. | [Intel release revision](https://github.com/intel/llm-scaler/blob/e0fc9eb458f3a7346d5f6359c8cc1210b2fdc933/LICENSE) |
| ComfyUI | GPL-3.0 | [Pinned revision](https://github.com/Comfy-Org/ComfyUI/blob/989d93d0d968e704c589ce0146bb18c77f6b50cc/LICENSE) |
| PyTorch | BSD-style terms and component-specific notices | [License](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| Comfy Kitchen | Apache-2.0 | [License](https://github.com/Comfy-Org/comfy-kitchen/blob/main/LICENSE) |
| Comfy AIMDO | GPL-3.0, with the original author's alternative licensing statement | [License](https://github.com/Comfy-Org/comfy-aimdo/blob/master/LICENSE) |
| rgthree-comfy | MIT | [License](https://github.com/rgthree/rgthree-comfy/blob/main/LICENSE) |
| KJNodes | GPL-3.0 | [License](https://github.com/kijai/ComfyUI-KJNodes/blob/main/LICENSE) |
| Ultimate SD Upscale and its upscale submodule | GPL-3.0 | [ComfyUI wrapper](https://github.com/ssitu/ComfyUI_UltimateSDUpscale) · [Upscale implementation](https://github.com/Coyote-A/ultimate-upscale-for-automatic1111) |
| Impact Pack / Impact Subpack | GPL-3.0 / AGPL-3.0 | [Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack) · [Subpack](https://github.com/ltdrdata/ComfyUI-Impact-Subpack) |
| Custom Scripts / image saver integrations | MIT in the inspected production copies | [Custom Scripts](https://github.com/pythongosssss/ComfyUI-Custom-Scripts) · [Image Saver](https://github.com/giriss/comfy-image-saver) |
| WAS text nodes / Comfyroll nodes | WAS copy contains the MIT notice. Redistribution rights for the exact local Comfyroll subset were not established. The site-assembled text-node bundle is excluded. | [WAS](https://github.com/WASasquatch/was-node-suite-comfyui) · [Comfyroll](https://github.com/Suzie1/ComfyUI_Comfyroll_CustomNodes) |

Optional nodes and their transitive Python packages are not vendored. Obtain and review the exact packages independently before redistribution. Model weights, adaptations, VAEs and encoders are separately licensed by their respective owners. Architecture support and record of a local derivative do not convey rights to the weights.

## YuE2 in V1.1.0

The original YuE2-3B model card and the Comfy Org repack both identify the weights as **CC BY-NC 4.0**. Obtain weights under the applicable model terms and check the provenance of any quantized derivative you use. This release distributes integration code and checkpoint identification metadata. [Original model card](https://huggingface.co/m-a-p/YuE2-3B) · [Comfy Org model card](https://huggingface.co/Comfy-Org/YuE2)

ComfyUI provides the generation loop, sampler and FixedKV. PyTorch provides the XPU graph API. The Intel image supplies its native operator packages, the Kitchen/AIMDO runtime integration and oneDNN. oneDNN is Apache-2.0. Each installed package retains its own notices. JR's three YuE2 modules implement the residency policy, capture boundaries, guarded replay and instrumentation. The public source archive contains no upstream model files or new native binary. [oneDNN license](https://github.com/uxlfoundation/oneDNN/blob/main/LICENSE) · [PyTorch license](https://github.com/pytorch/pytorch/blob/main/LICENSE)
