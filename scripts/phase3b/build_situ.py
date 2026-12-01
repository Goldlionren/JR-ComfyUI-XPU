"""Build the production operator against the selected Omni image. No GPU access needed."""

import hashlib
import json
from pathlib import Path
import subprocess
import sysconfig
import torch

SOURCE = Path("/llm/omni_xpu_kernel/omni_xpu_kernel/csrc/kitchen_gated_quant.cpp")
PIN = "94045d056a2f7a3a92cd01284754f945e2d3e1f3d9a846d533b189e0afedf78a"
OUT = Path("/jr/runtime")


def compile_variant(workgroup):
    source = SOURCE.read_bytes()
    if hashlib.sha256(source).hexdigest() != PIN:
        raise ValueError("Unexpected Intel source revision")
    name = f"jr_moss_wg{workgroup}"
    if source.count(b"constexpr int kThreads = 256;") != 1:
        raise ValueError("Intel workgroup definition changed")
    text = source.decode().replace("constexpr int kThreads = 256;", f"constexpr int kThreads = {workgroup};")
    text = text.replace("namespace omni_xpu::int8_ops", f"namespace omni_xpu::{name}")
    text += f"""
TORCH_LIBRARY({name}, lib) {{
    lib.def("run(Tensor input, str activation, int group_size) -> (Tensor, Tensor)");
}}
TORCH_LIBRARY_IMPL({name}, XPU, lib) {{
    lib.impl("run", &omni_xpu::{name}::gated_quantize_int8);
}}
"""
    cpp = OUT / f"{name}.cpp"
    so = OUT / f"{name}.so"
    cpp.write_text(text)
    torch_path = Path(torch.__file__).parent
    cmd = [
        "icpx",
        "-O3",
        "-DNDEBUG",
        "-fsycl",
        "-fsycl-esimd-force-stateless-mem",
        "-fsycl-targets=spir64_gen",
        "-Xs",
        "-device bmg",
        "-std=c++20",
        "-fPIC",
        "-shared",
        f"-DTORCH_VERSION_MAJOR={torch.__version__.split('.')[0]}",
        f"-DTORCH_VERSION_MINOR={torch.__version__.split('.')[1]}",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
        "-I" + str(SOURCE.parent),
        "-I" + sysconfig.get_paths()["include"],
        "-I" + str(torch_path / "include"),
        "-I" + str(torch_path / "include/torch/csrc/api/include"),
        str(cpp),
        "-L" + str(torch_path / "lib"),
        "-ltorch_xpu",
        "-lc10_xpu",
        "-ltorch_cpu",
        "-ltorch_python",
        "-ltorch",
        "-lc10",
        "-o",
        str(so),
    ]
    subprocess.run(cmd, check=True)
    torch.ops.load_library(str(so))
    return getattr(torch.ops, name).run, dict(
        cmd=cmd, so=so.name, sha256=hashlib.sha256(so.read_bytes()).hexdigest()
    )


if __name__ == "__main__":
    op, record = compile_variant(512)
    record.update(
        torch=torch.__version__,
        abi=torch.compiled_with_cxx11_abi(),
        intel_source_sha256=PIN,
        compiler=subprocess.check_output(["icpx", "--version"], text=True).splitlines()[0],
    )
    (OUT / "build.json").write_text(json.dumps(record, indent=2) + "\n")
