"""Run the pinned upstream checkout with a single visible B60."""
import os
import sys
import subprocess

# Check in a child process so the serving interpreter can honor Omni's pre-Torch bootstrap.
subprocess.run([sys.executable, '-c',
                "import torch,sys; sys.exit(0 if torch.xpu.is_available() and "
                "torch.xpu.device_count()==1 and 'B60' in torch.xpu.get_device_name(0) else 1)"],
               check=True)
args = ['main.py', '--listen', '0.0.0.0', '--port', '8188',
        '--extra-model-paths-config', '/llm/configs/comfyui_host_models.yaml', '/jr/configs/anima-path.yaml',
        '--input-directory', '/data/input', '--output-directory', '/data/output',
        '--temp-directory', '/jr/runtime/temp', '--user-directory', '/jr/runtime/user',
        '--disable-auto-launch', '--disable-api-nodes']
args.extend(['--enable-dynamic-vram', '--disable-all-custom-nodes', '--whitelist-custom-nodes',
             'ComfyUI-OmniXPU', 'jr_runtime', 'comfyui-krea2-conditioning'])
args.extend(name for name in os.environ.get('JR_COMPAT_NODES', '').split(',') if name)
sys.path.insert(0, os.getcwd())
sys.argv = args
import runpy
runpy.run_path(os.path.abspath('main.py'), run_name='__main__')
