"""Prepare the pinned Omni native allocator before starting the serving interpreter."""
import os
from pathlib import Path
import subprocess
import sys

bootstrap = '/llm/ComfyUI/custom_nodes/ComfyUI-OmniXPU/runtime_bootstrap.py'
hook = subprocess.check_output([sys.executable, bootstrap, '--allocator-preload-path'],
                               text=True, timeout=25).strip()
if not hook or not Path(hook).is_absolute() or not Path(hook).is_file():
    raise RuntimeError(f'Omni did not return a usable AIMDO hook: {hook!r}')
env = os.environ.copy()
env['AIMDO_XPU_ALLOCATOR_MODE'] = 'native_hook'
env['LD_PRELOAD'] = ':'.join(filter(None, [hook, env.get('LD_PRELOAD')]))
print(f'Phase 3B AIMDO preload {hook}', flush=True)
os.execve(sys.executable, [sys.executable, '/jr/scripts/serve.py'], env)
