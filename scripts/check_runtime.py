"""Container readiness for the selected persistent Compose profile."""
import json
import os
from urllib.request import urlopen

with urlopen('http://127.0.0.1:8188/jr/v1/status', timeout=5) as response:
    status = json.load(response)
memory = status['memory_runtime']
if not (memory['aimdo_enabled'] and memory['core_patcher'] == 'ModelPatcherDynamic'
        and memory['allocator'] == 'native_hook' and memory['provider'] == 'active'):
    raise SystemExit('AIMDO DynamicVRAM is not ready')
enabled = os.environ['JR_YUE2_NATIVE_XPU'] == '1'
graph = os.environ['JR_YUE2_XPU_DECODE_GRAPH'] == '1'
policy = status['yue2']
if (policy['strategy'] != ('phase_resident_int8' if enabled else 'disabled')
        or bool(policy.get('decode_graph_requested')) != graph):
    raise SystemExit('YuE2 ABI or configured mode differs from the running adapter')
