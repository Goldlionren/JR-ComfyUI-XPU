"""Executed without devices inside the exact candidate base image."""

import importlib.metadata as md
import json
from pathlib import Path
import sys
from packaging.requirements import Requirement

sys.path[:0] = [p for p in ("/jr/compat-site", "/jr/node-site") if Path(p).is_dir()]
for line in json.loads(Path("/jr/bundle/requirements.json").read_text()):
    req = Requirement(line)
    if req.marker and not req.marker.evaluate():
        continue
    if md.version(req.name) not in req.specifier:
        raise ValueError("节点依赖冲突 " + line)
packages = {
    d.metadata["Name"]: md.version(d.metadata["Name"]) for d in md.distributions() if d.metadata.get("Name")
}
print(json.dumps(packages, sort_keys=True))
