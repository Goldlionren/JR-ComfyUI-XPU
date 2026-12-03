# Install on a dedicated Linux B60 host

The public package supplies a Compose deployment of the model runtime. The certified site's service manager also uses private workflow fixtures, frozen node trees and a user database. Those assets belong to the operator. The portable packaging was checked with Docker Compose on the reference host. The production inference measurements come from the managed installation.

## Requirements and paths

Use Linux x86-64, Docker Engine, Docker Compose v2-compatible CLI, Bash, Python 3, Git, and a host Intel graphics driver that exposes an Arc Pro B60 render device. The image supplies its pinned PyTorch XPU, SYCL and Intel user-space libraries. Match the image's published host requirements. The reference system used Docker 29.9.1 and Compose 5.6.0. The installing user needs Docker access, read/write access to the render node and write access to the project state, input upload subdirectory and output subdirectory. [Docker Engine installation](https://docs.docker.com/engine/install/) · [Intel Omni](https://github.com/intel/llm-scaler/tree/main/omni)

```bash
docker version
docker compose version
lspci -Dnn | grep -i '8086:e211'
ls -l /dev/dri/by-path/*-render
id
git clone --branch jr-comfyui-xpu-b60-int8-v1.1.0 https://github.com/Goldlionren/JR-ComfyUI-XPU.git
cd JR-ComfyUI-XPU
cp .env.example .env
```

Set the following values in the local Bash-compatible `.env`. Quote paths containing spaces. Create or select the three directories first. For example, a site with shared assets under `/data/ComfyUI` could use these values and enter the PCI address printed for its B60.

```bash
MODELS_DIR=/data/ComfyUI/models
INPUT_DIR=/data/ComfyUI/input
OUTPUT_DIR=/data/ComfyUI/output
B60_PCI=0000:07:00.0
PORT=8191
```

The project checkout can live elsewhere. Each invocation resolves the by-path symlink and checks PCI vendor/device IDs. Use a host on which this worker has exclusive use of the B60. The wrapper rejects an already mapped render device in running containers. It cannot arbitrate an unrelated native process or a GPU exposed through a different device mechanism.

## First start

```bash
source .env
render=$(realpath -e "/dev/dri/by-path/pci-${B60_PCI}-render")
stat -c '%n gid=%g mode=%a' "$render"
test -r "$render" && test -w "$render"
./scripts/public-compose config
image=$(python3 -c 'import json;print(json.load(open("release.json"))["image"])')
docker info --format '{{.DockerRootDir}}'
df -h "$MODELS_DIR" .
# Check the free space on the Docker data filesystem as well before pulling.
docker pull --platform linux/amd64 "$image"
./scripts/public-compose build
./scripts/public-compose start
./scripts/public-compose status
curl -fsS "http://127.0.0.1:${PORT:-8191}/jr/v1/status"
```

Build compiles the SiTU variant from Intel source already inside the exact image. This CPU-only step checks the source hash. Start verifies the generated native library hash, mounts one DRM render device and waits for the DynamicVRAM health check. Open the localhost URL in a browser. Use ComfyUI's native workflow import with your own models and LoRAs. Host model and input trees are read-only except for the input subdirectory `JR-ComfyUI-XPU`. All outputs go to the matching project subdirectory. To expose your own API-format graphs in the model catalog routes, put one in `user-workflows/<family>/optimized.json`.

```bash
./scripts/public-compose logs
curl -fsS "http://127.0.0.1:${PORT:-8191}/queue"
# When queue_running and queue_pending are empty:
./scripts/public-compose stop
```

## YuE2 music

Use the official Text-to-Music workflow. Place a licensed copy of the qualified INT8 ConvRot checkpoint under `MODELS_DIR/checkpoints/yue2_3b_int8_convrot.safetensors` and select it in the original loader. The manifest lists its size and SHA-256. The model card links the official graph. Import the graph in the UI and supply your own text. To also serve your API-format export through `/jr/v1/workflows/yue2`, save it locally as `user-workflows/yue2/optimized.json`. [Official model and workflow](https://huggingface.co/Comfy-Org/YuE2#workflows) · [Qualification manifest](../custom_nodes/jr_runtime/yue2-manifest.json)

| Mode in local .env | JR_YUE2_NATIVE_XPU | JR_YUE2_XPU_DECODE_GRAPH |
|---|---:|---:|
| V1.1.0 default | 1 | 1 |
| RC1-style residency | 1 | 0 |
| Upstream YuE2 | 0 | 0 |

Drain the queue, then run `./scripts/public-compose stop` and `./scripts/public-compose start` after editing .env. After generation, inspect the `JR_YUE2_PHASE` logs or `yue2.phases.abc` and `yue2.phases.semantic` in `/jr/v1/status`. Eligible RC2 phases report `route=resident`, one capture and positive replay counts. Readiness alone checks the configured policy.

For upgrade qualification use one dedicated, freshly started B60 worker per run. Install Python 3.11+ with Requests and the FFmpeg/ffprobe commands on the verification host. Export the official 15-second API graph to the local path below. The verifier expects the official node IDs for checkpoint (33:15), ABC text (33:14) and FLAC output (10). Keep identical graph, seed, checkpoint and other inputs for both receipts. Store receipts under the ignored runtime directory. Run the following separately in the baseline and candidate checkout, with the mode matching the worker. For a V1.1.0-to-new-image upgrade, both modes are rc2.

```bash
source .env
mkdir -p runtime
python3 reference/scripts/production/upstream_yue2.py run \
  --url "http://127.0.0.1:${PORT:-8191}" --mode rc2 \
  --models "$MODELS_DIR" --output "$OUTPUT_DIR/JR-ComfyUI-XPU" \
  --workflow user-workflows/yue2/15s-api.json > runtime/music.json
```

Use `python3 reference/scripts/production/upstream_yue2.py compare BASELINE.json CANDIDATE.json` on the two receipts. The verifier checks checkpoint, executed graph, native AR paths, graph replay and decoded nonempty stereo 48 kHz FLAC. A baseline/candidate throughput ratio above 1.10 in either phase flags review. Keep the prior checkout, configuration and image for rollback.

## Adding a custom node

Install in a separate idle deployment first. This example uses an upstream rgthree checkout pinned to a specific commit, with an empty Python requirements file. Its public-source pin is distinct from the site-certified tree. Review any new revision before activating it. The patch checks Windows-style LoRA paths and fails explicitly on missing enabled files.

```bash
mkdir -p local-nodes
git clone https://github.com/rgthree/rgthree-comfy.git local-nodes/rgthree-comfy
git -C local-nodes/rgthree-comfy checkout --detach bc48c6aaeca87bedbc14245d89f9bc6be37a630e
python3 scripts/adapt_rgthree.py local-nodes/rgthree-comfy
cp docs/rgthree.compose.example.yaml compose.override.yaml
./scripts/public-compose config
# After draining and stopping the previous worker:
./scripts/public-compose start
```

The mount and whitelist persist when the container is rebuilt. To disable the example, stop the idle worker, move the override to a filename other than `compose.override.yaml` and start again. Preserve the node checkout. For nodes with dependencies, the managed installation stages exact commits and hash-locked wheels in an isolated candidate, protects torch, Kitchen, AIMDO and the native ABI, and requires real workflow validation before promotion. The public Compose example supports pre-provisioned dependencies. Use the production dependency resolver as a reference before adding packages or enabling installation hooks. [Resolver](../reference/scripts/production/dependencies.py) · [Node manager](../reference/scripts/production/nodes.py)

## Upgrading, rollback and recovery

The managed installation runs these commands from its full production checkout:

```bash
./scripts/comfyui.sh upstream check
./scripts/comfyui.sh upstream prepare
./scripts/comfyui.sh upstream report
# Set ID to the candidate named in the reviewed certification report:
./scripts/comfyui.sh upstream upgrade --id "$ID" --owner-approved
./scripts/comfyui.sh upstream rollback
```

The public checkout ships implementation references. Fully automatic site certification additionally needs the provisioned management service, production locks and operator-owned fixture set. For the portable deployment, stage a separately tagged public release in a second checkout. Pull the exact digest in its release.json and build from that release. Give it a separate writable output tree, user settings and node checkout. Stop the first worker after the queue drains before starting the second. Validate the image models, LoRA residual and YuE2 replay, audio and operator counters. Keep the previous image, checkout and state. To roll back, stop the idle candidate, return to the retained old checkout and run `./scripts/public-compose start`. The port comes from that checkout's .env. On cold boot, verify the data mount, Docker and render device, then run the same start and status commands.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Device validation fails | PCI address, by-path render symlink, 8086:e211, render GID and permissions. |
| Health check times out | Read service logs. Verify the pinned image, native library, requested DynamicVRAM, active provider and native_hook. |
| Krea character has little effect | Check exact relative LoRA name, separators, strength and sampler MODEL wiring. Put ordinary style LoRAs before one terminal model-only bypass LoRA. |
| H3 runs out of memory | Inspect host RAM and the live H3 encoder list before and after sampling. Dynamic unloading still needs enough space for activations and the VAE. |
| A node is missing | Check the mount and exact whitelist name. Verify the operator's local Python dependencies match the image. |
| Pull or compile fails | Inspect disk space on both filesystems, pinned digest, compiler and source hash. Keep the previous native library and image in their own release directory. |
