# JR-ComfyUI-XPU V1.0.1 中文使用说明

这是面向 Intel Arc Pro B60 24 GB 的 ComfyUI 运行环境。已批准的生产组合为 Intel Omni 0.2.0-b3、ComfyUI 0.45.0、PyTorch 2.14.0+xpu 和 AIMDO DynamicVRAM。五个扩散主模型使用 INT8 ConvRot。编码器、VAE 与人物 LoRA 残差保留各自所需精度。[生产版本清单](../release.json)

## 首次部署与日常操作

准备 Linux x86-64、Docker、Compose、Python 3、可访问的 Intel render 节点，以及有权使用的模型。使用自己的模型库和用户工作流。在专用 B60 主机执行以下命令。

```bash
git clone --branch jr-comfyui-xpu-b60-int8-v1.0.1 https://github.com/Goldlionren/JR-ComfyUI-XPU.git
cd JR-ComfyUI-XPU
lspci -Dnn | grep -i '8086:e211'
docker version
docker compose version
cp .env.example .env
```

编辑本地 `.env`。将 `B60_PCI` 设为上一步查到的 PCI 地址，填写已有的 `MODELS_DIR`、`INPUT_DIR`、`OUTPUT_DIR` 绝对路径。每次启动时脚本重新解析 render 节点。端口默认 8191，只绑定回环地址。检查 Docker 数据盘空间后执行以下命令。

```bash
./scripts/public-compose config
image=$(python3 -c 'import json;print(json.load(open("release.json"))["image"])')
docker pull --platform linux/amd64 "$image"
./scripts/public-compose build
./scripts/public-compose start
./scripts/public-compose status
./scripts/public-compose logs
```

浏览器打开 `http://127.0.0.1:8191`。通过 `/jr/v1/status` 检查 DynamicVRAM 的 `native_hook`、`ModelPatcherDynamic` 和 active Provider。停止时先检查 `/queue` 已排空，再执行 `./scripts/public-compose stop`。主机重启后确认数据目录已挂载，再执行 start。共享模型目录只读，输出集中在项目子目录。

## 五模型与性能

MOSS 使用 JR 基于 Intel 源码构建的 SiTU 512 工作组变体，Qwen 使用 Intel Shared QKV，Anima 采用稳定 Attention。Krea 通过 ComfyUI 的 model-only bypass 在浮点分支应用人物 LoRA，风格 LoRA 可置于其前方。H3 在文本编码之后、采样之前显式卸载编码器。V1.0.1 所采用的 DynamicVRAM 验证中，H3 单图 1024 × 1024、6 步，同词缓存热请求 3.103 秒，换词重编码 16.351 秒。两次均实际执行 1,200 次原生 INT8 GEMM。[条件与测量口径](../README.md#performance)

## 节点、升级与回退

公开包支持从持久化检出目录挂载已审核节点。安装示例固定 rgthree 提交，运行路径适配脚本，再通过独立 Compose 覆盖配置启用。生产站点的节点管理器另有依赖封存和保护机制。完整命令见[节点安装示例](INSTALL.md#adding-a-custom-node)。

正式站点通过 `upstream check` 检查 Intel 镜像，`upstream prepare` 构建并认证独立候选，负责人审批具体 ID 后方可提升。公开仓库提供编排参考源码。完整站点认证还依赖运营者自己的工作流、身份验收资产和部署记录。普通安装可在另一检出目录准备已发布版本，保留旧镜像、内核、配置与节点。先清空队列并停止旧 Worker，再启动候选。如需回退，停候选、回旧目录执行 start。单卡串行，数据目录和端口由本地配置决定。[升级与回退步骤](INSTALL.md#upgrading-rollback-and-recovery)

公开标签与私有生产标签对应同一版本。公开提交使用独立历史。生产站点的 34 项测试、五模型生图及冷启动恢复记录与公开打包检查分别记录。原始工作流、私人提示词、人物 LoRA 和照片由负责人本地保存。JR 原创部分尚未选定开源许可证。[第三方许可](../THIRD_PARTY_NOTICES.md)
