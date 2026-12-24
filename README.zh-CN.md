# Kabuki Ada NR · Linux RTX 4090 上的时序神经渲染

[![剑：实拍、护手对位转场、三维转台。点击下载 30 秒成片。](docs/media/sword.webp)](https://github.com/HenryZ838978/kabuki-ada-nr/releases/download/v0.1.0-sword/sword-reveal-30s-v2.mp4)

**[下载 30 秒成片 · MP4，19.7 MiB](https://github.com/HenryZ838978/kabuki-ada-nr/releases/download/v0.1.0-sword/sword-reveal-30s-v2.mp4)** · [下载 wheel](https://github.com/HenryZ838978/kabuki-ada-nr/releases/tag/v0.1.0-sword) · [安装与验收](#安装与验收) · [English](README.md)

Kabuki 用独立的 PyTorch 实现在 Linux RTX 4090 上运行 **DLSS 5 Neural Rendering 的 HT 网络**。输入 Blender Cycles 渲染序列，按运动信息对齐历史帧，输出原分辨率 RGB16 PNG。不用超分、插帧或 Wine。

**这不是 NVIDIA 官方 NGX 运行库。** 实验中 NGX Feature 18 未能启动，没有官方输出可供对照。本项目不提供替换 DLL，也不代表原厂支持。两份 wheel 只含代码，推理需[自备获授权的 HT 模型](docs/NOTICE.md)。

## 30 秒案例：从实拍到三维

上方动图把成片的三个 10 秒片段并排播放。正片前 5 秒是手持实拍，随后推近护手。第 10 秒沿纹饰划开画面，切到角度对齐的三维模型。第 14 秒开始拉远，第 20 秒起完整旋转一周。

![护手四格对照：上排是实拍参考和 Blender 灰模，下排是同一帧的 Cycles 输入与 HT 输出。](docs/media/guard.png)

**哪些变化来自建模，哪些来自 HT？** 看 02，卷纹和横棱已经在灰模上。看 03 和 04，HT 处理后高光的黄色减弱，凹处更暗。下排取自[同一张转场底图](evidence/sword-v2-plate.json)的相同区域，没有历史帧，也没有叠加划屏特效。模型改的是画面，不会改写网格。实拍只能作造型参考，不能据此认定材质或包浆。

## 4090 实测

成片以 **30 fps 播放**，900 帧包含实拍、转场和三维镜头。连续时序推理覆盖最后 16 秒，共 **480 帧**，另有一张独立处理的转场底图。离线推理约 **2.50 帧/秒**。

| 推理记录 | RGB16 输入 | 帧数 | 调用耗时 | 峰值分配 |
| --- | --- | ---: | ---: | ---: |
| [V2 拉远与转台](evidence/sword-v2-motion.json) | 720 × 1280 | 480 | **399.705 ms** | 1,908.9 MiB |
| [V2 转场底图](evidence/sword-v2-plate.json) | 1152 × 2048 | 1 | 1,047.195 ms | 3,385.2 MiB |
| [早期四镜头实验](evidence/sword-ada-ht.json) | 720 × 1280 | 4 × 48 | 407.28 ms | 1,908.9 MiB |

序列耗时取各镜头去掉首帧后的中位数，底图为单次耗时。计入数据传输和时序处理，不含 Cycles、运动预处理、PNG 读写和视频编码。峰值是 PyTorch 已分配显存，不是整卡占用。

V2 用 `natural` 档：强度 `0.8`、局部色调 `0.6`、局部结构 `0.85`、style `0`。首帧重置历史，后 479 帧用相机变换、物体运动、深度和物体 ID 计算运动与可见性。仅实测 RTX 4090（SM 8.9）。

## 安装与验收

实测 Linux x86_64，Ubuntu 22.04，4090 (sm_89)，驱动 580.95.05，CPython 3.13.13，PyTorch 2.8.0+cu128，FFmpeg 4.4.2。wheel 是 Python 代码，`py3-none-any` 不代表允许 CPU 回退。依赖需另装，建议在隔离环境使用；无需 Wine、Windows 或修改系统驱动。两份 wheel 在 `wheels/`，必须一起安装，勿仅凭同名版本替换上游。

```bash
git clone -b v0.1.0-sword https://github.com/HenryZ838978/kabuki-ada-nr.git
cd kabuki-ada-nr
sha256sum -c SHA256SUMS
python3 tools/verify.py
```

以上校验无需显卡和模型，检查 wheel、源码和推理记录，不会重新推理。直接下载 Release 全部附件时，请用[附件校验清单](docs/RELEASE.md)。运行推理另需以下环境：

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements-linux-py313.txt \
  wheels/dlssnr_pytorch-0.1.0-py3-none-any.whl \
  wheels/kabuki_ada_nr-0.1.0-py3-none-any.whl
uv pip check
export DLSSNR_COMPILE=0 DLSSNR_TRITON=0
python -I -m unittest discover -v -s tests
export MODEL=/path/to/authorized/ht.safetensors
python tests/probe_cuda.py "$MODEL" probe-local.json
```

`MODEL` 指向用户拥有并获准用于此用途的 HT safetensors，或有相应授权的原始 DLL。DLL 路径检查文件哈希，只读取模型资源，不执行 DLL。中间权重写入临时目录后删除，建议将 `TMPDIR` 放在私有 tmpfs。safetensors 路径只检查元数据，不能证明来源，应限于可信输入。未提供也未上传模型到公共平台。

```text
310.9.16.0  SHA-256  2bc19bc09a7b89dd44f73e2ac0108fcc586e2154bdd0830f242f4f040e28789f
```

先试一组按文件名排序的 RGB8 或 RGB16 PNG。各镜头必须连续，尺寸相同，输出目录须全新。没有提供向量时以 Farneback 估计反向光流，不能等同于实测的几何路径。单卡单进程，镜头之间显式重置，不支持任意镜头拼接或静止重复帧的验收。

```bash
ada-nr "$MODEL" png-shot runs/test --count 12 --profile natural --mode temporal single
```

## 早期四镜头实验：Blender 复现

以下命令对应早期 8 秒实验，不是上面的 30 秒成片，也不是通用 Blender 插件。镜头顺序为眼饰、护手、莲座、全景。输入为 Blender 5.1.2 Cycles AgX、24 samples、未抖动 RGB16，非已编码 MP4。`SHOTS` 下有 `eye guard base full` 四目录，各含 `0000.png` 到 `0047.png`。`GEO` 同名目录只读 JSON、Depth 和 IndexOB EXR，**不读取其 RGB**。原场景、导出器、素材和早期视频不在包内。自备普通连续 PNG 可直接使用上一节的命令。

```bash
python tools/cycles_motion.py "$GEO" vectors
ada-nr "$MODEL" "$SHOTS/guard" trials --vectors vectors/guard --start 18 --count 12 \
  --profile natural full strong balanced neutral --mode temporal single
ada-nr "$MODEL" "$SHOTS" film --vectors vectors --shots eye guard base full \
  --count 48 --profile natural --mode temporal
python tools/conform.py "$SHOTS" film natural sword-ada-ht.mp4
python tools/compare.py "$SHOTS" film natural sword-ada-ab.mp4
```

两个编码脚本只适用于此样片。对照需 FFmpeg 的 `drawtext` 和 DejaVu Sans。`tools/verify.py --videos DIR --source "$SHOTS"` 只适用于持有原始实验 MP4 和原图的用户。无参数的 `python3 tools/verify.py` 检查随包记录与 wheel，不会重新推理或验证缺席的素材。新片用 `conform.py` 自带的逐帧检查。

通用向量协议：每个非首帧对应同名 `.npz`，字段 `motion` 为 `[H,W,2]` float32，单位像素，从当前帧指向前一帧，向右、向下为正；可选 `confidence` 为 `[H,W]`，取值 0 到 1。几何脚本只适用固定相机和刚性转台，使用最邻近深度近似未抖动采样，不覆盖任意变形或复杂遮挡。实测运动可见性用深度差和物体 ID，再按色差削弱不可靠的历史。`run.json` 的 `controls` 记录上游单帧条件，运动和历史由外层单独传入，见 `mode` 和每帧记录。

## 实测

- 2026-12-24，单卡、容器断网推理。两个独立虚拟环境使用相同依赖缓存，两次 12 帧探针 JSON 一致；真实护手重跑 12/12 帧的 FP32 和 PNG 哈希一致。四项单测通过。`evidence/` 存输入输出摘要，不包含原图、权重或机器访问凭证。
- 合成平移首帧与上游单帧 PyTorch 对照的 8 位最大误差 0；强度 0 和切镜重置检查通过；末帧去掉历史后 RGB MAE 0.002539（0 到 1）。这不是和原版 NGX 的对比。
- 720 × 1280，24 fps，4 × 48 帧，8 秒。非首帧中位 407.28 ms，约 2.46 帧/秒，含网络输入输出传输和时序处理，不含 PNG、几何预计算和编码。总调用 78.37 秒。PyTorch 峰值已分配 1908.9 MiB，不是进程全部显存。适合离线制作，非实时。
- 实际用 `natural`。高光黄度下降，眼饰和远景也变暗；效果不代表实物包浆、材质测量或鉴定。资产没有被改写。

护手第 18 至 29 帧。参数按强度、局部色调、局部结构、style 排列，auto mask 关闭、skin 0、seed 0。后两列是相邻帧的增强残差按几何向量对齐后的平均绝对差，单位为 8 位色阶，越低表示改动越稳定。只能同档横向比较，小幅改动本身就更容易得低分。该指标不能证明没有拖影，也不能代表真实度。

| 档位 | 参数 | 逐帧 | 时序 |
| --- | --- | ---: | ---: |
| neutral | .15 / .08 / .12 / 1 | .0269 | .0247 |
| balanced | .30 / .18 / .22 / 1 | .0741 | .0747 |
| strong | .50 / .25 / .35 / 1 | .1692 | .1607 |
| natural | .80 / .60 / .85 / 0 | .4661 | .4499 |
| full | 1 / 1 / 1 / 0 | .7012 | .6368 |

## 来源与边界

- [mauri870/dlssnr-pytorch](https://github.com/mauri870/dlssnr-pytorch/tree/a2b8a9915c8973675dea190c74f1f1ab7aa97039)，MIT，原版代码 wheel，许可证随包。上游负责模型读取和单帧网络。本项目基于其固定的内部 API；更新前必须复测。HT 是多尺度 Swin 和 ViT 网络，包含 71 个块、152 层。这里按上游参考算术模拟 FP8 舍入，不是原生 FP8 优化内核。
- [OpenDLSS-NR-AMD 时序说明](https://github.com/spydrful/OpenDLSS-NR-AMD/blob/main/docs/frame.md) 是历史通道、五点采样、第四通道门控和 FP16 历史截断的工程参考。此处以 PyTorch 实现，另有自定义可信度、固定噪声和可见性规则，不声称复现全部厂商后处理。
- [openNR](https://github.com/clshortfuse/openNR) 是不同的 Windows 兼容性研究，未使用其二进制或构建产物。现有社区工作不支持把本项目称作首个兼容实现。
- [NVIDIA RTX SDK 许可](https://github.com/NVIDIA/DLSS/blob/main/LICENSE.txt) 第 4 节包含逆向、修改和技术限制相关条款。上游代码许可不覆盖 NVIDIA 模型。需另核对实际 DLL 来源、适用许可、权重使用及样片对外展示权限。自备文件不等于授权。本包没有授予 NVIDIA 资产的任何权利，未作发布或商用许可判断。

重建本项目 wheel：`SOURCE_DATE_EPOCH=1767225600 uv build --wheel`。上游代码 wheel 可在上述固定提交单独 `uv build --wheel`，重建产物的 ZIP 时间戳、构建工具版本和哈希可能变化。复现测试时优先核对所附 wheel 的 SHA-256。
