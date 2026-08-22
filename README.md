# Qwen3.8-27B-UD-Q4_K_XL — Docker + GPU 部署文档

> 本文档综合分析参考仓库 **`Qwen3.8-27B-UD-Q4_K_XL-L4`**（GPU 优化）与 **`qwen3.8-gguf-deploy`**（CPU 企业套件），
> 并在本机（2× RTX 3090）上实现了「Docker + GPU」的部署方案。本目录即独立可发布的 GitHub 部署仓库（自包含，Dockerfile 构建时自动拉取 llama.cpp）。

---

## 1. 目标与结论

| 项目 | 内容 |
| --- | --- |
| 模型 | `models/Qwen3.8-27B-UD-Q4_K_XL.gguf`（17.5 GiB，Unsloth Dynamic v3.0） |
| 多模态 | `models/mmproj-F16.gguf`（927 MiB，视觉投影器，**默认启用**） |
| 推理引擎 | llama.cpp `70aff2525`（= `70aff25250075bf23b533c207b55168a4f926350`，master，2026-08-20），CUDA 编译（默认多架构 sm_70/75/80/86/89/90，`CUDA_ARCHS` 可覆盖） |
| 部署方式 | **Docker + GPU**（nvidia-container-toolkit 直通，两张 RTX 3090 选一） |
| 投机解码 | 原生 MTP（`--spec-type draft-mtp`），无需额外下载草稿头；DFlash 2 实测负收益（§9.1） |
| 服务接口 | OpenAI 兼容 API `http://<host>:8080/v1`，Prometheus `/metrics` |
| 代码位置 | `Dockerfile`、`docker-compose.yml`、`scripts/`（仓库根目录） |

**一句话**：用最近版 llama.cpp 的 CUDA 构建，在容器里全量把模型放进 24 GB 显存，以 3090 的 936 GB/s 内存带宽获得远高于 CPU 方案的推理吞吐，并保留多模态、投机解码与 OpenAI 兼容接口。

---

## 2. 两个参考仓库的综合分析

两个仓库服务于同一模型、同一推理框架（llama.cpp），但硬件路径与工程取向截然不同。本文部署吸收了两者各自的优点。

| 维度 | `Qwen3.8-27B-UD-Q4_K_XL-L4` | `qwen3.8-gguf-deploy` |
| --- | --- | --- |
| **硬件路径** | NVIDIA **L4 24 GB**（300 GB/s，72 W 功耗墙） | 纯 **CPU**（AVX2 + DDR4 ~20 GB/s） |
| **推理引擎** | 打补丁的 llama.cpp（PR #27342 + `patches/0001`） | llama.cpp 官方 **b10431** 预编译 AVX2 版 |
| **部署机制** | GCP g2 实例 + **systemd** 单元 | 本机 **systemd**（qwen-server / sentinel / cpu-performance 三服务） |
| **投机解码** | DFlash 2 块扩散草稿头（`Q4_K_M`，n-max 7） | 原生 MTP 草稿头（n-max 2） |
| **量化 KV** | `q4_0`（`--cache-type-k/v q4_0`） | `q4_0` |
| **上下文** | `--fit` 自动规划，最高 ~226k | 固定 65,536 |
| **性能** | ~33–38 tok/s（L4）；README 推算 3090 上 ~100 tok/s | ~2.22 tok/s |
| **内存控制** | `--fit-target` 预留显存余量 | mmap+mlock + cgroups v2（MemoryHigh/Max、CPUQuota） |
| **高可用** | 无守护（GCP 重启策略） | `qwen-sentinel` 自愈看门狗（20s 探测、自动重启、缓存回收） |
| **多模态** | 支持（原生视觉） | 支持（mmproj） |
| **评测工具** | `bench.sh` / `verify-quality.sh`（7 类负载 + 40 题正确性） | `qwen-admin test`（单次流式冒烟） |

### 2.1 结论一：本模型是「混合注意力」架构，所以 27B 才能塞进 24 GB

模型 64 层中只有 16 层（`full_attention_interval=4`）维护 KV 缓存，其余 48 层是线性注意力（Gated DeltaNet）。
因此上下文开销约为同尺寸稠密模型的 1/4，这是 24 GB 显存能跑 27B 的根本原因。

### 2.2 结论二：吞吐的上限是内存带宽，不是算力

- 每次前向要读 15.75 GiB 权重，**解码是内存带宽受限**。
- L4 300 GB/s 上限 → 该仓库实测 33–38 tok/s；RTX 3090 有 **936 GB/s（3.12×）** → 单纯按带宽外推可到 ~100 tok/s（**上限估算**，实测与原因见 §7：约 42 tok/s）。
- 这就是为什么本部署选择 GPU 直通而不是沿用 CPU 方案：CPU 路径的 ~2 tok/s 是 DDR4 带宽的硬天花板，GPU 实测约 42 tok/s，提升约 **19×**。

### 2.3 结论三：两个仓库的做法各有所长，本部署分别借鉴

| 借鉴来源 | 采用的内容 | 落点 |
| --- | --- | --- |
| L4 仓库 | `--fit` 自动规划上下文、`q4_0` KV、`-ub 256`、`--flash-attn on`、`--jinja --tools all --metrics` | compose 命令 |
| L4 仓库 | 显式 `CMAKE_CUDA_ARCHITECTURES` 编译、`--spec-draft-n-max` 深度设置 | Dockerfile / compose |
| gguf-deploy | OpenAI 兼容接口、`q4_0` KV、简单可复现的部署 | compose / 脚本 |
| gguf-deploy | 自愈看门狗思想 | compose `restart: unless-stopped` + `healthcheck` |

**本部署与两仓库的关键差异**：一是用 **Docker** 而不是 systemd（容器化、可复现、与其它用户任务隔离）；二是按 **CUDA 多架构**编译（`CUDA_ARCHS` 可覆盖，默认覆盖 V100/A100/3090/L4/H100 等常见卡）；三是默认用**原生 MTP**（无需下载草稿头），DFlash 2 已按 L4 仓库配置实测验证（见 §9.1），在本机 3090 上负收益故不采用。

---

## 3. 环境勘察（本机实测）

| 项 | 实测值 |
| --- | --- |
| GPU | 2× NVIDIA GeForce RTX 3090（24 GiB，Ampere sm_86） |
| 驱动 / CUDA | 570.133.07 / CUDA 12.8（`nvidia-smi`） |
| Docker | 20.10.15，Compose v2.10.2 |
| nvidia-container-toolkit | 1.13.5（`nvidia-ctk` / `nvidia-container-runtime` 均已安装） |
| GPU 直通验证 | `docker run --rm --gpus all ubuntu:22.04 nvidia-smi` ✅ 识别两张卡 |
| 网络 | docker.io 直连超时；GitHub/HF/archive.ubuntu.com 可达；内网仓库 `hub.glodon.com` 可达 |
| 基础镜像 | `nvidia/cuda:12.6.3-cudnn-devel-ubuntu24.04`（本地已缓存，无需拉取） |

> **重要**：Docker 的 `--gpus` 无需在 `/etc/docker/daemon.json` 注册 `nvidia` runtime 即可工作
> （20.10 内置 device request 机制）。因此**不需要重启 docker daemon**，不影响机器上其它正在运行的容器。

---

## 4. 目录结构

`qwen3.8-27B-deploy/` 即 GitHub 仓库根目录，自包含、可复现（Dockerfile 构建时从 GitHub 拉取 llama.cpp）。

```
qwen3.8-27B-deploy/             # ← 本目录就是可发布的 GitHub 部署仓库
├── Dockerfile                  # CUDA(多架构) llama-server 镜像（构建时 git fetch llama.cpp）
├── docker-compose.yml          # 编排：GPU、挂载、端口、healthcheck、启动命令
├── scripts/
│   ├── start.sh                # 一键启动（构建→启动→等健康→状态汇总）
│   ├── smoke-test.sh           # 一次推理冒烟测试
│   └── bench.sh                # 流式吞吐测试
├── README.md                   # 本文档
├── .dockerignore               # 构建上下文排除
├── .gitignore                  # 提交排除（models/、llama.cpp/、构建产物等）
└── models/                     # 模型权重（17.5 GiB GGUF + mmproj），运行时只读挂载（.gitignore 排除）
```

> 模型目录通过 `MODELS_DIR` 环境变量指定（默认 `./models`，即本部署目录下的 `models/`）。
> 模型可用脚本一键下载（ModelScope，支持断点续传，可按目标分别下载）：
>
> ```bash
> bash scripts/download-models.sh            # 全部：主模型 + mmproj + DFlash2 → ./models/
> bash scripts/download-models.sh main       # 只下主模型 + mmproj
> bash scripts/download-models.sh dflash     # 只下 DFlash2 草稿头（§9.1，可选）
> ```

---

## 5. 构建镜像

```bash
# 在仓库根目录执行；构建上下文 = 本目录；Dockerfile 构建时自动 git fetch llama.cpp commit
# 注意：LLAMA_CPP_COMMIT 必须用完整 40 位 SHA（缩写会报 "couldn't find remote ref"）；
#       CUDA_ARCHS 的分号必须加引号（否则 bash 会拆成多条命令，docker build 直接报错）
docker build -f Dockerfile \
  --build-arg LLAMA_CPP_COMMIT=70aff25250075bf23b533c207b55168a4f926350 \
  --build-arg "CUDA_ARCHS=70;75;80;86;89;90" \
  -t qwen3.8-27b-llamacpp:latest .
# 或直接走 start.sh --build（CUDA_ARCHS 默认同上）
```

构建要点（详见 `Dockerfile` 注释）：

1. **源码自包含**：Dockerfile 在构建阶段 `git init + git fetch --depth 1` 拉取固定 commit 的 llama.cpp（无需本地源码、无子模块）。任何人 clone 本仓库即可构建；构建期需能访问 GitHub。
2. **基础镜像** `nvidia/cuda:12.6.3-cudnn-devel-ubuntu24.04`：本地已有，`FROM` 时不触发拉取。
3. **CUDA 架构** `-DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}"`（默认 `70;75;80;86;89;90`）：容器内没有可见 GPU，`-arch=native` 探测不到，必须显式指定。多架构默认让同一镜像可在 V100/T4/A100/3090/L4/H100 等常见卡上运行；只在单一型号 GPU 上部署时，可用 `CUDA_ARCHS=86`（或 80/89/90 等）缩小编译范围加速构建，例如 `CUDA_ARCHS=86 bash scripts/start.sh --build`。
4. **只编译 server**：`-DLLAMA_BUILD_SERVER=ON`。注意不能把 `-DLLAMA_BUILD_EXAMPLES=OFF`（/tools）一起关——`llama-server` 目标挂在 examples 门下，关掉后 `cmake --build --target llama-server` 会报 `No rule to make target`。只关 tests 即可。
5. **Flash Attention 支持量化 KV**：`-DGGML_CUDA_FA_ALL_QUANTS=ON`（配合 `q4_0` KV）。
6. **驱动 stub 链接**：构建期容器内无 GPU，链接 `llama-server` 时 `libcuda.so.1` 找不到（报 `undefined reference to cuMem*`）；在 CUDA stubs 目录补该符号链接，并加 `-DCMAKE_{EXE,SHARED}_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/lib64/stubs"` 即可。运行时由 nvidia-container-toolkit 挂载宿主真实驱动，stub 不参与。
7. **模型不打进镜像**：权重不进入构建上下文，通过 `volumes: ${MODELS_DIR:-../models}:/models:ro` 在运行时只读挂载。
8. 编译耗时约 10–20 分钟（`CMAKE_BUILD_PARALLEL_LEVEL=16`）。

---

## 6. 启动服务

### 6.1 一键启动（推荐）

```bash
# 在仓库任意目录执行：自动构建（镜像缺失时）→ 启动 → 等待健康 → 状态汇总
bash scripts/start.sh

# 可选参数
bash scripts/start.sh --build        # 强制重新构建镜像后启动
bash scripts/start.sh --gpu 1        # 使用 GPU 1（默认 0）
bash scripts/start.sh --port 9000    # 对外端口（默认 8080）
bash scripts/start.sh --smoke        # 启动完成后自动跑一次冒烟测试
# 环境变量等效写法：GPU_ID=1 PORT=9000 MODELS_DIR=/path/models bash scripts/start.sh
```

### 6.2 手动步骤

```bash
# 在仓库根目录执行；默认使用 GPU 0，如需 GPU 1：GPU_ID=1
docker compose up -d

# 查看日志（首次加载模型会看到 LLM load 进度）
docker compose logs -f
```

`docker-compose.yml` 关键配置逐条说明：

| 配置 | 值 | 说明 |
| --- | --- | --- |
| `deploy.resources.reservations.devices` | `driver: nvidia, device_ids: ["0"], capabilities: [gpu]` | 与 `--gpus device=0` 等效，选一张 3090 |
| `NVIDIA_VISIBLE_DEVICES` | `${GPU_ID:-0}` | nvidia-container-toolkit 环境变量（双保险） |
| `volumes` | `${MODELS_DIR:-../models}:/models:ro` | 权重只读挂载，不打进镜像 |
| `ports` | `${PORT:-8080}:8080` | OpenAI API 对外端口 |
| `healthcheck` | `curl /health` | 30 次 × 10s，加载模型期间不计失败 |
| `restart` | `unless-stopped` | 容器异常退出自动拉起 |

### llama-server 启动参数

```bash
llama-server \
  --model  /models/Qwen3.8-27B-UD-Q4_K_XL.gguf \
  --mmproj /models/mmproj-F16.gguf \        # 多模态：默认启用，支持图片输入
  --host 0.0.0.0 --port 8080 \
  --alias Qwen3.8-27B,Qwen3.8-27B-UD-Q4KXL \
  --jinja --tools all --metrics \            # Jinja 模板 / 工具调用 / Prometheus 指标
  --parallel 1 --flash-attn on \
  --fit on --fit-target 768 \                # 自动规划上下文，预留 768 MiB 显存余量
  -b 2048 -ub 256 \                          # 批处理大小 / 微批
  --cache-type-k q4_0 --cache-type-v q4_0 \  # 量化 KV，换取更大上下文
  --load-mode none \                        # 全量读入内存（旧 --no-mmap 的当前写法）
  --spec-type draft-mtp --spec-draft-n-max 5 # 原生 MTP 投机解码，草稿深度 5
```

> **`--fit` 说明**：让 llama.cpp 按显存自动决定 `-ngl`（全量卸载）和上下文长度，避免手动 `-c` 把显存撑爆。
> `--fit-target 768` 表示加载后至少预留 768 MiB，用于解码期计算图缓冲，防止运行中途 `cudaMalloc` 失败。

---

## 7. 验证

```bash
# 1) 健康检查
curl -fsS http://127.0.0.1:8080/health        # -> {"status":"ok"}

# 2) 冒烟测试（一次推理）
bash scripts/smoke-test.sh

# 3) 吞吐测试（流式，可指定 token 数）
bash scripts/bench.sh http://127.0.0.1:8080 300

# 4) 直接 API 调用
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3.8-27B",
    "messages": [{"role": "user", "content": "17*23 等于多少？"}],
    "max_tokens": 600, "temperature": 0
  }'
```

响应中 `reasoning_content` 为思考过程，`content` 为最终回答。若 `max_tokens` 很小，思考会吃掉全部预算导致 `content` 为空——建议 ≥512，或按请求关闭思考：

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B",
       "messages":[{"role":"user","content":"解释一下量子纠缠"}],
       "chat_template_kwargs":{"enable_thinking":false}}'
```

### 性能实测

| 指标 | 本机实测（2026-08-21，GPU 0） |
| --- | --- |
| 解码吞吐 | **~42 tok/s**（流式实测，GPU 满载 95–98%、~340 W） |
| 首内容 token | **~1.2 s**（关闭思考）；1.7–2.4 s（含思考阶段） |
| 上下文槽位 | **130,816**（`--fit` 自动规划，`/props` 的 `n_ctx_slot`） |
| 显存占用 | 22,531 / 24,576 MiB（模型 + q4_0 KV + mmproj，余 ~2 GiB） |
| 投机解码 | MTP 已启用（draft acceptance 0.28–0.33，mean len 2.4–2.6） |

> **关于 ~100 tok/s 的预期**：L4 仓库按带宽外推的数值是上限估算，实测约 42 tok/s。原因：① 单 pass 解码受 936 GB/s 带宽约束的理论上限即 ~50 tok/s（17.5 GiB 权重一次读满）；② 混合注意力中的 GDN/Flash-Attn 内核与 MTP 草稿路径有计算/延迟开销；③ 原生 MTP 与目标同模型、同权重，草稿生成的读带宽基本抵消其投机收益——本机 A/B 实测 **MTP ≈ 不开投机（42.2 vs 42.5 tok/s）**，MTP 对吞吐几乎中性（不拖慢、略增显存），但可减少端侧等待抖动，故保留。L4 仓库自身实测 33–38 tok/s 也远低于其单 pass 带宽上限，同属此理。
> 对比 CPU 方案（~2.22 tok/s），GPU 实测约 **19×** 提升。

---

## 8. 运维

```bash
docker compose logs -f            # 实时日志
docker compose ps                 # 状态 / 健康
docker compose restart            # 重启
docker compose down               # 停止并删除容器（镜像保留）
docker compose down --rmi all     # 连镜像一起删

nvidia-smi                        # 查看 GPU 占用：模型 ~17 GiB + KV + mmproj
curl -s http://127.0.0.1:8080/metrics   # Prometheus 指标
curl -s http://127.0.0.1:8080/props     # 当前槽位/上下文配置
```

---

## 9. 进阶优化（可选）

### 9.1 DFlash 2 块扩散草稿头（实测验证：能加载，但 3090 上负收益，不采用）

L4 仓库最终采用 DFlash 2 草稿模型（`Q4_K_M`，约 1.14 GiB），在其 L4 卡上比原生 MTP 快 ~15%（35.99 vs 31.30 tok/s，GSM8K 上 accepted length 5.57）。
本部署按相同配置实测验证（2026-08-21，RTX 3090），结论：**能正常加载，但吞吐反而低于 MTP，故不切换**。以下记录完整构建与测试过程，供复现。

#### (1) 为什么 master 加载失败，需要 PR #27342

DFlash 2 的 GGUF 有 81 个 tensor，而 llama.cpp master（本部署 `70aff2525`）的 `dflash.cpp` 只创建 58 个（未实现 DFlash2 专属的 conv/selector 张量），加载即报错：

```
done_getting_tensors: wrong number of tensors; expected 81, got 58
```

DFlash2 支持在**未合入的 PR #27342**（头 commit `5ecbe1a`，标题 "support DFlash2"），L4 仓库正是构建该 PR 分支；其 `dflash.cpp` 恰好补上缺失的 23 个张量，与文件对齐。

> **补丁无关性**：L4 的两个补丁（`0001-mmvq-runtime-crossover`、`0002-adaptive-draft-depth`）是 L4 卡专属的内核性能调优，与加载无关；失败纯粹是 master 缺 PR #27342 的 DFlash2 张量支持。

#### (2) 构建 DFlash2 镜像（独立 tag，不影响现有 MTP 镜像）

现有 Dockerfile 已支持任意 commit SHA（`LLAMA_CPP_COMMIT` build-arg），直接以 PR #27342 头构建即可：

```bash
# 完整 40 位 SHA；CUDA_ARCHS 保持默认多架构（注意分号需引号包裹）
docker build -f Dockerfile \
  --build-arg "LLAMA_CPP_COMMIT=5ecbe1ac17ec0484c5b44af0bd580cdc9c428ed4" \
  --build-arg "CUDA_ARCHS=70;75;80;86;89;90" \
  -t qwen3.8-27b-llamacpp:dflash .
```

编译约 10–60 分钟（取决于 `CUDA_ARCHS`）。编译出的 `llama-server` 同时保留 master 上的全部功能（MTP、多模态、`--fit`、量化 KV 等），仅投机类型多了 `draft-dflash`。

#### (3) 在 GPU 1 上验证加载 + 测速

草稿头：`models/Qwen3.8-27B-DFlash2-Q4_K_M.gguf`（1.14 GB）。
与 L4 所用 `incoai/Qwen3.8-27B-DFlash2-GGUF` 为同一文件（sha256 一致 `18a380ef…0594`）。
HF 直连不通时可用镜像站：`https://hf-mirror.com/incoai/Qwen3.8-27B-DFlash2-GGUF/resolve/main/Qwen3.8-27B-DFlash2-Q4_K_M.gguf`。

```bash
docker run -d --name dflash-test --gpus "device=1" \
  -v "${MODELS_DIR}:/models:ro" -p 18080:8080 \
  qwen3.8-27b-llamacpp:dflash \
  llama-server --model /models/Qwen3.8-27B-UD-Q4_K_XL.gguf \
  --mmproj /models/mmproj-F16.gguf --host 0.0.0.0 --port 8080 \
  --jinja --tools all --metrics --parallel 1 --flash-attn on \
  --fit on --fit-target 768 -b 2048 -ub 256 \
  --cache-type-k q4_0 --cache-type-v q4_0 --load-mode none \
  --spec-type draft-dflash --spec-draft-model /models/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --spec-draft-ngl 99 --spec-draft-n-max 7 --spec-draft-n-min 1 --spec-draft-p-min 0.0
```

加载成功标志（日志）：

```
loading draft model '/models/Qwen3.8-27B-DFlash2-Q4_K_M.gguf'
adding speculative implementation 'draft-dflash'
- n_max=7, n_min=1, p_min=0.00
- block_size=8, mask_token_id=248070, n_extract=5
```

#### (4) 实测结果（同一张 RTX 3090，受控 A/B）

| 配置 | 解码吞吐 | 投机 acceptance（接受 draft token / 轮） |
| --- | --- | --- |
| **MTP**（当前生产配置） | **50.4 tok/s** | 1.72 |
| DFlash 2（PR #27342，n-max 7） | 37.5 tok/s | 1.60 |

- 对比方法：同一英文 prompt、关闭思考、temp 0、max_tokens 300，两台服务各自独立跑（吞吐为控制变量后的对比，与 §7 含思考的真实负载绝对值不同，**比值才有意义**）。
- 中文常规 prompt（含思考）下 DFlash 2 同样更慢：29.9 vs 38–40 tok/s。
- **为什么慢**：两者 acceptance 几乎相同（1.6 vs 1.7），DFlash 2 的**整块前向（7 token）+ 8 宽验证**开销大于其收益。
- **为什么 L4 赢、3090 输**：L4 带宽受限（300 GB/s）目标解码慢，且基准含 GSM8K 型短 prompt（accepted length 可达 5+），高 acceptance 才能覆盖草稿开销；3090 带宽高（936 GB/s）MTP 已够快，DFlash 2 变成净负（同 L4 自述 EAGLE3「acceptance 可接受却比 MTP 慢」的现象）。

**结论：当前 RTX 3090 部署保持 MTP，不切换 DFlash 2。** 若未来使用低带宽 GPU、或主要跑短结构化 prompt，可再用 `qwen3.8-27b-llamacpp:dflash` 镜像重估。

### 9.2 其它可调项

| 项 | 建议 | 说明 |
| --- | --- | --- |
| `--fit-target` | 512–1792 | 越小上下文越大，越容易在解码期 OOM |
| `-ub` | 256 或 512 | 256 对大上下文更稳（计算图缓冲减半） |
| 第二张卡 | `GPU_ID=1` 再起一套 | 两卡并行各服务一套实例 |
| 镜像瘦身 | 多阶段构建 | 目前单阶段（cudnn-devel ~8 GB）；可把 CUDA runtime 库拷到 `ubuntu:24.04` 收成 ~2 GB |
| L4 补丁 | `GGML_MMVQ_MAX` 内核路由 | 仅对 L4 的窄批核选择优化，3090 上收益待实测 |

---

## 10. 故障排查

| 现象 | 排查 |
| --- | --- |
| 容器起不来 / `could not select device driver` | 确认 `nvidia-container-toolkit` 已装、`docker run --rm --gpus all ubuntu nvidia-smi` 可过 |
| `/health` 超时 | `docker compose logs`：首次要读 17.5 GiB，耐心等加载完成 |
| `CUDA error: out of memory` | 调大 `--fit-target`（如 1792）缩小上下文、或调小 `-ub`；关 ECC 无意义（3090 默认关） |
| 模型不被识别 | 主模型需 llama.cpp 支持 `qwen35` 架构（master 即可）；DFlash 2 草稿报 `expected 81, got 58` 需 PR #27342（见 §9.1） |
| 端口冲突 | `PORT=8000 docker compose up -d` 换端口 |
| 显存不够 | 去掉 `--mmproj`；或换更大 `--fit-target` 缩小上下文 |

---

## 11. 参考

- L4 优化仓库：`../Qwen3.8-27B-UD-Q4_K_XL-L4/`（GCP + systemd + DFlash2，含详尽成本模型与实测表）
- CPU 企业套件：`../qwen3.8-gguf-deploy/`（systemd + sentinel + mlock，~2.22 tok/s）
- 模型：https://huggingface.co/unsloth/Qwen3.8-27B-GGUF （UD-Q4_K_XL 2026-08-19 重建版）
- 引擎：https://github.com/ggml-org/llama.cpp （commit `70aff25250075bf23b533c207b55168a4f926350`）
- 架构说明：Qwen3.8 混合注意力（16/64 层全注意力 + Gated DeltaNet 线性注意力）

---

## 12. License（许可证）

本仓库只包含部署编排（`Dockerfile`、`docker-compose.yml`、`scripts/`、README），**不含模型权重**。
权重与引擎的许可证由各上游项目单独授予，使用前请自行核对是否符合你的用途。各依赖的许可证如下：

| 组件 | 角色 | 许可证 | 来源 |
| --- | --- | --- | --- |
| llama.cpp | 推理引擎（构建为 llama-server） | **MIT** | © 2023-2026 The ggml authors，[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) |
| Qwen3.8-27B | 基座模型 | **Apache-2.0** | Alibaba，[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) |
| `Qwen3.8-27B-UD-Q4_K_XL.gguf` + `mmproj-F16.gguf` | 量化权重 / 多模态投影器 | **Apache-2.0** | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)（GGUF 内 `general.license=apache-2.0`） |
| `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` | DFlash2 草稿头（§9.1，可选） | **Apache-2.0** | Inco AI，[incoai/Qwen3.8-27B-DFlash2-GGUF](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2-GGUF)（源 [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)，基于 Qwen3.8-27B） |
| `nvidia/cuda:12.6.3-cudnn-devel-ubuntu24.04` | 基础镜像 | NVIDIA CUDA 软件许可（EULA）+ Ubuntu（Canonical 及 OSS 组件） | [NVIDIA NGC](https://hub.docker.com/r/nvidia/cuda) |

说明：

- **Apache-2.0**（模型/权重）：允许商用、修改、分发，但须保留版权与许可声明（LLM 输出不要求，模型本身的重分发须附 LICENSE 与 NOTICE）。
- **MIT**（llama.cpp）：宽松许可，允许商用/修改/分发，须保留版权与许可声明。
- **基础镜像**：CUDA 组件受 NVIDIA 软件许可（EULA）约束；镜像内 Ubuntu 用户态组件遵循各自开源许可证。
- **本仓库自身代码**暂无独立 `LICENSE` 文件；发布前建议显式声明许可证（可参照 L4 参考仓库采用 Apache-2.0），其与上游模型/引擎许可证相互独立。
