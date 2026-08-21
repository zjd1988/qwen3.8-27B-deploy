# ==============================================================================
# Qwen3.8-27B-UD-Q4_K_XL — llama.cpp CUDA 推理服务器镜像
#
# 基础镜像 : nvidia/cuda:12.6.3-cudnn-devel-ubuntu24.04（本地已缓存，无需拉取）
# 目标硬件 : 常见 NVIDIA 服务器/桌面 GPU（默认多架构 sm_70/75/80/86/89/90，可经 CUDA_ARCHS 覆盖）
# 构建内容 : llama-server（GGML_CUDA=ON，按 CUDA_ARCHS 编译，仅编译 server 目标）
# 源码获取 : 构建时从 GitHub 浅取固定 commit 的 llama.cpp（仓库自包含，可复现）
# 使用方式 : 见 docker-compose.yml；模型权重通过 volume 挂载，不打进镜像
#
# 说明：
#   * 容器构建阶段没有可见的 GPU，nvcc 的 `-arch=native` 探测不到卡，
#     因此必须显式指定 -DCMAKE_CUDA_ARCHITECTURES（经 ARG CUDA_ARCHS 传入）。
#   * 默认 CUDA_ARCHS=70;75;80;86;89;90 覆盖 V100/T4/A100/3090/L4/H100 等常见卡；
#     仅在单卡环境部署时可用 --build-arg CUDA_ARCHS=86 之类缩小编译范围以加快构建。
#   * GGML_CUDA_FA_ALL_QUANTS=ON：让 Flash Attention 支持量化 KV（q4_0）缓存。
#   * 运行时通过 nvidia-container-toolkit（docker run --gpus / compose devices）
#     注入驱动库，镜像内只需 CUDA runtime 库（基础镜像自带）。
#   * llama.cpp 无 git 子模块，浅取单个 commit 即可，无需 --recurse-submodules。
# ==============================================================================
FROM nvidia/cuda:12.6.3-cudnn-devel-ubuntu24.04

# 固定 llama.cpp commit（构建时经 git fetch 取回，同时写入镜像 LABEL）
# 注意：git fetch 按 SHA 拉取需要完整 40 位（缩写 SHA 会报 "couldn't find remote ref"）
ARG LLAMA_CPP_COMMIT=70aff25250075bf23b533c207b55168a4f926350

# CUDA 架构（分号分隔的多架构列表，覆盖常见服务器/桌面 GPU；单卡环境可覆盖加速构建）
# 注意：传给 cmake 时须加引号，否则 shell 会把分号当作命令分隔符
ARG CUDA_ARCHS=70;75;80;86;89;90

LABEL org.opencontainers.image.source="https://github.com/ggml-org/llama.cpp" \
      llama.cpp.commit="${LLAMA_CPP_COMMIT}" \
      description="llama.cpp CUDA (multi-arch) llama-server for Qwen3.8-27B-UD-Q4_K_XL"

ENV DEBIAN_FRONTEND=noninteractive \
    CMAKE_BUILD_PARALLEL_LEVEL=16

# 安装构建与运行时依赖（archive.ubuntu.com 可达）
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential \
      cmake \
      git \
      pkg-config \
      curl \
      ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# 构建时从 GitHub 浅取固定 commit 的 llama.cpp 源码（仓库自包含，无需本地源码）
WORKDIR /opt/llama.cpp
RUN git init -q . \
 && git remote add origin https://github.com/ggml-org/llama.cpp \
 && git fetch --depth 1 origin "${LLAMA_CPP_COMMIT}" \
 && git checkout -q FETCH_HEAD

# 编译 CUDA 版 llama-server（架构由 ARG CUDA_ARCHS 决定，默认多架构）
#
# 驱动 stub 说明：构建期容器内没有 GPU，libggml-cuda.so 链接 CUDA::cuda_driver 时会
# 记录 DT_NEEDED libcuda.so.1（driver 只提供 stubs/libcuda.so，其 SONAME 就是 .so.1）。
# 下游链接 llama-server 时 ld 找不到 libcuda.so.1 会报 "undefined reference to cuMem*"。
# 注意：-L 对传递依赖（shared lib 的 DT_NEEDED）无效，必须用 -rpath-link。
# 故在 stubs 目录补一个 libcuda.so.1 符号链接，并通过 -rpath-link 指向 stubs 目录。
# 运行时无需担心：nvidia-container-toolkit 会把宿主真实 libcuda.so.1 挂进容器并通过
# LD_LIBRARY_PATH 优先加载，stub 不会被用到。
RUN ln -sf libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 \
 && cmake -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON \
      -DGGML_CUDA_FA_ALL_QUANTS=ON \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
      -DGGML_NATIVE=OFF \
      -DLLAMA_CURL=OFF \
      -DGGML_CCACHE=OFF \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_SERVER=ON \
      -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
      -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
 && cmake --build build --target llama-server

ENV PATH="/opt/llama.cpp/build/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/llama.cpp/build/bin:${LD_LIBRARY_PATH:-}"

# nvidia-container-toolkit 环境变量（与 compose devices 互为备份）
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /opt/llama.cpp
# 不设 ENTRYPOINT，llama-server 及参数由 compose / docker run 显式传入，便于调试
CMD ["llama-server", "--help"]
