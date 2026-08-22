#!/usr/bin/env bash
# ==============================================================================
# Qwen3.8-27B-UD-Q4_K_XL — 一键启动脚本
#
# 用法（在仓库任意目录执行均可）:
#   bash scripts/start.sh                            # 用已有镜像启动（无镜像则自动构建）
#   bash scripts/start.sh --build                    # 强制重新构建镜像后启动
#   bash scripts/start.sh --gpu 1                    # 使用 GPU 1（默认 0）
#   bash scripts/start.sh --port 9000                # 对外端口（默认 8080）
#   bash scripts/start.sh --smoke                    # 启动完成后自动跑一次冒烟测试
#
# 环境变量覆盖（与命令行等价）:
#   GPU_ID=1 PORT=9000 MODELS_DIR=/path/models CUDA_ARCHS=86 bash scripts/start.sh
# ==============================================================================
set -euo pipefail

# ---- 定位部署仓库根目录（脚本可放在 scripts/ 下任意位置运行） ----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

IMAGE="qwen3.8-27b-llamacpp:latest"
LLAMA_CPP_COMMIT="70aff25250075bf23b533c207b55168a4f926350"
CUDA_ARCHS="${CUDA_ARCHS:-70;75;80;86;89;90}"   # 默认多架构；单卡环境可覆盖如 86 以加速构建

GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-8080}"
MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"
DO_BUILD=0
DO_SMOKE=0

# ---- 解析命令行参数 ----
while [[ $# -gt 0 ]]; do
  case "$1" in
    --build|--rebuild)  DO_BUILD=1 ;;
    --gpu)   GPU_ID="$2"; shift ;;
    --port)  PORT="$2";  shift ;;
    --smoke) DO_SMOKE=1 ;;
    *) echo "未知参数: $1（支持 --build / --gpu N / --port N / --smoke）"; exit 1 ;;
  esac
  shift
done

# ---- 1. 构建镜像（--build 强制，或镜像缺失时自动构建） ----
if [[ "$DO_BUILD" -eq 1 ]] || ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
  echo "==> 构建镜像 ${IMAGE}（CUDA 编译约 10–60 分钟，取决于 CUDA_ARCHS=${CUDA_ARCHS}）..."
  docker build -f "${REPO_ROOT}/Dockerfile" \
    --build-arg LLAMA_CPP_COMMIT="${LLAMA_CPP_COMMIT}" \
    --build-arg CUDA_ARCHS="${CUDA_ARCHS}" \
    -t "${IMAGE}" "${REPO_ROOT}"
else
  echo "==> 使用已有镜像 ${IMAGE}"
fi

# ---- 2. 启动服务 ----
echo "==> 启动服务 (GPU ${GPU_ID}, 端口 ${PORT}, models=${MODELS_DIR})..."
cd "${REPO_ROOT}"
GPU_ID="${GPU_ID}" PORT="${PORT}" MODELS_DIR="${MODELS_DIR}" CUDA_ARCHS="${CUDA_ARCHS}" docker compose up -d

# ---- 3. 等待健康（首次加载 17.5 GiB 模型，最多等 300s） ----
echo -n "==> 等待服务就绪 http://127.0.0.1:${PORT}/health "
for i in $(seq 1 100); do
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "OK（${i}×3s）"
    HEALTH=1
    break
  fi
  echo -n "."
  sleep 3
done

if [[ -z "${HEALTH:-}" ]]; then
  echo
  echo "!!! 服务在 300s 内未就绪，请查看日志："
  echo "    docker compose -f ${REPO_ROOT}/docker-compose.yml logs -f"
  exit 1
fi

# ---- 4. 状态汇总 ----
echo
echo "==> 服务健康: $(curl -fsS "http://127.0.0.1:${PORT}/health")"
echo "==> GPU ${GPU_ID} 状态:"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv -i "${GPU_ID}"
PROPS_JSON="$(curl -fsS "http://127.0.0.1:${PORT}/props")"
MODEL_PATH="$(printf '%s' "${PROPS_JSON}" | python3 -c 'import sys,json; print(json.load(sys.stdin)["model_path"])')"
TOTAL_SLOTS="$(printf '%s' "${PROPS_JSON}" | python3 -c 'import sys,json; print(json.load(sys.stdin)["total_slots"])')"
echo "==> 模型: ${MODEL_PATH} (slots=${TOTAL_SLOTS})"

# ---- 5. 可选冒烟测试 ----
if [[ "$DO_SMOKE" -eq 1 ]]; then
  echo
  echo "==> 冒烟测试:"
  bash "${SCRIPT_DIR}/smoke-test.sh" "http://127.0.0.1:${PORT}"
fi

echo
echo "✔ 启动完成. OpenAI 兼容接口: http://127.0.0.1:${PORT}/v1"
echo "  冒烟: bash scripts/smoke-test.sh http://127.0.0.1:${PORT}"
echo "  压测: bash scripts/bench.sh http://127.0.0.1:${PORT} 300"
