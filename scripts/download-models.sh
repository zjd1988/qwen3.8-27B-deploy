#!/usr/bin/env bash
# ==============================================================================
# 模型下载脚本（ModelScope）— Qwen3.8-27B-UD-Q4_K_XL + mmproj + DFlash2 草稿头
#
# 用法:
#   bash scripts/download-models.sh              # 下载全部（等价于 all）
#   bash scripts/download-models.sh main         # 只下载主模型 + mmproj
#   bash scripts/download-models.sh dflash       # 只下载 DFlash2 草稿头（§9.1，3090 负收益，可选）
#   bash scripts/download-models.sh main dflash
#   MODELS_DIR=/path/models bash scripts/download-models.sh all
#
# 前置: pip install modelscope
# 已存在的文件会跳过（modelscope 支持断点续传，重复执行安全）。
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"

command -v modelscope >/dev/null 2>&1 || {
  echo "!!! 未找到 modelscope CLI，请先安装: pip install modelscope"; exit 1;
}

dl_main() {
  echo "==> 下载 Qwen3.8-27B-UD-Q4_K_XL + mmproj-F16（unsloth/Qwen3.8-27B-GGUF）→ ${MODELS_DIR}/"
  modelscope download --model unsloth/Qwen3.8-27B-GGUF \
    Qwen3.8-27B-UD-Q4_K_XL.gguf mmproj-F16.gguf \
    --local_dir "${MODELS_DIR}"
}

dl_dflash() {
  echo "==> 下载 DFlash2 草稿头（incoai/Qwen3.8-27B-DFlash2-GGUF）→ ${MODELS_DIR}/"
  modelscope download --model incoai/Qwen3.8-27B-DFlash2-GGUF \
    Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
    --local_dir "${MODELS_DIR}"
}

# 无参数 = all
TARGETS=("${@:-all}")
for t in "${TARGETS[@]}"; do
  case "${t}" in
    all)    dl_main; dl_dflash ;;
    main)   dl_main ;;
    dflash) dl_dflash ;;
    *) echo "未知目标: ${t}（支持 all / main / dflash）"; exit 1 ;;
  esac
done

echo
echo "✔ 下载完成:"
ls -lh "${MODELS_DIR}/" | grep -v '^total\|^d'
