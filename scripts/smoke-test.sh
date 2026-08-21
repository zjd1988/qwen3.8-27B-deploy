#!/usr/bin/env bash
# Qwen3.8-27B 推理服务冒烟测试：向 /v1/chat/completions 发一次请求
set -euo pipefail

BASE_URL="${1:-http://127.0.0.1:8080}"
MODEL="${MODEL:-Qwen3.8-27B}"

echo "==> 健康检查: ${BASE_URL}/health"
curl -fsS "${BASE_URL}/health" && echo

echo "==> 推理请求: ${BASE_URL}/v1/chat/completions (model=${MODEL})"
curl -s "${BASE_URL}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [
      {\"role\": \"user\", \"content\": \"计算 17 * 23，只回答数字。\"}
    ],
    \"max_tokens\": 128,
    \"temperature\": 0
  }" | python3 -c "
import sys, json
try:
    d = json.load(sys.stdin)
    msg = d.get('choices', [{}])[0].get('message', {})
    print('reasoning_content:', (msg.get('reasoning_content') or '')[:200])
    print('content:', msg.get('content'))
except Exception as e:
    print('parse failed:', e)
    sys.exit(1)
"
