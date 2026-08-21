#!/usr/bin/env bash
# Qwen3.8-27B 简单解码速度测试：测量生成 N 个 token 的吞吐
# 用法: bash scripts/bench.sh [http://127.0.0.1:8080] [max_tokens]
set -euo pipefail

BASE_URL="${1:-http://127.0.0.1:8080}"
MAX_TOKENS="${2:-200}"
MODEL="${MODEL:-Qwen3.8-27B}"

curl -fsS "${BASE_URL}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [
      {\"role\": \"user\", \"content\": \"写一段关于人工智能发展的文章，大约 ${MAX_TOKENS} 字。\"}
    ],
    \"max_tokens\": ${MAX_TOKENS},
    \"temperature\": 0.7,
    \"stream\": true
  }" | python3 -c "
import sys, json, time
start = time.time()
n = 0
first_tok = None
for line in sys.stdin:
    line = line.strip()
    if not line.startswith('data:'):
        continue
    payload = line[5:].strip()
    if payload == '[DONE]':
        break
    d = json.loads(payload)
    delta = d.get('choices', [{}])[0].get('delta', {})
    c = delta.get('content') or ''
    r = delta.get('reasoning_content') or ''
    if c:
        if first_tok is None:
            first_tok = time.time()
        n += 1
elapsed = time.time() - start
print(f'生成 tokens: {n}')
print(f'总耗时: {elapsed:.2f}s')
if n > 0 and first_tok is not None:
    decode = elapsed - (first_tok - start)
    print(f'TTFT(首个内容token): {(first_tok-start):.2f}s')
    print(f'解码吞吐: {n/decode:.1f} tok/s')
"
