#!/usr/bin/env bash
# Bootstrap for the Lightning AI L4 GPU session: installs deps, starts the local vLLM
# OpenAI-compatible server, runs the 10-condition smoke test across all 3 arms, and only
# proceeds to the full 900-trial run if the smoke test passes cleanly.
#
# Usage: bash lightning_bootstrap.sh
# Env overrides: LOCAL_MODEL (default Qwen/Qwen2.5-3B-Instruct), GPU_MEM_UTIL (default 0.85)
set -euo pipefail

cd "$(dirname "$0")"

LOCAL_MODEL="${LOCAL_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
VLLM_LOG="vllm_server.log"

echo "=== Installing dependencies ==="
pip install -q -r requirements.txt

echo "=== Starting vLLM server (model: $LOCAL_MODEL) ==="
# --enable-auto-tool-choice + --tool-call-parser hermes: required for the tool-calling
# evaluator (evaluator.py / tools.py) to receive structured tool_calls back from the model.
python -m vllm.entrypoints.openai.api_server \
    --model "$LOCAL_MODEL" \
    --served-model-name "$LOCAL_MODEL" \
    --port 8000 \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!
echo "$VLLM_PID" > vllm_server.pid
echo "vLLM server PID: $VLLM_PID (logs: $VLLM_LOG, pid file: vllm_server.pid)"
# Deliberately no trap-kill here: the server should stay up between the smoke test and the
# full run so the full run doesn't re-pay model-load time. Stop it explicitly when done:
#   kill $(cat vllm_server.pid)

echo "=== Smoke test (10 conditions x 3 arms) ==="
python run_local_all.py --smoke

echo ""
echo "=== Smoke test complete. Inspect results/smoke_{baseline,anthropic,mem0}.jsonl above. ==="
echo "If the garbage-row / malformed-tool-call rate looks acceptable, run the full batch with:"
echo ""
echo "    python run_local_all.py"
echo ""
echo "(This script stops here deliberately -- the full 900-trial run is a separate,"
echo " explicit step so a bad smoke test never silently burns the GPU budget.)"
echo ""
echo "When fully done, stop the server with:  kill \$(cat vllm_server.pid)"
