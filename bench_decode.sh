#!/bin/bash
# Baseline / A-B decode benchmark: counting prompt, 256 tokens, greedy.
# Usage: bench_decode.sh <label> <runs>
CLI=build/linux-hip/src/cli/r4dx-cli
MODEL=/mnt/ssd1tb/models/r4dx/qwen4-35b-a3b-unbound-w4a4.r4dx
TOK=/mnt/ssd1tb/models/r4dx/qwen4-35b-a3b-unbound-tokenizer
PROMPT="Count upwards in English words separated by commas, starting: one, two, three, four, five, six, seven, eight, nine, ten, and keep counting as far as you can without stopping:"
LABEL=${1:-base}
RUNS=${2:-3}
for ((i=1; i<=RUNS; i++)); do
  echo "=== [$LABEL] 1GPU run $i ==="
  R4DX_Q4_DEVICES=0,0 $CLI --model $MODEL --layout w4a4 --tokenizer-dir $TOK \
    --prompt "$PROMPT" --max-tokens 256 --temperature 0 --stats 2>&1 | grep -E "^\[stats\] (prefill|decode)|decode:" | tail -3
  echo "=== [$LABEL] TP2 run $i ==="
  $CLI --model $MODEL --layout w4a4 --tokenizer-dir $TOK --tp 2 \
    --prompt "$PROMPT" --max-tokens 256 --temperature 0 --stats 2>&1 | grep -E "^\[stats\] (prefill|decode)|decode:" | tail -3
done
