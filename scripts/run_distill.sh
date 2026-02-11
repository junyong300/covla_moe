#!/bin/bash
# MoE Distillation Launcher
#
# Student: SmolLM2-1.7B → 5-expert top-2 MoE (~6.6B total, ~3B active)
# Teacher: GPT-OSS-20B (optional, cross-tokenizer)
#
# Usage:
#   bash scripts/run_distill.sh                    # CE-only baseline (no teacher)
#   bash scripts/run_distill.sh --with-teacher      # Online distillation with teacher
#   bash scripts/run_distill.sh --max-steps 100     # Smoke test
#   bash scripts/run_distill.sh --upcycle-only      # Just upcycle, don't train

set -euo pipefail
cd "$(dirname "$0")/.."

# ─── Configuration ───────────────────────────────────────────────────────────
DENSE_MODEL="${DENSE_MODEL:-HuggingFaceTB/SmolLM2-1.7B}"
TEACHER_MODEL="${TEACHER_MODEL:-openai/gpt-oss-20b}"
NUM_EXPERTS="${NUM_EXPERTS:-5}"
TOP_K="${TOP_K:-2}"

UPCYCLED_PATH="experiments/moe_upcycled"
OUTPUT_PATH="experiments/moe_distilled"

GPUS="${GPUS:-$(nvidia-smi -L 2>/dev/null | wc -l)}"
GPUS="${GPUS:-1}"

BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
LR="${LR:-2e-4}"
MAX_STEPS="${MAX_STEPS:-3800}"
WARMUP="${WARMUP:-1000}"
SEQ_LEN="${SEQ_LEN:-2048}"

# ─── NCCL configuration ─────────────────────────────────────────────────────
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN
export NCCL_P2P_DISABLE=1
export NCCL_CUMEM_ENABLE=0
export NCCL_ALGO=Ring
export NCCL_IB_DISABLE=1
export NCCL_TIMEOUT=1800
export TORCH_NCCL_BLOCKING_WAIT=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

# ─── Parse arguments ────────────────────────────────────────────────────────
USE_TEACHER=false
UPCYCLE_ONLY=false
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --with-teacher)
            USE_TEACHER=true
            shift
            ;;
        --upcycle-only)
            UPCYCLE_ONLY=true
            shift
            ;;
        --max-steps)
            MAX_STEPS="$2"
            shift 2
            ;;
        --gpus)
            GPUS="$2"
            shift 2
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

echo "============================================================"
echo "MoE Distillation"
echo "============================================================"
echo "  Dense base:  ${DENSE_MODEL}"
echo "  Experts:     ${NUM_EXPERTS} (top-${TOP_K})"
echo "  Teacher:     ${USE_TEACHER:+${TEACHER_MODEL}}${USE_TEACHER:- none (CE-only)}"
echo "  GPUs:        ${GPUS}"
echo "  Batch:       ${BATCH_SIZE}/GPU × ${GRAD_ACCUM} accum × ${GPUS} GPU = $((BATCH_SIZE * GRAD_ACCUM * GPUS))"
echo "  Max steps:   ${MAX_STEPS}"
echo "  Seq len:     ${SEQ_LEN}"
echo "============================================================"

# ─── Step 1: Upcycle if needed ───────────────────────────────────────────────
if [ ! -d "${UPCYCLED_PATH}" ] || [ ! -f "${UPCYCLED_PATH}/config.json" ]; then
    echo ""
    echo ">>> Upcycling ${DENSE_MODEL} → ${NUM_EXPERTS}-expert MoE..."
    python scripts/upcycle.py \
        --dense-model "${DENSE_MODEL}" \
        --output "${UPCYCLED_PATH}" \
        --num-experts "${NUM_EXPERTS}" \
        --top-k "${TOP_K}" \
        --verify
    echo ">>> Upcycling complete!"
else
    echo ""
    echo ">>> Upcycled model found at ${UPCYCLED_PATH}, skipping upcycle."
fi

if [ "${UPCYCLE_ONLY}" = true ]; then
    echo ">>> --upcycle-only flag set, stopping here."
    exit 0
fi

# ─── Step 2: Distillation training ──────────────────────────────────────────
echo ""
echo ">>> Starting distillation training..."

TRAIN_ARGS=(
    --student "${UPCYCLED_PATH}"
    --output "${OUTPUT_PATH}"
    --batch-size "${BATCH_SIZE}"
    --grad-accum "${GRAD_ACCUM}"
    --lr "${LR}"
    --warmup-steps "${WARMUP}"
    --max-steps "${MAX_STEPS}"
    --seq-len "${SEQ_LEN}"
    --deepspeed_config configs/deepspeed_zero2.json
)

if [ "${USE_TEACHER}" = true ]; then
    TRAIN_ARGS+=(--teacher "${TEACHER_MODEL}")
fi

TRAIN_ARGS+=("${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}")

if [ "${GPUS}" -eq 1 ]; then
    python scripts/train_distill.py "${TRAIN_ARGS[@]}"
else
    deepspeed --num_gpus="${GPUS}" scripts/train_distill.py "${TRAIN_ARGS[@]}"
fi

echo ""
echo ">>> Training complete! Output: ${OUTPUT_PATH}"

# ─── Step 3: Evaluate ───────────────────────────────────────────────────────
echo ""
echo ">>> Running perplexity evaluation..."
python scripts/eval_ppl.py \
    --model "${OUTPUT_PATH}/final" \
    --baseline "${DENSE_MODEL}" \
    --upcycled "${UPCYCLED_PATH}" \
    --output "${OUTPUT_PATH}/eval_results.json"

echo ""
echo ">>> Done! Results at ${OUTPUT_PATH}/eval_results.json"
