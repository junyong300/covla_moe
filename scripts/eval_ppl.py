"""Evaluate perplexity of MoE student vs baselines.

Compares:
  1. SmolLM2-1.7B (dense baseline)
  2. MoE before distillation (upcycled)
  3. MoE after distillation
  4. Teacher (optional)

Also reports routing entropy and load balance metrics.

Usage:
    python scripts/eval_ppl.py --model experiments/moe_distilled/final
    python scripts/eval_ppl.py --model experiments/moe_distilled/final \
        --baseline HuggingFaceTB/SmolLM2-1.7B \
        --upcycled experiments/moe_upcycled
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, MixtralForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import get_eval_dataset
from src.routing_analysis import RoutingAnalyzer


def evaluate_model(model, eval_samples, device, model_name="model",
                   is_moe=False, routing_analyzer=None):
    """Evaluate perplexity and routing stats on eval samples."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    n_samples = 0

    with torch.no_grad():
        for i, sample in enumerate(eval_samples):
            input_ids = sample["input_ids"].unsqueeze(0).to(device)
            labels = sample["labels"].unsqueeze(0).to(device)

            # Clamp to vocab
            vocab_size = model.config.vocab_size
            input_ids = input_ids.clamp(0, vocab_size - 1)
            labels[labels >= vocab_size] = -100

            # Capture routing on first few samples
            capture = is_moe and routing_analyzer and i < 5
            if capture:
                routing_analyzer.enable()

            kwargs = {"input_ids": input_ids, "labels": labels}
            if is_moe:
                kwargs["output_router_logits"] = True
            outputs = model(**kwargs)

            if capture:
                routing_analyzer.analyze(step=i)
                routing_analyzer.disable()

            loss = outputs.loss
            seq_len = labels[labels != -100].numel()
            total_loss += loss.item() * seq_len
            total_tokens += seq_len
            n_samples += 1

    avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    ppl = torch.exp(torch.tensor(avg_loss)).item()

    return {
        "model": model_name,
        "loss": avg_loss,
        "ppl": ppl,
        "n_samples": n_samples,
        "n_tokens": total_tokens,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="MoE model to evaluate")
    parser.add_argument("--baseline", default=None, help="Dense baseline model")
    parser.add_argument("--upcycled", default=None, help="Upcycled MoE (before distillation)")
    parser.add_argument("--teacher", default=None, help="Teacher model")
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--output", default=None, help="Save results JSON")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load eval data using student tokenizer
    print(f"Loading eval dataset ({args.n_samples} samples, seq_len={args.seq_len})...")
    tokenizer_name = args.model
    eval_samples = get_eval_dataset(
        tokenizer_name=tokenizer_name,
        seq_len=args.seq_len,
        n_samples=args.n_samples,
    )
    print(f"  Loaded {len(eval_samples)} samples")

    results = []

    # --- Evaluate main model (MoE) ---
    print(f"\nEvaluating MoE: {args.model}")
    moe = MixtralForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16
    ).to(device)
    num_experts = moe.config.num_local_experts
    top_k = moe.config.num_experts_per_tok

    routing_analyzer = RoutingAnalyzer(
        moe, num_experts=num_experts, top_k=top_k
    )

    result = evaluate_model(
        moe, eval_samples, device,
        model_name=f"MoE ({args.model})",
        is_moe=True, routing_analyzer=routing_analyzer,
    )
    results.append(result)
    print(f"  Loss: {result['loss']:.4f}, PPL: {result['ppl']:.2f}")

    routing_analyzer.remove_hooks()
    del moe
    torch.cuda.empty_cache()

    # --- Evaluate dense baseline ---
    if args.baseline:
        print(f"\nEvaluating baseline: {args.baseline}")
        baseline = AutoModelForCausalLM.from_pretrained(
            args.baseline, torch_dtype=torch.bfloat16
        ).to(device)
        result = evaluate_model(
            baseline, eval_samples, device,
            model_name=f"Dense ({args.baseline})",
        )
        results.append(result)
        print(f"  Loss: {result['loss']:.4f}, PPL: {result['ppl']:.2f}")
        del baseline
        torch.cuda.empty_cache()

    # --- Evaluate upcycled (before distillation) ---
    if args.upcycled:
        print(f"\nEvaluating upcycled: {args.upcycled}")
        upcycled = MixtralForCausalLM.from_pretrained(
            args.upcycled, torch_dtype=torch.bfloat16
        ).to(device)
        result = evaluate_model(
            upcycled, eval_samples, device,
            model_name=f"MoE upcycled ({args.upcycled})",
            is_moe=True,
        )
        results.append(result)
        print(f"  Loss: {result['loss']:.4f}, PPL: {result['ppl']:.2f}")
        del upcycled
        torch.cuda.empty_cache()

    # --- Evaluate teacher ---
    if args.teacher:
        print(f"\nEvaluating teacher: {args.teacher}")
        teacher_model = AutoModelForCausalLM.from_pretrained(
            args.teacher, torch_dtype=torch.bfloat16
        ).to(device)
        result = evaluate_model(
            teacher_model, eval_samples, device,
            model_name=f"Teacher ({args.teacher})",
        )
        results.append(result)
        print(f"  Loss: {result['loss']:.4f}, PPL: {result['ppl']:.2f}")
        del teacher_model
        torch.cuda.empty_cache()

    # --- Summary ---
    print(f"\n{'='*60}")
    print(f"{'Model':<45} {'Loss':>8} {'PPL':>10}")
    print(f"{'-'*60}")
    for r in results:
        print(f"{r['model']:<45} {r['loss']:>8.4f} {r['ppl']:>10.2f}")
    print(f"{'='*60}")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
