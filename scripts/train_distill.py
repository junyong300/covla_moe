"""MoE distillation training: SmolLM2-1.7B×5 student + GPT-OSS-20B teacher.

Supports two modes:
  1. Online distillation (KL + CE): teacher loaded alongside student, same tokenizer required
  2. CE-only pre-training: no teacher, standard causal LM + MoE load balancing

For cross-tokenizer distillation (GPT-OSS-20B → SmolLM2), use CE-only mode
with teacher-generated training data, or add a vocab projection layer.

Usage:
    # CE-only (MoE baseline, no teacher)
    deepspeed --num_gpus=8 scripts/train_distill.py \
        --student experiments/moe_upcycled \
        --output experiments/moe_distilled \
        --deepspeed configs/deepspeed_zero2.json

    # Online KL distillation (same-tokenizer teacher)
    deepspeed --num_gpus=8 scripts/train_distill.py \
        --student experiments/moe_upcycled \
        --teacher HuggingFaceTB/SmolLM2-1.7B \
        --output experiments/moe_distilled \
        --deepspeed configs/deepspeed_zero2.json
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import deepspeed

from transformers import AutoModelForCausalLM, AutoTokenizer, MixtralForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import get_train_dataset
from src.distill_loss import DistillationLoss
from src.routing_analysis import RoutingAnalyzer


def parse_args():
    parser = argparse.ArgumentParser()
    # Models
    parser.add_argument("--student", required=True, help="Path to upcycled MoE student")
    parser.add_argument("--teacher", default=None, help="Teacher model (None = CE-only mode)")
    parser.add_argument("--output", default="experiments/moe_distilled")
    # Data
    parser.add_argument("--single-dataset", default=None,
                        help="Use single dataset instead of SmolLM2 mix (for testing)")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit training samples (for smoke tests)")
    # Training
    parser.add_argument("--batch-size", type=int, default=4, help="Per-GPU micro batch")
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=3800,
                        help="Total optimizer steps (~2B tokens with default config)")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    # Distillation
    parser.add_argument("--alpha", type=float, default=0.5, help="KL weight (0 = CE only)")
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--aux-loss-weight", type=float, default=0.01)
    # Logging
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--routing-log-interval", type=int, default=100)
    # DeepSpeed
    parser.add_argument("--local_rank", type=int, default=-1)
    parser = deepspeed.add_config_arguments(parser)
    return parser.parse_args()


def resolve_deepspeed_config(args):
    """Fill in 'auto' values in DeepSpeed config."""
    with open(args.deepspeed_config, 'r') as f:
        ds_config = json.load(f)

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    total_batch = args.batch_size * args.grad_accum * world_size

    ds_config["train_micro_batch_size_per_gpu"] = args.batch_size
    ds_config["gradient_accumulation_steps"] = args.grad_accum
    ds_config["train_batch_size"] = total_batch
    ds_config["gradient_clipping"] = args.grad_clip

    # Optimizer
    if "optimizer" in ds_config:
        opt_params = ds_config["optimizer"]["params"]
        if opt_params.get("lr") == "auto":
            opt_params["lr"] = args.lr

    # Scheduler
    if "scheduler" in ds_config:
        sched_params = ds_config["scheduler"]["params"]
        if sched_params.get("warmup_num_steps") == "auto":
            sched_params["warmup_num_steps"] = args.warmup_steps
        if sched_params.get("total_num_steps") == "auto":
            sched_params["total_num_steps"] = args.max_steps
        if sched_params.get("warmup_max_lr") == "auto":
            sched_params["warmup_max_lr"] = args.lr
        if sched_params.get("warmup_min_lr") == "auto":
            sched_params["warmup_min_lr"] = args.lr * 0.01

    return ds_config


def main():
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))

    deepspeed.init_distributed()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    is_main = rank == 0
    use_teacher = args.teacher is not None

    if is_main:
        print(f"\n{'='*60}")
        print(f"MoE Distillation Training")
        print(f"{'='*60}")
        print(f"  Student: {args.student}")
        print(f"  Teacher: {args.teacher or 'None (CE-only mode)'}")
        print(f"  Mode: {'KL + CE distillation' if use_teacher else 'CE + MoE aux loss'}")
        print(f"  World size: {world_size}")
        print(f"  Effective batch: {args.batch_size} × {args.grad_accum} × {world_size} "
              f"= {args.batch_size * args.grad_accum * world_size}")
        print(f"  Max steps: {args.max_steps}")
        tokens_per_step = args.batch_size * args.grad_accum * world_size * args.seq_len
        print(f"  Tokens/step: {tokens_per_step:,}")
        print(f"  Total tokens: ~{tokens_per_step * args.max_steps / 1e9:.1f}B")
        print(f"  Data: {args.single_dataset or 'SmolLM2 mix (FineWeb-Edu 60% + DCLM 25% + Cosmopedia 10% + FineMath 5%)'}")
        print(f"{'='*60}\n")

    # --- Load student MoE ---
    if is_main:
        print("Loading student MoE...")
    student = MixtralForCausalLM.from_pretrained(
        args.student, torch_dtype=torch.bfloat16
    )
    student.config.output_router_logits = True
    student.gradient_checkpointing_enable()
    student.train()

    num_experts = student.config.num_local_experts
    top_k = student.config.num_experts_per_tok

    # --- Load teacher (optional) ---
    teacher = None
    if use_teacher:
        if is_main:
            print(f"Loading teacher: {args.teacher}")
        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher, torch_dtype=torch.bfloat16
        ).to(device).eval()
        for p in teacher.parameters():
            p.requires_grad = False
        if is_main:
            t_params = sum(p.numel() for p in teacher.parameters())
            print(f"  Teacher params: {t_params / 1e9:.2f}B (frozen)")

    # --- Tokenizer ---
    tokenizer = AutoTokenizer.from_pretrained(args.student)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # --- Dataset ---
    train_dataset = get_train_dataset(
        tokenizer_name=args.student,
        seq_len=args.seq_len,
        max_samples=args.max_samples,
        single_dataset=args.single_dataset,
    )
    if is_main:
        print(f"  Dataset: {train_dataset}")

    # --- DataLoader (manual, since IterableDataset has no len()) ---
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=0,  # streaming datasets: network-bound, not CPU-bound
        pin_memory=True,
    )

    # --- DeepSpeed init (no training_data — we handle the DataLoader) ---
    ds_config = resolve_deepspeed_config(args)
    model_engine, optimizer, _, lr_scheduler = deepspeed.initialize(
        model=student,
        config=ds_config,
    )

    if is_main:
        s_params = sum(p.numel() for p in student.parameters())
        s_train = sum(p.numel() for p in student.parameters() if p.requires_grad)
        print(f"  Student params: {s_params / 1e9:.2f}B total, {s_train / 1e9:.2f}B trainable")

    # --- Loss ---
    distill_loss_fn = DistillationLoss(
        alpha=args.alpha if use_teacher else 0.0,
        temperature=args.temperature,
        aux_loss_weight=args.aux_loss_weight,
    )

    # --- Routing analyzer ---
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    routing_analyzer = RoutingAnalyzer(
        model_engine, num_experts=num_experts, top_k=top_k, log_dir=output_path
    )

    # --- Progress log ---
    progress_path = output_path / "progress.jsonl"

    # --- Training loop ---
    if is_main:
        print("\nStarting training...")
    global_step = 0
    prev_step = -1
    micro_steps = 0
    total_tokens = 0
    running_loss = 0.0
    running_count = 0
    running_metrics = {}
    start_time = time.time()

    while global_step < args.max_steps:
        for batch in train_loader:
            if global_step >= args.max_steps:
                break

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            # Clamp to vocab size
            vocab_size = student.config.vocab_size
            input_ids = input_ids.clamp(0, vocab_size - 1)
            labels[labels >= vocab_size] = -100

            # --- Routing capture on designated steps ---
            capture_routing = (
                (global_step + 1) % args.routing_log_interval == 0
            )
            if capture_routing:
                routing_analyzer.enable()

            # --- Student forward ---
            student_out = model_engine(
                input_ids=input_ids,
                labels=labels,
                output_router_logits=True,
            )

            # --- MoE auxiliary loss ---
            aux_loss = getattr(student_out, 'aux_loss', None)
            if aux_loss is None:
                router_logits = getattr(student_out, 'router_logits', None)
                if router_logits is not None:
                    from transformers.models.mixtral.modeling_mixtral import (
                        load_balancing_loss_func,
                    )
                    aux_loss = load_balancing_loss_func(
                        router_logits, num_experts=num_experts, top_k=top_k
                    )

            # --- Teacher forward (optional) ---
            if use_teacher:
                with torch.no_grad():
                    teacher_out = teacher(input_ids=input_ids)
                teacher_logits = teacher_out.logits.detach()
                loss, metrics = distill_loss_fn(
                    student_out.logits, teacher_logits, labels, aux_loss
                )
            else:
                # CE-only mode: use the model's own CE loss + aux
                loss = student_out.loss
                if aux_loss is not None:
                    loss = loss + args.aux_loss_weight * aux_loss
                metrics = {
                    'ce_loss': student_out.loss.item(),
                    'total_loss': loss.item(),
                }
                if aux_loss is not None:
                    metrics['aux_loss'] = aux_loss.item()

            # --- Routing analysis ---
            routing_summary = None
            if capture_routing:
                routing_summary = routing_analyzer.analyze(global_step)
                routing_analyzer.disable()

            # --- Backward + step ---
            model_engine.backward(loss)
            model_engine.step()

            # --- Tracking ---
            micro_steps += 1
            new_step = model_engine.global_steps
            step_happened = new_step > prev_step
            if step_happened:
                global_step = new_step
                prev_step = new_step

            batch_tokens = input_ids.numel()
            total_tokens += batch_tokens * world_size

            for k, v in metrics.items():
                running_metrics[k] = running_metrics.get(k, 0.0) + v
            running_loss += metrics.get('total_loss', loss.item())
            running_count += 1

            # --- Logging (only on actual optimizer steps) ---
            if is_main and step_happened and global_step % args.log_interval == 0 and global_step > 0:
                elapsed = time.time() - start_time
                avg_loss = running_loss / max(running_count, 1)
                avg_metrics = {k: v / max(running_count, 1) for k, v in running_metrics.items()}
                tokens_per_sec = total_tokens / elapsed
                steps_remaining = args.max_steps - global_step
                eta_sec = steps_remaining / (global_step / elapsed) if global_step > 0 else 0

                lr = optimizer.param_groups[0]['lr']

                parts = [
                    f"step {global_step}/{args.max_steps}",
                    f"loss={avg_loss:.4f}",
                    f"ce={avg_metrics.get('ce_loss', 0):.4f}",
                ]
                if 'kl_loss' in avg_metrics:
                    parts.append(f"kl={avg_metrics['kl_loss']:.4f}")
                if 'aux_loss' in avg_metrics:
                    parts.append(f"aux={avg_metrics['aux_loss']:.4f}")
                parts.extend([
                    f"lr={lr:.2e}",
                    f"tok/s={tokens_per_sec:.0f}",
                    f"ETA={eta_sec/60:.0f}m",
                ])

                log_line = " | ".join(parts)
                if routing_summary:
                    log_line += " | " + routing_analyzer.format_summary(routing_summary)
                print(log_line)

                # JSONL progress
                log_entry = {
                    "step": global_step,
                    "elapsed_sec": elapsed,
                    "total_tokens": total_tokens,
                    "lr": lr,
                    **avg_metrics,
                }
                if routing_summary:
                    log_entry["routing"] = routing_summary
                with open(progress_path, 'a') as f:
                    f.write(json.dumps(log_entry) + '\n')

                running_loss = 0.0
                running_count = 0
                running_metrics = {}

            # --- Checkpoint ---
            if is_main and step_happened and global_step % args.save_interval == 0 and global_step > 0:
                ckpt_path = output_path / f"checkpoint-{global_step}"
                print(f"Saving checkpoint: {ckpt_path}")
                unwrapped = model_engine.module
                unwrapped.save_pretrained(ckpt_path, safe_serialization=True)
                tokenizer.save_pretrained(ckpt_path)

                meta = {
                    "step": global_step,
                    "total_tokens": total_tokens,
                    "elapsed_sec": time.time() - start_time,
                    "config": {
                        "num_experts": num_experts,
                        "top_k": top_k,
                        "lr": args.lr,
                        "batch_size": args.batch_size,
                        "grad_accum": args.grad_accum,
                        "seq_len": args.seq_len,
                        "teacher": args.teacher,
                    },
                }
                with open(ckpt_path / "training_meta.json", 'w') as f:
                    json.dump(meta, f, indent=2)

    # --- Final save ---
    if is_main:
        elapsed = time.time() - start_time
        print(f"\nTraining complete!")
        print(f"  Steps: {global_step}")
        print(f"  Tokens: {total_tokens:,}")
        print(f"  Time: {elapsed/3600:.1f}h")

        final_path = output_path / "final"
        print(f"  Saving final model: {final_path}")
        unwrapped = model_engine.module
        unwrapped.save_pretrained(final_path, safe_serialization=True)
        tokenizer.save_pretrained(final_path)

    routing_analyzer.remove_hooks()

    if dist.is_initialized():
        dist.barrier()


if __name__ == "__main__":
    main()
