"""Upcycle dense SmolLM2-1.7B into Mixtral-style 5-expert top-2 MoE.

Sparse Upcycling (Komatsuzaki et al.):
1. Copy attention, norms, embeddings from SmolLM2 → Mixtral structure
2. Duplicate FFN weights identically to all 5 experts
3. Initialize routers with small random weights (near-uniform)
4. Result: model starts at SmolLM2's exact quality

Architecture:
    SmolLM2-1.7B: hidden=2048, intermediate=8192, 24 layers, 32 heads, 32 KV heads, 49152 vocab
    → MoE: 5 experts, top-2 routing, ~6.6B total, ~3B active

Usage:
    python scripts/upcycle.py --output experiments/moe_upcycled
    python scripts/upcycle.py --output experiments/moe_upcycled --verify
"""

import argparse
import torch
import torch.nn as nn
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    MixtralConfig,
    MixtralForCausalLM,
)

DENSE_MODEL = "HuggingFaceTB/SmolLM2-1.7B"

# SmolLM2-1.7B architecture (from config.json)
SMOLLM2_CONFIG = dict(
    hidden_size=2048,
    intermediate_size=8192,
    num_hidden_layers=24,
    num_attention_heads=32,
    num_key_value_heads=32,
    vocab_size=49152,
    rope_theta=10000.0,
    max_position_embeddings=8192,
    hidden_act="silu",
    rms_norm_eps=1e-5,
)


def create_mixtral_config(num_experts: int = 5, top_k: int = 2) -> MixtralConfig:
    """Create MixtralConfig matching SmolLM2-1.7B dimensions."""
    return MixtralConfig(
        **SMOLLM2_CONFIG,
        num_local_experts=num_experts,
        num_experts_per_tok=top_k,
        output_router_logits=True,
        router_aux_loss_coef=0.01,
        tie_word_embeddings=False,
        torch_dtype=torch.bfloat16,
    )


def upcycle(
    dense_model_name: str = DENSE_MODEL,
    output_path: str = "experiments/moe_upcycled",
    num_experts: int = 5,
    top_k: int = 2,
    router_init_scale: float = 0.01,
):
    """Convert dense SmolLM2 to Mixtral-style MoE."""
    print(f"Loading dense model: {dense_model_name}")
    dense = AutoModelForCausalLM.from_pretrained(
        dense_model_name, torch_dtype=torch.bfloat16
    )
    dense_sd = dense.state_dict()

    print(f"Creating MixtralForCausalLM ({num_experts} experts, top-{top_k})...")
    config = create_mixtral_config(num_experts=num_experts, top_k=top_k)
    moe = MixtralForCausalLM(config)

    moe_sd = moe.state_dict()
    new_sd = {}
    mapped, copied_expert, router_init, unmapped = 0, 0, 0, 0

    for key in moe_sd.keys():
        # Direct match: embeddings, lm_head, attention, layer norms
        if key in dense_sd:
            new_sd[key] = dense_sd[key].clone()
            mapped += 1
            continue

        # Expert FFN: model.layers.N.block_sparse_moe.experts.E.{w1,w2,w3}.weight
        # Mixtral naming: w1=gate_proj, w2=down_proj, w3=up_proj
        if "block_sparse_moe.experts" in key:
            parts = key.split(".")
            layer_idx = parts[2]
            weight_name = parts[6]  # w1, w2, w3
            param_type = parts[7]   # weight

            ffn_map = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}
            llama_name = ffn_map[weight_name]
            dense_key = f"model.layers.{layer_idx}.mlp.{llama_name}.{param_type}"

            if dense_key in dense_sd:
                new_sd[key] = dense_sd[dense_key].clone()
                copied_expert += 1
            else:
                print(f"  WARNING: no dense key for {key} (tried {dense_key})")
                unmapped += 1
            continue

        # Router: model.layers.N.block_sparse_moe.gate.weight
        if "block_sparse_moe.gate" in key:
            nn.init.kaiming_uniform_(moe_sd[key])
            new_sd[key] = moe_sd[key] * router_init_scale
            router_init += 1
            continue

        print(f"  WARNING: unmapped MoE key: {key}")
        new_sd[key] = moe_sd[key]
        unmapped += 1

    print(f"  Weight mapping: {mapped} direct, {copied_expert} expert FFN copies, "
          f"{router_init} router inits, {unmapped} unmapped")

    missing, unexpected = moe.load_state_dict(new_sd, strict=False)
    if missing:
        print(f"  Missing keys ({len(missing)}): {missing[:5]}...")
    if unexpected:
        print(f"  Unexpected keys ({len(unexpected)}): {unexpected[:5]}...")

    # Save
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"Saving MoE model to {output_path}")
    moe.save_pretrained(output_path, safe_serialization=True)

    # Copy tokenizer
    print("Copying tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(dense_model_name)
    tokenizer.save_pretrained(output_path)

    # Summary
    total_params = sum(p.numel() for p in moe.parameters())
    ffn_per_layer = 3 * config.hidden_size * config.intermediate_size
    shared_per_layer = 4 * config.hidden_size * config.hidden_size  # approx attention
    active_params = (
        sum(p.numel() for n, p in moe.named_parameters()
            if "block_sparse_moe.experts" not in n)
        + top_k * config.num_hidden_layers * ffn_per_layer
    )

    print(f"\nUpcycling complete!")
    print(f"  Dense model: {dense_model_name}")
    print(f"  Total parameters: {total_params / 1e9:.2f}B")
    print(f"  Active parameters (top-{top_k}): ~{active_params / 1e9:.2f}B")
    print(f"  Experts: {num_experts}, Top-K: {top_k}")
    print(f"  Layers: {config.num_hidden_layers}")
    print(f"  Output: {output_path}")

    return moe


def verify_upcycle(
    moe_path: str,
    dense_model_name: str = DENSE_MODEL,
):
    """Verify upcycled MoE matches dense model's output quality."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(dense_model_name)

    print("Loading dense model...")
    dense = AutoModelForCausalLM.from_pretrained(
        dense_model_name, torch_dtype=torch.bfloat16
    ).to(device).eval()

    print("Loading MoE model...")
    moe = MixtralForCausalLM.from_pretrained(
        moe_path, torch_dtype=torch.bfloat16
    ).to(device).eval()

    prompts = [
        "The capital of France is",
        "In machine learning, a neural network",
        "The quick brown fox jumps over",
    ]

    print("\n--- Verification ---")
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            dense_out = dense(**inputs)
            moe_out = moe(**inputs, output_router_logits=True)

        dense_logits = dense_out.logits[0, -1]
        moe_logits = moe_out.logits[0, -1]

        dense_top5 = torch.topk(dense_logits, 5).indices
        moe_top5 = torch.topk(moe_logits, 5).indices

        cos_sim = torch.nn.functional.cosine_similarity(
            dense_logits.float().unsqueeze(0),
            moe_logits.float().unsqueeze(0),
        ).item()

        overlap = len(set(dense_top5.tolist()) & set(moe_top5.tolist()))
        dense_next = tokenizer.decode(dense_top5[0])
        moe_next = tokenizer.decode(moe_top5[0])

        print(f"\n  Prompt: '{prompt}'")
        print(f"  Dense top-1: '{dense_next}', MoE top-1: '{moe_next}'")
        print(f"  Top-5 overlap: {overlap}/5, cosine sim: {cos_sim:.6f}")

        if moe_out.router_logits:
            n_layers = len(moe_out.router_logits)
            first_router = moe_out.router_logits[0]
            print(f"  Router logits: {n_layers} layers, shape: {first_router.shape}")

    # Perplexity comparison
    test_text = (
        "Machine learning is a subset of artificial intelligence that focuses on "
        "building systems that learn from data. Instead of being explicitly programmed, "
        "these systems improve their performance through experience."
    )
    inputs = tokenizer(test_text, return_tensors="pt").to(device)
    with torch.no_grad():
        dense_loss = dense(**inputs, labels=inputs["input_ids"]).loss
        moe_loss = moe(**inputs, labels=inputs["input_ids"]).loss

    print(f"\n  Perplexity check:")
    print(f"    Dense loss: {dense_loss.item():.4f} (ppl: {dense_loss.exp().item():.2f})")
    print(f"    MoE loss:   {moe_loss.item():.4f} (ppl: {moe_loss.exp().item():.2f})")

    diff = abs(dense_loss.item() - moe_loss.item())
    status = "PASS" if diff < 0.1 else "WARNING"
    print(f"  {status}: Loss difference {diff:.4f} {'< 0.1' if diff < 0.1 else '>= 0.1'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Upcycle SmolLM2-1.7B to MoE")
    parser.add_argument("--dense-model", default=DENSE_MODEL)
    parser.add_argument("--output", default="experiments/moe_upcycled")
    parser.add_argument("--num-experts", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--router-init-scale", type=float, default=0.01)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    moe = upcycle(
        dense_model_name=args.dense_model,
        output_path=args.output,
        num_experts=args.num_experts,
        top_k=args.top_k,
        router_init_scale=args.router_init_scale,
    )

    if args.verify:
        verify_upcycle(args.output, args.dense_model)
