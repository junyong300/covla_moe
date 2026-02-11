"""Expert routing monitor for text-only MoE distillation.

Simplified from CoVLA's ExpertRoutingAnalyzer — no vision mask logic.
Hooks MoE router modules, captures routing logits, computes per-expert
frequency, entropy, and load balance metrics.
"""

import json
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional


class RoutingAnalyzer:
    """Captures and analyzes MoE expert routing patterns (text-only).

    Usage in training loop:
        analyzer = RoutingAnalyzer(model, num_experts=8, top_k=2, log_dir=output_path)
        # On routing-log steps:
        analyzer.enable()
        outputs = model(**batch)
        summary = analyzer.analyze(step)
        analyzer.disable()
    """

    def __init__(self, model: nn.Module, num_experts: int = 8, top_k: int = 2,
                 log_dir: Optional[Path] = None):
        self.num_experts = num_experts
        self.top_k = top_k
        self.log_dir = Path(log_dir) if log_dir else None
        self._hooks: List = []
        self._captured: List[Dict] = []
        self._enabled = False
        self._hooked_layers: List[str] = []

        # Unwrap DeepSpeed if needed
        base = model.module if hasattr(model, 'module') else model

        self._find_and_hook_routers(base)

        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._log_path = self.log_dir / "expert_routing.jsonl"

    def _find_and_hook_routers(self, model: nn.Module):
        """Auto-discover MoE router modules and register forward hooks."""
        # Pass 1: name-matched Linear(*, num_experts)
        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if module.out_features != self.num_experts:
                continue
            name_lower = name.lower()
            if any(p in name_lower for p in ['gate', 'router']):
                hook = module.register_forward_hook(self._make_router_hook(name))
                self._hooks.append(hook)
                self._hooked_layers.append(name)

        if self._hooked_layers:
            print(f"RoutingAnalyzer: hooked {len(self._hooked_layers)} router layers")
            for n in self._hooked_layers[:3]:
                print(f"  - {n}")
            if len(self._hooked_layers) > 3:
                print(f"  ... and {len(self._hooked_layers) - 3} more")
            return

        # Pass 2: fallback — any Linear(*, num_experts)
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and module.out_features == self.num_experts:
                hook = module.register_forward_hook(self._make_router_hook(name))
                self._hooks.append(hook)
                self._hooked_layers.append(name)

        if self._hooked_layers:
            print(f"RoutingAnalyzer: fallback — hooked {len(self._hooked_layers)} layers")
        else:
            print(f"RoutingAnalyzer: WARNING — no router modules found "
                  f"(looked for Linear(*, {self.num_experts}))")

    def _make_router_hook(self, layer_name: str):
        def hook_fn(module, input, output):
            if self._enabled:
                self._captured.append({
                    'layer': layer_name,
                    'logits': output.detach(),
                })
        return hook_fn

    def enable(self):
        self._enabled = True
        self._captured = []

    def disable(self):
        self._enabled = False

    def analyze(self, step: int) -> Optional[Dict]:
        """Analyze captured routing data and log results."""
        if not self._captured:
            self._captured = []
            return None

        per_layer: Dict[str, Dict] = {}

        for entry in self._captured:
            layer = entry['layer']
            logits = entry['logits']

            # Reshape to [N, E] where N = total tokens across batch
            if logits.dim() == 3:
                logits = logits.reshape(-1, logits.size(-1))
            elif logits.dim() == 1:
                logits = logits.unsqueeze(0)

            E = self.num_experts
            N = logits.size(0)
            probs = torch.softmax(logits.float(), dim=-1)  # [N, E]
            top_indices = torch.topk(probs, self.top_k, dim=-1).indices  # [N, top_k]

            # Expert frequency: how often each expert is selected
            onehot = torch.zeros(N, E, device=logits.device)
            onehot.scatter_(1, top_indices, 1.0)
            expert_freq = (onehot.sum(0) / (N * self.top_k)).cpu().tolist()

            # Routing entropy (per-token, then averaged)
            token_entropy = -(probs * (probs + 1e-10).log()).sum(-1).mean().item()

            # Load balance: coefficient of variation of expert frequency
            freq_arr = np.array(expert_freq)
            load_balance_cv = float(freq_arr.std() / (freq_arr.mean() + 1e-10))

            per_layer[layer] = {
                'expert_freq': expert_freq,
                'routing_entropy': token_entropy,
                'load_balance_cv': load_balance_cv,
                'n_tokens': N,
            }

        self._captured = []

        if not per_layer:
            return None

        summary = self._compute_summary(per_layer)

        if self.log_dir:
            log_entry = {
                'step': step,
                'summary': summary,
                'per_layer': per_layer,
            }
            try:
                with open(self._log_path, 'a') as f:
                    f.write(json.dumps(log_entry) + '\n')
            except Exception:
                pass

        return summary

    @staticmethod
    def _compute_summary(per_layer: Dict[str, Dict]) -> Dict:
        """Aggregate statistics across all MoE layers."""
        all_freq = []
        all_ent = []
        all_cv = []

        for stats in per_layer.values():
            all_freq.append(stats['expert_freq'])
            all_ent.append(stats['routing_entropy'])
            all_cv.append(stats['load_balance_cv'])

        avg_freq = np.mean(all_freq, axis=0)
        top5 = sorted(range(len(avg_freq)), key=lambda i: avg_freq[i], reverse=True)[:5]

        # Max expert load (should be ~1/num_experts for perfect balance)
        max_load = float(np.max(avg_freq))
        min_load = float(np.min(avg_freq))

        return {
            'avg_routing_entropy': float(np.mean(all_ent)),
            'avg_load_balance_cv': float(np.mean(all_cv)),
            'top5_experts': top5,
            'max_expert_load': max_load,
            'min_expert_load': min_load,
            'load_ratio': max_load / (min_load + 1e-10),
            'n_layers_analyzed': len(per_layer),
            'avg_expert_freq': avg_freq.tolist(),
        }

    def format_summary(self, summary: Dict) -> str:
        """Format summary as compact one-line string for console output."""
        if not summary:
            return "routing: no data"
        ent = summary.get('avg_routing_entropy', 0)
        cv = summary.get('avg_load_balance_cv', 0)
        max_l = summary.get('max_expert_load', 0)
        min_l = summary.get('min_expert_load', 0)
        ratio = summary.get('load_ratio', 0)
        return (f"routing: ent={ent:.3f} cv={cv:.3f} "
                f"load=[{min_l:.3f},{max_l:.3f}] ratio={ratio:.1f}x")

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []
