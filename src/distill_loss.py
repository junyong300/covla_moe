"""Distillation loss: KL divergence + cross-entropy + MoE load balancing."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class DistillationLoss(nn.Module):
    """Combined distillation loss for MoE student learning from dense teacher.

    L = alpha * KL(softmax(z_t/tau) || softmax(z_s/tau)) * tau^2
      + (1 - alpha) * CE(z_s, targets)
      + beta * L_balance(router_logits)
    """

    def __init__(self, alpha: float = 0.5, temperature: float = 2.0,
                 aux_loss_weight: float = 0.01):
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.aux_loss_weight = aux_loss_weight

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
        aux_loss: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute combined distillation loss.

        Args:
            student_logits: [B, T, V] student output logits
            teacher_logits: [B, T, V] teacher output logits (detached)
            labels: [B, T] target token ids (-100 for ignored positions)
            aux_loss: scalar MoE load balancing loss from router

        Returns:
            (total_loss, metrics_dict)
        """
        # Shift for causal LM: predict next token
        shift_student = student_logits[..., :-1, :].contiguous()
        shift_teacher = teacher_logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        B, T, V = shift_student.shape

        # --- KL divergence loss ---
        # Soften with temperature
        student_log_probs = F.log_softmax(shift_student / self.temperature, dim=-1)
        teacher_probs = F.softmax(shift_teacher / self.temperature, dim=-1)

        # KL(teacher || student) = sum(teacher * log(teacher/student))
        # Using F.kl_div which expects log-probs as input
        kl_loss = F.kl_div(
            student_log_probs.view(-1, V),
            teacher_probs.view(-1, V),
            reduction='batchmean',
        ) * (self.temperature ** 2)

        # --- Cross-entropy loss (hard targets) ---
        ce_loss = F.cross_entropy(
            shift_student.view(-1, V),
            shift_labels.view(-1),
            ignore_index=-100,
        )

        # --- Combined loss ---
        total = self.alpha * kl_loss + (1 - self.alpha) * ce_loss

        metrics = {
            'kl_loss': kl_loss.item(),
            'ce_loss': ce_loss.item(),
        }

        # --- MoE auxiliary (load balancing) loss ---
        if aux_loss is not None:
            total = total + self.aux_loss_weight * aux_loss
            metrics['aux_loss'] = aux_loss.item()

        metrics['total_loss'] = total.item()

        return total, metrics
