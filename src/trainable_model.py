"""Interpretable fuzzy model for multimodal fake-news classification."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

SIGNAL_NAMES = [
    "text_ocr_overlap",
    "text_image_similarity",
    "ocr_image_similarity",
    "ocr_text_presence",
    "linguistic_style_risk",
]

class InterpretableFuzzySignalLayer(nn.Module):
    """Sparse ANFIS-style layer with trainable Gaussian antecedents and Sugeno consequents."""
    SIGNAL_NAMES = SIGNAL_NAMES

    def __init__(self, input_dim=5, num_rules=16, num_classes=4, min_width=0.04, eps=1e-8):
        super().__init__()
        if input_dim != len(SIGNAL_NAMES):
            raise ValueError(f"Expected {len(SIGNAL_NAMES)} signals, got {input_dim}")
        if num_rules < 1:
            raise ValueError("num_rules must be >= 1")
        self.input_dim, self.num_rules, self.num_classes = input_dim, num_rules, num_classes
        self.min_width, self.eps = min_width, eps
        self.centres = nn.Parameter(torch.rand(num_rules, input_dim) * 0.8 + 0.1)
        self.raw_widths = nn.Parameter(torch.full((num_rules, input_dim), -1.0))
        self.consequent_weights = nn.Parameter(torch.zeros(num_rules, input_dim, num_classes))
        self.consequent_bias = nn.Parameter(torch.zeros(num_rules, num_classes))
        nn.init.normal_(self.consequent_weights, mean=0.0, std=0.02)

    def membership(self, x):
        widths = F.softplus(self.raw_widths) + self.min_width
        z = (x.unsqueeze(1) - self.centres.unsqueeze(0)) / widths.unsqueeze(0)
        return torch.exp(-0.5 * z.square()).clamp_min(self.eps)

    def rule_strengths(self, x):
        return torch.softmax(torch.log(self.membership(x)).sum(dim=-1), dim=-1)

    def forward(self, x, return_details=False):
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"Expected [batch, {self.input_dim}] input, got {tuple(x.shape)}")
        x = x.float().clamp(0.0, 1.0)
        strengths = self.rule_strengths(x)
        rule_logits = torch.einsum("bi,ric->brc", x, self.consequent_weights)
        rule_logits = rule_logits + self.consequent_bias.unsqueeze(0)
        logits = (strengths.unsqueeze(-1) * rule_logits).sum(dim=1)
        if return_details:
            return logits, {
                "memberships": self.membership(x),
                "rule_strengths": strengths,
                "per_rule_logits": rule_logits,
                "rule_centres": self.centres,
                "rule_widths": F.softplus(self.raw_widths) + self.min_width,
            }
        return logits

class MultimodalFuzzyModel(nn.Module):
    """Compatibility wrapper: classifies the five interpretable signal inputs."""
    def __init__(self, input_dim=5, num_rules=16, num_classes=4, **kwargs):
        super().__init__()
        self.fuzzy_layer = InterpretableFuzzySignalLayer(
            input_dim=input_dim, num_rules=num_rules, num_classes=num_classes, **kwargs
        )

    def forward(self, signals, return_details=False):
        return self.fuzzy_layer(signals, return_details=return_details)

    def explain(self, signals):
        return self.forward(signals, return_details=True)
