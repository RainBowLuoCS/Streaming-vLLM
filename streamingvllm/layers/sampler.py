import torch
from torch import nn


class Sampler(nn.Module):
    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        greedy = temperatures == 0
        # A single batch can contain both greedy and stochastic sessions.
        scale = temperatures.masked_fill(greedy, 1).unsqueeze(1)
        probs = torch.softmax(logits.float() / scale, dim=-1)
        noise = torch.empty_like(probs).exponential_().clamp_min_(1e-10)
        return torch.where(greedy, logits.argmax(-1), (probs / noise).argmax(-1))
