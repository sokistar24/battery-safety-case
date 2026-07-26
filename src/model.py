"""The perception component: a State-of-Health classifier.

Ported from the tinysafe prototype. The only structural change is the input
width - seven discharge-curve features instead of three synthetic sensor
channels - and the class names, which are now SoH bands. The integer coding
(0=HEALTHY, 1=DEGRADED, 2=NEAR_EOL) is unchanged, so the abstraction, Markov
analysis and PRISM model need no modification.

The network is kept small (7 -> 8 -> 3) for the same reason as before: the
abstraction's size is independent of the network's complexity, so a tiny,
fully inspectable network demonstrates the method as well as a large one.
"""

from __future__ import annotations

import torch
import torch.nn as nn

# Index 0/1/2 correspond to the SoH band integer codes.
CLASS_NAMES = ("HEALTHY", "DEGRADED", "NEAR_EOL")
N_FEATURES = 7
N_CLASSES = 3
N_HIDDEN = 8


class BatteryClassifier(nn.Module):
    """Estimates the SoH band from discharge-curve summary features."""

    def __init__(self, n_hidden: int = N_HIDDEN):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(N_FEATURES, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, N_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Raw logits, not probabilities."""
        return self.network(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return torch.softmax(self.forward(x), dim=-1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return torch.argmax(self.forward(x), dim=-1)

    @torch.no_grad()
    def hidden_activations(self, x: torch.Tensor) -> torch.Tensor:
        """Post-ReLU hidden-layer activations, for the Stage 16 rule guard."""
        self.eval()
        h = self.network[0](x)
        h = self.network[1](h)
        return h

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
