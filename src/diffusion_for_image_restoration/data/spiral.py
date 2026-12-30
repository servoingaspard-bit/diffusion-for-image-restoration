"""
Generate tensor representing a spiral
"""

import math
import torch

def spiral_curve(s: torch.Tensor, turns: float = 2.0) -> torch.Tensor:
    """Point de la spirale pour un paramètre s : [0, 1] → (n, 2)."""
    theta = 2 * math.pi * turns * s
    r = 0.2 + s                                   # rayon croissant
    return torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=-1)

def sample_spiral(n: int, noise: float = 0.02, turns: float = 2.0,
                  generator: torch.Generator | None = None) -> torch.Tensor:
    """n points i.i.d. de la loi « spirale » : position uniforme sur la courbe + petit bruit."""
    s = torch.rand(n, generator=generator)
    x = spiral_curve(s, turns)
    return x + noise * torch.randn(x.shape, generator=generator)