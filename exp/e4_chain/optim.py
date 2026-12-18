"""Stage defaults and the learning rate used for each optimizer update."""

import math
from typing import NamedTuple


class StageRecipe(NamedTuple):
    epochs: int
    peak_lr: float
    min_lr: float
    clip_norm: float


RECIPES = {
    "A": StageRecipe(50, 2e-4, 2e-5, 1.0),
    "B": StageRecipe(35, 1e-4, 1e-5, 1.0),
    "C": StageRecipe(70, 1e-4, 1e-5, 0.5),
}
BETAS = (0.9, 0.999)
WEIGHT_DECAY = 0.01


def warmup_steps(total_steps):
    return (total_steps + 19) // 20  # ceil(5% of optimizer updates)


def scheduled_lr(step, total_steps, peak_lr, min_lr):
    """One-based update number. Reach the peak at warmup end and the floor on the last update."""
    if not 1 <= step <= total_steps:
        raise ValueError(f"Update {step} outside 1..{total_steps}")
    warmup = warmup_steps(total_steps)
    if step <= warmup:
        return peak_lr * (step / warmup)
    fraction = (step - warmup) / (total_steps - warmup)
    return min_lr + (peak_lr - min_lr) * (1 + math.cos(math.pi * fraction)) / 2
