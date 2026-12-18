"""Short four-GPU batch comparison using the E4 training step and resident data bank."""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .archives import OUT
from .cache import SHAPE
from .data import Bank
from .model import Chain, MODULES
from .optim import BETAS, RECIPES, WEIGHT_DECAY, scheduled_lr
from .train import audit_gradients, objective


def measure(bank, stage, batch_size, rank, device):
    torch.manual_seed(41)
    net = Chain(len(bank.names)).to(device)
    net.configure(stage)
    ddp = DDP(net, device_ids=[device.index])
    recipe = RECIPES[stage]
    opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=recipe.peak_lr,
                            betas=BETAS, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng([41, rank])
    partners = np.random.default_rng([73, rank])
    # Same number of training examples in both timed windows, even on a smoke index.
    warmup = 1024 // batch_size
    steps = 3072 // batch_size
    ids = rng.choice(bank.ids["train"], size=(warmup + steps, batch_size))
    for i, ids_in_step in enumerate(ids):
        if i == warmup:
            dist.barrier()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
        batch, self_pairs = bank.batch_with_pair_mask(ids_in_step, "train", partners)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = ddp(*batch)
            loss = objective(result, batch[0], self_pairs)
        loss.backward()
        if i == 0:
            audit_gradients(net, stage)
        torch.nn.utils.clip_grad_norm_(net.parameters(), recipe.clip_norm, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = scheduled_lr(i + 1, warmup + steps, recipe.peak_lr, recipe.min_lr)
        opt.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    stats = torch.tensor([elapsed, torch.cuda.max_memory_allocated() / 2**30], device=device)
    dist.all_reduce(stats, op=dist.ReduceOp.MAX)
    seconds, gib = stats.tolist()
    return dict(stage=stage, per_gpu=batch_size, global_batch=batch_size * dist.get_world_size(),
                timed_steps=steps, step_ms=round(1000 * seconds / steps, 2),
                examples_per_s=round(steps * batch_size * dist.get_world_size() / seconds),
                peak_allocated_gib=round(gib, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-features", action="store_true",
                        help="Keep the real targets, poses and pair lists; replace missing JEPA inputs in memory")
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank = dist.get_rank()
    try:
        for stage in MODULES:
            if args.synthetic_features and stage != "A":
                bank = Bank("A", device)
                torch.manual_seed(99)
                bank.x = torch.randn((len(bank.rows), *SHAPE), dtype=torch.float16, device=device)
                if stage == "C":
                    bank.load_partners(OUT)
            else:
                bank = Bank(stage, device)
            for batch_size in (128, 256):
                row = measure(bank, stage, batch_size, rank, device)
                if rank == 0:
                    row.update(train_donors=len(bank.ids["train"]), world_size=dist.get_world_size(),
                               synthetic_features=(args.synthetic_features and stage != "A"))
                    print(json.dumps(row), flush=True)
            del bank
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
