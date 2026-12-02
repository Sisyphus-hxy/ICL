"""Stage A action reconstruction, B RGB alignment, C layout-conditioned latent residual."""

import argparse
import contextlib
from copy import deepcopy
import fcntl
import hashlib
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel
import torch.distributed as dist

from e2.common import sha, write
from e2.phase1 import save_pt
from .archives import OUT
from .cache import SIGNATURE, SPATIAL_ROOT
from .data import Bank
from .model import Chain, MODULES, osc
from .optim import BETAS, RECIPES, WEIGHT_DECAY, scheduled_lr, warmup_steps

DEFAULT_GLOBAL_BATCH_SIZE = 256
CHECKPOINT_INTERVAL = 10


def mse_per_example(prediction, target):
    return (prediction.float() - target.float()).square().mean(dim=(1, 2))


def objective(result, target, self_pairs=None):
    prediction, z, teacher, delta = result
    action = mse_per_example(osc(prediction), osc(target))
    auxiliary = (
        mse_per_example(prediction[:, :, :7], target[:, :, :7])
        + mse_per_example(prediction[:, :, 14:], target[:, :, 14:])
    ) / 2
    alignment = mse_per_example(z, teacher)
    total = action + 0.25 * auxiliary + alignment
    if delta is not None:
        residual_mse = delta.float().square().mean(dim=(1, 2))
        total = total + 0.02 * residual_mse
        if self_pairs is not None:
            total = torch.where(self_pairs, residual_mse, total)
    return total.mean()


def link_checkpoint(source, destination):
    """Publish an atomic alias without duplicating a checkpoint's contents."""
    if destination.exists() and destination.samefile(source):
        return
    tmp = destination.with_suffix(".link")
    tmp.unlink(missing_ok=True)
    os.link(source, tmp)
    os.replace(tmp, destination)


def frozen_hash(net):
    h = hashlib.sha256()
    for name, par in net.named_parameters():
        if not par.requires_grad:
            h.update(name.encode())
            h.update(par.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def audit_gradients(net, stage):
    norms = {}
    for name, module in net.named_children():
        active = name in MODULES[stage]
        grads = []
        for p in module.parameters():
            if p.requires_grad != active or (p.grad is not None) != active:
                raise RuntimeError(f"Gradient/freeze contract failed in {name}")
            if active:
                grads.append(p.grad.detach().float().norm())
        norms[name] = torch.stack(grads).norm().item() if grads else 0.0
        if active and not 0 < norms[name] < float("inf"):
            raise RuntimeError(f"Invalid gradient in {name}")
    return norms


@torch.no_grad()
def evaluate(net, bank, stage, batch_size):
    net.eval()
    ids = bank.ids["val"]
    rng = np.random.default_rng(1024)
    sums = {}
    for start in range(0, len(ids), batch_size):
        batch = bank.batch(ids[start : start + batch_size], "val", rng)
        target = batch[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if stage == "C":
                pred, donor, delta = net.predict(*batch[1:])
                zero_delta = net.decoder(donor)
                result = pred, donor + delta, net.action_encoder(osc(target)), delta
            else:
                result = net(*batch)
        pred, z, teacher, delta = result
        error = (pred - target) * bank.std
        values = dict(
            loss=objective(result, target),
            osc6_mae=error[:, :, 8:14].abs().mean(),
            late_osc6_mae=error[:, 96:, 8:14].abs().mean(),
            grip_accuracy=((pred[:, :, 7] > 0) == (target[:, :, 7] > 0)).float().mean(),
            position_mm=1000 * error[:, :, :3].norm(dim=-1).mean(),
            latent_rmse=(z.float() - teacher.float()).square().mean(),
        )
        if delta is not None:
            values["delta_ms"] = delta.float().square().mean()
            values["donor_ms"] = donor.float().square().mean()
            values["uncorrected_osc6_mae"] = (
                ((zero_delta - target) * bank.std)[:, :, 8:14].abs().mean()
            )
            values["uncorrected_latent_rmse"] = (
                (donor.float() - teacher.float()).square().mean()
            )
        for key, v in values.items():
            sums[key] = sums.get(key, 0.0) + len(target) * v.double()
    metrics = {k: v.item() / len(ids) for k, v in sums.items()}
    for key in ("latent_rmse", "uncorrected_latent_rmse"):
        if key in metrics:
            metrics[key] = metrics[key] ** 0.5
    if stage == "C":
        metrics["residual_to_donor_rms"] = (
            metrics.pop("delta_ms") / max(metrics.pop("donor_ms"), 1e-16)
        ) ** 0.5
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=MODULES, required=True)
    p.add_argument("--index-dir", type=Path, default=OUT)
    p.add_argument("--run", type=Path, default=SPATIAL_ROOT / "training")
    p.add_argument("--epochs", type=int, help="planned duration of this stage and its LR schedule")
    p.add_argument("--stop-after-epoch", type=int, help="pause after saving this epoch, keeping the planned schedule")
    p.add_argument("--batch-size", type=int,
                   help=f"per GPU override; default global batch {DEFAULT_GLOBAL_BATCH_SIZE} "
                        "(64 per GPU on four GPUs); resume uses checkpoint")
    p.add_argument("--lr", type=float, help="override peak LR; the cosine floor scales proportionally")
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    stage = args.stage
    recipe = RECIPES[stage]
    if any(v is not None and v <= 0 for v in (args.epochs, args.batch_size, args.stop_after_epoch)) or (
        args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0)
    ):
        p.error("Epoch counts, batch size and LR must be positive and finite")
    rank, local, world = (
        int(os.environ.get(k, d))
        for k, d in (("RANK", 0), ("LOCAL_RANK", 0), ("WORLD_SIZE", 1))
    )
    if args.batch_size is None and not args.resume:
        if DEFAULT_GLOBAL_BATCH_SIZE % world:
            p.error(f"Global batch {DEFAULT_GLOBAL_BATCH_SIZE} cannot be split evenly across "
                    f"{world} ranks. Select four GPUs or specify --batch-size per GPU.")
        args.batch_size = DEFAULT_GLOBAL_BATCH_SIZE // world
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    torch.manual_seed(args.seed)
    folder = args.run / stage
    folder.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        if dist.is_initialized():
            stack.callback(dist.destroy_process_group)
        if rank == 0:
            handle = stack.enter_context((folder / "train.lock").open("a"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        last = folder / "last.pt"
        ck_resume = torch.load(last, map_location="cpu", weights_only=True) if args.resume else None
        saved = ck_resume["config"] if args.resume else {}
        plan = saved.get("schedule", {})
        legacy = args.resume and not plan
        # Legacy checkpoints used a constant LR and did not store a planned horizon.
        if legacy:
            default_epochs = max(ck_resume["epoch"], {"A": 32, "B": 24, "C": 24}[stage])
        else:
            default_epochs = plan.get("epochs", recipe.epochs)
        epochs = args.epochs or default_epochs
        stop_epoch = args.stop_after_epoch or epochs
        if stop_epoch > epochs:
            p.error("--stop-after-epoch exceeds the planned --epochs")
        peak_lr = args.lr if args.lr is not None else saved.get("lr", recipe.peak_lr)
        min_lr = peak_lr * (recipe.min_lr / recipe.peak_lr)
        clip_norm = 1.0 if legacy else recipe.clip_norm
        if args.resume and args.batch_size is None:
            args.batch_size = ck_resume["config"]["batch_size"]
        train_self_pairs = stage == "C" and saved.get("train_self_pairs", not args.resume)
        bank = Bank(stage, device, args.index_dir, train_self_pairs=train_self_pairs)
        ids = bank.ids["train"]
        global_batch = args.batch_size * world
        steps_per_epoch = (len(ids) + global_batch - 1) // global_batch
        total_steps = epochs * steps_per_epoch
        model = Chain(len(bank.names)).to(device)
        previous = args.run / ({"B": "A", "C": "B"}.get(stage, "")) / "best.pt"
        lineage = dict(
            data=bank.fingerprint, geometry=bank.names, feature_recipe=SIGNATURE
        )
        parent_sha = None
        if stage != "A":
            ck = torch.load(previous, map_location="cpu", weights_only=True)
            if ck["lineage"] != lineage or ck["stage"] != previous.parent.name:
                raise ValueError(f"Incompatible parent {previous}")
            model.load_state_dict(ck["model"])
            parent_sha = sha(previous)
            del ck
        model.configure(stage)
        opt = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=peak_lr,
            betas=BETAS,
            weight_decay=WEIGHT_DECAY,
        )
        config = dict(
            batch_size=args.batch_size,
            world=world,
            seed=args.seed,
            lr=peak_lr,
            parent_sha=parent_sha,
        )
        if train_self_pairs:
            config["train_self_pairs"] = True
        if not legacy:
            config.update(betas=BETAS, weight_decay=WEIGHT_DECAY, clip_norm=clip_norm,
                          schedule=dict(kind="linear_warmup_cosine", epochs=epochs,
                                        steps_per_epoch=steps_per_epoch, total_steps=total_steps,
                                        warmup_steps=warmup_steps(total_steps), min_lr=min_lr))
        start, best, history, grad = 0, float("inf"), [], {}
        best_source = folder / "best.pt"
        pending_best = None
        if args.resume:
            ck = ck_resume
            del ck_resume
            if (
                ck["config"] != config
                or ck["lineage"] != lineage
                or ck["stage"] != stage
            ):
                raise ValueError(
                    "Resume checkpoint has different lineage/training settings"
                )
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            start, best, history, grad = (
                ck[k] for k in ("epoch", "best", "history", "gradients")
            )
            if not legacy and ck["global_step"] != start * steps_per_epoch:
                raise ValueError("Checkpoint update count does not match its epoch and schedule")
            if rank == 0:
                if "best_checkpoint" in ck:
                    best_source = folder / ck["best_checkpoint"]
                    link_checkpoint(best_source, folder / "best.pt")
                elif min(history, key=lambda record: record["loss"])["epoch"] == start:
                    link_checkpoint(last, folder / "best.pt")
            del ck
        elif last.exists() or (folder / "best.pt").exists():
            raise FileExistsError(
                f"{folder} already contains weights; use --resume or a fresh --run"
            )
        frozen = frozen_hash(model)
        net = DistributedDataParallel(model, device_ids=[local]) if world > 1 else model
        global_step = start * steps_per_epoch
        if rank == 0:
            print(f"Batch: {args.batch_size} per GPU × {world} ranks = "
                  f"{args.batch_size * world} global", flush=True)
            print(f"{steps_per_epoch} updates/epoch, planned {epochs} epochs; "
                  f"LR schedule: {config.get('schedule', 'legacy constant')}", flush=True)
            print(
                stage,
                "training donors/episodes",
                len(ids),
                "validation",
                len(bank.ids["val"]),
                flush=True,
            )
        for epoch in range(start + 1, stop_epoch + 1):
            epoch_start = perf_counter()
            model.configure(stage)
            rng = np.random.default_rng([args.seed, epoch])
            order = rng.permutation(ids)
            order = np.resize(order, len(order) + (-len(order)) % world)[rank::world]
            partner_rng = np.random.default_rng([args.seed, epoch, rank])
            train_loss = torch.zeros(2, device=device)
            for k in range(0, len(order), args.batch_size):
                batch, self_pairs = bank.batch_with_pair_mask(order[k : k + args.batch_size], "train", partner_rng)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = net(*batch)
                    loss = objective(result, batch[0], self_pairs)
                loss.backward()
                if not grad and (self_pairs is None or not self_pairs.all().item()):
                    grad = audit_gradients(model, stage)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), clip_norm, error_if_nonfinite=True
                )
                global_step += 1
                lr = peak_lr if legacy else scheduled_lr(global_step, total_steps, peak_lr, min_lr)
                for group in opt.param_groups:
                    group["lr"] = lr
                opt.step()
                n = len(batch[0])
                train_loss += torch.stack((loss.detach() * n, loss.new_tensor(n)))
            if world > 1:
                dist.all_reduce(train_loss)
            if rank == 0:
                torch.cuda.synchronize(device)
                validation_start = perf_counter()
                metrics = evaluate(model, bank, stage, args.batch_size)
                if not all(
                    np.isfinite(v) for v in metrics.values()
                ) or frozen != frozen_hash(model):
                    raise ValueError("Validation/parameter freeze check failed")
                record = dict(
                    epoch=epoch,
                    global_step=global_step,
                    lr=lr,
                    train_loss=(train_loss[0] / train_loss[1]).item(),
                    **metrics,
                )
                history.append(record)
                improved = metrics["loss"] < best
                best = min(best, metrics["loss"])
                checkpoint_start = perf_counter()
                save_now = epoch % CHECKPOINT_INTERVAL == 0 or epoch == stop_epoch
                if save_now or improved:
                    ck = dict(stage=stage, config=config, lineage=lineage,
                              model=model.state_dict(), optimizer=opt.state_dict(),
                              mean=bank.mean, std=bank.std, epoch=epoch, global_step=global_step,
                              best=best, gradients=grad, history=history, frozen_sha256=frozen)
                    if save_now:
                        archive = folder / "checkpoints"
                        archive.mkdir(exist_ok=True)
                        snapshot = archive / f"epoch_{epoch:04d}.pt"
                        if improved:
                            best_source = snapshot
                        elif pending_best is not None:
                            best_source = archive / f"best_epoch_{pending_best['epoch']:04d}.pt"
                            save_pt(best_source, pending_best)
                        pending_best = None
                        ck["best_checkpoint"] = str(best_source.relative_to(folder))
                        save_pt(snapshot, ck)
                        link_checkpoint(snapshot, last)
                        link_checkpoint(best_source, folder / "best.pt")
                    else:
                        # state_dict tensors and history are live until copied.
                        pending_best = deepcopy(ck)
                write(
                    folder / "metrics.json",
                    dict(
                        history=history,
                        gradients=grad,
                        frozen_sha256=frozen,
                        parameters={
                            n: sum(p.numel() for p in m.parameters())
                            for n, m in model.named_children()
                        },
                    ),
                )
                print(stage, record, flush=True)
                print(f"Epoch timing (s): train={validation_start-epoch_start:.3f} "
                      f"validation+freeze={checkpoint_start-validation_start:.3f} "
                      f"checkpoint+metrics={perf_counter()-checkpoint_start:.3f}", flush=True)
            if world > 1:
                dist.barrier()


if __name__ == "__main__":
    main()
