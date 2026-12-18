"""Joint E4 action-supervised training and paired offline validation."""

import argparse
import fcntl
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from e2.common import sha, write
from e2.phase1 import save_pt
from .archives import OUT
from .cache import SIGNATURE, SPATIAL_ROOT
from .data import Bank, LEGACY_FRAME
from .model import Chain, JointChain, osc
from .optim import BETAS, WEIGHT_DECAY, scheduled_lr, warmup_steps
from .train import DEFAULT_GLOBAL_BATCH_SIZE, link_checkpoint, mse_per_example


PEAK_LRS = {"behavior_encoder": 2e-5, "transfer": 1e-4, "decoder": 1e-5}
REC_WEIGHT, RES_WEIGHT = 0.5, 0.001


def action_loss_per_example(pred, target):
    """E4 normalized OSC + auxiliary EEF/finger loss, with antipodal quaternions."""
    pos_sq = (pred[..., :3] - target[..., :3]).square().sum(-1)
    q, t = pred[..., 3:7], target[..., 3:7]
    quat_sq = torch.minimum((q - t).square().sum(-1), (q + t).square().sum(-1))
    pose = (pos_sq + quat_sq).mean(1) / 7
    fingers = mse_per_example(pred[..., 14:], target[..., 14:])
    return mse_per_example(osc(pred), osc(target)) + 0.125 * (pose + fingers)


def action_loss(pred, target):
    return action_loss_per_example(pred, target).mean()


def objective(outputs, targets, self_pairs=None):
    demo, query, z, delta = outputs
    rec = action_loss(demo, targets[0])
    transfer = action_loss_per_example(query, targets[1])
    donor_energy = z.float().square().sum((1, 2))
    residual_energy = delta.float().square().sum((1, 2))
    res = residual_energy / (donor_energy.detach() + 1e-8)
    correction = transfer + RES_WEIGHT * res
    if self_pairs is not None:
        correction = torch.where(self_pairs, delta.float().square().mean((1, 2)), correction)
    return dict(loss=correction.mean() + REC_WEIGHT * rec,
                transfer_loss=transfer.mean(), rec_loss=rec, res_loss=res.mean(),
                delta_energy=residual_energy.mean(), donor_energy=donor_energy.mean())


def action_errors(pred, target, std):
    error = ((pred - target) * std).abs()
    q = F.normalize(pred[..., 3:7], dim=-1)
    t = F.normalize(target[..., 3:7], dim=-1)
    angle = 2 * torch.acos((q * t).sum(-1).abs().clamp(max=1))
    return dict(osc7_mae=osc(error).mean(), osc6_mae=error[..., 8:14].mean(),
                position_mm=1000 * error[..., :3].norm(dim=-1).mean(),
                rotation_deg=torch.rad2deg(angle).mean(),
                grip_accuracy=((pred[..., 7] > 0) == (target[..., 7] > 0)).float().mean())


class EpochMetrics:
    """Sample-weighted means across all batches and ranks, including short batches."""

    def __init__(self):
        self.sums = {}

    def add(self, values, count):
        for key, value in values.items():
            self.sums[key] = self.sums.get(key, 0) + value.detach().double() * count
        self.sums["count"] = self.sums.get("count", 0) + count

    def finish(self, device):
        keys = sorted(self.sums)
        totals = torch.stack([torch.as_tensor(self.sums[k], device=device, dtype=torch.float64)
                              for k in keys])
        dist.all_reduce(totals)
        result = dict(zip(keys, totals.tolist()))
        count = result.pop("count")
        result = {k: v / count for k, v in result.items()}
        if "delta_energy" in result:
            result["residual_to_donor_rms"] = math.sqrt(
                result.pop("delta_energy") / max(result.pop("donor_energy"), 1e-16))
        if not all(math.isfinite(v) for v in result.values()):
            raise ValueError(f"Non-finite epoch metrics: {result}")
        result["pairs"] = int(count)
        return result


@torch.no_grad()
def evaluate(model, bank, pairs, batch_size):
    model.eval()
    totals = EpochMetrics()
    local_pairs = pairs[dist.get_rank()::dist.get_world_size()]
    for start in range(0, len(local_pairs), batch_size):
        donor, query = local_pairs[start:start + batch_size].T
        inputs, targets = bank.joint_batch(donor, query)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred, z, delta = model.predict(*inputs)
            zero = model.decoder(z)
        values = objective((zero, pred, z, delta), targets)
        values["zero_transfer_loss"] = action_loss(zero, targets[1])
        for prefix, prediction, target in (("demo", zero, targets[0]),
                                            ("query", pred, targets[1]),
                                            ("zero_query", zero, targets[1])):
            for key, value in action_errors(prediction, target, bank.std).items():
                values[f"{prefix}_{key}"] = value
        totals.add(values, len(donor))
    result = totals.finish(bank.device)
    if result["pairs"] != len(pairs):
        raise ValueError("Validation pair coverage mismatch")
    return result


def gradient_norms(model):
    norms = {}
    for name in PEAK_LRS:
        params = list(getattr(model, name).parameters())
        norms[name] = torch.stack([p.grad.norm() for p in params]).norm().item()
    # With a zero output head the backbone first receives a signal on step two.
    norms["transfer_backbone"] = model.transfer.project.weight.grad.norm().item()
    if not all(math.isfinite(v) and v > 0 for v in norms.values()):
        raise ValueError(f"Missing joint gradient on second update: {norms}")
    return norms


def weight_changes(model, initial):
    groups = {}
    for name, p in model.named_parameters():
        module = name.split(".")[0]
        delta = p.detach().cpu() - initial[name]
        groups.setdefault(module, []).append(delta.flatten())
        if module == "transfer" and not name.startswith("transfer.delta."):
            groups.setdefault("transfer_backbone", []).append(delta.flatten())
    rms = {k: torch.cat(v).square().mean().sqrt().item() for k, v in groups.items()}
    if rms["action_encoder"] != 0 or not all(rms[k] > 0 for k in (*PEAK_LRS, "transfer_backbone")):
        raise ValueError(f"Joint parameter update check failed: {rms}")
    return rms


def run(args, folder, device, rank, world):
    last = folder / "last.pt"
    ck = torch.load(last, map_location="cpu", weights_only=True) if args.resume else None
    if ck is None:
        previous = args.run / "joint" / "best.pt"
        parent_path = args.parent or (previous if previous.exists() else args.run / "C" / "last.pt")
    else:
        parent_path = args.parent or Path(ck["config"]["parent"])
    fixed_frame = ck is None or ck["config"].get("pose_frame", LEGACY_FRAME)["kind"] == "fixed_train_eef"
    train_self_pairs = ck is None or ck["config"].get("train_self_pairs", False)
    bank = Bank("C", device, args.index_dir, train_self_pairs=train_self_pairs, fixed_pose_frame=fixed_frame)
    pairs = np.load(args.index_dir / "val_pairs.npy", allow_pickle=False)
    parent = torch.load(parent_path, map_location="cpu", weights_only=True)
    lineage = dict(data=bank.fingerprint, geometry=bank.names, feature_recipe=SIGNATURE)
    if parent["stage"] not in ("C", "joint") or parent["lineage"] != lineage or not all(
            torch.equal(parent[k], getattr(bank, k).cpu()) for k in ("mean", "std")):
        raise ValueError(f"Incompatible E4 checkpoint, data split or normalization: {parent_path}")
    if parent["stage"] == "joint" and parent["config"]["latent_scale"] != "unit_rms_per_demo":
        raise ValueError("Incompatible parent latent scale")
    batch_size = DEFAULT_GLOBAL_BATCH_SIZE // world
    ids = bank.ids["train"]
    steps = math.ceil(len(ids) / DEFAULT_GLOBAL_BATCH_SIZE)
    total_steps = steps * args.epochs
    config = dict(parent=str(parent_path), parent_sha=sha(parent_path), parent_epoch=parent["epoch"],
                  epochs=args.epochs, seed=args.seed, world=world, batch_size=batch_size,
                  global_batch=DEFAULT_GLOBAL_BATCH_SIZE, steps_per_epoch=steps,
                  warmup_steps=warmup_steps(total_steps), schedule="warmup_cosine", floor_fraction=0.1,
                  clip_norm=1.0, optimizer="AdamW", weight_decay=WEIGHT_DECAY, betas=BETAS,
                  peak_lrs=PEAK_LRS, rec_weight=REC_WEIGHT, res_weight=RES_WEIGHT,
                  latent_scale="unit_rms_per_demo", selection="val.transfer_loss")
    if train_self_pairs:
        config["train_self_pairs"] = True
    if fixed_frame:
        config["pose_frame"] = bank.pose_frame
    model = JointChain(len(bank.names)).to(device)
    model.load_state_dict(parent["model"])
    torch.nn.init.zeros_(model.transfer.delta.weight)
    torch.nn.init.zeros_(model.transfer.delta.bias)
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if rank == 0 else {}
    optimizer = torch.optim.AdamW([dict(params=getattr(model, k).parameters(), lr=v, name=k)
                                   for k, v in PEAK_LRS.items()], betas=BETAS, weight_decay=WEIGHT_DECAY)
    best_path = folder / "best.pt"
    if args.resume:
        if ck["config"] != config or ck["lineage"] != lineage or ck["stage"] != "joint":
            raise ValueError("Joint resume settings or data have changed")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        history, baseline, gradients = (ck[k] for k in ("history", "baseline", "gradients"))
        if rank == 0 and ck["best_epoch"] == ck["epoch"]:
            link_checkpoint(last, best_path)
        del ck
    else:
        if last.exists() or best_path.exists():
            raise FileExistsError(f"Existing run in {folder}, use --resume")
        parent_cls = JointChain if parent["stage"] == "joint" else Chain
        original = parent_cls(len(bank.names)).to(device)
        original.load_state_dict(parent["model"])
        parent_scores = evaluate(original, bank, pairs, batch_size)
        # The predecessor may emit episode-local EEF poses. Its native OSC and
        # gripper channels have identical targets under both coordinate frames.
        baseline = {"parent_native_actions": {
                        k: v for k, v in parent_scores.items() if "osc" in k or "grip_accuracy" in k},
                    "joint_init": evaluate(model, bank, pairs, batch_size)}
        init = baseline["joint_init"]
        if init["residual_to_donor_rms"] != 0 or init["transfer_loss"] != init["zero_transfer_loss"]:
            raise ValueError("Joint initialization did not reproduce the zero-residual prediction")
        del original
        history, gradients = [], {}
    del parent
    ddp = DistributedDataParallel(model, device_ids=[device.index])
    if rank == 0:
        print(config, flush=True)
    for epoch in range(len(history) + 1, args.epochs + 1):
        ddp.train()
        order = np.random.default_rng([args.seed, epoch]).permutation(ids)
        order = np.resize(order, len(order) + (-len(order)) % world)[rank::world]
        rng = np.random.default_rng([args.seed, epoch, rank])
        totals = EpochMetrics()
        for batch_idx, start in enumerate(range(0, len(order), batch_size), 1):
            step = (epoch - 1) * steps + batch_idx
            donor = order[start:start + batch_size]
            query = bank.sample_queries(donor, "train", rng)
            inputs, targets = bank.joint_batch(donor, query)
            self_pairs = torch.as_tensor(donor == query, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = ddp(*inputs)
            values = objective(outputs, targets, self_pairs)
            values["loss"].backward()
            if step == 2:
                gradients = gradient_norms(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip_norm"], error_if_nonfinite=True)
            for group in optimizer.param_groups:
                peak = PEAK_LRS[group["name"]]
                group["lr"] = scheduled_lr(step, total_steps, peak, config["floor_fraction"] * peak)
            optimizer.step()
            totals.add(values, len(donor))
        train = totals.finish(device)
        val = evaluate(model, bank, pairs, batch_size)
        history.append(dict(epoch=epoch, step=step, train=train, val=val,
                            lrs={g["name"]: g["lr"] for g in optimizer.param_groups}))
        if rank == 0:
            best_epoch = min(history, key=lambda h: h["val"]["transfer_loss"])["epoch"]
            save_pt(last, dict(stage="joint", model=model.state_dict(), optimizer=optimizer.state_dict(),
                               mean=bank.mean, std=bank.std, epoch=epoch, best_epoch=best_epoch,
                               gradients=gradients, baseline=baseline, config=config, lineage=lineage,
                               history=history))
            if epoch == best_epoch:
                link_checkpoint(last, best_path)
            write(folder / "metrics.json", dict(config=config, baseline=baseline, history=history,
                                                best_epoch=best_epoch, gradients=gradients))
            print(f"epoch={epoch} transfer={val['transfer_loss']:.5f} rec={val['rec_loss']:.5f} "
                  f"query_osc6={val['query_osc6_mae']:.5f} zero_osc6={val['zero_query_osc6_mae']:.5f} "
                  f"residual_rms_ratio={val['residual_to_donor_rms']:.4f}", flush=True)
        dist.barrier()
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best["model"])
    selected = evaluate(model, bank, pairs, batch_size)
    if rank == 0:
        expected = history[best["epoch"] - 1]["val"]
        for key, value in selected.items():
            if not math.isclose(value, expected[key], rel_tol=1e-5, abs_tol=1e-7):
                raise ValueError(f"Reloaded validation differs for {key}: {value} vs {expected[key]}")
        write(folder / "offline_validation.json", dict(epoch=best["epoch"], checkpoint_sha=sha(best_path),
              config=config, baseline=baseline, selected=selected, gradients=gradients,
              parameter_change_rms=weight_changes(model, initial)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=SPATIAL_ROOT / "training")
    parser.add_argument("--parent", type=Path, help="Pretrained Joint or Stage C checkpoint")
    parser.add_argument("--output", type=Path, help="Joint checkpoint directory (default: RUN/joint_fixed_frame)")
    parser.add_argument("--index-dir", type=Path, default=OUT)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epoch count must be positive")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if world != 4:
            raise ValueError("Joint training requires four DDP ranks")
        torch.manual_seed(args.seed)
        folder = args.output or args.run / "joint_fixed_frame"
        if (args.resume and args.output is None and not (folder / "last.pt").exists()
                and (args.run / "joint/last.pt").exists()):
            folder = args.run / "joint"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "train.lock").open("a") as lock:
            if rank == 0:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            dist.barrier()
            run(args, folder, device, rank, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
