"""Two-stage RGB action pretraining and joint residual transfer on the E4 Chain bank."""

import argparse
from contextlib import nullcontext
import fcntl
import math
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from e2.common import ROOT, read, sha, write
from e2.phase1 import save_pt
from .archives import OUT
from .cache import SIGNATURE, SPATIAL_ROOT
from .data import Bank
from .epoch_windows import EpochChunkBatches
from .fixed_windows import FixedChunkBatches
from .joint import EpochMetrics
from .model import osc
from .optim import BETAS, WEIGHT_DECAY, scheduled_lr, warmup_steps
from .live_model import CHUNK, EXECUTE, HISTORY
from .simplified_data import ChunkBatches, reset_observations, verify_bank
from .simplified_model import (BPP_EXPERIMENTS, CHUNK_RUNS, CLIP_BACKBONE, CLIP_EXPERIMENTS,
                               FIXED_BPP_EXPERIMENT, UNIQUE_BPP_EXPERIMENT, CLIPPatchGrid, ChunkTransfer, JointTransfer, RGBAction)
from .train import link_checkpoint

DEFAULT_CONFIG = Path(__file__).with_name("simplified.json")
DEFAULT_RUN = SPATIAL_ROOT / "training/simplified"


def joint_loss(outputs, demo_target, query_target, recipe):
    demo, query, z, delta = outputs
    demo_loss = F.mse_loss(demo, demo_target)
    query_loss = F.mse_loss(query, query_target)
    demo_energy = z.float().square().mean((1, 2))
    delta_energy = delta.float().square().mean((1, 2))
    res = (delta_energy / demo_energy.detach().clamp_min(1e-12)).mean()
    loss = query_loss + recipe["demo_weight"] * demo_loss + recipe["residual_weight"] * res
    return dict(loss=loss, demo_mse=demo_loss, query_mse=query_loss, res_loss=res,
                donor_energy=demo_energy.mean(), delta_energy=delta_energy.mean())


def batch_metrics(model, bank, donor, query, observations, recipe, *, evaluate=False):
    donor = torch.as_tensor(donor, device=bank.device)
    inputs = (bank.x[donor],)
    if query is not None:
        query = torch.as_tensor(query, device=bank.device)
        rgb, proprio = observations
        inputs += (rgb[query], proprio[query])
    with torch.autocast(bank.device.type, dtype=torch.bfloat16):
        output = model(*inputs)
    demo_target = osc(bank.y[donor])
    if query is None:
        values = dict(loss=F.mse_loss(output, demo_target))
        if evaluate:
            values["demo_osc7_mae"] = ((output - demo_target) * osc(bank.std)).abs().mean()
        return values
    query_target = osc(bank.y[query])
    values = joint_loss(output, demo_target, query_target, recipe)
    if evaluate:
        # Shared D(Z_d) is exactly the residual=0 prediction on the same query target.
        demo, pred, _, _ = output
        values["zero_query_mse"] = F.mse_loss(demo, query_target)
        for key, action in (("query", pred), ("zero_query", demo)):
            values[key + "_osc7_mae"] = ((action - query_target) * osc(bank.std)).abs().mean()
    return values


def metric_batches(model, bank, keys, observations, recipe, batch_size, *, evaluate=False, pair_rng=None):
    if isinstance(observations, (ChunkBatches, FixedChunkBatches, EpochChunkBatches)):
        mean, std = osc(bank.mean), osc(bank.std)
        for donor, rgb, state, actions in observations.batches(keys):
            target = (actions - mean) / std
            with torch.autocast(bank.device.type, dtype=torch.bfloat16):
                output = model(bank.x[donor], rgb, state)
                if evaluate:
                    zero = model.decode_query(output[2])
            values = joint_loss(output, osc(bank.y[donor]), target, recipe)
            if evaluate:
                values["zero_query_mse"] = F.mse_loss(zero, target)
                for key, pred in (("query", output[1]), ("zero_query", zero)):
                    values[key + "_osc7_mae"] = ((pred - target) * std).abs().mean()
            yield values, len(donor)
        return
    for start in range(0, len(keys), batch_size):
        batch = keys[start:start + batch_size]
        donor, query = (batch, None) if batch.ndim == 1 else batch.T
        if pair_rng is not None:
            query = bank.sample_queries(donor, "train", pair_rng)
        yield batch_metrics(model, bank, donor, query, observations, recipe, evaluate=evaluate), len(donor)


@torch.no_grad()
def validate(model, bank, val, observations, recipe, batch_size):
    model.eval()
    totals = EpochMetrics()
    local = val[dist.get_rank()::dist.get_world_size()]
    for values, count in metric_batches(model, bank, local, observations, recipe, batch_size, evaluate=True):
        totals.add(values, count)
    scores = totals.finish(bank.device)
    if scores["pairs"] != len(val):
        raise ValueError("Incomplete distributed validation")
    return scores


def gradient_norms(model):
    norms = {}
    for name, module in model.named_children():
        params = list(module.parameters())
        if any(p.grad is None for p in params):
            raise RuntimeError(f"Missing gradient in {name}")
        norms[name] = torch.stack([p.grad.detach().norm() for p in params]).norm().item()
    if isinstance(model, JointTransfer):
        vision = model.observation_encoder.vision
        if isinstance(vision, CLIPPatchGrid):
            rgb = vision.backbone.patch_embed.proj
            norms.update(vit_last_block=vision.backbone.blocks[-1].attn.qkv.weight.grad.norm().item(),
                         vision_projection=vision.projection.weight.grad.norm().item())
        else:
            rgb = vision[0]
        norms.update(transfer_backbone=model.transfer.project.weight.grad.norm().item(),
                     rgb=rgb.weight.grad.norm().item(),
                     proprio=model.observation_encoder.robot.weight.grad.norm().item())
    if not all(0 < n < math.inf for n in norms.values()):
        raise RuntimeError(f"Invalid gradients: {norms}")
    return norms


def optimizer_groups(model, peak_lrs):
    groups = {name: dict(name=name, lr=lr, params=[]) for name, lr in peak_lrs.items()}
    for path, parameter in model.named_parameters():
        name = "vision_backbone" if path.startswith("observation_encoder.vision.backbone.") else path.split(".", 1)[0]
        groups[name]["params"].append(parameter)
    if any(not g["params"] for g in groups.values()):
        raise ValueError("Empty optimizer parameter group")
    return list(groups.values())


def load_checkpoint(path, stage, bank, experiment):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck["stage"] != stage or ck["config"]["experiment"] != experiment
            or ck["index_sha256"] != bank.fingerprint or ck["feature_recipe"] != SIGNATURE
            or not all(torch.equal(ck[k], osc(getattr(bank, k)).cpu()) for k in ("mean", "std"))):
        raise ValueError(f"Incompatible stage, split, JEPA recipe or action normalization in {path}")
    return ck


def train_stage(stage, bank, settings, run, resume):
    rank, world = dist.get_rank(), dist.get_world_size()
    recipe = settings[stage]
    folder = run / stage
    folder.mkdir(exist_ok=True)
    last, best = folder / "last.pt", folder / "best.pt"
    if (last.exists() or best.exists()) and not (resume and last.exists()):
        raise FileExistsError(f"Existing {stage} checkpoints in {folder}. Use --resume.")
    seed = settings["seed"]
    torch.manual_seed(seed)
    batch_size = settings["global_batch"] // world
    ids = bank.ids["train"]
    steps = math.ceil(len(ids) / settings["global_batch"])
    total_steps = steps * recipe["epochs"]
    config = dict(experiment=settings["experiment"], **recipe, seed=seed, world=world,
                  global_batch=settings["global_batch"], steps_per_epoch=steps, precision="bf16",
                  optimizer="AdamW", betas=BETAS, weight_decay=WEIGHT_DECAY, schedule="warmup_cosine",
                  warmup_steps=warmup_steps(total_steps), clip_norm=settings["clip_norm"],
                  cosine_floor_fraction=settings["cosine_floor_fraction"])
    observations = None
    experiment = settings["experiment"]
    chunk = experiment in CHUNK_RUNS
    microbatch = min(settings.get("microbatch_per_rank", batch_size), batch_size)
    if microbatch < 1 or batch_size % microbatch or (microbatch != batch_size and not chunk):
        raise ValueError("Expected whole microbatches per rank and optimizer update")
    accumulation = batch_size // microbatch
    if stage == "stage1":
        model = RGBAction()
        val = np.array([i for i, row in enumerate(bank.rows) if row["fold"] == "val"])
        selection = "loss"
    else:
        parent_path = SPATIAL_ROOT / settings["parent"] if chunk else run / "stage1/best.pt"
        parent = load_checkpoint(parent_path, "stage1", bank, "e4_simplified_v1" if chunk else settings["experiment"])
        config.update(parent_sha256=sha(parent_path), parent_epoch=parent["epoch"],
                      train_self_pairs=True)
        if parent["best_epoch"] != parent["epoch"]:
            raise ValueError(f"Expected selected Stage 1 checkpoint at {parent_path}")
        vision_weights = None
        if experiment in CLIP_EXPERIMENTS:
            config.update(query_backbone=CLIP_BACKBONE, vision_sha256=settings["vision_sha256"],
                          vision_revision=settings["vision_revision"], microbatch_per_rank=microbatch,
                          accumulation=accumulation)
            if not last.is_file():
                vision_weights = ROOT / settings["vision_weights"]
                if sha(vision_weights) != config["vision_sha256"]:
                    raise ValueError(f"Pretrained Query ViT checksum mismatch: {vision_weights}")
        if chunk:
            model = ChunkTransfer(stage1_weights=parent["model"], experiment=experiment, vision_weights=vision_weights)
        else:
            model = JointTransfer(stage1_weights=parent["model"])
        del parent
        if chunk:
            config.update(action_horizon=CHUNK, execution_horizon=EXECUTE, demo_horizon=192,
                          query_observation="current_agentview_rgb_and_proprio", action="native_osc7",
                          start_sampling="per_query_permutation_v1", validation_seed=settings["validation_seed"])
            if experiment in BPP_EXPERIMENTS:
                config.update(query_observation="agentview_rgb_eye_in_hand_rgb_and_proprio",
                              history=HISTORY, observation_stride=1, observation_padding="repeat_first",
                              action_start="same_archive_index", action_padding="repeat_last", action_stride=1)
            if experiment in (FIXED_BPP_EXPERIMENT, UNIQUE_BPP_EXPERIMENT):
                loader = EpochChunkBatches if experiment == UNIQUE_BPP_EXPERIMENT else FixedChunkBatches
                observations = loader(bank, settings, world, rank, batch_size=microbatch)
                manifest = observations.manifest_path
                config.update(start_sampling="unique_query_starts_v1" if experiment == UNIQUE_BPP_EXPERIMENT else "fixed_windows_v1",
                              window_manifest=str(manifest.relative_to(SPATIAL_ROOT)),
                              window_manifest_sha256=sha(manifest), train_windows=len(observations.train),
                              val_windows=len(observations.val))
                if rank == 0:
                    print("Using query window manifest", config["window_manifest"], flush=True)
            else:
                observations = ChunkBatches(bank, settings, world, batch_size=microbatch)
            mean, std = (observations.stats[k] for k in ("proprio_mean", "proprio_std"))
            val = observations.val
        else:
            config["query_observation"] = "agentview_rgb_and_proprio_at_frame_0"
            rgb, proprio, mean, std = reset_observations(bank)
            observations = (rgb, proprio)
            val = np.load(OUT / "val_pairs.npy", allow_pickle=False)
        model.proprio_mean.copy_(mean)
        model.proprio_std.copy_(std)
        selection = "query_mse"
    model.to(bank.device)
    optimizer = torch.optim.AdamW(optimizer_groups(model, recipe["peak_lrs"]), betas=BETAS, weight_decay=WEIGHT_DECAY)
    history, gradients, baseline = [], {}, {}
    if last.exists():
        ck = load_checkpoint(last, stage, bank, settings["experiment"])
        if ck["config"] != config:
            raise ValueError(f"Resume config or Stage 1 parent changed for {last}")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        history, gradients, baseline = (ck[k] for k in ("history", "gradients", "baseline"))
        if isinstance(observations, ChunkBatches):
            observations.starts.visits[:] = ck["query_visits"].numpy()
        if rank == 0 and ck["best_epoch"] == ck["epoch"]:
            link_checkpoint(last, best)
        del ck
    ddp = DistributedDataParallel(model, device_ids=[bank.device.index]) if world > 1 else model
    if not history and stage == "stage2":
        baseline = validate(model, bank, val, observations, recipe, batch_size)
        if baseline["res_loss"] != 0 or baseline["query_mse"] != baseline["zero_query_mse"]:
            raise RuntimeError("Initial transfer must reproduce D(Z_d)")
    if rank == 0:
        print(stage, config, flush=True)
        if chunk:
            print("Initial validation", baseline, flush=True)
    for epoch in range(len(history) + 1, recipe["epochs"] + 1):
        started = monotonic()
        ddp.train()
        if chunk:
            order = observations.train_keys(epoch)[rank::world]
        else:
            order = np.random.default_rng([seed, epoch]).permutation(ids)
            order = np.resize(order, len(order) + (-len(order)) % world)[rank::world]
        rng = np.random.default_rng([seed, epoch, rank]) if stage == "stage2" and not chunk else None
        totals = EpochMetrics()
        batches = metric_batches(ddp, bank, order, observations, recipe, batch_size, pair_rng=rng)
        optimizer.zero_grad(set_to_none=True)
        for batch_idx in range(1, math.ceil(len(order) / batch_size) + 1):
            step = (epoch - 1) * steps + batch_idx
            for micro in range(accumulation):
                sync = world == 1 or micro + 1 == accumulation
                with nullcontext() if sync else ddp.no_sync():
                    values, count = next(batches)
                    (values["loss"] / accumulation).backward()
                totals.add(values, count)
            if step == (2 if stage == "stage2" else 1):
                gradients = gradient_norms(model)
                if rank == 0 and chunk:
                    print("Gradient norms at optimizer step", step, gradients, flush=True)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip_norm"], error_if_nonfinite=True)
            for group in optimizer.param_groups:
                peak = recipe["peak_lrs"][group["name"]]
                group["lr"] = scheduled_lr(step, total_steps, peak, peak * config["cosine_floor_fraction"])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        train = totals.finish(bank.device)
        trained = monotonic()
        scores = validate(model, bank, val, observations, recipe, batch_size)
        history.append(dict(epoch=epoch, step=step, train=train, val=scores,
                            lrs={g["name"]: g["lr"] for g in optimizer.param_groups}))
        if rank == 0:
            if experiment in (FIXED_BPP_EXPERIMENT, UNIQUE_BPP_EXPERIMENT):
                history[-1].update(train_seconds=trained - started, validation_seconds=monotonic() - trained)
            best_epoch = min(history, key=lambda h: h["val"][selection])["epoch"]
            record = dict(stage=stage, config=config, epoch=epoch, best_epoch=best_epoch,
                          history=history, baseline=baseline, gradients=gradients)
            save_pt(last, dict(**record, model=model.state_dict(), optimizer=optimizer.state_dict(),
                               mean=osc(bank.mean).cpu(), std=osc(bank.std).cpu(),
                               index_sha256=bank.fingerprint, feature_recipe=SIGNATURE,
                               **({"query_visits": torch.from_numpy(observations.starts.visits)}
                                  if isinstance(observations, ChunkBatches) else {})))
            if best_epoch == epoch:
                link_checkpoint(last, best)
            write(folder / "metrics.json", record)
            print(stage, epoch, scores, flush=True)
        dist.barrier()
    ck = load_checkpoint(best, stage, bank, settings["experiment"])
    model.load_state_dict(ck["model"], strict=True)
    selected = validate(model, bank, val, observations, recipe, batch_size)
    expected = history[ck["epoch"] - 1]["val"]
    if not all(math.isclose(v, expected[k], rel_tol=1e-5, abs_tol=1e-7) for k, v in selected.items()):
        raise RuntimeError("Reloaded best checkpoint did not reproduce validation")
    if rank == 0:
        write(folder / "offline_validation.json", dict(epoch=ck["epoch"], checkpoint_sha256=sha(best),
              selected=selected, baseline=baseline, gradients=gradients, config=config))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("stage1", "stage2", "both"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--resume", action="store_true", help="Continue from the stage's own last.pt if present")
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        settings = read(args.config)
        experiment = settings["experiment"]
        chunk = experiment in CHUNK_RUNS
        args.stage = args.stage or ("stage2" if chunk else "both")
        args.run = args.run or (SPATIAL_ROOT / "training" / CHUNK_RUNS[experiment] if chunk else DEFAULT_RUN)
        if chunk and args.stage != "stage2":
            raise ValueError("The native chunk recipe starts at Stage 2 with a pretrained RGBAction")
        worlds = (1, 2, 4) if experiment in CLIP_EXPERIMENTS else (2, 4)
        if dist.get_world_size() not in worlds or settings["global_batch"] != 256 or not torch.cuda.is_bf16_supported():
            raise ValueError(f"Expected {worlds} BF16 GPU ranks and global batch 256")
        args.run.mkdir(parents=True, exist_ok=True)
        with (args.run / "train.lock").open("a") as lock:
            if dist.get_rank() == 0:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            dist.barrier()
            bank = Bank("C", device, train_self_pairs=True)
            if dist.get_rank() == 0:
                verify_bank(bank, args.run)
            dist.barrier()
            stages = ("stage1", "stage2") if args.stage == "both" else (args.stage,)
            for stage in stages:
                train_stage(stage, bank, settings, args.run, args.resume)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
