"""Train the E4 live action policy from scratch using a frozen demonstration encoder."""

import argparse
from contextlib import nullcontext
import fcntl
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from e2.common import read, sha, write
from e2.phase1 import save_pt
from .archives import OUT
from .cache import SHAPE, SIGNATURE, SPATIAL_ROOT, bank_file
from .data import Bank, LEGACY_FRAME
from .joint import EpochMetrics, REC_WEIGHT, RES_WEIGHT, action_loss
from .model import LATENT, TOKENS
from .live_data import QueryWindows, WindowSampler
from .live_model import CHUNK, EXECUTE, LiveChain
from .optim import BETAS, WEIGHT_DECAY, scheduled_lr
from .train import link_checkpoint

DEFAULT_RUN = SPATIAL_ROOT / 'training/live_query_scratch'
DEFAULT_PARENT = SPATIAL_ROOT / 'training/joint/best.pt'
PEAK_LRS = dict(transfer=1e-4, decoder=1e-5)


def resume_schedule(saved, config, epoch, groups):
    """An explicit horizon extension starts at the restored optimizer LRs."""
    previous = saved.copy()
    extension = previous.pop('lr_extension', None)
    old_epochs = previous['epochs']
    if previous != dict(config, epochs=old_epochs) or config['epochs'] < old_epochs:
        raise ValueError('Incompatible live-policy resume settings')
    if config['epochs'] > old_epochs:
        extension = dict(from_epochs=old_epochs, start_epoch=epoch,
                         start_lrs={g['name']: g['lr'] for g in groups})
    if extension is not None:
        config['lr_extension'] = extension


def live_lr(name, step, config):
    steps = config['steps_per_epoch']
    total = steps * config['epochs']
    peak = config['peak_lrs'][name]
    floor = .1 * peak
    extension = config.get('lr_extension')
    if extension is None:
        return scheduled_lr(step, total, peak, floor)
    start = steps * extension['start_epoch']
    progress = (step - start) / (total - start)
    return floor + (extension['start_lrs'][name] - floor) * (1 + math.cos(math.pi * progress)) / 2


@torch.no_grad()
def encode_demos(model, rows, device):
    audit = read(SPATIAL_ROOT / 'cache_audit.json')
    if audit['recipe'] != SIGNATURE or tuple(audit['shape']) != SHAPE or audit['rgb_episodes'] != len(rows):
        raise ValueError('Unverified demo feature bank')
    model.behavior_encoder.eval()
    codes = torch.zeros(len(rows), TOKENS, LATENT, device=device)
    ids = np.array_split(np.arange(len(rows)), dist.get_world_size())[dist.get_rank()]
    for start in range(0, len(ids), 32):
        batch = ids[start:start+32]
        arrays = []
        for i in batch:
            row = rows[i]
            path = bank_file(row['id'].rsplit('/', 1)[-1], row['archive_sha'])
            x = np.load(path, allow_pickle=False)
            if x.shape != SHAPE or x.dtype != np.float16:
                raise ValueError(f'Invalid demo features in {path}')
            arrays.append(x)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            codes[batch[0]:batch[-1]+1] = model.encode_demo(torch.from_numpy(np.stack(arrays)).to(device))
    dist.all_reduce(codes)
    if not torch.isfinite(codes).all() or not torch.allclose(codes.square().mean((1, 2)), torch.ones_like(codes[:, 0, 0]), atol=1e-4):
        raise ValueError('Invalid frozen demo latents')
    return codes


def errors(action, target, scale):
    diff = action - target
    return dict(transfer_loss=(diff / scale).square().mean(), xyz_command_mae=diff[..., :3].abs().mean(),
                rot6d_mae=diff[..., 3:9].abs().mean(),
                grip_accuracy=((action[..., -1] > 0) == (target[..., -1] > 0)).float().mean())


def losses(outputs, demo_target, target, scale, self_pairs):
    action, demo, z, delta = outputs
    v = errors(action, target, scale)
    donor_energy = z.float().square().sum((1, 2))
    delta_energy = delta.float().square().sum((1, 2))
    rec = action_loss(demo, demo_target)
    res = delta_energy / (donor_energy.detach() + 1e-8)
    reg = torch.where(self_pairs, delta.float().square().mean((1, 2)), RES_WEIGHT * res).mean()
    v.update(rec_loss=rec, res_loss=res.mean(), donor_energy=donor_energy.mean(), delta_energy=delta_energy.mean(),
             loss=v['transfer_loss'] + REC_WEIGHT * rec + reg)
    return v


@torch.no_grad()
def validate(model, loader, sampler, keys, bank, codes, scale, stale=False):
    model.eval()
    if stale:
        keys = np.column_stack((keys, np.ones(len(keys), dtype=int)))
    sampler.keys = keys[dist.get_rank()::dist.get_world_size()]
    totals = EpochMetrics()
    for batch in loader:
        donor, self_pairs, rgb, state, target, *extra = [x.to(bank.device, non_blocking=True) for x in batch]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = codes[donor]
            obs = model.observe(rgb, state)
            action, delta = model.conditioned_action(z, obs)
            values = losses((action, model.decoder(z), z, delta), bank.y[donor], target, scale, self_pairs)
            zero = model.decode_chunk(z, obs)
            values.update({'zero_'+k: v for k, v in errors(zero, target, scale).items()})
            if stale:
                other, _ = model.predict_action(z, *extra)
                values.update({'stale_'+k: v for k, v in errors(other, target, scale).items()})
        totals.add(values, len(donor))
    result = totals.finish(bank.device)
    if result['pairs'] != len(keys):
        raise ValueError('Lost validation pairs')
    return result


def run(args, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    if world not in (2, 4) or 256 % (world * args.microbatch):
        raise ValueError("Expected 2 or 4 GPU ranks and an integral global batch of 256")
    accum = 256 // (world * args.microbatch)
    print(f'rank={rank} loading frozen JEPA feature bank', flush=True)
    parent = torch.load(args.parent, weights_only=True, map_location='cpu')
    frame = parent['config'].get('pose_frame', LEGACY_FRAME)
    bank = Bank('A', device, fixed_pose_frame=frame['kind'] == 'fixed_train_eef')
    bank.load_partners(OUT, train_self_pairs=True)
    dataset = QueryWindows(bank.rows)
    scale = dataset.stats['action_std'].to(device)
    sampler = WindowSampler()
    loader = DataLoader(dataset, batch_size=args.microbatch, sampler=sampler, num_workers=args.workers,
                        persistent_workers=args.workers > 0, pin_memory=True)
    val_pairs = np.load(OUT/'val_pairs.npy')
    val_keys = dataset.keys(*val_pairs.T, np.random.default_rng(1024))
    lineage = dict(data=bank.fingerprint, geometry=bank.names, feature_recipe=SIGNATURE)
    if (parent['stage'] != 'joint' or parent['lineage'] != lineage or frame != bank.pose_frame
            or not all(torch.equal(parent[k], getattr(bank, k).cpu()) for k in ('mean', 'std'))):
        raise ValueError('Parent checkpoint does not match the training bank')
    model = LiveChain(len(bank.names), bank.mean.cpu(), bank.std.cpu(),
                      dataset.stats['proprio_mean'], dataset.stats['proprio_std'])
    model.load_demo_encoder(parent['model'])
    del parent
    initial = {k: v.detach().clone() for k, v in model.state_dict().items()} if rank == 0 else {}
    model.to(device)
    codes = encode_demos(model, bank.rows, device)
    ddp = DDP(model, device_ids=[device.index])
    opt = torch.optim.AdamW([dict(params=[p for p in getattr(model,k).parameters() if p.requires_grad],
                                   lr=v, name=k) for k,v in PEAK_LRS.items()], betas=BETAS, weight_decay=WEIGHT_DECAY)
    ids = bank.ids['train']
    steps = math.ceil(len(ids)/256)
    config = dict(version=2, frozen_demo_encoder=True, train_self_pairs=True,
                  action_initialization='scratch', loaded_modules=['behavior_encoder'],
                  parent_sha=sha(args.parent), epochs=args.epochs, seed=args.seed, world=world,
                  microbatch=args.microbatch, accumulation=accum, global_batch=256, steps_per_epoch=steps,
                  peak_lrs=PEAK_LRS, rec_weight=REC_WEIGHT, res_weight=RES_WEIGHT,
                  pose_frame=bank.pose_frame, history=2, action_horizon=CHUNK, execution_horizon=EXECUTE,
                  validation_pairs=len(val_keys), validation_seed=1024,
                  demo_input='agentview_rgb_64', query_inputs=['agentview_rgb','eye_in_hand_rgb','ee_pos','ee_ori','gripper_states'],
                  action='delta_xyz_rot6d_grip', selection='val.transfer_loss')
    last, best = args.output/'last.pt', args.output/'best.pt'
    history, gradients = [], {}
    if last.exists():
        ck = torch.load(last, weights_only=True, map_location='cpu')
        if ck['stage'] != 'live_query' or ck['lineage'] != lineage:
            raise ValueError('Incompatible live-policy resume')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        resume_schedule(ck['config'], config, ck['epoch'], opt.param_groups)
        history, gradients, baseline = ck['history'], ck['gradients'], ck['baseline']
        if rank == 0:
            print(f"Restored model and optimizer from {last}, completed epoch {ck['epoch']}/{args.epochs}", flush=True)
        if rank==0 and ck['best_epoch']==ck['epoch']:
            link_checkpoint(last,best)
        del ck
    else:
        if best.exists():
            raise FileExistsError(best)
        if rank == 0:
            print(f"Starting at epoch 0/{args.epochs} with a fresh optimizer and action policy; "
                  f"loaded only the frozen behavior_encoder from {args.parent}", flush=True)
        baseline = validate(model, loader, sampler, val_keys, bank, codes, scale)
        if baseline['residual_to_donor_rms'] != 0 or baseline['transfer_loss'] != baseline['zero_transfer_loss']:
            raise RuntimeError('Zero-initialized live transfer does not match residual=0')
    if rank == 0:
        print(config, flush=True)
    for epoch in range(len(history)+1, args.epochs+1):
        started = time.monotonic()
        rng = np.random.default_rng([args.seed, epoch])
        donors = np.resize(rng.permutation(ids), steps*256)
        keys = dataset.keys(donors, bank.sample_queries(donors, 'train', rng), rng)
        sampler.keys = keys[rank::world]
        ddp.train()
        opt.zero_grad(set_to_none=True)
        totals = EpochMetrics()
        for i,batch in enumerate(loader):
            update = (i+1) % accum == 0
            step = (epoch-1)*steps + i//accum+1
            ix, self_pairs, rgb, state, target = [x.to(device, non_blocking=True) for x in batch]
            with nullcontext() if update else ddp.no_sync():
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    out = ddp(codes[ix],rgb,state,self_pairs)
                    values = losses(out,bank.y[ix],target,scale,self_pairs)
                (values['loss']/accum).backward()
            totals.add(values,len(ix))
            if update:
                if step==2:
                    probes = dict(transfer=model.transfer.project.weight, live_vision=model.transfer.observations.vision[0].weight,
                                  live_proprio=model.transfer.observations.robot.weight, decoder=model.decoder.head[-1].weight)
                    gradients={name: p.grad.norm().item() for name,p in probes.items()}
                    if not all(math.isfinite(x) and x>0 for x in gradients.values()):
                        raise RuntimeError(f'Broken online supervision: {gradients}')
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                for g in opt.param_groups:
                    g['lr']=live_lr(g['name'],step,config)
                opt.step()
                opt.zero_grad(set_to_none=True)
        train=totals.finish(device)
        val=validate(model,loader,sampler,val_keys,bank,codes,scale)
        history.append(dict(epoch=epoch,train=train,val=val))
        if rank==0:
            best_epoch=min(history,key=lambda h:h['val']['transfer_loss'])['epoch']
            save_pt(last,dict(stage='live_query',epoch=epoch,best_epoch=best_epoch,model=model.state_dict(),
                              optimizer=opt.state_dict(),stats=dataset.stats,config=config,lineage=lineage,
                              history=history,baseline=baseline,gradients=gradients))
            if best_epoch==epoch:
                link_checkpoint(last,best)
            write(args.output/'metrics.json',dict(config=config,history=history,baseline=baseline,best_epoch=best_epoch))
            print(f"epoch={epoch} val={val['transfer_loss']:.4f} zero={val['zero_transfer_loss']:.4f} "
                  f"demo={val['rec_loss']:.4f} ratio={val['residual_to_donor_rms']:.3f} seconds={time.monotonic()-started:.1f}",flush=True)
        dist.barrier()
    ck=torch.load(best,weights_only=True,map_location='cpu')
    model.load_state_dict(ck['model'])
    final=validate(model,loader,sampler,val_keys,bank,codes,scale,stale=True)
    if rank==0:
        for k,v in history[ck['epoch']-1]['val'].items():
            if not math.isclose(final[k],v,rel_tol=1e-5,abs_tol=1e-7):
                raise ValueError(f'Best checkpoint reload differs on {k}')
        changes = {}
        for name, module in model.named_children():
            differences = [(p.detach().cpu() - initial[f'{name}.{k}']).flatten() for k,p in module.named_parameters()]
            changes[name] = torch.cat(differences).square().mean().sqrt().item()
        if any(changes[k] != 0 for k in ('behavior_encoder', 'action_encoder')) or not all(changes[k] > 0 for k in PEAK_LRS):
            raise ValueError(f'Unexpected parameter changes: {changes}')
        write(args.output/'offline_validation.json',dict(epoch=ck['epoch'],checkpoint_sha256=sha(best),
              baseline=baseline,selected=final,parameter_change_rms=changes,gradients=gradients))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=DEFAULT_RUN)
    p.add_argument('--parent',type=Path,default=DEFAULT_PARENT)
    p.add_argument('--microbatch',type=int,default=64)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--seed',type=int,default=41)
    args=p.parse_args()
    device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl',device_id=device)
    try:
        torch.manual_seed(args.seed)
        args.output.mkdir(parents=True,exist_ok=True)
        with (args.output/'train.lock').open('a') as lock:
            if dist.get_rank()==0:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            dist.barrier()
            run(args,device)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    main()
