"""Prepare a held-out E4 video prompt and run one observation-conditioned LIBERO rollout."""

import argparse
from collections import deque
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from behavior_transfer.dataset import resized_rgb, save_feature
from behavior_transfer.sampling import frame_indices
from e2.common import read, sha, write
from .archives import CATALOG, OUT, TEST, verified
from .cache import CKPT, SHAPE, SIGNATURE, SPATIAL_ROOT, WEIGHTS, encode, load_encoder
from .eval_chain import DEFAULT_PROMPT_SLOTS, HORIZON, WARMUP, paths
from .live_data import history_indices, upright_pair
from .live_model import CHUNK, EXECUTE, HISTORY, LiveChain, PromptedLivePolicy, environment_actions, proprioception
from .simplified_model import BPP_EXPERIMENTS, CHUNK_RUNS, ChunkTransfer


@torch.inference_mode()
def prepare_prompt(task, donor, dest, *, encoder=None):
    raw = paths(task)[2]
    size, digest = CATALOG['files'][f'{TEST}/{raw.name}']
    if not verified(raw, size, digest) or sha(CKPT) != WEIGHTS:
        raise ValueError('Unexpected prompt archive or JEPA weights')
    with h5py.File(raw) as f:
        video = f[f'data/demo_{donor}/obs/agentview_rgb']
        frames = video[:][frame_indices(len(video))]
        convention = f['data'].attrs['macros_image_convention']
        if convention == 'opengl':
            frames = frames[:, ::-1]
        elif convention != 'opencv':
            raise ValueError(convention)
    patches = encode(encoder if encoder is not None else load_encoder('cuda'), resized_rgb(frames, 384))
    if patches.shape != SHAPE or not np.isfinite(patches).all():
        raise ValueError('Invalid prompt features')
    save_feature(dest, patches)
    write(dest.with_suffix('.json'), dict(recipe=SIGNATURE, task=task, donor=donor, sha256=sha(dest)))


def policy_observations(history):
    obs = {}
    for key, sim_key in (('agentview_rgb', 'agentview_image'), ('eye_in_hand_rgb', 'robot0_eye_in_hand_image')):
        upright = np.stack([o[sim_key][::-1] for o in history])
        frames = torch.from_numpy(upright).permute(0, 3, 1, 2).float().div_(255)
        obs[key] = torch.nn.functional.interpolate(frames, (224, 224), mode='bilinear', align_corners=False)[None]
    rotation = Rotation.from_quat(np.stack([o['robot0_eef_quat'] for o in history]))
    obs['ee_ori'] = torch.from_numpy(rotation.as_matrix()[:, :2].reshape(HISTORY, 6)).float()[None]
    for key, sim_key in (('ee_pos', 'robot0_eef_pos'), ('gripper_states', 'robot0_gripper_qpos')):
        obs[key] = torch.from_numpy(np.stack([o[sim_key] for o in history])).float()[None]
    return obs


def live_commands(policy, history):
    actions = policy.predict_action(policy_observations(history))['action'][0].detach().cpu().numpy()
    if actions.shape != (CHUNK, 10) or not np.isfinite(actions).all():
        raise ValueError('Expected a finite 16 x 10 action chunk')
    return environment_actions(actions)


def chunk_camera_names(experiment):
    return ('agentview', 'robot0_eye_in_hand') if experiment in BPP_EXPERIMENTS else ('agentview',)


def chunk_observations(history, experiment, convention):
    now = len(history) - 1
    indices = history_indices(now) if experiment in BPP_EXPERIMENTS else (now,)
    observations = [history[i] for i in indices]
    cameras = chunk_camera_names(experiment)
    rgb = np.stack([[obs[name + '_image'] for name in cameras] for obs in observations])
    rgb = np.ascontiguousarray(upright_pair(rgb, convention))
    state = proprioception(np.stack([obs['robot0_eef_pos'] for obs in observations]),
                           Rotation.from_quat(np.stack([obs['robot0_eef_quat'] for obs in observations])),
                           np.stack([obs['robot0_gripper_qpos'] for obs in observations]))
    return torch.from_numpy(rgb)[None], torch.from_numpy(state)[None]


@torch.inference_mode()
def chunk_planner(checkpoint, features, *, device='cpu'):
    from robosuite import macros

    config = checkpoint['config']
    if (checkpoint['stage'] != 'stage2' or config['experiment'] not in CHUNK_RUNS
            or checkpoint['feature_recipe'] != SIGNATURE
            or (config['action_horizon'], config['execution_horizon']) != (CHUNK, EXECUTE)):
        raise ValueError('Incompatible native chunk checkpoint')
    model = ChunkTransfer(experiment=config['experiment']).eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    model.to(device)
    z = model.encode_demo(features.to(device))
    mean, std = checkpoint['mean'].to(device), checkpoint['std'].to(device)

    @torch.inference_mode()
    def plan(history):
        rgb, proprio = chunk_observations(history, config['experiment'], macros.IMAGE_CONVENTION)
        pred, _, _ = model.predict_from_latent(z, rgb.to(device), proprio.to(device))
        return (pred[0] * std + mean).cpu().numpy()

    return plan


def execute_chunks(env, history, plan, max_steps):
    replans, steps = [], 0
    success = bool(env.check_success())
    while not success and steps < max_steps:
        replans.append(steps)
        commands = plan(history)
        if commands.shape != (CHUNK, 7) or not np.isfinite(commands).all():
            raise ValueError('Expected a finite 16 x 7 OSC action chunk')
        for command in commands[:min(EXECUTE, max_steps - steps)]:
            obs, _, _, _ = env.step(command)
            history.append(obs)
            steps += 1
            success = bool(env.check_success())
            if success:
                break
    return dict(success=success, steps=steps, replan_steps=replans)


def run_trial(policy, task, layout, max_steps, *, native_chunk=False, expected_warm_state=None, camera_names=('agentview',)):
    from libero.libero.envs.env_wrapper import ControlEnv

    bddl, init, _ = paths(task)
    states = torch.load(init, weights_only=False, map_location='cpu')
    if not 0 <= layout < len(states) or not 1 <= max_steps <= HORIZON:
        raise ValueError('Invalid layout or rollout horizon')
    env = ControlEnv(str(bddl), use_camera_obs=True, has_offscreen_renderer=True,
                     hard_reset=False, ignore_done=True, control_freq=20,
                     **({'camera_names': list(camera_names)} if native_chunk else {}))
    try:
        if not env.robots[0].controller.use_delta:
            raise ValueError('Expected delta OSC_POSE')
        env.seed(7)
        env.env.reset()
        initial = env.set_init_state(np.asarray(states[layout]))
        controller = env.robots[0].controller
        controller.update(force=True)
        controller.reset_goal()
        env.robots[0].gripper.current_action = np.zeros(2)
        history = deque([initial] * HISTORY, maxlen=HISTORY)
        warmup = np.r_[np.zeros(6), -1.]
        for _ in range(WARMUP):
            obs, _, _, _ = env.step(warmup)
            history.append(obs)
        if expected_warm_state is not None and not np.allclose(
                env.get_sim_state(), expected_warm_state, atol=1e-7, rtol=0):
            raise ValueError(f'Post-warmup state differs from the baseline for {task}/{layout}')
        plan = policy if native_chunk else lambda h: live_commands(policy, h)
        return dict(task=task, layout=layout, **execute_chunks(env, history, plan, max_steps))
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prompt', 'rollout'))
    parser.add_argument('--task', required=True)
    parser.add_argument('--layout', type=int, default=0)
    parser.add_argument('--max-steps', type=int, default=HORIZON)
    parser.add_argument('--policy', choices=('live_query_scratch', *CHUNK_RUNS.values()), default='live_query_scratch')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    native_chunk = args.policy in CHUNK_RUNS.values()
    args.checkpoint = args.checkpoint or SPATIAL_ROOT/'training'/args.policy/('stage2/best.pt' if native_chunk else 'best.pt')
    args.output = args.output or SPATIAL_ROOT/'evaluation'/args.policy
    if args.task not in read(OUT/'data_summary.json')['official_test_tasks']:
        parser.error('Select an official held-out Chain task')
    donor = args.layout % DEFAULT_PROMPT_SLOTS
    folder = args.output / args.task
    dest = folder/'prompts'/f'demo_{donor}.npy'
    if args.mode == 'prompt':
        prepare_prompt(args.task, donor, dest)
        return
    meta = read(dest.with_suffix('.json'))
    if meta != dict(recipe=SIGNATURE, task=args.task, donor=donor, sha256=sha(dest)):
        raise ValueError('Prompt source mismatch')
    ck = torch.load(args.checkpoint, weights_only=True, map_location='cpu', mmap=True)
    config = ck['config']
    features = torch.from_numpy(np.load(dest, allow_pickle=False)).float()[None]
    if native_chunk:
        if CHUNK_RUNS.get(config['experiment']) != args.policy:
            parser.error('The checkpoint and the selected chunk policy must use the same visual encoder')
        policy = chunk_planner(ck, features)
    else:
        if (ck['stage'] != 'live_query' or config['version'] != 2 or ck['lineage']['feature_recipe'] != SIGNATURE
                or (config['history'], config['action_horizon'], config['execution_horizon']) != (HISTORY, CHUNK, EXECUTE)):
            raise ValueError('Incompatible live policy')
        state = ck['model']
        model = LiveChain(len(ck['lineage']['geometry']), state['plan_mean'], state['plan_std'],
                          state['proprio_mean'], state['proprio_std'])
        model.load_state_dict(state)
        policy = PromptedLivePolicy(model)
        policy.prompt(features)
    result = run_trial(policy, args.task, args.layout, args.max_steps, native_chunk=native_chunk,
                       camera_names=chunk_camera_names(config.get('experiment')))
    result.update(checkpoint_sha256=sha(args.checkpoint), donor=donor, prompt_sha256=meta['sha256'])
    write(folder/f'layout_{args.layout:02d}'/'result.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
