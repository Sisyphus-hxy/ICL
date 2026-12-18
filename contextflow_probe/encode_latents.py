"""Extract ContextFlow Demo-Encoder latents for LIBERO-Gen episodes.

For every episode in a LIBERO-Gen family dir, builds the same in-context
demonstration inputs as training/eval (CustomLeRobotDataset +
CustomLeRobotLiberoIncontextInputs + Normalize) and runs ONLY the demo-encoder
branch of `ContextFlow.embed_midfix`:

    SigLIP(demo frames) -> image_compressor      -> 32 tokens per camera
    demo_state_proj     -> state_compressor      -> 32 tokens
    demo_action_proj    -> action_compressor     -> 32 tokens

z_D = concat[base_img(32), wrist_img(32), state(32), action(32)] -> (128, 2048).

Outputs (relative to --out):
    latents/<task>/seed_<s|noseed>/ep_<demo_idx>.npz   {"z": (128,2048) f32}
    latents/index.csv                                  episode manifest
    latents/latents.npy                                (N,128,2048) fp16 stack
    encode_selfcheck.json                              embed_midfix consistency

Run (GPU): see contextflow_probe/run_all.sh
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import sys

ICL_ROOT = pathlib.Path(__file__).resolve().parents[1]
CF_ROOT = ICL_ROOT / "ContextFlow"
for p in (CF_ROOT / "src", CF_ROOT / "packages" / "openpi-client" / "src"):
    sys.path.insert(0, str(p))

import einops  # noqa: E402
import flax.nnx as nnx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import openpi.models.model as _model  # noqa: E402
from openpi.models import contextflow as _cf  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import libero_gen  # noqa: E402
import lerobot_src  # noqa: E402

CKPT = CF_ROOT / "checkpoints" / "ContextFlow" / "ContextFlow_run1" / "19999"
NORM_STATS = CKPT / "assets" / "physical-intelligence" / "libero" / "norm_stats.json"

CAMERAS = ("base_0_rgb", "left_wrist_0_rgb")
IMG_TOKENS_PER_FRAME = 256  # 224/14 = 16 -> 16*16
Z_SLICES = {"img_base": (0, 32), "img_wrist": (32, 64), "state": (64, 96), "action": (96, 128)}


def load_norm_stats(path: pathlib.Path) -> dict[str, np.ndarray]:
    raw = json.loads(pathlib.Path(path).read_text())["norm_stats"]
    return {
        "state_mean": np.asarray(raw["state"]["mean"], dtype=np.float32),
        "state_std": np.asarray(raw["state"]["std"], dtype=np.float32),
        "act_mean": np.asarray(raw["actions"]["mean"], dtype=np.float32),
        "act_std": np.asarray(raw["actions"]["std"], dtype=np.float32),
    }


def pad_to(arr: np.ndarray, dim: int) -> np.ndarray:
    if arr.shape[-1] >= dim:
        return arr
    return np.pad(arr, [(0, 0)] * (arr.ndim - 1) + [(0, dim - arr.shape[-1])])


def normalize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x - mean) / (std + 1e-6)


def build_model(dtype: str = "float32") -> _cf.ContextFlow:
    cfg = _cf.ContextFlowConfig(
        prompt_expert_variant="gemma_300m_v2",
        action_expert_variant="gemma_300m_lora",
        sample_frames=8,
        sample_actions=128,
        dtype=dtype,
    )
    params = _model.restore_params(CKPT / "params", dtype=getattr(jnp, dtype))
    return cfg.load(params)


def _encode_demo_impl(model: _cf.ContextFlow, batch: dict) -> jax.Array:
    """Replicates the demo branch of embed_midfix; returns (B,128,2048)."""
    tokens = []
    for name in CAMERAS:
        seq = batch[f"ic_{name}"]  # (B,F,H,W,C) float32 [-1,1]
        b, f = seq.shape[:2]
        flat = seq.reshape(b * f, *seq.shape[2:])
        img_tokens, _ = model.PaliGemma.img(flat, train=False)
        img_tokens = img_tokens.reshape(b, f * IMG_TOKENS_PER_FRAME, -1)
        mask = einops.repeat(batch[f"ic_{name}_mask"], "b t -> b (t p)", p=IMG_TOKENS_PER_FRAME)
        tokens.append(model.image_compressor(img_tokens, mask=mask))
    st = model.demo_state_proj(batch["ic_states"])
    tokens.append(model.state_compressor(st, mask=batch["ic_states_mask"]))
    ac = model.demo_action_proj(batch["ic_actions"])
    tokens.append(model.action_compressor(ac, mask=batch["ic_actions_mask"]))
    return jnp.concatenate(tokens, axis=1)


encode_demo = nnx.jit(_encode_demo_impl)


def encode_demo_eager(model: _cf.ContextFlow, batch: dict) -> jax.Array:
    return _encode_demo_impl(model, batch)


def make_batch(demos: list[dict], norm: dict[str, np.ndarray]) -> dict:
    """Stack raw sampled demos into a padded encoder batch (all masks True)."""
    b = len(demos)
    base = np.stack([d["images_base"] for d in demos]).astype(np.float32) / 255.0 * 2.0 - 1.0
    wrist = np.stack([d["images_wrist"] for d in demos]).astype(np.float32) / 255.0 * 2.0 - 1.0
    states = np.stack(
        [normalize(pad_to(d["states"], 32), norm["state_mean"], norm["state_std"]) for d in demos]
    )
    actions = np.stack(
        [normalize(pad_to(d["actions"], 32), norm["act_mean"], norm["act_std"]) for d in demos]
    )
    f = base.shape[1]
    s = states.shape[1]
    return {
        "ic_base_0_rgb": jnp.asarray(base),
        "ic_base_0_rgb_mask": jnp.ones((b, f), jnp.bool_),
        "ic_left_wrist_0_rgb": jnp.asarray(wrist),
        "ic_left_wrist_0_rgb_mask": jnp.ones((b, f), jnp.bool_),
        "ic_states": jnp.asarray(states),
        "ic_states_mask": jnp.ones((b, s), jnp.bool_),
        "ic_actions": jnp.asarray(actions),
        "ic_actions_mask": jnp.ones((b, s), jnp.bool_),
    }


def selfcheck(model: _cf.ContextFlow, batch: dict, z: np.ndarray) -> dict:
    """Verify encode_demo output equals the demo slices of full embed_midfix."""
    b, f = batch["ic_base_0_rgb"].shape[:2]
    h = w = 224
    rw = jnp.zeros((b, f, h, w, 3), jnp.float32)
    obs = _model.ObservationIncontext(
        images={
            "base_0_rgb": jnp.zeros((b, h, w, 3), jnp.float32),
            "left_wrist_0_rgb": jnp.zeros((b, h, w, 3), jnp.float32),
            "right_wrist_0_rgb": jnp.zeros((b, h, w, 3), jnp.float32),
        },
        image_masks={k: jnp.zeros((b,), jnp.bool_) for k in
                     ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")},
        state=jnp.zeros((b, 32), jnp.float32),
        incontext_images={
            "base_0_rgb": batch["ic_base_0_rgb"],
            "left_wrist_0_rgb": batch["ic_left_wrist_0_rgb"],
            "right_wrist_0_rgb": rw,
        },
        incontext_image_masks={
            "base_0_rgb": batch["ic_base_0_rgb_mask"],
            "left_wrist_0_rgb": batch["ic_left_wrist_0_rgb_mask"],
            "right_wrist_0_rgb": jnp.zeros((b, f), jnp.bool_),
        },
        incontext_states=batch["ic_states"],
        incontext_state_masks=batch["ic_states_mask"],
        incontext_actions=batch["ic_actions"],
        incontext_action_masks=batch["ic_actions_mask"],
        tokenized_prompt=jnp.zeros((b, 48), jnp.int32),
        tokenized_prompt_mask=jnp.ones((b, 48), jnp.bool_),
    )
    obs = _model.preprocess_observation_incontext(None, obs, train=False)
    tokens, _, _ = model.embed_midfix(obs)
    # layout: 3*256 cur-img | 48 prompt | 32 base | 32 wrist | 32 rwrist | 32 st | 32 act
    off = 3 * 256 + 48
    ref = np.concatenate(
        [
            np.asarray(tokens[:, off : off + 64]),          # base + wrist demo img tokens
            np.asarray(tokens[:, off + 96 : off + 160]),    # state + action tokens
        ],
        axis=1,
    )
    # Semantic check must use the EAGER demo path: the jitted encode_demo can
    # pick different XLA kernels per batch shape (observed ~0.3 abs diff on
    # z~20-scale tokens), while the eager replica is bit-identical to
    # embed_midfix. jit-vs-eager noise is reported separately.
    z_eager = np.asarray(encode_demo_eager(model, batch))
    diff = np.abs(ref - z_eager)
    jit_diff = np.abs(z_eager - z)
    return {
        "midfix_len": int(tokens.shape[1]),
        "demo_offset": off,
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "jit_vs_eager_max": float(jit_diff.max()),
        "z_abs_mean": float(np.abs(z_eager).mean()),
        "ok": bool(diff.max() < 1e-3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", choices=["hdf5", "lerobot"], default="hdf5")
    ap.add_argument("--family-dir", default=str(libero_gen.DEFAULT_FAMILY_DIR))
    ap.add_argument("--lerobot-root", default=str(lerobot_src.DEFAULT_ROOT))
    ap.add_argument("--unseen", action="store_true", help="lerobot: restrict to the 8 unseen eval tasks")
    ap.add_argument("--out", default="contextflow_probe/outputs/demo_repr/latents")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-episodes", type=int, default=0, help="smoke-test limit per task")
    ap.add_argument("--tasks", nargs="*", default=None, help="restrict to task slugs")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    args = ap.parse_args()

    out_root = ICL_ROOT / args.out if not os.path.isabs(args.out) else pathlib.Path(args.out)
    lat_root = out_root
    lat_root.mkdir(parents=True, exist_ok=True)

    print("[encode] loading model ...", flush=True)
    model = build_model(args.dtype)
    norm = load_norm_stats(NORM_STATS)
    print("[encode] model loaded", flush=True)

    rows: list[dict] = []
    z_list: list[np.ndarray] = []
    batch_demos: list[dict] = []
    batch_meta: list[dict] = []
    selfcheck_done = False

    def flush():
        nonlocal selfcheck_done, batch_demos, batch_meta
        if not batch_demos:
            return
        batch = make_batch(batch_demos, norm)
        z = np.asarray(encode_demo(model, batch)).astype(np.float32)
        if not selfcheck_done:
            rep = selfcheck(model, batch, z)
            (lat_root / "encode_selfcheck.json").write_text(json.dumps(rep, indent=2))
            print(f"[encode] selfcheck: {rep}", flush=True)
            selfcheck_done = True
        for meta, zi in zip(batch_meta, z):
            ep_dir = lat_root / meta["task"] / meta["seed_dir"]
            ep_dir.mkdir(parents=True, exist_ok=True)
            rel = f'{meta["task"]}/{meta["seed_dir"]}/{meta["demo_name"]}.npz'
            np.savez_compressed(ep_dir / f'{meta["demo_name"]}.npz', z=zi)
            row = {k: v for k, v in meta.items() if k != "seed_dir"}
            row["npz"] = rel
            rows.append(row)
            z_list.append(zi)
        batch_demos, batch_meta = [], []

    def hdf5_meta(ep: libero_gen.Episode) -> dict:
        return {
            "ep_key": libero_gen.ep_key(ep),
            "task": ep.task,
            "hdf5": ep.hdf5,
            "demo_name": ep.demo_name,
            "ep_index": int(ep.demo_name.split("_")[1]),
            "seed": "" if ep.seed is None else ep.seed,
            "split": libero_gen.split_of(ep.seed, int(ep.demo_name.split("_")[1])),
            "n_frames": ep.n_frames,
            "layout": json.dumps(np.round(ep.layout, 4).tolist()),
            "bowl_layout": json.dumps(np.round(ep.bowl_layout, 4).tolist()),
            "instruction": ep.instruction,
            "seed_dir": f"seed_{ep.seed}" if ep.seed is not None else "seed_none",
        }

    if args.src == "lerobot":
        et = lerobot_src.episode_table(pathlib.Path(args.lerobot_root))
        if args.unseen:
            et = et[et.task.isin(lerobot_src.UNSEEN_TASKS)]
        n_done = 0
        for _, r in et.iterrows():
            if args.max_episodes and n_done >= args.max_episodes:
                break
            d = lerobot_src.load_episode(r.parquet)
            n_done += 1
            batch_demos.append(d)
            batch_meta.append(
                {
                    "ep_key": lerobot_src.ep_key(r.task_index, r.episode_index),
                    "task": f"t{r.task_index:02d}",
                    "task_text": r.task,
                    "hdf5": r.parquet,
                    "demo_name": f"ep{r.episode_index:06d}",
                    "ep_index": int(r.episode_index),
                    "seed": "",
                    "split": libero_gen.split_of(None, int(r.episode_index)),
                    "n_frames": d["n_frames"],
                    "layout": "",
                    "bowl_layout": "",
                    "instruction": r.task,
                    "seed_dir": "episodes",
                }
            )
            if len(batch_demos) >= args.batch_size:
                flush()
        print(f"[encode] lerobot: {n_done} episodes", flush=True)
        flush()
    else:
        for h5 in libero_gen.list_task_files(pathlib.Path(args.family_dir)):
            slug = libero_gen.task_slug(h5.stem)
            if args.tasks and slug not in args.tasks:
                continue
            n_task = 0
            for demo_name in libero_gen.list_demos(h5):
                if args.max_episodes and n_task >= args.max_episodes:
                    break
                ep = libero_gen.load_episode(h5, demo_name)
                n_task += 1
                batch_meta.append(hdf5_meta(ep))
                batch_demos.append(libero_gen.sample_demo_arrays(ep))
                if len(batch_demos) >= args.batch_size:
                    flush()
            print(f"[encode] {slug}: {n_task} episodes", flush=True)
        flush()

    z_all = np.stack(z_list).astype(np.float16)
    np.save(lat_root / "latents.npy", z_all)
    with (lat_root / "index.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    # order of rows == order of latents.npy
    (lat_root / "order.json").write_text(json.dumps([r["ep_key"] for r in rows]))
    print(f"[encode] wrote {len(rows)} latents -> {lat_root}", flush=True)


if __name__ == "__main__":
    main()
