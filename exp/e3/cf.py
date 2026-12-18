"""Native ContextFlow flow matching and sampling with a cached demonstration memory."""

import dataclasses
from functools import lru_cache
import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx
from contextflow_probe.encode_latents import (
    CKPT,
    build_model,
    load_norm_stats,
    NORM_STATS,
    CAMERAS,
    make_batch,
    encode_demo,
    pad_to,
    normalize,
)
from openpi.models.model import ObservationIncontext
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.shared.nnx_utils import module_jit


@nnx.jit
def flow_gradient(model, memory, obs, actions, rng):
    def loss(m):
        return model.compute_loss(rng, obs, actions, train=False, demo_memory=m).mean()

    return jax.value_and_grad(loss)(memory)


@nnx.jit
def sample(model, memory, obs, rng):
    return model.sample_actions(rng, obs, demo_memory=memory)


class ContextPolicy:
    def __init__(self, release=False):
        assert jax.default_backend() == "gpu"
        x = jnp.ones((128, 128))
        assert (x @ x).mean().item() == 128
        self.norm = load_norm_stats(NORM_STATS)
        if release:
            from openpi.training.config import get_config
            from openpi.models.model import restore_params

            cfg = get_config("ContextFlow").model
            self.model = cfg.load(restore_params(CKPT / "params", dtype=jnp.float32))
        else:
            self.model = build_model()
        self.original_sample = module_jit(self.model.sample_actions)
        self.tokens = lru_cache(maxsize=256)(PaligemmaTokenizer().tokenize)

    def native(self, demos):
        return np.asarray(encode_demo(self.model, make_batch(demos, self.norm)))

    def set_demos(self, demos):
        batch = make_batch(demos, self.norm)
        images = {k: batch["ic_" + k] for k in CAMERAS}
        masks = {k: batch["ic_" + k + "_mask"] for k in CAMERAS}
        images["right_wrist_0_rgb"] = -jnp.ones_like(images[CAMERAS[0]])
        masks["right_wrist_0_rgb"] = jnp.zeros_like(masks[CAMERAS[0]])
        self.demo_fields = dict(
            incontext_images=images,
            incontext_image_masks=masks,
            incontext_states=batch["ic_states"],
            incontext_state_masks=batch["ic_states_mask"],
            incontext_actions=batch["ic_actions"],
            incontext_action_masks=batch["ic_actions_mask"],
        )

    def set_release_memory(self, memory):
        # The release model keeps slots for the absent right wrist between
        # the two real cameras and the state/action banks.
        memory = jnp.asarray(memory)
        n = self.model.num_image_queries
        expected = 2 * n + self.model.num_state_queries + self.model.num_action_queries
        if memory.shape[1] != expected:
            raise ValueError(f"Expected {expected} valid release slots")
        blank = jnp.zeros_like(memory[:, :n])
        tokens = jnp.concatenate(
            (memory[:, : 2 * n], blank, memory[:, 2 * n :]), axis=1
        )
        mask = (
            jnp.ones(tokens.shape[:2], dtype=jnp.bool_).at[:, 2 * n : 3 * n].set(False)
        )
        self.release_memory = (tokens, mask)

    def original_actions(self, batches, seed, active=None, adapted=False):
        obs = self.observations(batches)
        if not adapted:
            obs = dataclasses.replace(obs, **self.demo_fields)
        rng = jax.random.key(seed)
        shape = (len(batches), self.model.action_horizon, self.model.action_dim)
        # Draw the identical noise used by the batched ablations, then run the
        # full native demo branch at its deployment batch size.
        noise = jax.random.normal(rng, shape)
        result = np.zeros((*shape[:2], 7), dtype=np.float32)
        for i in range(len(batches)):
            if active is None or active[i]:
                single = jax.tree.map(lambda x: x[i : i + 1], obs)
                memory = (
                    tuple(x[i : i + 1] for x in self.release_memory)
                    if adapted
                    else None
                )
                y = self.original_sample(
                    rng, single, initial_noise=noise[i : i + 1], demo_memory=memory
                )
                result[i] = (
                    np.asarray(y[0]) * (self.norm["act_std"] + 1e-6)
                    + self.norm["act_mean"]
                )[..., :7]
        return result

    def observations(self, batches):
        base, wrist, state, texts = [list(v) for v in zip(*batches)]
        imgs = {
            k: jnp.asarray(v, dtype=jnp.float32) / 127.5 - 1
            for k, v in zip(CAMERAS, (np.stack(base), np.stack(wrist)))
        }
        b = len(base)
        imgs["right_wrist_0_rgb"] = jnp.zeros_like(imgs[CAMERAS[0]])
        tokens, mask = map(np.stack, zip(*(self.tokens(t) for t in texts)))
        return ObservationIncontext(
            images=imgs,
            image_masks={k: jnp.full((b,), k in CAMERAS) for k in imgs},
            state=jnp.asarray(
                normalize(
                    pad_to(np.stack(state), 32),
                    self.norm["state_mean"],
                    self.norm["state_std"],
                )
            ),
            tokenized_prompt=jnp.asarray(tokens, dtype=jnp.int32),
            tokenized_prompt_mask=jnp.asarray(mask),
        )

    def loss(self, memory, batches, seed):
        gt = normalize(
            pad_to(np.stack([r[-1] for r in batches]), 32),
            self.norm["act_mean"],
            self.norm["act_std"],
        )
        loss, grad = flow_gradient(
            self.model,
            jnp.asarray(memory),
            self.observations([r[:-1] for r in batches]),
            jnp.asarray(gt),
            jax.random.key(seed),
        )
        return float(loss), np.asarray(grad)

    def actions(self, memory, batches, seed):
        y = sample(
            self.model,
            jnp.asarray(memory),
            self.observations(batches),
            jax.random.key(seed),
        )
        return (np.asarray(y) * (self.norm["act_std"] + 1e-6) + self.norm["act_mean"])[
            ..., :7
        ]
