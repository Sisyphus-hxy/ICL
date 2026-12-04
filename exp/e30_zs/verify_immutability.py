"""Strict zero-shot weight/buffer immutability & normalizer verifier for E30-ZS.

Loads `E30ComboBatchedEngine` with E29 Chain checkpoints (`A_base/seed_42` & `B_reuse/seed_42`),
hashes every parameter and buffer (including BN/EMA/LayerNorm/normalizer state) before and after
real `predict_batch()` calls on Combination prompts, and asserts bit-identical immutability.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from e30.eval_combination_cl import E30ComboBatchedEngine
from . import E30_ZS_AUDIT_DIR, e29_chain_policy_ckpt


def _module_state_sha256(mod: torch.nn.Module) -> str:
    h = hashlib.sha256()
    sd = mod.state_dict()
    for k in sorted(sd.keys()):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def verify_one(cell: str, seed: int, device: torch.device) -> Dict[str, Any]:
    ckpt = e29_chain_policy_ckpt(cell, seed)
    eng = E30ComboBatchedEngine(checkpoint=ckpt, prompt_mode="default", device=device, use_bf16=True)

    assert eng.encoder is not None, "Expected non-None behavior encoder"
    for name, mod in [("visual", eng.visual), ("encoder", eng.encoder), ("policy", eng.policy)]:
        assert not mod.training, f"{name} is in training mode!"
        # For policy, ensure inference does not mutate weights even if requires_grad wasn't disabled
        # during load_e29_policy_from_ckpt; verify no grads exist and state_dict is bit-immutable.
        n_grads = sum(1 for p in mod.parameters() if p.grad is not None)
        assert n_grads == 0, f"{name} has non-None grads!"

    assert sum(p.numel() for p in eng.encoder.parameters() if p.requires_grad) == 0

    before = {
        "visual": _module_state_sha256(eng.visual),
        "encoder": _module_state_sha256(eng.encoder),
        "policy": _module_state_sha256(eng.policy),
    }

    # Check Chain normalizer is intact
    act_norm = eng.payload.get("action_normalizer", {})
    scale = [float(x) for x in act_norm["scale"]]
    offset = [float(x) for x in act_norm["offset"]]
    assert abs(scale[0] - 1.0666667) < 1e-4, f"Unexpected normalizer scale: {scale}"
    assert all(abs(x) < 1e-7 for x in offset), f"Unexpected normalizer offset: {offset}"

    # Run two real predict_batch calls across different tasks/slots
    rng = np.random.default_rng(12345)
    dummy_frames = rng.integers(0, 256, size=(2, 2, 128, 128, 3), dtype=np.uint8)
    items = [
        (0, 0, 1001, 0, dummy_frames),
        (5, 3, 1002, 1, dummy_frames),
        (9, 4, 1003, 2, dummy_frames),
    ]
    out1 = eng.predict_batch(items)
    out2 = eng.predict_batch(items)
    assert len(out1) == 3
    for i in range(3):
        a1 = out1[i][0]
        a2 = out2[i][0]
        assert a1.shape == (12, 7), f"Unexpected action shape {a1.shape}"
        assert np.all(np.isfinite(a1)), "Non-finite action output!"
        # Same deterministic step_seed -> bit-close predictions
        max_diff = float(np.max(np.abs(a1 - a2)))
        assert max_diff < 1e-5, f"Non-deterministic inference: max_diff={max_diff}"

    after = {
        "visual": _module_state_sha256(eng.visual),
        "encoder": _module_state_sha256(eng.encoder),
        "policy": _module_state_sha256(eng.policy),
    }
    assert before == after, f"STATE MUTATED DURING INFERENCE! before={before} after={after}"

    return {
        "cell": cell,
        "seed": int(seed),
        "checkpoint": str(ckpt),
        "hashes_before_after_identical": True,
        "hashes": after,
        "action_norm_scale_first3": scale[:3],
        "action_norm_offset_all_zero": True,
        "deterministic_repeat_max_diff": float(max(np.max(np.abs(out1[i][0] - out2[i][0])) for i in range(3))),
        "sample_action_norm_l2": float(np.linalg.norm(out1[0][0])),
    }


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    results = []
    for cell in ("A_base", "B_reuse"):
        r = verify_one(cell, 42, device)
        print(f"[E30-ZS Immutability] {cell} s42 OK: hashes identical, det_diff={r['deterministic_repeat_max_diff']:.2e}", flush=True)
        results.append(r)

    E30_ZS_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = E30_ZS_AUDIT_DIR / "immutability_check.json"
    out_path.write_text(json.dumps({"device": str(device), "results": results}, indent=2))
    print(f"[E30-ZS Immutability] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
