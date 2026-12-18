"""Stage B and fixed-observation tests using the pretrained policies' own action losses."""

import argparse
from functools import lru_cache
import numpy as np
import torch
from e2.common import sha, table, write
from e2.phase1 import save_pt
from .data import Episodes, ROOT, OUT
from .model import E3
from .bpp import BPP
from .rpc import Worker
from .teachers import cf_env


class Experiment:
    def __init__(self):
        self.data = Episodes()
        self.model = E3().cuda().eval().requires_grad_(False)
        self.a_path = OUT / "stage_a/model.pt"
        self.model.load_state_dict(torch.load(self.a_path, weights_only=True)["model"])
        self.cf = Worker(ROOT.parent / "ContextFlow/.venv/bin/python", "cf", cf_env())
        self.bpp = {k: BPP(k) for k in ("spatial", "chain")}

    @lru_cache(maxsize=4096)
    @torch.no_grad()
    def encode(self, eid):
        x = torch.from_numpy(self.data.feature(eid)).cuda().unsqueeze(0)
        return self.model.encoder(x.float())

    def sample(self, k, split, n, rng):
        groups = self.data.pairs[split, k]
        keys = list(sorted(groups))
        pairs = []
        wrong = []
        for _ in range(n):
            task = keys[rng.integers(len(keys))]
            choices = groups[task]
            pairs.append(choices[rng.integers(len(choices))])
            others = [v for v in keys if v != task] or [task]
            pool = groups[others[rng.integers(len(others))]]
            wrong.append(pool[rng.integers(len(pool))][0])
        z = torch.cat([self.encode(d) for d, q in pairs])
        w = torch.cat([self.encode(d) for d in wrong])
        g = torch.tensor(
            np.stack([self.data.delta(d, q) for d, q in pairs]), device="cuda"
        )
        examples = [
            self.data.chunk(
                q, rng, 50 if k == "cf" else self.bpp[k].policy.action_horizon
            )
            for d, q in pairs
        ]
        return z, w, g, examples

    def loss(self, k, memory, examples, seed):
        if k == "cf":
            value, grad = self.cf.call(
                "loss", memory.detach().cpu().numpy(), examples, seed
            )
            # VJP of the frozen JAX action model, with the original scalar value.
            surrogate = (memory * torch.as_tensor(grad.copy(), device="cuda")).sum()
            return value + (surrogate - surrogate.detach())
        torch.manual_seed(seed)
        return self.bpp[k].loss(memory, self.bpp[k].batch(examples))

    def actions(self, k, memory, examples, seed):
        if k == "cf":
            return self.cf.call(
                "actions", memory.cpu().numpy(), [r[:-1] for r in examples], seed
            )
        torch.manual_seed(seed)
        return self.bpp[k].actions(memory, self.bpp[k].batch(examples)["obs"])

    @torch.no_grad()
    def diagnostic(self, n, seed=2381):
        rng = np.random.default_rng(seed)
        rows = []
        for k in ("spatial", "cf"):
            for rep in range(n):
                z, w, g, examples = self.sample(k, "val", 2, rng)
                gt = np.stack([r[-1] for r in examples])
                seed_i = int(rng.integers(2**30))
                preds = {}
                for name, mem in (
                    ("correct", self.model.memory(k, z)),
                    ("wrong_task", self.model.memory(k, w)),
                    ("mean", self.model.adapters[k].mean[None].expand(len(z), -1, -1)),
                ):
                    preds[name] = self.actions(k, mem, examples, seed_i)
                for j in range(len(z)):
                    rows.append(
                        dict(
                            policy=k,
                            batch=rep,
                            sample=j,
                            seed=seed_i,
                            **{
                                name: float(np.square(y[j] - gt[j]).mean())
                                for name, y in preds.items()
                            },
                            swap_action_rms=float(
                                np.square(
                                    preds["correct"][j] - preds["wrong_task"][j]
                                ).mean()
                                ** 0.5
                            ),
                        )
                    )
        return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--diagnostic-batches", type=int, default=24)
    a = p.parse_args()
    torch.manual_seed(13)
    exp = Experiment()
    try:
        out = OUT / "stage_b"
        out.mkdir(parents=True, exist_ok=True)
        write(out / "policy_loading.json", {k: v.metadata for k, v in exp.bpp.items()})
        diag = exp.diagnostic(a.diagnostic_batches)
        table(OUT / "stage_a/demo_intervention.csv", diag)
        checks = {}
        for k in ("spatial", "cf"):
            rows = [r for r in diag if r["policy"] == k]
            scores = {
                v: float(np.mean([r[v] for r in rows]))
                for v in ("correct", "wrong_task", "mean", "swap_action_rms")
            }
            scores["effective"] = (
                scores["correct"] < scores["wrong_task"]
                and scores["swap_action_rms"] > 1e-4
            )
            checks[k] = scores
        write(OUT / "stage_a/action_validation.json", checks)
        print("Validation intervention", checks, flush=True)
        if not all(r["effective"] for r in checks.values()):
            raise ValueError(
                "Stage A failed the validation demo intervention; inspect action_validation.json before fitting Transfer"
            )
        model = exp.model
        model.transfer.requires_grad_(True)
        opt = torch.optim.AdamW(model.transfer.parameters(), lr=0.002)
        rng = np.random.default_rng(135)
        curve = []
        best = float("inf")
        for step in range(1, a.steps + 1):
            key = ("spatial", "cf", "chain", "cf", "spatial", "cf")[(step - 1) % 6]
            z, _, g, b = exp.sample(key, "train", 2 if key == "cf" else 4, rng)
            loss = exp.loss(key, model.memory(key, z, g), b, int(rng.integers(2**30)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.transfer.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if step == 1 or step % 30 == 0 or step == a.steps:
                val_rng = np.random.default_rng(921)
                diff = {}
                with torch.no_grad():
                    for k in ("cf", "spatial"):
                        gaps = []
                        for _ in range(6):
                            zz, _, gg, bb = exp.sample(k, "val", 2, val_rng)
                            seed = int(val_rng.integers(2**30))
                            on = exp.loss(k, model.memory(k, zz, gg), bb, seed).item()
                            off = exp.loss(k, model.memory(k, zz), bb, seed).item()
                            gaps.append((on - off) / max(off, 1e-8))
                        diff[k] = float(np.mean(gaps))
                curve.append(
                    dict(
                        step=step,
                        policy=key,
                        train_loss=float(loss.detach()),
                        gradient_norm=float(norm),
                        **diff,
                    )
                )
                table(out / "curve.csv", curve)
                score = np.mean(list(diff.values()))
                if score < best:
                    best = score
                    save_pt(
                        out / "transfer.pt",
                        dict(
                            model=model.transfer.state_dict(),
                            alignment_sha=sha(exp.a_path),
                            step=step,
                        ),
                    )
                print(curve[-1], flush=True)
        for name, v in torch.load(exp.a_path, weights_only=True)["model"].items():
            if not name.startswith("transfer."):
                assert torch.equal(
                    model.state_dict()[name], v.to(model.state_dict()[name].device)
                )
        assert all(
            p.grad is None
            for policy in exp.bpp.values()
            for p in policy.policy.parameters()
        )
        write(
            out / "fit.json",
            dict(
                steps=a.steps,
                trainable=sum(p.numel() for p in model.transfer.parameters()),
                frozen_encoder_adapters_verified=True,
                policy_gradients="input only",
                seed=135,
            ),
        )
    finally:
        exp.cf.close()


if __name__ == "__main__":
    main()
