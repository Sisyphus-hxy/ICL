"""Stage A fits the RGB encoder and checkpoint-specific adapters to native demo memories."""

import argparse
import numpy as np
import torch
from torch import nn
from e2.common import read, table, write
from e2.phase1 import save_pt
from .data import Episodes, OUT, POLICIES
from .teachers import target
from .model import E3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=24)
    a = p.parse_args()
    torch.manual_seed(43)
    rng = np.random.default_rng(43)
    data = Episodes()
    model = E3().cuda()
    model.warm_start()
    model.transfer.requires_grad_(False)
    enc = nn.DataParallel(model.encoder)
    arrays = {}
    for k in POLICIES:
        ids = read(OUT / "alignment_targets" / (k + ".json"))
        for s, names in ids.items():
            if not names:
                continue
            assert set(names) <= data.subsets[s]
            x = torch.stack([torch.from_numpy(data.feature(i)) for i in names]).cuda()
            y = torch.from_numpy(np.stack([np.load(target(i)) for i in names])).cuda()
            arrays[s, k] = x, y
            if s == "train":
                mean = y.float().mean(0)
                scale = (y.float() - mean).square().mean((0, 2)).sqrt().clamp_min(0.01)
                model.adapters[k].mean.copy_(mean)
                model.adapters[k].scale.copy_(scale[:, None])

    def error(k, x, y):
        z = enc(x.float())
        adapter = model.adapters[k]
        return ((adapter(z.float()) - y) / adapter.scale).square().mean()

    opt = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 1e-4},
            {"params": model.adapters.parameters(), "lr": 0.002},
        ]
    )
    path = OUT / "stage_a"
    path.mkdir(parents=True, exist_ok=True)
    curve = []
    best = float("inf")
    for step in range(1, a.steps + 1):
        model.train()
        # Spatial and CF have comparable task coverage; Chain has one fit task.
        k = ("spatial", "cf", "chain", "cf", "spatial", "cf")[step % 6]
        x, y = arrays["train", k]
        idx = rng.integers(len(y), size=a.batch)
        loss = error(k, x[idx], y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 20 == 0 or step == a.steps:
            model.eval()
            with torch.no_grad():
                val = {
                    key: float(
                        torch.stack(
                            [
                                error(key, xx, yy) * len(xx)
                                for xx, yy in zip(vx.split(16), vy.split(16))
                            ]
                        ).sum()
                        / len(vx)
                    )
                    for (s, key), (vx, vy) in arrays.items()
                    if s == "val"
                }
            score = np.mean(list(val.values()))
            if not np.isfinite(score):
                raise ValueError(f"Nonfinite validation at step {step}: {val}")
            curve.append(dict(step=step, policy=k, train=float(loss.detach()), **val))
            table(path / "curve.csv", curve)
            if score < best:
                best = score
                save_pt(path / "model.pt", dict(model=model.state_dict(), step=step))
            print(curve[-1], flush=True)
    write(
        path / "fit.json",
        dict(
            steps=a.steps,
            batch=a.batch,
            validation_best=float(best),
            examples={s + "_" + k: len(y) for (s, k), (x, y) in arrays.items()},
        ),
    )


if __name__ == "__main__":
    main()
