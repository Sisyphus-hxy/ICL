"""Optimize residual adapters on verified train-only positive pairs."""

import argparse
import numpy as np
import torch
from torch.nn import functional as F
from .common import OUT, read, write, table, sha
from .data import Data, difference, balanced
from .model import Autoencoder, Transfer, RawTransfer, loss
from .phase1 import amp, save_pt, curve, metrics, unnorm


def load_ae():
    gate = read(OUT / "phase1/acceptance.json")
    assert gate["passed"] and gate["model_sha"] == sha(OUT / "phase1/model.pt")
    ck = torch.load(OUT / "phase1/model.pt", map_location="cuda", weights_only=True)
    assert ck["split_sha"] == sha(OUT / "split.json") and ck["cache_sha"] == sha(
        OUT / "cache/inventory.json"
    )
    ae = Autoencoder().cuda().eval().requires_grad_(False)
    ae.load_state_dict(ck["model"])
    return ae, ck


@torch.inference_mode()
def validation_comparison(out, ae, ck, latents, labels, delta, lookup, val):
    models = {"transfer": Transfer().cuda().eval(), "raw": RawTransfer().cuda().eval()}
    for name, model in models.items():
        state = torch.load(out / (name + ".pt"), weights_only=True)
        assert state["ae_sha"] == sha(OUT / "phase1/model.pt")
        model.load_state_dict(state["model"])
    rows = []
    for task, ids in val.items():
        donor, query = lookup[ids].T
        z = latents[donor]
        moved = models["transfer"](z, delta[ids])
        truth = unnorm(labels[query], ck)
        predictions = [
            ("rgb_ae", ae.decoder(z), z),
            ("rgb_transfer", ae.decoder(moved), moved),
            ("shared_raw", models["raw"](labels[donor], delta[ids]), None),
        ]
        for method, plan, prediction_z in predictions:
            rows.append(
                dict(
                    task=task,
                    method=method,
                    pairs=len(ids),
                    latent_mse=F.mse_loss(prediction_z, latents[query]).item()
                    if prediction_z is not None
                    else None,
                    **metrics(unnorm(plan, ck), truth),
                )
            )
    table(out / "validation_comparison.csv", rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(17)
    torch.set_num_threads(2)
    rng = np.random.default_rng(17)
    out = OUT / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    ae, ck = load_ae()
    D = Data()
    assert torch.equal(ck["mean"], D.mean) and torch.equal(ck["std"], D.std)
    with torch.no_grad(), amp():
        z = torch.cat([ae.encoder(x).float() for x in D.x.split(16)])
    del D.x
    groups = D.pairs()
    train = {}
    val = {}
    pairs = []
    for k, pp in groups.items():
        ids = list(range(len(pairs), len(pairs) + len(pp)))
        pairs.extend(pp)
        if k in D.train:
            train[k] = ids
        else:
            val[k] = rng.choice(ids, min(150, len(ids)), replace=False).tolist()
    delta = torch.tensor(
        np.stack([difference(D.geom[i], D.geom[j]) for i, j in pairs]), device="cuda"
    )
    lookup = torch.tensor(pairs, device="cuda")
    if args.validate_only:
        return validation_comparison(out, ae, ck, z, D.y, delta, lookup, val)
    model = Transfer().cuda()
    raw = RawTransfer().cuda()
    om = torch.optim.AdamW(model.parameters(), lr=0.001)
    orr = torch.optim.AdamW(raw.parameters(), lr=0.001)

    def objectives(ids):
        i, j = lookup[ids].T
        g = delta[ids]
        zz = model(z[i], g)
        yy = ae.decoder(zz)
        lt = (
            loss(yy, D.y[j])
            + 0.35 * F.mse_loss(zz, z[j])
            + 0.02 * (zz - z[i]).square().mean()
        )
        return lt, loss(raw(D.y[i], g), D.y[j])

    best = [np.inf, np.inf]
    hist = [[], []]
    buckets = [[], []]
    for step in range(1, args.steps + 1):
        idx = balanced(train, 32, rng)
        fits = objectives(idx)
        for a, (objective, opt, module) in enumerate(
            zip(fits, [om, orr], [model, raw])
        ):
            opt.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(module.parameters(), 2.0)
            opt.step()
            buckets[a].append(objective.item())
        if step % 100 == 0 or step == args.steps:
            with torch.no_grad():
                vals = [
                    [
                        np.array([v.item() for v in objectives(ids)]) * len(ids)
                        for ids in np.array_split(v, (len(v) + 31) // 32)
                    ]
                    for v in val.values()
                ]
                scores = np.mean(
                    [
                        np.sum(v, axis=0) / len(ids)
                        for v, ids in zip(vals, val.values())
                    ],
                    axis=0,
                )
            for a, (name, module) in enumerate(zip(["transfer", "raw"], [model, raw])):
                hist[a].append(
                    dict(
                        step=step,
                        train=float(np.mean(buckets[a])),
                        validation=float(scores[a]),
                    )
                )
                buckets[a].clear()
                table(out / (name + "_loss.csv"), hist[a])
                if scores[a] < best[a]:
                    best[a] = scores[a]
                    save_pt(
                        out / (name + ".pt"),
                        dict(
                            model=module.state_dict(),
                            step=step,
                            ae_sha=sha(OUT / "phase1/model.pt"),
                        ),
                    )
            print(step, scores, flush=True)
    for name, h in zip(["transfer", "raw"], hist):
        curve(out / (name + "_loss.png"), h)
    assert all(torch.equal(p, ck["model"][k]) for k, p in ae.state_dict().items())
    assert all(p.grad is None for p in ae.parameters())
    with torch.no_grad():
        identity = (
            (model(z[:8], torch.zeros_like(delta[:8])) - z[:8]).abs().max().item()
        )
    assert identity < 1e-5
    write(
        out / "fit.json",
        dict(
            train_positive_pairs=sum(map(len, train.values())),
            train_tasks=len(train),
            validation_pairs=sum(map(len, val.values())),
            validation_tasks=len(val),
            encoder_decoder_unchanged=True,
            identity_max=identity,
            parameters=sum(p.numel() for p in model.parameters()),
            raw_parameters=sum(p.numel() for p in raw.parameters()),
            ae_sha=sha(OUT / "phase1/model.pt"),
        ),
    )

    validation_comparison(out, ae, ck, z, D.y, delta, lookup, val)


if __name__ == "__main__":
    main()
