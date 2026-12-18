"""Compare fixed-noise actions from genuine native demos against their cached memory path."""

import subprocess
import sys
import numpy as np
from e2.common import write
from .data import Episodes, OUT, ROOT
from .teachers import cf_env


def verify_cf(data):
    from .cf import ContextPolicy

    policy = ContextPolicy()
    d, q = next(iter(data.pairs["val", "cf"].values()))[0]
    demo = data.teacher_demo(d)
    query = data.chunk(q, np.random.default_rng(29), 50)[:-1]
    policy.set_demos([demo])
    a = policy.original_actions([query], 49)
    b = policy.actions(policy.native([demo]), [query], 49)
    return compare(a, b)


def verify_release(data, worker):
    """Compare the full native prompt with its genuine memory in the release slot layout."""
    d, q = next(iter(data.pairs["val", "cf"].values()))[0]
    demos = [data.teacher_demo(d)]
    query = [data.chunk(q, np.random.default_rng(29), 50)[:-1]]
    worker.call("set_demos", demos)
    a = worker.call("original_actions", query, 49)
    worker.call("set_release_memory", worker.call("native", demos))
    b = worker.call("original_actions", query, 49, [True], True)
    return dict(donor=d, query=q, **compare(a, b))


def compare(a, b):
    if a.shape != b.shape:
        raise ValueError(f"Action chunk shape mismatch: {a.shape}, {b.shape}")
    error = np.abs(a - b)
    if not np.isfinite(error).all():
        raise ValueError("Non-finite action difference")
    result = dict(
        max_abs=float(error.max()),
        rms=float(np.mean(error**2) ** 0.5),
        raw_action_shape=list(a.shape),
    )
    result["rms_tolerance"] = 0.002
    result["within_tolerance"] = result["rms"] <= result["rms_tolerance"]
    return result


def verify_bpp(data, key):
    import torch
    from .bpp import BPP

    policy = BPP(key)
    split = "train" if key == "chain" else "val"
    d, q = next(iter(data.pairs[split, key].values()))[0]
    obs = policy.observations([data.chunk(q, np.random.default_rng(29), 16)[:-1]])
    memory = policy.native(*data.teacher_demo(d))
    torch.manual_seed(49)
    with torch.no_grad():
        pred = policy.policy.predict_action(obs)["action"].cpu().numpy()
    original = np.concatenate(
        [pred[:, :, :3], policy.rot.inverse(pred[:, :, 3:9]), pred[:, :, 9:]], axis=-1
    )
    torch.manual_seed(49)
    result = compare(original, policy.actions(memory, obs))
    if not result["within_tolerance"]:
        raise ValueError(result)
    return result


if __name__ == "__main__":
    data = Episodes()
    if sys.argv[1:] == ["cf"]:
        result = verify_cf(data)
        write(OUT / "validation/cf.json", result)
        if not result["within_tolerance"]:
            print(
                "CF cached actions exceed the parity tolerance. Use the complete native_release baseline.",
                result,
            )
    else:
        cf = subprocess.Popen(
            [str(ROOT.parent / "ContextFlow/.venv/bin/python"), "-m", "e3.parity", "cf"],
            env=cf_env(),
        )
        try:
            for key in ("spatial", "chain"):
                write(OUT / "validation" / (key + ".json"), verify_bpp(data, key))
            if cf.wait():
                raise RuntimeError("CF parity check failed")
        finally:
            if cf.poll() is None:
                cf.terminate()
                cf.wait()
