"""Train/validation native demonstration memories, used only for Stage A alignment."""

import argparse
import subprocess
import os
import sys
import numpy as np
from e2.common import write
from .data import OUT, ROOT, Episodes


def cf_env():
    return dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=os.environ["E3_CF_GPU"],
        LD_LIBRARY_PATH="/usr/local/cuda-12.8/lib64:"
        + os.environ.get("LD_LIBRARY_PATH", ""),
    )


def target(eid):
    return OUT / "alignment_targets" / (eid + ".npy")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", choices=["bpp", "cf"])
    p.add_argument("--per-task", type=int, default=12)
    a = p.parse_args()
    if not a.worker:
        proc = subprocess.Popen(
            [
                str(ROOT.parent / "ContextFlow/.venv/bin/python"),
                "-u",
                "-m",
                "e3.teachers",
                "--worker",
                "cf",
                "--per-task",
                str(a.per_task),
            ],
            env=cf_env(),
        )
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "e3.teachers",
                    "--worker",
                    "bpp",
                    "--per-task",
                    str(a.per_task),
                ],
                check=True,
            )
            if proc.wait():
                raise RuntimeError("CF teacher worker failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
        return
    data = Episodes()
    for key in ("cf",) if a.worker == "cf" else ("spatial", "chain"):
        ids = {
            s: data.alignment_ids(s, key, a.per_task if s == "train" else 6, 43)
            for s in ("train", "val")
        }
        native = None
        for eid in sum(ids.values(), []):
            path = target(eid)
            if path.exists():
                continue
            if native is None:
                if key == "cf":
                    from .cf import ContextPolicy

                    native = ContextPolicy()
                else:
                    from .bpp import BPP

                    native = BPP(key)
            demo = data.teacher_demo(eid)
            if key == "cf":
                memory = native.native([demo])[0]
            else:
                from torch.nn.functional import interpolate

                z = native.native(*demo)
                memory = (
                    interpolate(
                        z.transpose(1, 2), size=16, mode="linear", align_corners=True
                    )
                    .transpose(1, 2)[0]
                    .cpu()
                    .numpy()
                )
            assert np.isfinite(memory).all()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, memory.astype(np.float16))
            tmp.replace(path)
        write(OUT / "alignment_targets" / (key + ".json"), ids)
        print(key, {k: len(v) for k, v in ids.items()}, flush=True)
        del native


if __name__ == "__main__":
    main()
