"""RGB contact sheets sampled directly from both native training sources."""

from pathlib import Path
import io
import subprocess
import h5py
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
from .build import BPP_DATA, ROOT, DEFAULT_OUT, read_json
from .sampling import frame_indices


def main():
    cf = (
        ROOT
        / "contextflow_probe/e1/outputs/cf_train/libero_goal/put_the_cream_cheese_in_the_bowl"
    )
    bp = (
        BPP_DATA
        / "libero_spatial_selected_combinations_inverse_view/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_ramekin_demo.hdf5"
    )
    out = DEFAULT_OUT / "checks"
    out.mkdir(parents=True, exist_ok=True)
    for bench in ("cf", "bpp"):
        canvas = Image.new("RGB", (960, 374), "white")
        draw = ImageDraw.Draw(canvas)
        for j in range(2):
            if bench == "cf":
                r = read_json(cf / "manifest.json")["episodes"][j]
                source = Path(r["source"])
                images = pq.read_table(source, columns=["image"])["image"]
                indices = frame_indices(len(images))[[0, 12, 25, 38, 51, 63]]
                frames = [
                    Image.open(io.BytesIO(images[int(i)].as_py()["bytes"])).convert(
                        "RGB"
                    )
                    for i in indices
                ]
                label = (
                    "ContextFlow   "
                    + cf.name
                    + "   "
                    + source.stem
                    + "   "
                    + r["layout"]
                )
            else:
                with h5py.File(bp, "r") as f:
                    g = f[f"data/demo_{j}/obs/agentview_rgb"]
                    indices = frame_indices(len(g))[[0, 12, 25, 38, 51, 63]]
                    frames = [Image.fromarray(g[int(i)][::-1]) for i in indices]
                label = "BPP   " + bp.name[:-10] + f"   demo_{j}"
            if j == 0:
                if bench == "cf":
                    seq = [
                        Image.open(io.BytesIO(images[int(i)].as_py()["bytes"])).convert(
                            "RGB"
                        )
                        for i in frame_indices(len(images))
                    ]
                    duration = float(
                        pq.read_table(source, columns=["timestamp"])["timestamp"][
                            -1
                        ].as_py()
                    )
                else:
                    with h5py.File(bp, "r") as src:
                        g = src["data/demo_0/obs/agentview_rgb"]
                        seq = [
                            Image.fromarray(g[int(i)][::-1])
                            for i in frame_indices(len(g))
                        ]
                        duration = float(
                            src["data/demo_0/states"][-1, 0]
                            - src["data/demo_0/states"][0, 0]
                        )
                w, h = seq[0].size
                video = out / (bench + "_rgb.mp4")
                subprocess.run(
                    [
                        "ffmpeg",
                        "-loglevel",
                        "error",
                        "-y",
                        "-f",
                        "rawvideo",
                        "-pixel_format",
                        "rgb24",
                        "-video_size",
                        f"{w}x{h}",
                        "-framerate",
                        str(63 / duration),
                        "-i",
                        "pipe:0",
                        "-c:v",
                        "libx264",
                        "-threads",
                        "1",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        str(video),
                    ],
                    input=b"".join(img.tobytes() for img in seq),
                    check=True,
                )
            draw.text((3, 187 * j + 2), label, fill="black")
            for k, (i, frame) in enumerate(zip(indices, frames)):
                canvas.paste(frame.resize((160, 160)), (160 * k, 187 * j + 15))
                draw.text((160 * k + 3, 187 * j + 175), str(i), fill="black")
        canvas.save(out / (bench + "_rgb.jpg"), quality=93)
        print(out / (bench + "_rgb.jpg"))


if __name__ == "__main__":
    main()
