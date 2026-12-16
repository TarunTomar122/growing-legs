"""Join the three sizes of each robot into one looping video: docs/media/<robot>.mp4. The first 8 frames fade in from the 8 after the loop. Needs ffmpeg."""
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
LOOP, FADE, GAP = 72, 8, 8


def cell(robot, size, k):
    read = lambda i: np.asarray(Image.open(ROOT / f"film/renders/bodies/{robot}-{size}/{i:04d}.png").convert("RGB"), float)  # noqa: E731
    if k >= FADE:
        return read(k)
    u = (k + .5) / FADE
    return u * read(k) + (1 - u) * read(LOOP + k)


for robot in ("halfcheetah", "walker", "ant"):
    frames = []
    for k in range(LOOP):
        c = [cell(robot, s, k) for s in (80, 100, 120)]
        gap = np.full((c[0].shape[0], GAP, 3), (253, 251, 247.))
        frames.append(np.hstack([c[0], gap, c[1], gap, c[2]]).round().astype(np.uint8))
    h, w = frames[0].shape[:2]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "24", "-i", "-", "-vf", "scale=1920:-2:flags=lanczos", "-c:v", "libx264", "-crf", "23",
                    "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(ROOT / f"docs/media/{robot}.mp4")], input=b"".join(f.tobytes() for f in frames * 2), check=True)
    Image.fromarray(frames[0]).resize((1280, round(1280 * h / w))).save(ROOT / f"docs/media/{robot}.jpg", quality=82)
    print(robot)
