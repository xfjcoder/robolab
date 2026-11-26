"""GIFs and images: write, shrink for a README, tile, show on screen."""
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence


def _img(f):
    return f if isinstance(f, Image.Image) else Image.fromarray(np.asarray(f, dtype=np.uint8))


def save_gif(frames, path, fps=25, loop=0):
    """Frames: HxWx3 uint8 arrays or PIL images. No optimize=True (it mangles frames that repeat regions)."""
    F = [_img(f).convert("RGB") for f in frames]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    F[0].save(path, save_all=True, append_images=F[1:], duration=round(1000 / fps), loop=loop)
    return path


def shrink_gif(src, dst, scale=0.55, every=2, colors=64, method=Image.Quantize.FASTOCTREE):
    """A smaller copy for the repo (keep the full one elsewhere): resize, drop frames, fewer colours.
    Octree quantization by default: median cut merges small coloured objects (a ball, a marker) into the
    large grey areas."""
    im = Image.open(src)
    d = im.info.get("duration", 40)
    F = [f.convert("RGB").resize((max(1, round(f.width * scale)), max(1, round(f.height * scale))))
         .quantize(colors, method=method)
         for i, f in enumerate(ImageSequence.Iterator(im)) if i % every == 0]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    F[0].save(dst, save_all=True, append_images=F[1:], duration=d * every, loop=0)
    return dst


def montage(images, cols, pad=4, bg=(255, 255, 255)):
    """Tile images (same size) in a grid."""
    I = [_img(i).convert("RGB") for i in images]
    w, h = I[0].size
    rows = -(-len(I) // cols)
    out = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * h + (rows + 1) * pad), bg)
    for k, im in enumerate(I):
        r, c = divmod(k, cols)
        out.paste(im, (pad + c * (w + pad), pad + r * (h + pad)))
    return out


def show(path):
    """Open on screen, detached (the caller does not wait)."""
    subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)
