import numpy as np
from PIL import Image

from robolab import evalpool, media


def episode(seed, bonus):
    rng = np.random.default_rng(seed)
    return dict(kept=bool(rng.random() < 0.8), laps=float(rng.normal(2, 0.5) + bonus))


def test_evaluate_parallel_matches_serial(tmp_path):
    A = evalpool.evaluate(episode, range(40), procs=4, args=(0.3,))
    B = evalpool.evaluate(episode, range(40), procs=1, args=(0.0,))
    assert [r["seed"] for r in A] == list(range(40))
    assert [r["kept"] for r in A] == [r["kept"] for r in B]
    evalpool.save_jsonl(A, tmp_path / "a.jsonl")
    assert evalpool.load_jsonl(tmp_path / "a.jsonl") == A
    s = evalpool.compare(A, B, "laps", "new", "old")
    assert "+0.30" in s and "new better" in s
    assert "kept" in evalpool.summarise(A, rates=["kept"], means=["laps"])


def test_gif_roundtrip(tmp_path):
    frames = [np.full((40, 60, 3), i * 20, np.uint8) for i in range(10)]
    p = media.save_gif(frames, tmp_path / "a.gif", fps=20)
    im = Image.open(p)
    assert im.n_frames == 10 and im.info["duration"] == 50
    media.shrink_gif(p, tmp_path / "b.gif", scale=0.5, every=2)
    im = Image.open(tmp_path / "b.gif")
    assert im.n_frames == 5 and im.size == (30, 20)
    assert media.montage(frames[:5], cols=3, pad=2).size == (3 * 60 + 8, 2 * 40 + 6)
