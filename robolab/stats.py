"""Evaluation statistics: is a difference real, and how many episodes does it take to tell?

    wilson(93, 120)                  -> 95% CI of a success rate
    mean_ci(laps)                    -> bootstrap 95% CI of a mean
    paired(a, b)                     -> same-seed comparison of two policies (dicts seed -> value, or aligned lists)
    two_prop(93, 120, 80, 120)       -> CI of the difference of two success rates (different seeds)
    n_for_rates(0.75, 0.85)          -> episodes per policy to detect that difference
"""
import math

import numpy as np

Z95 = 1.959963984540054


def wilson(k, n, z=Z95):
    """Wilson score interval for k successes in n trials."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (0.0 if k == 0 else max(0.0, mid - half), 1.0 if k == n else min(1.0, mid + half))


def mean_ci(x, n_boot=10000, alpha=0.05, seed=0):
    """(mean, lo, hi), percentile bootstrap."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return (float(x.mean()), float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2)))


def sign_test_p(wins, losses):
    """Exact two-sided sign test (McNemar's exact test when the values are pass/fail)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def _align(a, b):
    if isinstance(a, dict):
        keys = sorted(set(a) & set(b))
        return np.array([a[k] for k in keys], float), np.array([b[k] for k in keys], float)
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, "paired samples need the same seeds"
    return a, b


def paired(a, b, n_boot=10000, seed=0):
    """Policy a vs b on the same seeds. -> dict(n, mean_a, mean_b, diff, lo, hi, wins, losses, ties, p)."""
    a, b = _align(a, b)
    d = a - b
    m, lo, hi = mean_ci(d, n_boot, seed=seed)
    w, l = int((d > 0).sum()), int((d < 0).sum())
    return dict(n=len(d), mean_a=float(a.mean()), mean_b=float(b.mean()), diff=m, lo=lo, hi=hi, wins=w, losses=l,
                ties=len(d) - w - l, p=sign_test_p(w, l))


def two_prop(k1, n1, k2, n2, z=Z95):
    """Difference p1 - p2 of two independent success rates, Newcombe's hybrid Wilson interval."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1, z)
    l2, u2 = wilson(k2, n2, z)
    d = p1 - p2
    return (d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


def n_for_rates(p1, p2, power=0.8, z_alpha=Z95):
    """Episodes per policy for a two-sided 5% test to detect success rates p1 vs p2 with the given power."""
    z_b = {0.8: 0.8416212335729143, 0.9: 1.2815515655446004, 0.95: 1.6448536269514722}[power]
    pb = (p1 + p2) / 2
    num = (z_alpha * math.sqrt(2 * pb * (1 - pb)) + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / (p1 - p2) ** 2)


def n_for_means(sd, diff, power=0.8, paired_=False, z_alpha=Z95):
    """Episodes per policy to detect a mean difference `diff` with per-episode sd `sd` (paired: sd of the
    per-seed differences)."""
    z_b = {0.8: 0.8416212335729143, 0.9: 1.2815515655446004, 0.95: 1.6448536269514722}[power]
    k = 1 if paired_ else 2
    return math.ceil(k * ((z_alpha + z_b) * sd / diff) ** 2)


def fmt_rate(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * lo:.0f}-{100 * hi:.0f}%)"


def fmt_mean(x, digits=2):
    m, lo, hi = mean_ci(x)
    return f"{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def summarise(results, rates=(), means=()):
    """One line for a list of per-episode dicts: rates are boolean keys, means numeric keys, all with 95% CIs."""
    parts = [f"{k} {fmt_rate(sum(bool(r[k]) for r in results), len(results))}" for k in rates]
    parts += [f"{k} {fmt_mean([r[k] for r in results])}" for k in means]
    return "  ".join(parts)


def fmt_paired(r, name_a="a", name_b="b", digits=2):
    verdict = "no clear difference"
    if r["lo"] > 0:
        verdict = f"{name_a} better"
    elif r["hi"] < 0:
        verdict = f"{name_b} better"
    return (f"{name_a} {r['mean_a']:.{digits}f} vs {name_b} {r['mean_b']:.{digits}f}: diff {r['diff']:+.{digits}f} "
            f"[{r['lo']:+.{digits}f}, {r['hi']:+.{digits}f}], {name_a} ahead on {r['wins']}/{r['n']} seeds, behind on "
            f"{r['losses']} (sign test p={r['p']:.3f}) -> {verdict}")
