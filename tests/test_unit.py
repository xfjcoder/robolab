import math

from robolab import stats
from robolab.logs import clean
from robolab.watch import check_rules, parse_score, step_of


def S(*scores):
    return [dict(step=1000 * (i + 1), score=s) for i, s in enumerate(scores)]


def test_wilson_known_value():
    lo, hi = stats.wilson(93, 120)
    assert abs(lo - 0.6930) < 1e-3 and abs(hi - 0.8411) < 1e-3
    assert stats.wilson(0, 10)[0] == 0.0 and stats.wilson(10, 10)[1] == 1.0


def test_sign_test():
    assert abs(stats.sign_test_p(9, 1) - 22 / 1024) < 1e-12
    assert stats.sign_test_p(5, 5) == 1.0 and stats.sign_test_p(0, 0) == 1.0


def test_two_prop_and_n():
    d, lo, hi = stats.two_prop(93, 120, 80, 120)
    assert abs(d - 13 / 120) < 1e-12 and lo < 0 < hi        # 93 vs 80 of 120 is NOT a clear difference
    assert 240 < stats.n_for_rates(0.75, 0.85) < 260
    assert stats.n_for_means(1.0, 0.5, paired_=True) == math.ceil((1.959964 + 0.841621) ** 2 * 4)


def test_paired_by_seed():
    a = {s: 1.0 + (s % 3 == 0) for s in range(60)}
    b = {s: 1.0 for s in range(60)}
    r = stats.paired(a, b)
    assert r["wins"] == 20 and r["losses"] == 0 and r["lo"] > 0 and r["p"] < 1e-5
    r = stats.paired({0: 1, 1: 2}, {1: 2, 5: 9})              # only common seeds are compared
    assert r["n"] == 1


def test_parse_score():
    assert parse_score("x\nSCORE: 1.5\n") == (1.5, {})
    assert parse_score("SCORE=-2e-3") == (-0.002, {})
    assert parse_score('junk\n{"score": 0.8, "kept": 93}\nbye') == (0.8, {"kept": 93})
    assert parse_score("nothing here")[0] is None


def test_step_of():
    assert step_of("runs/x/checkpoints/ppo_103999740_steps.zip") == 103999740
    assert step_of("student_7.pt") == 7 and step_of("final.zip") is None


def test_no_progress():
    cfg = dict(no_progress=3)
    assert check_rules(cfg, S(1, 2, 3, 2.9, 2.8)) is None
    assert check_rules(cfg, S(1, 2, 3, 2.9, 2.8, 2.7)).startswith("no_progress")
    assert check_rules(dict(no_progress=2, min_delta=0.5), S(1, 1.2, 1.3)).startswith("no_progress")


def test_collapse():
    cfg = dict(collapse=0.5, collapse_n=2)
    assert check_rules(cfg, S(4, 1.9, 3)) is None
    assert check_rules(cfg, S(4, 1.9, 1.5)).startswith("collapse")


def test_require_and_lower():
    assert check_rules(dict(require=[[2000, 0.5]]), S(0.1, 0.2)).startswith("too_slow")
    assert check_rules(dict(require=[[2000, 0.5]]), S(0.1, 0.6)) is None
    assert check_rules(dict(require=[[9000, 0.5]]), S(0.1, 0.2)) is None      # not reached yet
    low = dict(higher=False, no_progress=2)
    assert check_rules(low, S(5, 4, 3, 2)) is None
    assert check_rules(low, S(5, 2, 3, 4)).startswith("no_progress")


def test_failed_scores_ignored():
    sc = S(1, 2) + [dict(step=3000, score=None)]
    assert check_rules(dict(no_progress=1), sc) is None


def test_clean_logs():
    lines = ["iter 0 ok", "Exception ignored in: <function GLContext.__del__>", "Traceback (most recent call last):",
             '  File "egl.py", line 3', "    x()", "OSError: egl teardown", "iter 1 ok", "libEGL warning: foo",
             "Traceback (most recent call last):", '  File "train.py", line 9', "ValueError: real bug"]
    assert clean(lines) == ["iter 0 ok", "iter 1 ok", "Traceback (most recent call last):", '  File "train.py", line 9',
                            "ValueError: real bug"]
