from cachebench.core import warm_up


def simulate(durations, **kw):
    now, it = [0.0], iter(durations)
    def round_():
        now[0] += next(it)
    return warm_up(round_, clock=lambda: now[0], **kw)


def test_waits_for_stable_rounds():
    r = simulate([5, 3, 2, 1.5, 1.01, 1.0, 1.0, 9], min_s=1, max_s=100)
    assert r["stable"] and r["rounds"] == 7


def test_respects_min_time():
    assert simulate([1.0] * 50, min_s=10, max_s=40)["rounds"] == 10


def test_gives_up_at_max_time_and_says_so():
    r = simulate([1.0, 2.0] * 50, min_s=5, max_s=20)
    assert not r["stable"] and r["total_s"] <= 22
