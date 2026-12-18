import numpy as np
from scipy.optimize import brentq

from lib.gami_q.age30 import ages
from lib.gami_q.blend import Curves, permille
from lib.gami_q.shrink import moving_median

MAX_AGE = 400


def _curves(eps=0.0, c_clamp=None, d=(0.0, 0.0)):
    """Two GRECOs × TFV codes 0..119: code 10 in both, code 100 (fallback) in GRECO 1 only.
    ``d``: linear term of code 10 per GRECO (0 = plain CR)."""
    A, B, C, D = (np.full((2, 120), np.nan) for _ in range(4))
    A[:, 10], B[:, 10], C[:, 10], D[:, 10] = [300.0, 200.0], [0.02, 0.035], [2.0, 1.4], list(d)
    A[1, 100], B[1, 100], C[1, 100], D[1, 100] = 250.0, 0.025, 1.8, 0.0
    return Curves((A, B, C, D), C if c_clamp is None else c_clamp, MAX_AGE, eps)


def _cr_lin(t, a, b, c, d, slope=False):
    e = np.exp(-b * t)
    return a * b * c * e * (1 - e) ** (c - 1) + d if slope else a * (1 - e) ** c + d * t


def _brute(cv, w, code, agb_kg, q):
    tab = cv.table.reshape(len(cv.codes), cv.n_greco, cv.max_age + 1)[cv.lut[code]]
    s = (w[:, None] * tab).sum(0) / w.sum()
    return int(np.flatnonzero(q * s <= agb_kg).max())


def test_permille_masks_like_the_bookkeeping():
    assert permille(np.array([np.nan, -1, 19.4, 19.6, 1000.2]), 20).tolist() == [0, 0, 0, 20, 1000]


def test_age_floor_matches_brute_force_on_a_blend():
    cv = _curves()
    rng = np.random.default_rng(1)
    w = np.stack([rng.integers(20, 1000, 50), rng.integers(0, 1000, 50)]).astype(np.uint16)
    w[1, w[1] < 20] = 0
    agb = rng.uniform(0, 280, 50)
    q = rng.uniform(0.4, 1.6, 50)
    px = cv.pixels(np.full(50, 10), w)
    t, _, _ = ages(px, agb, q)
    for i in range(50):
        assert t[i] == _brute(cv, w[:, i].astype(float), 10, np.round(agb[i] * 1000), q[i])


def test_clamp_equals_the_closed_form_on_one_curve():
    eps, c, b = 0.25, 2.0, 0.02
    cv = _curves(eps)
    u = brentq(lambda u: u / ((1 - u) * -np.log1p(-u)) - c / eps, 1e-9, 1 - 1e-12)
    px = cv.pixels(np.array([10]), np.array([[1000], [0]], np.uint16))
    assert px.age_clamp()[0] == int(np.floor(-np.log1p(-u) / b))
    t, clamped, above = ages(px, np.array([1e3]), np.array([1.0]))
    assert clamped[0] and above[0] and t[0] == px.age_clamp()[0]


def test_layer_without_curve_is_skipped_then_fallback():
    cv = _curves()
    w = np.array([[600, 1000], [400, 0]], np.uint16)  # pixel 0: both GRECOs; pixel 1: GRECO 0 only
    px = cv.pixels(np.array([1, 1]), w)  # code 1 has no curve → fallback 100 (GRECO 1 only)
    assert px.fallback.tolist() == [True, False]  # pixel 1: fallback has no curve in its GRECO either
    assert px.ok.tolist() == [True, False]
    assert np.isclose(px.asymptote()[0], 250.0)
    t, _, _ = ages(px, np.array([100.0, 100.0]), np.array([1.0, 1.0]))
    assert t[1] == -1


def test_moving_median_matches_numpy_within_bin():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.5, (30, 30)).astype(np.float32)
    med, n = moving_median(x, (31, 31))
    assert n[15, 15] == 900
    assert abs(med[15, 15] - np.median(x)) < 0.05


def test_stored_q_rounds_to_thousandths_and_keeps_positive():
    from lib.gami_q.age30 import ND, stored_q
    q = np.array([0.8234, 1.0005, 0.0001, np.nan, 0.0, 10.5104])
    assert stored_q(q).tolist() == [823, 1000, 1, ND, ND, 10510]


def test_linear_term_enters_the_tables_and_the_age():
    d = (0.8, 0.5)
    cv = _curves(d=d)
    t = np.arange(MAX_AGE + 1)
    tab = cv.table.reshape(len(cv.codes), cv.n_greco, MAX_AGE + 1)[cv.lut[10]]
    assert np.array_equal(tab[0], np.round(1000 * _cr_lin(t, 300.0, 0.02, 2.0, 0.8)))
    rng = np.random.default_rng(2)
    w = np.stack([rng.integers(20, 1000, 40), rng.integers(20, 1000, 40)]).astype(np.uint16)
    agb = rng.uniform(0, 500, 40)
    q = rng.uniform(0.5, 1.5, 40)
    px = cv.pixels(np.full(40, 10), w)
    tt, _, above = ages(px, agb, q)
    for i in range(40):
        assert tt[i] == _brute(cv, w[:, i].astype(float), 10, np.round(agb[i] * 1000), q[i])
    assert not above.any() and np.isinf(px.asymptote()).all()
    S, D = px.stock(np.full(40, 50.0))
    wn = w / w.sum(0)
    assert np.allclose(S, wn[0] * _cr_lin(50.0, 300, 0.02, 2.0, 0.8) + wn[1] * _cr_lin(50.0, 200, 0.035, 1.4, 0.5))
    assert np.allclose(D, wn[0] * _cr_lin(50.0, 300, 0.02, 2.0, 0.8, True)
                       + wn[1] * _cr_lin(50.0, 200, 0.035, 1.4, 0.5, True))


def test_clamp_only_where_the_age_stays_unidentifiable():
    eps, d = 0.25, (0.1, 0.25)
    cv = _curves(eps, d=d)
    rng = np.random.default_rng(3)
    w = np.stack([rng.integers(20, 1000, 30), rng.integers(0, 1000, 30)]).astype(np.uint16)
    w[1, w[1] < 20] = 0
    w[:, 0] = (0, 1000)  # pixel 0: GRECO 1 curve only
    px = cv.pixels(np.full(30, 10), w)
    t = np.arange(1, MAX_AGE + 1, dtype=float)
    pars = [(300.0, 0.02, 2.0, d[0]), (200.0, 0.035, 1.4, d[1])]
    g1 = [eps * _cr_lin(t, *pp) - t * _cr_lin(t, *pp, slope=True) for pp in pars]
    # GRECO 1 curve: σ_t/t > 1 on a plateau window only, then ≤ 1 again (S' → d): not clamped
    assert (g1[1] > 0).any() and g1[1][-1] < 0
    n_dip = n_clamp = 0
    for i, tm in enumerate(px.age_clamp()):
        wi = w[:, i] / w[:, i].sum()
        g = wi[0] * g1[0] + wi[1] * g1[1]
        if g[-1] > 0:  # unidentifiable up to max_age: t_max = last age with g ≤ 0 (age = index + 1)
            n_clamp += 1
            ok = np.flatnonzero(g <= 0)
            assert tm == (ok[-1] + 1 if len(ok) else 0)
        else:
            n_dip += bool((g > 0).any())
            assert tm == MAX_AGE
    assert n_dip > 0 and px.age_clamp()[0] == MAX_AGE


def test_pure_linear_curve_is_never_clamped():
    A, B, C, D = (np.full((1, 20), np.nan) for _ in range(4))
    A[0, 10], B[0, 10], C[0, 10], D[0, 10] = 0.0, 0.1, 1.0, 1.0
    cv = Curves((A, B, C, D), C, MAX_AGE, 0.25)
    px = cv.pixels(np.array([10]), np.array([[1000]], np.uint16))
    assert px.age_clamp()[0] == MAX_AGE
    t, clamped, _ = ages(px, np.array([123.4]), np.array([1.0]))
    assert t[0] == 123 and not clamped[0]


def test_curve_form_reader():
    from lib.curves import linear_term
    assert linear_term({"curve_form": "cr", "d_50": 1.2, "TFV": 1, "greco": "A"}, 50) == 0.0
    assert linear_term({"TFV": 1, "greco": "A"}, 50) == 0.0
    assert linear_term({"curve_form": "cr_linear", "d_50": 1.2, "TFV": 1, "greco": "A"}, 50) == 1.2
    for bad in ({"curve_form": "korf"}, {"curve_form": "cr_linear", "d_50": np.nan}):
        try:
            linear_term(dict(bad, TFV=1, greco="A"), 50)
        except ValueError:
            continue
        raise AssertionError(f"{bad} accepted")


def test_age_max_supported_is_blended_and_unknown_is_never_flagged():
    A, B, C, D = (np.full((2, 120), np.nan) for _ in range(4))
    A[:, 10], B[:, 10], C[:, 10], D[:, 10] = 300.0, 0.03, 1.5, 0.0
    A[0, 100], B[0, 100], C[0, 100], D[0, 100] = 250.0, 0.03, 1.5, 0.0
    am = np.full((2, 120), np.nan)
    am[:, 10] = [60.0, 100.0]  # code 100 has no age_max: +inf
    am[1, 100] = np.inf  # an unknown layer with weight 0 must not hide a known one
    cv = Curves((A, B, C, D), C, MAX_AGE, 0.0, age_max=am)
    px = cv.pixels(np.array([10, 10, 100]), np.array([[1000, 250, 1000], [0, 750, 0]]))
    assert np.allclose(px.age_max(), [60.0, 90.0, np.inf])
    am[0, 10] = np.nan
    cv2 = Curves((A, B, C, D), C, MAX_AGE, 0.0, age_max=am)
    assert np.allclose(cv2.pixels(np.array([10]), np.array([[0], [1000]])).age_max(), [100.0])
    assert np.isinf(Curves((A, B, C, D), C, MAX_AGE, 0.0).pixels(np.array([10]), np.array([[1000], [0]])).age_max()).all()


def test_blocked_moving_median_equals_whole_grid():
    from lib.gami_q.shrink import _moving_median_dense
    rng = np.random.default_rng(3)
    lq = rng.normal(0.0, 0.6, (230, 310)).astype(np.float32)
    lq[rng.random(lq.shape) < 0.4] = np.nan
    lq[:60, :80] = np.nan  # an empty block
    for size in ((10, 15), (50, 75)):
        m0, n0 = _moving_median_dense(lq, size)
        m1, n1 = moving_median(lq, size, block=64)
        assert np.array_equal(n0, n1) and np.array_equal(m0, m1, equal_nan=True)


def test_cell_medians_one_sort():
    from lib.gami_q.native import cell_medians
    cell = np.array([7, 3, 7, 3, 3, 7, 7, 12])
    ratio = np.array([0.5, 2.0, 4.0, 1.0, 3.0, 1.0, 2.0, 0.25], np.float32)
    c, med, n = cell_medians(cell, ratio)
    assert c.tolist() == [3, 7, 12] and n.tolist() == [3, 4, 1]
    assert np.allclose(med, [2.0, 1.5, 0.25])  # odd: middle; even: mean of the two middle


def test_median_ratio_puts_median_age_at_gami_age():
    """One curve: with q = median AGB / S(A), the median inverted age is A, even with skewed AGB."""
    t = np.arange(0, 301)
    S = 200 * (1 - np.exp(-0.03 * t)) ** 1.5
    A = 60
    agb = np.array([60, 70, 80, 90, 400.0])
    for q, want_median_at_A in ((np.median(agb / S[A]), True), (agb.sum() / (len(agb) * S[A]), False)):
        age = np.array([t[q * S <= y].max() for y in agb])
        assert (abs(np.median(age) - A) <= 1) == want_median_at_A


def _sd_curves():
    from lib.gami_q.blend import Curves
    A = np.full((2, 512), np.nan)
    B, C, D = A.copy(), A.copy(), A.copy()
    A[:, 1], B[:, 1], C[:, 1], D[:, 1] = 100.0, 0.05, 1.0, 0.0
    return Curves((A, B, C, D), C.copy(), 200, 0.0)


def test_agb_sd_table_matches_closed_form():
    from lib.gami_q import sd
    cv = _sd_curves()
    tab, op = sd.agb_sd_table(cv, 0.30)
    f = cv.lut[1] * cv.n_greco
    s20 = 1 - np.exp(-1.0)
    lo, hi = -np.log(1 - 0.7 * s20) / 0.05, -np.log(1 - 1.3 * s20) / 0.05
    assert abs(tab[f, 20] - (hi - lo) / 2) < 0.3 and not op[f, 20]
    assert op[f, 150]  # 1.3 · S(150) > asymptote: upper side open


def test_curve_sd_table_zero_for_identical_draws_open_for_low_draws():
    from lib.gami_q import sd
    cv = _sd_curves()
    n = len(cv.a)
    P = np.full((4, n, 10), np.nan)
    f = cv.lut[1] * cv.n_greco
    P[:, f] = np.array([100.0, 0.05, 1.0, 0.0])[:, None]
    tab, op = sd.curve_sd_table(cv, P)
    assert np.nanmax(tab[f, :100]) < 0.3 and not op[f, :100].any()
    assert np.isnan(tab[f + 1]).all()  # second GRECO: no draws
    P[0, f] = 50.0  # every draw below the P50 curve's AGB at old ages
    tab, op = sd.curve_sd_table(cv, P)
    assert op[f, 60] and not op[f, 5]


def test_pixel_sd_blends_layers():
    from lib.gami_q import sd
    cv = _sd_curves()
    tab = np.zeros((len(cv.a), cv.max_age + 1))
    f = cv.lut[1] * cv.n_greco
    tab[f], tab[f + 1] = 2.0, 6.0
    op = np.zeros(tab.shape, bool)
    op[f + 1, 50] = True
    px = cv.pixels(np.array([1, 1]), np.array([[750, 1000], [250, 0]], np.uint16))
    s, o, nov = sd.pixel_sd(px, tab, op, np.array([50, 50]))
    assert np.allclose(s, [0.75 * 2 + 0.25 * 6, 2.0]) and o.tolist() == [True, False] and not nov.any()


def test_anchored_sd_table_cancels_level_and_sees_shift():
    from lib.gami_q import sd
    cv = _sd_curves()
    n = len(cv.a)
    f = cv.lut[1] * cv.n_greco
    P = np.full((5, n, 20), np.nan)
    P[:, f] = np.array([100.0, 0.05, 1.0, 0.0, 0.0])[:, None]
    P[0, f] = np.linspace(80, 120, 20)  # level only: cancels against the anchor
    tab, op = sd.anchored_sd_table(cv, P, n=101)
    assert np.nanmax(tab[f, 40, :80]) < 0.3
    P[0, f], P[4, f] = 100.0, np.linspace(-10, 10, 20)  # Δ_G offsets: age at the anchor moves by ~off
    tab, op = sd.anchored_sd_table(cv, P, n=101)
    assert 5 < tab[f, 40, 40] < 10


def test_block_lnq_fallback_and_interpolation():
    from lib.gami_q import blocks
    # two fine blocks (2 × 2 cells each) side by side; the right one has too few reference cells
    cr = np.array([0, 0, 1, 1, 0])
    cc = np.array([0, 1, 0, 1, 2])
    cell = cr * 10 + cc
    ratio = np.array([1.0, 1.0, 1.0, 1.0, 4.0], np.float32)
    lq, lev, geo, nat = blocks.block_lnq(cr, cc, cell, ratio, [(2, 2), (4, 4)], 2, 0, 0, 2, 4)
    assert lev.tolist() == [[1, 2]] and np.isclose(lq[0, 0], 0.0)
    assert np.isclose(np.exp(lq[0, 1]), 1.0)  # coarse block (4 × 4 cells): median of 1, 1, 1, 1, 4 = 1
    q = blocks.interpolate(np.array([[0.0, np.log(4.0)]]), (2, 2, 0, 0), 0, 0, 2, 4)
    assert np.allclose(q[:, 0], 1.0) and np.allclose(q[:, 3], 4.0) and 1.0 < q[0, 1] < q[0, 2] < 4.0
