import numpy as np

from lib.gami_a import fill as F
from lib.gami_a.build import STRIP, strips


def test_weighted_median_per_key():
    key = np.array([5, 5, 5, 2, 2])
    age = np.array([10, 30, 20, 50, 40])
    w = np.array([1, 1, 5, 1, 3])
    uk, med, n, tot, _ = F.median_table(key, age, w)
    assert uk.tolist() == [2, 5] and n.tolist() == [2, 3] and tot.tolist() == [4, 7]
    assert med.tolist() == [40, 20]  # key 2: weight 3 on 40; key 5: weight 5 on 20
    uk, med, _, _, _ = F.median_table(np.zeros(4, int), np.array([1, 2, 3, 4]), np.ones(4))
    assert med[0] == 2  # lower median on a tie


def test_lookup_needs_enough_donors():
    tab = F.median_table(np.array([1, 1, 1, 7]), np.array([10, 20, 30, 99]), np.ones(4))
    out, sp = F.lookup(tab, np.array([1, 7, 3]), min_n=2)
    assert out.tolist() == [20, -1, -1] and sp[0] == 10 and np.isnan(sp[1:]).all()  # (P84 30 − P16 10) / 2


def test_cell_records_count_cells_not_pixels():
    key = np.array([3, 3, 3, 3])
    cell = np.array([100, 100, 100, 200])
    age = np.array([40, 40, 40, 80])
    k, a, w = F.cell_records(key, cell, age)
    tab = F.median_table(k, a, w)
    assert tab[2].tolist() == [2] and tab[1].tolist() == [40]  # 2 cells; median weighted by 3 px vs 1 px


def test_cascade_takes_first_level():
    l1 = np.array([-1, 5, -1, -1])
    l2 = np.array([7, 6, -1, -1])
    l3 = np.array([8, 8, 9, -1])
    age, lev, sp = F.cascade([(l, np.full(4, float(i))) for i, l in enumerate((l1, l2, l3))])
    assert age.tolist() == [7, 5, 9, -1] and lev.tolist() == [2, 1, 3, F.UNFILLED]
    assert sp[:3].tolist() == [1, 0, 2] and np.isnan(sp[3])


def test_strips_align_on_global_tiles():
    s = list(strips(1000, 2000))
    assert s[0] == (0, STRIP * 2 - 1000) and sum(h for _, h in s) == 2000
    assert all((1000 + r) % STRIP == 0 for r, _ in s[1:])


def test_local_keys_same_tile_same_key():
    k = F.local_keys(np.array([0, 32, 33]), np.array([0, 32, 0]), 1, 2, F.TILE1, 38338)
    assert k[0] == k[1] != k[2]


def test_agb_class_and_groups():
    assert F.agb_class([0, 9.9, 10, 185]).tolist() == [0, 0, 1, 7]
    assert F.GROUP_LUT[[1, 100, 51, 200, 402]].tolist() == [0, 1, 2, 3, 3]


def test_regional_keys_levels():
    ser, greco, code, cls = np.array([7, 7]), np.array([2, 3]), np.array([100, 100]), np.array([4, 4])
    k_ser, k_greco, k_nat = F.regional_keys(ser, greco, code, cls)
    assert k_ser[0] == k_ser[1] and k_greco[0] != k_greco[1] and k_nat[0] == k_nat[1]
    assert k_nat[0] == F.regional_key(0, 100, 4)


def test_ages_flags_shift_clip_and_beyond():
    from lib.gami_a.build import FL_BEYOND, FL_CLIP, FL_EDGE, _ages_flags
    has = np.array([True, False, False, True])
    ages = np.array([50, -1, -1, 3])
    fa, lev = np.array([-1, 40, -1, -1]), np.array([F.UNFILLED, 2, F.UNFILLED, F.UNFILLED])
    r = _ages_flags(has, ages, fa, lev, np.array([False, False, False, True]), np.array([-10, -10, -10, -10]),
                    np.array([30.0, np.inf, np.inf, np.inf]), np.full(4, -1))
    assert r["a0"].tolist() == [50, 40, -1, 3] and r["a1"].tolist() == [40, 30, -1, 0]
    assert r["lev"].tolist() == [0, 2, F.UNFILLED, 0] and r["ok"].tolist() == [True, True, False, True]
    assert r["fl"].tolist() == [FL_BEYOND, 2, F.UNFILLED, FL_EDGE | FL_CLIP]


def test_mixed_flag_keeps_the_age_and_stays_below_not_forest():
    from lib.gami_a.build import FL_MIXED, _ages_flags, _raster_values
    has = np.array([True, True])
    ages = np.array([50, 50])
    args = (has, ages, np.full(2, -1), np.full(2, F.UNFILLED), np.array([True, True]), np.array([-60, -60]),
            np.array([0.0, 0.0]), np.array([-1, 5]))
    r0 = _ages_flags(*args)
    r = _ages_flags(*args, mixed=np.array([False, True]))
    assert r["a0"].tolist() == r0["a0"].tolist() and r["a0k"].tolist() == r0["a0k"].tolist()
    assert ((r["fl"] & FL_MIXED) > 0).tolist() == [False, True]
    assert int(r["fl"].max()) < 255 and int(_raster_values(r)[8].max()) & FL_MIXED  # stand flags keep bit 128


def test_known_ages_and_a0k():
    from lib.gami_a.build import FL_KNOWN, _ages_flags, known_ages, known_table
    ev = np.array([0, 2005, 2005, 2019, 2005, 1990])
    dist = np.array([0, 2005, 2005, 2019, 2021, 1990])
    dnbr = np.array([-500, -300, -280, -260, -400, -32768])  # NBR change post − pre × 1000 (negative = loss)
    ka = known_ages(dist, ev, dnbr, -32768, 0.27, 2020, 1000)
    assert ka.tolist() == [-1, 15, 15, -1, -1, -1]  # no event / dNBR < 0.27 / later event (2021) / nodata
    assert known_ages(dist[1:2], ev[1:2], np.array([300]), -32768, 0.27, 2020, 1000).tolist() == [-1]  # NBR gain
    n = len(ka)
    res = _ages_flags(np.array([True, True, False, True, True, False]), np.array([50, 60, -1, 70, 80, -1]),
                      np.array([-1, -1, -1, -1, -1, -1]), np.zeros(n, int), np.zeros(n, bool), np.zeros(n, int),
                      np.full(n, np.inf), ka)
    assert res["a0k"].tolist() == [50, 15, 15, 70, 80, -1]
    assert res["okk"].tolist() == [True, True, True, True, True, False]  # gap pixel 2 gets an age from ka
    assert ((res["fl"] & FL_KNOWN) > 0).tolist() == [False, True, True, False, False, False]
    kv = np.zeros((61, 301), np.int64)
    kv[15, 60] = 3
    kv[16, 20] = 1
    t = known_table(kv)
    assert t["px"].tolist() == [4] and t["stand_gami median"].iloc[0] == 60
    assert abs(t["|stand_gami − known| ≤ 10 yr %"].iloc[0] - 25.0) < 1e-9


def test_ages_flags_std_by_source():
    from lib.gami_a.build import _ages_flags, _raster_values
    has = np.array([True, False, True, False])
    res = _ages_flags(has, np.array([50, -1, 30, -1]), np.array([-1, 40, -1, -1]),
                      np.array([F.UNFILLED, 2, F.UNFILLED, F.UNFILLED]), np.zeros(4, bool), np.zeros(4, int),
                      np.full(4, np.inf), np.array([-1, -1, 12, -1]), sd=np.array([8.0, np.nan, 0.0, np.nan]),
                      fsd=np.array([np.nan, 6.0, np.nan, np.nan]), sdg=np.array([6.0, 8.0, 0.0, 0.0]), known_sd=1.0)
    assert np.allclose(res["sd0"][:3], [8, 6, 0]) and np.isnan(res["sd0"][3])  # GAMI std / fill spread / none
    assert np.allclose(res["sd1"][:2], [10, 10])  # √(8² + 6²), √(6² + 8²)
    assert res["sd0k"][2] == 1.0 and res["sd0k"][0] == 8.0  # known pixel: 1 yr
    v = _raster_values(res)
    assert v[5].tolist() == [8, 6, 0, -9999] and v[7].tolist() == [8, 6, 1, -9999]
    assert v[9].tolist() == [50, 40, 12, -9999]  # species_corrected_gami_known: species_corrected_gami (Δ_G = 0 here), known age on the known pixel
    assert v[10].tolist() == [10, 10, 1, -9999]  # species_corrected_gami_known std: species_corrected_gami std, 1 yr on the known pixel


def test_calibrated_sigma_on_stand_not_on_stand_gami():
    from lib.gami_a.build import _ages_flags, _raster_values
    has = np.array([True, False, True])
    res = _ages_flags(has, np.array([50, -1, 30]), np.array([-1, 40, -1]), np.array([F.UNFILLED, 2, F.UNFILLED]),
                      np.zeros(3, bool), np.zeros(3, int), np.full(3, np.inf), np.array([-1, -1, 12]),
                      sd=np.array([0.0, np.nan, 9.0]), fsd=np.array([np.nan, 30.0, np.nan]),
                      sdg=np.array([30.0, 0.0, 0.0]), known_sd=1.0, sigma0=40.0)
    v = _raster_values(res)
    assert v[5].tolist() == [0, 30, 9]  # stand_gami σ: GAMI std / fill spread, as published
    assert v[7].tolist() == [40, 50, 1]  # stand σ: √(σ² + 40²); known pixel 1 yr
    assert v[6].tolist() == [50, 50, 41]  # species_corrected_gami σ: √(40² + 30²), √(50² + 0), √(9² + 40²) → 41
