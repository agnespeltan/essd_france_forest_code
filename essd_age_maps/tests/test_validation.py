import numpy as np

from lib.validation import compare as C
from lib.validation import ign


def test_shares_on_classes():
    h = np.zeros(C.NA)
    h[[3, 25, 25, 70, 1000]] = [1, 1, 1, 1, 1]  # note: fancy assign sets h[25] once
    h[25] = 2
    s = C.shares(h, ign.C4_EDGES)
    assert np.allclose(s, [20, 40, 0, 40])
    assert np.allclose(C.shares(np.stack([h, h]), ign.C4_EDGES)[1], s)


def test_tvd_and_median():
    assert C.tvd([50, 50, 0, 0], [0, 50, 50, 0]) == 50
    s = np.array([25.0, 25, 25, 25])
    assert np.isclose(C.median_from_classes(s, [0, 20, 40, 60]), 40)


def test_ign_readers(tmp_path=None):
    import tempfile
    from pathlib import Path
    d = Path(tempfile.mkdtemp())
    head = "﻿Méthode :;x\n\nDomaine spatial;...\n"
    (d / "nat.csv").write_text(head + "France;F;10;0 - 5 ans;01;1 000;5;50;\nFrance;F;10;0 - 5 ans;01;1 000;5;50;\n"
                               "France;F;5;MD;MD;20;9;2;\nFrance;F;5;x;02;n.s.;;;\nFrance;F;3;AA;AA;7;;;\n", encoding="utf-8")
    n = ign.national(d / "nat.csv")
    assert n["area"][0] == 1020 and n["area"][1] == 0 and n["ci"][0] == 50 and n["excluded"]["no measured trees"] == 7
    (d / "g.csv").write_text(head + "France;F;Nord;B;4;0-10;0;n.s.;\nFrance;F;Nord;B;6;10-20;1;5;\n"
                             "France;F;Nord;B;10;>=60;6;9;\nFrance;F;Nord;B;3;Abs;A;1;\n", encoding="utf-8")
    g = ign.by_greco(d / "g.csv")
    assert g.loc["B"].tolist() == [10, 0, 0, 10]
    (d / "s.csv").write_text(head + "France;F;4;Douglas;R5;0-10;0;n.s.;\nFrance;F;2;Douglas;R5;>=60;6;1;\n"
                             "France;F;8;Hêtre;F2;40-50;4;3;\n", encoding="utf-8")
    s = ign.by_species(d / "s.csv")
    assert s.loc["Douglas", [0, 3]].tolist() == [4, 2] and bool(s.loc["Douglas", "conifer"])
    assert not bool(s.loc["Hêtre", "conifer"])


def test_product_paths(tmp_path=None):
    import tempfile
    from pathlib import Path

    from lib import products
    root = Path(tmp_path or tempfile.mkdtemp())
    cfg = {"output_dir": str(root)}
    assert products.path(cfg, "stand", create=False) == root / "Age_map_stand" / "forest_age_stand_30m.tif"
    assert products.path(cfg, "biomass", "sd", window=(1, 2, 3, 4), create=False) == \
        root / "Age_map_biomass" / "window_1_2" / "forest_age_biomass_sd_30m.tif"
    assert products.folder(cfg, "species_corrected_gami", create=False) == products.folder(cfg, "stand_gami", create=False) == \
        root / "Age_map_sensitivity" / "gami"
    assert products.name("biomass_q1", "report", "txt") == "forest_age_biomass_q1_report.txt"
    assert not (root / "Age_map_stand").exists()
    assert products.folder(cfg, "biomass_q1").is_dir()
    try:
        products.folder(cfg, "X9", create=False)
    except KeyError:
        pass
    else:
        raise AssertionError("unknown map accepted")


def test_figure_helpers():
    from lib.figures.maps import _sd_by_age
    from lib.figures.rasters import NA, _block_median
    h = np.zeros((3, NA), np.int64)
    h[0, [10, 20, 30]] = 1
    h[1, 50] = 5
    assert list(_block_median(h)) == [20, 50, -1]
    j = np.zeros((NA, NA), np.int64)
    j[5, 2] = 8
    j[7, 4] = 2
    j[15, 9] = 1
    t = _sd_by_age(j, [0, 10, 20, 30])
    assert list(t[0]) == [2, 2, 4] and list(t[1]) == [9, 9, 9] and np.isnan(t[2]).all()


def test_add_curve():
    import pandas as pd
    from lib.figures.validation import add_known_ages
    d = pd.DataFrame({"stand_gami": [50, 40, np.nan], "species_corrected_gami": [60, 45, np.nan], "species_corrected_gami_sd": [10, np.nan, np.nan],
                      "Known age": [np.nan, 12, 20]})
    o = add_known_ages(d)
    assert o["species_corrected_gami_known"].tolist()[:2] == [60, 12] and o["species_corrected_gami_known"].iloc[2] == 20
    assert o["species_corrected_gami_known_sd"].tolist() == [10, 1, 1]
    assert (add_known_ages(o.assign(species_corrected_gami_known=0))["species_corrected_gami_known"] == 0).all()  # columns already there: kept
    assert "species_corrected_gami_known" not in add_known_ages(d.drop(columns="Known age"))  # no known ages: nothing derived


def test_from_legacy():
    from lib import products
    assert [products.from_legacy(c) for c in ("A0k", "A1k_sd", "H1_sd", "age_1", "Known age")] == \
        ["stand", "species_corrected_gami_known_sd", "biomass_qcell_sd", "age_1", "Known age"]
