"""Step 07: age maps × IGN aggregated tables, France (20 classes), per GRECO and per TFV group / species.

One pass over the 30 m maps builds 1-yr age histograms per map × GRECO (dominant soft weight) × TFV code
(curves recoding), cached in age_hist.npz; the report reads only the cache and the IGN tables.
TVD = ½ Σ |share map − share IGN| over the classes (percentage points; 0 = same distribution).
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from tqdm import tqdm

from lib import products
from lib.config import product_dir, raster_path, weights_dir
from lib.curves import TFV_GROUP, list_greco_ids, tfv_codes
from lib.naming import weight_filename
from lib.validation import ign

NA = 1001  # 1-yr age bins, last = 1000+
GROUPS = ["Pure deciduous", "Mixed deciduous", "Pure conifers", "Mixed conifers"]
# IGN main species → TFV codes of the maps (pure stands of that species)
SPECIES = [("Oak", ["Chênes pédonculé, rouvre et pubescent"], [1]), ("Beech", ["Hêtre"], [9]),
           ("Chestnut", ["Châtaignier"], [10]), ("Maritime pine", ["Pin maritime"], [51]),
           ("Scots pine", ["Pin sylvestre"], [52]), ("Fir / spruce", ["Sapin pectiné", "Epicéa commun"], [61]),
           ("Douglas fir", ["Douglas"], [64])]
COLORS = {"stand_gami": "#257de0", "stand": "#8a5cd8", "species_corrected_gami": "#00b894", "species_corrected_gami_known": "#007a62",
          "biomass_qcell": "#f47230", "biomass": "#c0392b", "biomass_q1": "#f2a600"}
NAMES = {"stand": "Stand age: GAMI + known clear-cut ages", "biomass": "Biomass age: AGB inverted, q per 1 km block",
         "stand_gami": "Stand age, GAMI only (sensitivity)", "species_corrected_gami": "Species-corrected GAMI: GAMI + Δ_G(TFV) (sensitivity)",
         "species_corrected_gami_known": "Species-corrected GAMI + known clear-cut ages (sensitivity)",
         "biomass_qcell": "Biomass age, q per GAMI cell (sensitivity)", "biomass_q1": "Biomass age, q = 1 (sensitivity)"}


def settings(cfg):
    s = dict(out_dir="Age_map_validation_nfi")
    s.update(cfg.get("validation") or {})
    for k in ("ign_national", "ign_greco", "ign_species"):
        if k not in s:
            raise KeyError(f"validation.{k} (IGN aggregated table) missing in config")
    return s


def map_paths(cfg) -> dict[str, Path]:
    """The age maps (steps 02 and 05), published ones first; sensitivity maps only if they were built."""
    out = {k: products.path(cfg, k, create=False) for k in products.ALL}
    missing = [k for k in products.MAIN if not out[k].exists()]
    if missing:
        raise FileNotFoundError(f"published age maps missing: {', '.join(missing)} (run steps 02–05)")
    return {k: v for k, v in out.items() if v.exists()}


def tabulate(cfg, d: Path, rows=512):
    """1-yr age histograms per map × GRECO × TFV code index → d/age_hist.npz."""
    paths = map_paths(cfg)
    gids = list_greco_ids(cfg)
    codes = np.array(sorted(TFV_GROUP), np.int64)
    lut = np.full(512, len(codes), np.int64)  # other codes → last index
    lut[codes] = np.arange(len(codes))
    nc = len(codes) + 1
    srcs = [rasterio.open(p) for p in paths.values()]
    tfv, ser = rasterio.open(raster_path(cfg, "tfv")), rasterio.open(raster_path(cfg, "ser"))
    wds = [rasterio.open(weights_dir(cfg) / weight_filename(g)) for g in gids]
    H, W = srcs[0].shape
    hist = np.zeros((len(srcs), len(gids), nc, NA), np.int64)
    with ThreadPoolExecutor(8) as pool:
        for r in tqdm(range(0, H, rows), desc="age histograms", mininterval=30):
            w = Window(0, r, W, min(rows, H - r))
            arrs = list(pool.map(lambda s: s.read(1, window=w), srcs + [tfv, ser]))
            ages = arrs[:len(srcs)]
            m = ages[0] >= 0
            if not m.any():
                continue
            iy, ix = np.nonzero(m)
            ci = lut[np.maximum(tfv_codes(arrs[-2], tfv.nodata, arrs[-1])[iy, ix], 0)]
            wt = np.stack(list(pool.map(lambda s: s.read(1, window=w)[iy, ix], wds)))
            gi = np.where(np.isfinite(wt), wt, 0).argmax(0)
            for k, a in enumerate(ages):
                v = a[iy, ix].astype(np.int64)
                ok = v >= 0
                key = (gi[ok] * nc + ci[ok]) * NA + np.minimum(v[ok], NA - 1)
                hist[k] += np.bincount(key, minlength=len(gids) * nc * NA).reshape(len(gids), nc, NA)
    for s in srcs + [tfv, ser] + wds:
        s.close()
    np.savez_compressed(d / "age_hist.npz", hist=hist, maps=np.array(list(paths)), gids=np.array(gids),
                        codes=codes, sources=np.array([str(p) for p in paths.values()]))


def shares(h, edges):
    """1-yr histogram(s) (…, NA) → % per class with lower ``edges`` (last class open)."""
    c = np.concatenate([np.zeros(h.shape[:-1] + (1,)), np.cumsum(h, -1)], -1)
    v = np.diff(c[..., list(edges) + [NA]], axis=-1)
    return v / np.maximum(v.sum(-1, keepdims=True), 1) * 100


def tvd(a, b):
    return 0.5 * np.abs(np.asarray(a) - np.asarray(b)).sum(-1)


def median_from_classes(s, edges):
    e = list(edges) + [edges[-1] + 60]
    c = np.cumsum(s)
    j = int(np.searchsorted(c, 50))
    lo = c[j - 1] if j else 0.0
    return e[j] + (50 - lo) / s[j] * (e[j + 1] - e[j])


def tables(cfg, d: Path) -> dict:
    """Shares of every map and of IGN from the cached histograms (age_hist.npz): France (20 IGN classes and 6
    coarse classes), per GRECO and per TFV group / species (4 classes)."""
    st = settings(cfg)
    z = np.load(d / "age_hist.npz")
    hist, maps, gids, codes = z["hist"], [str(m) for m in z["maps"]], [str(g) for g in z["gids"]], z["codes"]
    pos = {int(c): i for i, c in enumerate(codes)}
    by_code = lambda k, cs: hist[k][:, [pos[c] for c in cs]].sum((0, 1))  # noqa: E731
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)

    # France, 20 classes
    nat = ign.national(st["ign_national"])
    E = nat["edges"]
    ig = nat["area"] / nat["area"].sum() * 100
    m_nat = {m: shares(hist[k].sum((0, 1)), E) for k, m in enumerate(maps)}
    coarse = lambda s: dict(zip(["0-19", "20-39", "40-59", "60-99", "100-139", "140+"],  # noqa: E731
                                [s[:4].sum(), s[4:8].sum(), s[8:10].sum(), s[10:13].sum(), s[13:15].sum(), s[15:].sum()]))
    t_fr = pd.DataFrame([dict(source="IGN", **coarse(ig), median_yr=median_from_classes(ig, E), TVD=np.nan)]
                        + [dict(source=m, **coarse(s), median_yr=median_from_classes(s, E), TVD=tvd(s, ig))
                           for m, s in m_nat.items()]).set_index("source")

    # per GRECO, 4 classes
    g = ign.by_greco(st["ign_greco"]).reindex(gids)
    g4 = g.div(g.sum(1), axis=0).to_numpy() * 100
    rows = []
    for gi, gname in enumerate(gids):
        r = {"GRECO": gname, "IGN 0-19": g4[gi, 0], "IGN 60+": g4[gi, 3]}
        for k, m in enumerate(maps):
            s = shares(hist[k, gi].sum(0), ign.C4_EDGES)
            r.update({f"{m} 0-19": s[0], f"{m} 60+": s[3], f"{m} TVD": tvd(s, g4[gi])})
        rows.append(r)
    t_g = pd.DataFrame(rows).set_index("GRECO")

    # per TFV group and species, 4 classes
    sp = ign.by_species(st["ign_species"])
    sp = sp[sp.index != "Non défini"]
    cls = [0, 1, 2, 3]
    ign_bl, ign_co = sp[~sp.conifer.astype(bool)][cls].sum().to_numpy(), sp[sp.conifer.astype(bool)][cls].sum().to_numpy()
    rows = []

    def add(label, ign_pts, cs, ref):
        i4 = ign_pts / ign_pts.sum() * 100
        r = {"group": label, "IGN ref": ref, "map kha": hist[0][:, [pos[c] for c in cs]].sum() * 0.09 / 1e3,
             "IGN 0-19": i4[0], "IGN 60+": i4[3]}
        for k, m in enumerate(maps):
            s = shares(by_code(k, cs), ign.C4_EDGES)
            r.update({f"{m} 0-19": s[0], f"{m} 60+": s[3], f"{m} TVD": tvd(s, i4)})
        rows.append(r)

    add("Broadleaf", ign_bl, [c for c, x in TFV_GROUP.items() if x < 2], "IGN broadleaf")
    add("Conifer", ign_co, [c for c, x in TFV_GROUP.items() if x >= 2], "IGN conifer")
    for gi, gname in enumerate(GROUPS):
        add(gname, ign_bl if gi < 2 else ign_co, [c for c, x in TFV_GROUP.items() if x == gi],
            "IGN broadleaf" if gi < 2 else "IGN conifer")
    for lab, ess, cs in SPECIES:
        add(lab, sp.loc[ess, cls].sum().to_numpy(), cs, " + ".join(ess) + " (TFV " + ", ".join(map(str, cs)) + ")")
    t_t = pd.DataFrame(rows).set_index("group")

    return dict(z=z, maps=maps, gids=gids, nat=nat, m_nat=m_nat, t_fr=t_fr, t_g=t_g, t_t=t_t, st=st)


def report(cfg, d: Path):
    T = tables(cfg, d)
    z, maps, gids, nat, m_nat, t_fr, t_g, t_t, st = (T[k] for k in ("z", "maps", "gids", "nat", "m_nat", "t_fr", "t_g",
                                                                   "t_t", "st"))
    for name, t in (("france", t_fr), ("greco", t_g), ("tfv", t_t)):
        t.to_csv(d / f"age_maps_vs_ign_{name}.csv")
    ex = ", ".join(f"{k} {v:,.0f} kha" for k, v in nat["excluded"].items())
    sel = lambda t: t[[c for c in t.columns if c.endswith(("0-19", "60+", "TVD"))]]  # noqa: E731
    txt = ("Age maps vs IGN aggregated tables (validation only; no NFI plot data; the maps are not calibrated on NFI).\n"
           f"Maps: {', '.join(maps)} ({', '.join(str(s) for s in z['sources'])}).\n"
           "TVD = ½ Σ|share map − share IGN| over the classes (pp).\n\n"
           f"France, {Path(st['ign_national']).name} (20 stand-age classes; temporarily cleared counted 0–5 yr; "
           f"excluded: {ex}); shares in % of area with an age:\n" + t_fr.round(1).to_string()
           + f"\n\nPer GRECO (dominant weight), {Path(st['ign_greco']).name} (production forest; point shares):\n"
           + sel(t_g).round(1).to_string()
           + "\nMean TVD over GRECOs: " + ", ".join(f"{m} {t_g[m + ' TVD'].mean():.1f}" for m in maps)
           + f"\n\nPer TFV group and species, {Path(st['ign_species']).name} (production forest; point shares). "
           "IGN has no pure / mixed split: TFV groups are compared with IGN broadleaf or conifer; species rows match "
           "the IGN main species with the TFV code of its pure stands:\n" + sel(t_t).round(1).to_string()
           + "\nMean TVD over the species: " + ", ".join(f"{m} {t_t[m + ' TVD'].iloc[6:].mean():.1f}" for m in maps)
           + "\nMap area per row (kha): " + ", ".join(f"{k} {v:,.0f}" for k, v in t_t["map kha"].items()))
    (d / "age_maps_vs_ign_report.txt").write_text(txt)
    print(txt)
    figures(d, maps, m_nat, nat, t_g, t_t, gids)


def _style(ax):
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors="#666666", labelsize=9, length=0)


def figures(d, maps, m_nat, nat, t_g, t_t, gids):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2 = "#191919", "#666666"
    E = nat["edges"]
    ig, ig_ci = (nat[k] / nat["area"].sum() * 100 for k in ("area", "ci"))

    # France + GRECO
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.22))
    w = np.diff(E + [300]).astype(float)
    x0 = np.array(E, float)
    ax.bar(x0, ig / w, width=w, align="edge", color="#d9d9d9", edgecolor="white", label="NFI (IGN)")
    ax.errorbar(x0 + w / 2, ig / w, yerr=ig_ci / w, fmt="none", ecolor="#7a7a7a", lw=1, capsize=2)
    for m in maps:
        s = m_nat[m] / w
        ax.step(np.r_[x0, 300], np.r_[s, s[-1]], where="post", color=COLORS[m], lw=2, label=NAMES[m])
    ax.set_xlim(0, 300)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Stand age (yr), IGN classes", fontsize=9.5, color=ink2)
    ax.set_ylabel("% of forest area per year of class width", fontsize=9.5, color=ink2)
    ax.set_title("a  France: age distribution vs NFI", loc="left", fontsize=12.5, color=ink, weight="bold")
    ax.legend(frameon=False, fontsize=9.5)
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    gx = np.arange(len(gids))
    off = dict(zip(["IGN"] + maps, np.linspace(-0.3, 0.3, len(maps) + 1)))
    bx.scatter(gx + off["IGN"], t_g["IGN 60+"], color="#111111", marker="s", s=36, label="NFI (IGN)", zorder=3)
    for m in maps:
        bx.scatter(gx + off[m], t_g[f"{m} 60+"], color=COLORS[m], s=30, label=products.TITLE[m], zorder=3)
    bx.set_xticks(gx)
    bx.set_xticklabels(gids)
    bx.set_ylim(0, 100)
    bx.set_xlabel("GRECO", fontsize=9.5, color=ink2)
    bx.set_ylabel("Share of forest area ≥ 60 yr (%)", fontsize=9.5, color=ink2)
    bx.set_title("b  Share ≥ 60 yr per GRECO", loc="left", fontsize=12.5, color=ink, weight="bold")
    bx.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    bx.grid(axis="y", color="#e7e7e7", lw=0.8)
    for a in (ax, bx):
        _style(a)
    fig.text(0.125, -0.04, "NFI: IGN aggregated tables only (no plot data); a: all forest, 95 % CI bars; b: production "
             "forest, point shares. Maps: 30 m forest pixels, GRECO by dominant weight. Validation only.",
             fontsize=8.5, color=ink2)
    fig.savefig(d / "age_maps_vs_ign_france_greco.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # TFV groups and species
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.2), sharey=True, gridspec_kw=dict(wspace=0.08))
    y = np.arange(len(t_t))[::-1]
    off = dict(zip(["IGN"] + maps, np.linspace(0.3, -0.3, len(maps) + 1)))
    for ax, col, ttl in ((axs[0], "0-19", "a  Share of area under 20 yr"), (axs[1], "60+", "b  Share of area 60 yr and older")):
        ax.scatter(t_t[f"IGN {col}"], y + off["IGN"], color="#111111", marker="s", s=34, label="NFI (IGN)", zorder=3)
        for m in maps:
            ax.scatter(t_t[f"{m} {col}"], y + off[m], color=COLORS[m], s=28, label=products.TITLE[m], zorder=3)
        for b in (len(t_t) - 2.5, len(t_t) - 6.5):
            ax.axhline(b, color="#c2c2c2", lw=0.8)
        ax.set_title(ttl, loc="left", fontsize=12.5, color=ink, weight="bold")
        ax.set_xlabel("% of area of the group", fontsize=9.5, color=ink2)
        ax.grid(axis="x", color="#e7e7e7", lw=0.8)
        _style(ax)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(t_t.index)
    axs[0].set_xlim(0, 80)
    axs[1].set_xlim(0, 100)
    axs[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.text(0.125, -0.05, "NFI: IGN aggregated table, age class × main species (production forest, point shares); no plot "
             "data. IGN has no pure / mixed split: the four TFV groups\nare compared with IGN broadleaf or conifer. Species: "
             "TFV 1 oak, 9 beech, 10 chestnut, 51 maritime pine, 52 Scots pine, 61 fir / spruce, 64 Douglas. Validation only.",
             fontsize=8.5, color=ink2)
    fig.savefig(d / "age_maps_vs_ign_tfv.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run(cfg, tabulate_maps=True):
    d = product_dir(cfg, settings(cfg)["out_dir"])
    if tabulate_maps or not (d / "age_hist.npz").exists():
        t0 = time.time()
        tabulate(cfg, d)
        print(f"age histograms: {time.time() - t0:.0f} s")
    report(cfg, d)
