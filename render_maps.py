#!/usr/bin/env python3
"""
SLD 45 Weather Operations - Native 3km / 0.25deg Postage-Stamp Renderer (GitHub Actions)

Products (each rendered as single-panel "stamps", every 2 h where the model has hourly output,
native 3 h / 6 h steps otherwise; the web page lets the forecaster pick any 2 per day):

  hrrr_refl  HRRR 3 km  composite reflectivity + MSLP + 10 m wind      (days 1-2, GFS days 3-7)
  hrrr_qpf   HRRR 3 km  3-hr precip            + MSLP + 10 m wind      (days 1-2, GFS days 3-7)
  rrfs_refl  RRFS 3 km  composite reflectivity + MSLP + 10 m wind      (days 1-2, GFS days 3-7)
  rrfs_qpf   RRFS 3 km  3-hr precip            + MSLP + 10 m wind      (days 1-2, GFS days 3-7)
  gfs        GFS 0.25   3-hr precip            + MSLP + 10 m wind      (days 1-7)
  euro       IFS 0.25   3-hr precip (6-hr past F144) + MSLP + 10 m wind (days 1-7)

Every stamp is also rendered in a "cloud" variant: total cloud cover shaded gray beneath the
precip/reflectivity fill (HRRR/RRFS/GFS TCDC entire atmosphere, ECMWF tcc). The page toggles variants.

Per-product legend strips (labelled colour boxes + model/cycle text) are rendered separately;
the page composites [left stamp | legend | right stamp] for each slide.

Usage
  python render_maps.py            # render everything into ./site
  python render_maps.py --probe    # print resolved cycles + matching GRIB inventory lines only
"""
import os, io, sys, json, time, datetime, traceback, warnings
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from zoneinfo import ZoneInfo

import requests
from PIL import Image
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.ndimage import gaussian_filter
from herbie import Herbie

warnings.filterwarnings("ignore", category=FutureWarning)          # cfgrib/xarray merge noise
warnings.filterwarnings("ignore", message=".*Downloading.*")        # cartopy Natural Earth notices

SITE_DIR = "site"
ASSETS_DIR = os.path.join(SITE_DIR, "assets")
STAMP_DIR = os.path.join(ASSETS_DIR, "stamps")
THUMB_DIR = os.path.join(ASSETS_DIR, "thumbs")
LOCAL_TZ = ZoneInfo("America/New_York")
UTC = datetime.timezone.utc
NUM_DAYS = 7
HIRES_DAYS = 2
STAMP_EVERY_H = 2
DEFAULT_PAIR_LOCAL = (8, 14)
MAP_EXTENT = [-88.2, -76.2, 23.0, 31.8]          # W, E, S, N
MS_TO_KT = 1.94384
WORKERS = max(1, min(4, os.cpu_count() or 1))

# Stamp / legend geometry (pixels). Panel aspect matches the PlateCarree map extent (12 x 8.8 deg).
DPI = 170
PANEL_W_IN, PANEL_H_IN = 6.0, 4.4
LEGEND_W_PX = 92                                   # labelled colour boxes only
THUMB_W_PX = 360

PRECIP_LVLS = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 3.00]
PRECIP_COLS = ["#B8F2B0", "#7BE374", "#3AC93A", "#159E28", "#0D7340", "#0C5C78", "#0E4299",
               "#2A248A", "#5E178A", "#A824A8", "#F28CEB"]
DBZ_LVLS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70]
DBZ_COLS = ["#04E9E7", "#019FF4", "#0300F4", "#02FD02", "#01C501", "#008E00", "#FDF802",
            "#E5BC00", "#FD9500", "#FD0000", "#BC0000", "#D400FD"]
MSLP_LVLS = np.arange(960, 1048, 2)
# Total cloud cover (%): transparent below 10 %, light -> mid gray with rising opacity
CLOUD_LVLS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 101]
CLOUD_RGBA = [(g, g, g, a) for g, a in zip(np.linspace(0.93, 0.66, 9), np.linspace(0.10, 0.46, 9))]
CLOUD_SEARCH = {"hrrr": r":TCDC:entire atmosphere", "rrfs": r":TCDC:entire atmosphere",
                "gfs": r":TCDC:entire atmosphere", "ifs": r":tcc:"}

# Regex search strings (Herbie uses pandas str.contains -> regex)
SFC_MSLP_RE = r":(?:MSLMA|PRMSL|MSLET):mean sea level"
WIND10_RE = r":[UV]GRD:10 m above ground"
REFC_RE = r":REFC:entire atmosphere"

MODELS = {
    "hrrr": dict(herbie="hrrr", products=["sfc"], priority=["aws", "nomads"],
                 max_f=48, cycle_every=6, label="HRRR", stride=28, sigma=4.0),
    "rrfs": dict(herbie="rrfs", products=["2dfld", "prslev"], priority=["aws", "nomads"],
                 max_f=84, cycle_every=6, label="RRFS", domain="conus", stride=28, sigma=4.0),
    "gfs":  dict(herbie="gfs", products=["pgrb2.0p25"], priority=["aws", "nomads"],
                 max_f=384, cycle_every=6, label="GFS", stride=3, sigma=1.1),
    # AWS ecmwf-forecasts mirror returned 503 on every GET (2 Dec 2026); Google mirror is current.
    "ifs":  dict(herbie="ifs", products=["oper"], priority=["google", "ecmwf", "azure", "aws"],
                 max_f=240, cycle_every=6, label="ECMWF", resolution="0p25", stride=3, sigma=1.1),
}

# Fill kinds
FILLS = {
    "refl": dict(title="Composite Reflectivity (dBZ)", unit="dBZ", lvls=DBZ_LVLS, cols=DBZ_COLS, fmt="{:d}"),
    "qpf":  dict(title="3-hr Precip (in)", unit="in", lvls=PRECIP_LVLS, cols=PRECIP_COLS, fmt="{:.2f}"),
}

# Web products -> (model for days 1..HIRES_DAYS, fill), and whether days beyond fall back to GFS
PRODUCTS = {
    "hrrr_refl": dict(model="hrrr", fill="refl", hires=True,
                      label="HRRR 3km – Simulated Reflectivity (Days 1–2) + GFS (Days 3–7)"),
    "hrrr_qpf":  dict(model="hrrr", fill="qpf", hires=True,
                      label="HRRR 3km – 3-hr Precip (Days 1–2) + GFS (Days 3–7)"),
    "rrfs_refl": dict(model="rrfs", fill="refl", hires=True,
                      label="RRFS 3km – Simulated Reflectivity (Days 1–2) + GFS (Days 3–7)"),
    "rrfs_qpf":  dict(model="rrfs", fill="qpf", hires=True,
                      label="RRFS 3km – 3-hr Precip (Days 1–2) + GFS (Days 3–7)"),
    "gfs":       dict(model="gfs", fill="qpf", hires=False, label="GFS Global 0.25° – 3-hr Precip (7-Day)"),
    "euro":      dict(model="ifs", fill="qpf", hires=False, label="ECMWF IFS 0.25° – 3-hr Precip (7-Day)"),
}


def log(msg):
    print(msg, flush=True)


# --------------------------------------------------------------------------------------------
# Forecast-hour helpers
# --------------------------------------------------------------------------------------------
def valid_steps(mk):
    if mk in ("hrrr", "rrfs"):
        return list(range(0, MODELS[mk]["max_f"] + 1))
    if mk == "gfs":
        return list(range(0, 121)) + list(range(123, 385, 3))
    if mk == "ifs":
        return list(range(0, 145, 3)) + list(range(150, 241, 6))
    raise KeyError(mk)


def nearest_step(mk, hours):
    return min(valid_steps(mk), key=lambda s: (abs(s - hours), s))


def local_dt(d, hh):
    return datetime.datetime(d.year, d.month, d.day, hh, tzinfo=LOCAL_TZ)


def naive_utc(dt):
    return dt.astimezone(UTC).replace(tzinfo=None)


def day_stamps(mk, cyc, d):
    """[(fxx, valid_utc_naive)] for local day d: every STAMP_EVERY_H h snapped to model steps,
    de-duplicated, restricted to forecast hours that exist and to valid times inside day d."""
    out = {}
    max_f = MODELS[mk]["max_f"]
    for hh in range(0, 24, STAMP_EVERY_H):
        hrs = (naive_utc(local_dt(d, hh)) - cyc).total_seconds() / 3600.0
        if hrs < -0.01:
            continue
        f = nearest_step(mk, hrs)
        if f > max_f:
            continue
        vt = cyc + datetime.timedelta(hours=f)
        if vt.replace(tzinfo=UTC).astimezone(LOCAL_TZ).date() != d:
            continue
        out.setdefault(f, vt)
    return sorted(out.items())


def default_pair(stamps):
    """Indices of the stamps closest to DEFAULT_PAIR_LOCAL (08L / 14L), distinct, chronological."""
    if not stamps:
        return []
    if len(stamps) == 1:
        return [0, 0]
    picks = []
    for hh in DEFAULT_PAIR_LOCAL:
        def dist(i):
            lt = stamps[i][1].replace(tzinfo=UTC).astimezone(LOCAL_TZ)
            return abs((lt.hour + lt.minute / 60) - hh)
        order = sorted(range(len(stamps)), key=dist)
        picks.append(next(i for i in order if i not in picks))
    return sorted(picks)


# --------------------------------------------------------------------------------------------
# Herbie access (per-mirror fallback, retries on transient errors, index reused per file)
# --------------------------------------------------------------------------------------------
def herbie_kwargs(mk, product, fxx):
    cfg = MODELS[mk]
    kw = dict(model=cfg["herbie"], product=product, fxx=int(fxx), priority=cfg["priority"], verbose=False)
    for extra in ("domain", "resolution"):
        if extra in cfg:
            kw[extra] = cfg[extra]
    return kw


def file_exists(mk, cyc, fxx):
    try:
        H = Herbie(cyc, **herbie_kwargs(mk, MODELS[mk]["products"][0], fxx))
        return H.grib is not None and H.idx is not None
    except Exception as e:
        log(f"   [check] {mk} {cyc:%Y-%m-%d %HZ} f{fxx:03d}: {e}")
        return False


def resolve_cycle(mk, last_valid_naive, lookback_h=48):
    """Newest cycle whose furthest-needed file exists."""
    cfg = MODELS[mk]
    now = datetime.datetime.now(UTC).replace(tzinfo=None)
    c = now.replace(minute=0, second=0, microsecond=0)
    c -= datetime.timedelta(hours=c.hour % cfg["cycle_every"])
    stop = now - datetime.timedelta(hours=lookback_h)
    while c >= stop:
        need = min(nearest_step(mk, max(0.0, (last_valid_naive - c).total_seconds() / 3600)), cfg["max_f"])
        ok = file_exists(mk, c, need)
        log(f"   [cycle] {mk:4s} {c:%Y-%m-%d %HZ}  needs f{need:03d} -> {'OK' if ok else 'missing'}")
        if ok:
            return c
        c -= datetime.timedelta(hours=cfg["cycle_every"])
    return None


@lru_cache(maxsize=64)
def get_herbie(mk, cyc, fxx, product, source):
    kw = herbie_kwargs(mk, product, fxx)
    kw["priority"] = [source]
    return Herbie(cyc, **kw)


def _transient(e):
    t = str(e)
    return any(x in t for x in ("503", "502", "500", "504", "429", "Timeout", "timed out",
                                "Connection", "SlowDown"))


@lru_cache(maxsize=32)
def fetch(mk, cyc, fxx, search):
    errs = []
    for product in MODELS[mk]["products"]:
        for source in MODELS[mk]["priority"]:
            for attempt in range(3):
                try:
                    H = get_herbie(mk, cyc, fxx, product, source)
                    if H.grib is None:
                        errs.append(f"{product}@{source}: not found")
                        break
                    ds = H.xarray(search, remove_grib=True)
                    if isinstance(ds, list):
                        ds = ds[0]
                    if not ds.data_vars:
                        errs.append(f"{product}@{source}: no match {search!r}")
                        break
                    return ds
                except Exception as e:
                    if _transient(e) and attempt < 2:
                        get_herbie.cache_clear()
                        time.sleep(3 * (attempt + 1))
                        continue
                    errs.append(f"{product}@{source}: {type(e).__name__}: {str(e)[:160]}")
                    break
    raise RuntimeError(f"{mk} {cyc:%Y%m%d %HZ} f{fxx:03d} {search!r} -> " + " | ".join(errs))


def pick(ds, *prefer):
    for name in prefer:
        if name in ds.data_vars:
            return ds[name].values
    return list(ds.data_vars.values())[0].values


def lonlat(ds):
    lat = ds["latitude"].values
    lon = ds["longitude"].values
    lon = np.where(lon > 180, lon - 360, lon)
    if lat.ndim == 1:
        lon, lat = np.meshgrid(lon, lat)
    return lon, lat


def crop_box(lon, lat, pad=2.0):
    W, E, S, N = MAP_EXTENT
    m = (lon >= W - pad) & (lon <= E + pad) & (lat >= S - pad) & (lat <= N + pad)
    if not m.any():
        raise RuntimeError("grid does not cover the Florida map extent")
    r = np.where(m.any(axis=1))[0]
    c = np.where(m.any(axis=0))[0]
    return (slice(r[0], r[-1] + 1), slice(c[0], c[-1] + 1))


# --------------------------------------------------------------------------------------------
# Field loaders
# --------------------------------------------------------------------------------------------
def load_base(mk, cyc, fxx):
    """MSLP (mb) + 10 m wind (m/s) on the cropped grid."""
    mslp_re = {"gfs": r":PRMSL:mean sea level", "ifs": r":msl:"}.get(mk, SFC_MSLP_RE)
    wind_re = r":10[uv]:" if mk == "ifs" else WIND10_RE
    ds_m = fetch(mk, cyc, fxx, mslp_re)
    lon, lat = lonlat(ds_m)
    sl = crop_box(lon, lat)
    mslp = pick(ds_m, "mslma", "prmsl", "mslet", "msl")[sl] / 100.0
    ds_w = fetch(mk, cyc, fxx, wind_re)
    return dict(lon=lon[sl], lat=lat[sl], sl=sl, mslp=mslp,
                u=pick(ds_w, "u10")[sl], v=pick(ds_w, "v10")[sl])


def load_cloud(mk, cyc, fxx, sl):
    """Total cloud cover in % on the cropped grid."""
    tcc = pick(fetch(mk, cyc, fxx, CLOUD_SEARCH[mk]), "tcc", "tcdc")[sl].astype("float32")
    if np.nanmax(tcc) <= 1.01:          # ECMWF can deliver 0-1 fraction
        tcc = tcc * 100.0
    return gaussian_filter(np.nan_to_num(tcc), sigma=MODELS[mk]["sigma"] * 0.5)


def apcp_total(mk, cyc, f, sl):
    """Run-total precip 0-f (kg m-2) from the '0-f hour acc' message."""
    if f <= 0:
        return 0.0
    return pick(fetch(mk, cyc, f, rf":APCP:surface:0-{f} hour acc"), "tp", "apcp", "unknown")[sl]


def apcp_window(mk, cyc, f, win, sl):
    """Precip (inches) over (f-win, f]. Tries 0-f totals first, then summed 1-h buckets."""
    try:
        a = apcp_total(mk, cyc, f, sl) - apcp_total(mk, cyc, f - win, sl)
        return np.clip(a, 0, None) / 25.4, "APCP 0-f diff"
    except Exception as e1:
        tot = 0.0
        try:
            for k in range(f - win + 1, f + 1):
                tot = tot + pick(fetch(mk, cyc, k, rf":APCP:surface:{k-1}-{k} hour acc"),
                                 "tp", "apcp", "unknown")[sl]
            return np.clip(tot, 0, None) / 25.4, "APCP 1-h sum"
        except Exception as e2:
            raise RuntimeError(f"APCP unavailable ({e1}) / ({e2})")


def load_fill(mk, fill, cyc, fxx, sl):
    """Return (array or None, tag text)."""
    if fill == "refl":
        return pick(fetch(mk, cyc, fxx, REFC_RE), "refc")[sl], "Comp. reflectivity"

    # precip
    if fxx <= 0:
        return None, "No precip at F000"
    if mk == "ifs":
        win = 3 if fxx <= 144 else 6
        win = min(win, fxx)
        tp1 = pick(fetch(mk, cyc, fxx, r":tp:"), "tp")[sl]
        tp0 = pick(fetch(mk, cyc, fxx - win, r":tp:"), "tp")[sl] if fxx - win > 0 else 0.0
        return np.clip(tp1 - tp0, 0, None) * 39.3701, f"{win}-hr precip"
    win = min(3, fxx)
    if mk == "gfs":
        try:
            arr, _ = apcp_window(mk, cyc, fxx, win, sl)
            return gaussian_filter(arr, sigma=0.7), f"{win}-hr precip"
        except Exception:
            prate = pick(fetch(mk, cyc, fxx, r":PRATE:surface"), "prate")[sl]
            return gaussian_filter(prate * 10800.0 / 25.4, sigma=0.7), "3-hr equiv (PRATE)"
    arr, _ = apcp_window(mk, cyc, fxx, win, sl)
    return arr, f"{win}-hr precip"


# --------------------------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------------------------
def cmap_norm(fill):
    f = FILLS[fill]
    cmap = mcolors.ListedColormap(f["cols"])
    return cmap, mcolors.BoundaryNorm(f["lvls"], cmap.N), f["lvls"]


def draw_stamp(out_png, out_thumb, mk, fill, cyc, fxx, vt, base, arr, tag, failed, cloud=None, cloud_note=""):
    cmap, norm, lvls = cmap_norm(fill)
    fig = plt.figure(figsize=(PANEL_W_IN, PANEL_H_IN), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1], projection=ccrs.PlateCarree())
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#F4ECD8", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#D6EAF5", zorder=0)
    pc = ccrs.PlateCarree()
    if base is not None:
        if cloud is not None:
            ax.contourf(base["lon"], base["lat"], cloud, levels=CLOUD_LVLS,
                        colors=CLOUD_RGBA, transform=pc, zorder=1.5)
        if arr is not None:
            ax.contourf(base["lon"], base["lat"], arr, levels=lvls, cmap=cmap, norm=norm, extend="max",
                        alpha=0.82 if fill == "refl" else 0.78, transform=pc, zorder=2)
        cs = ax.contour(base["lon"], base["lat"], gaussian_filter(base["mslp"], sigma=MODELS[mk]["sigma"]),
                        levels=MSLP_LVLS, colors="#111", linewidths=0.95, transform=pc, zorder=5)
        ax.clabel(cs, inline=True, fontsize=7, fmt="%d")
        s = MODELS[mk]["stride"]
        ax.barbs(base["lon"][::s, ::s], base["lat"][::s, ::s], base["u"][::s, ::s] * MS_TO_KT,
                 base["v"][::s, ::s] * MS_TO_KT, length=4.5, linewidth=0.55, color="#555",
                 transform=pc, zorder=3)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.85, edgecolor="#222", zorder=4)
    ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.55, edgecolor="#444", zorder=4)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.70, edgecolor="#222", zorder=4)

    lt = vt.replace(tzinfo=UTC).astimezone(LOCAL_TZ)
    ax.text(0.50, 0.93, f"{lt:%H%M} L", transform=ax.transAxes, ha="center", va="center", fontsize=14,
            fontweight="bold", color="white",
            bbox=dict(boxstyle="square,pad=0.35", facecolor="#333", edgecolor="none", alpha=0.92), zorder=10)
    ax.text(0.012, 0.018, f"F{fxx:03d} · {tag}{cloud_note}", transform=ax.transAxes, ha="left", va="bottom", fontsize=7,
            color="#222", bbox=dict(boxstyle="square,pad=0.25", facecolor="white", edgecolor="none", alpha=0.8),
            zorder=10)
    ax.text(0.988, 0.018, f"{MODELS[mk]['label']} {cyc:%HZ %d %b}", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=7, color="#222",
            bbox=dict(boxstyle="square,pad=0.25", facecolor="white", edgecolor="none", alpha=0.8), zorder=10)
    if failed:
        ax.text(0.5, 0.5, "NO DATA", transform=ax.transAxes, ha="center", va="center", fontsize=22,
                fontweight="bold", color="#B00020", alpha=0.85, zorder=11)
    ax.spines["geo"].set_linewidth(1.0)
    fig.savefig(out_png, dpi=DPI, facecolor="white")
    plt.close(fig)
    im = Image.open(out_png).convert("RGB")
    im.thumbnail((THUMB_W_PX, THUMB_W_PX))
    im.save(out_thumb, "JPEG", quality=82)


def _lum(hexcol):
    r, g, b = mcolors.to_rgb(hexcol)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def draw_legend(out_png, mk, fill, cyc, cloud=False):
    """Vertical legend strip: labelled colour boxes (model/cycle info lives on each stamp)."""
    f = FILLS[fill]
    h_px = int(round(PANEL_H_IN * DPI))
    fig = plt.figure(figsize=(LEGEND_W_PX / DPI, h_px / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, color="white"))
    head = 0.075
    foot = 0.07 if cloud else 0.0
    ax.text(0.5, 1 - head / 2, f["unit"], ha="center", va="center", fontsize=11, fontweight="bold", color="#111")
    cols, lvls = f["cols"], f["lvls"]
    n = len(cols)
    bh = (1 - head - foot) / n
    for i, col in enumerate(cols):                    # i=0 lowest -> bottom
        y = foot + i * bh
        ax.add_patch(plt.Rectangle((0.06, y + 0.004), 0.88, bh - 0.008, color=col))
        v = lvls[i]
        txt = f["fmt"].format(int(v)) if fill == "refl" else f["fmt"].format(v)
        if i == n - 1:
            txt += "+"
        ax.text(0.5, y + bh / 2, txt, ha="center", va="center", fontsize=10.5, fontweight="bold",
                color="#000" if _lum(col) > 0.45 else "#fff")
    if cloud:
        ax.add_patch(plt.Rectangle((0.06, 0.008), 0.88, foot - 0.012, color=CLOUD_RGBA[6]))
        ax.text(0.5, foot / 2, "gray =\ncloud cvr", ha="center", va="center", fontsize=6.5, color="#222",
                linespacing=0.95)
    fig.savefig(out_png, dpi=DPI, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------------------------
# Worker: one (model, fxx) -> every fill that needs it
# --------------------------------------------------------------------------------------------
def render_task(task):
    mk, cyc, fxx, vt, jobs = task           # jobs: [(fill, png, thumb)]; cloud variant = *_c.png/.jpg
    results = []
    base, base_err, cloud, cloud_err = None, None, None, None
    try:
        base = load_base(mk, cyc, fxx)
    except Exception as e:
        base_err = f"{mk} f{fxx:03d} base: {e}"
    if base is not None:
        try:
            cloud = load_cloud(mk, cyc, fxx, base["sl"])
        except Exception as e:
            cloud_err = f"{mk} f{fxx:03d} cloud: {e}"
            print(f"   [WARN] {cloud_err[:300]}", flush=True)
    for fill, png, thumb in jobs:
        arr, tag, err = None, "", base_err
        if base is not None:
            try:
                arr, tag = load_fill(mk, fill, cyc, fxx, base["sl"])
            except Exception as e:
                err = f"{mk} f{fxx:03d} {fill}: {e}"
                tag = "fill unavailable"
        try:
            draw_stamp(png, thumb, mk, fill, cyc, fxx, vt, base, arr, tag or "", failed=base is None)
            draw_stamp(png.replace(".png", "_c.png"), thumb.replace(".jpg", "_c.jpg"), mk, fill, cyc, fxx, vt,
                       base, arr, tag or "", failed=base is None, cloud=cloud,
                       cloud_note="" if cloud is not None or base is None else " · no cloud field")
        except Exception as e:
            err = (err or "") + f" | draw: {e}"
            traceback.print_exc(limit=1)
        ok = err is None
        print(f"   [{'ok' if ok else 'FAIL'}] {mk} {fill:4s} {cyc:%d/%HZ} f{fxx:03d}"
              + ("" if ok else f"  {err[:300]}"), flush=True)
        results.append((png, ok, err, cloud is not None, cloud_err))
    return results


# --------------------------------------------------------------------------------------------
# Static products
# --------------------------------------------------------------------------------------------
def download_png(url, out_path):
    try:
        r = requests.get(url, timeout=25)
        r.raise_for_status()
        im = Image.open(io.BytesIO(r.content)).convert("RGBA")
        im.save(out_path, "PNG")
        return round(im.size[0] / im.size[1], 4)
    except Exception as e:
        log(f"[WARN] Failed {url}: {e}")
        return None


def prewarm_natural_earth():
    for feat in (cfeature.LAND, cfeature.OCEAN, cfeature.COASTLINE, cfeature.STATES, cfeature.BORDERS):
        try:
            list(feat.with_scale("50m").geometries())
        except Exception as e:
            log(f"[WARN] Natural Earth prewarm: {e}")


# --------------------------------------------------------------------------------------------
# Probe mode
# --------------------------------------------------------------------------------------------
def probe(last_valid):
    searches = {
        "hrrr": [REFC_RE, SFC_MSLP_RE, WIND10_RE, r":APCP:surface", CLOUD_SEARCH["hrrr"]],
        "rrfs": [REFC_RE, SFC_MSLP_RE, WIND10_RE, r":APCP:surface", CLOUD_SEARCH["rrfs"]],
        "gfs": [r":APCP:surface", r":PRATE:surface", r":PRMSL:mean sea level", WIND10_RE, CLOUD_SEARCH["gfs"]],
        "ifs": [r":tp:", r":msl:", r":10[uv]:", CLOUD_SEARCH["ifs"]],
    }
    for mk in MODELS:
        log(f"\n===== {mk.upper()} =====")
        lv = last_valid["hires"] if mk in ("hrrr", "rrfs") else last_valid["global"]
        cyc = resolve_cycle(mk, lv)
        if cyc is None:
            log("   no usable cycle found"); continue
        fxx = 12
        for product in MODELS[mk]["products"]:
            try:
                H = Herbie(cyc, **herbie_kwargs(mk, product, fxx))
                log(f"   {product} f{fxx:03d}: {H.grib}")
                for s in searches[mk]:
                    try:
                        inv = H.inventory(s)
                        log(f"     {s!r:42s} -> {len(inv)} msg  {inv['search_this'].tolist()[:6]}")
                    except Exception as e:
                        log(f"     {s!r:42s} -> ERROR {e}")
            except Exception as e:
                log(f"   {product}: ERROR {e}")


# --------------------------------------------------------------------------------------------
def main():
    for d in (ASSETS_DIR, STAMP_DIR, THUMB_DIR):
        os.makedirs(d, exist_ok=True)
    now_local = datetime.datetime.now(LOCAL_TZ)
    start_d = now_local.date()
    days = [start_d + datetime.timedelta(days=i) for i in range(NUM_DAYS)]
    last_valid = {
        "global": naive_utc(local_dt(days[-1], 22)),
        "hires": naive_utc(local_dt(days[HIRES_DAYS - 1], 22)),
    }

    if "--probe" in sys.argv:
        probe(last_valid)
        return

    log("Resolving cycles ...")
    cycles = {mk: resolve_cycle(mk, last_valid["hires" if mk in ("hrrr", "rrfs") else "global"])
              for mk in ("gfs", "ifs", "hrrr", "rrfs")}
    for k, v in cycles.items():
        log(f"  {k:4s}: {v}")

    prewarm_natural_earth()

    # ---- plan: which (model, fill, day) stamps are needed --------------------------------
    needed = {}            # (mk, fill) -> set of day indices
    for pk, p in PRODUCTS.items():
        for i in range(NUM_DAYS):
            if p["hires"] and i >= HIRES_DAYS:
                needed.setdefault(("gfs", "qpf"), set()).add(i)
            else:
                needed.setdefault((p["model"], p["fill"]), set()).add(i)

    stamp_index = {}       # (mk, fill, day_i) -> list of stamp dicts
    tasks = {}             # (mk, fxx) -> [cyc, vt, jobs]
    for (mk, fill), day_set in needed.items():
        cyc = cycles[mk]
        for i in sorted(day_set):
            lst = []
            if cyc is not None:
                for fxx, vt in day_stamps(mk, cyc, days[i]):
                    name = f"{mk}_{fill}_{vt:%Y%m%d%H}_f{fxx:03d}"
                    png = os.path.join(STAMP_DIR, name + ".png")
                    thumb = os.path.join(THUMB_DIR, name + ".jpg")
                    lt = vt.replace(tzinfo=UTC).astimezone(LOCAL_TZ)
                    lst.append(dict(iso=vt.strftime("%Y-%m-%dT%H:%MZ"), fxx=fxx, png=png,
                                    label=f"{lt:%H%M} L", day=f"{lt:%a}",
                                    src=os.path.relpath(png, SITE_DIR), thumb=os.path.relpath(thumb, SITE_DIR)))
                    t = tasks.setdefault((mk, fxx), [cyc, vt, []])
                    if not any(j[1] == png for j in t[2]):
                        t[2].append((fill, png, thumb))
            stamp_index[(mk, fill, i)] = lst

    task_list = [(mk, v[0], fxx, v[1], v[2]) for (mk, fxx), v in sorted(tasks.items())]
    n_stamps = sum(len(t[4]) for t in task_list)
    log(f"Rendering {n_stamps} stamps from {len(task_list)} model files with {WORKERS} workers ...")
    t0 = time.time()
    ok_map = {}
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for res in ex.map(render_task, task_list, chunksize=1):
            for png, ok, err, cld_ok, cld_err in res:
                ok_map[png] = (ok, err, cld_ok, cld_err)
    log(f"Rendered in {time.time() - t0:.0f} s")

    # ---- legends -------------------------------------------------------------------------
    legends = {}
    for (mk, fill) in needed:
        for c in (False, True):
            p = os.path.join(ASSETS_DIR, f"legend_{mk}_{fill}{'_c' if c else ''}.png")
            draw_legend(p, mk, fill, cycles[mk], cloud=c)
            legends[(mk, fill, c)] = os.path.relpath(p, SITE_DIR)

    # ---- static products -----------------------------------------------------------------
    nhc_asp = download_png("https://www.nhc.noaa.gov/xgtwo/two_atl_7d0.png", os.path.join(ASSETS_DIR, "nhc.png"))
    cpc_t_asp = download_png("https://www.cpc.ncep.noaa.gov/products/predictions/814day/814temp.new.gif",
                             os.path.join(ASSETS_DIR, "cpc_t.png"))
    cpc_p_asp = download_png("https://www.cpc.ncep.noaa.gov/products/predictions/814day/814prcp.new.gif",
                             os.path.join(ASSETS_DIR, "cpc_p.png"))

    # ---- status + manifest ---------------------------------------------------------------
    status = {}
    products_out = {}
    for pk, p in PRODUCTS.items():
        st = dict(cycle=None, ok=0, fail=0, cloud_fail=0, errors=[])
        cyc = cycles[p["model"]]
        st["cycle"] = cyc.strftime("%d %b %Y %HZ") if cyc else None
        day_entries = []
        for i in range(NUM_DAYS):
            mk, fill = (("gfs", "qpf") if (p["hires"] and i >= HIRES_DAYS) else (p["model"], p["fill"]))
            stamps = []
            for s in stamp_index.get((mk, fill, i), []):
                ok, err, cld_ok, cld_err = ok_map.get(s["png"], (False, "not rendered", False, None))
                stamps.append({k: v for k, v in s.items() if k != "png"} | dict(
                    ok=ok, cloud_ok=cld_ok,
                    src_c=s["src"].replace(".png", "_c.png"), thumb_c=s["thumb"].replace(".jpg", "_c.jpg")))
                if mk == p["model"]:
                    st["ok" if ok else "fail"] += 1
                    if ok and not cld_ok:
                        st["cloud_fail"] += 1
                    for e in (err, cld_err):
                        if e and len(st["errors"]) < 6:
                            st["errors"].append(e[:300])
            day_entries.append(dict(model=MODELS[mk]["label"], fill=fill, legend=legends[(mk, fill, False)],
                                    legend_c=legends[(mk, fill, True)],
                                    stamps=stamps, default=default_pair(
                                        [(s["fxx"], datetime.datetime.strptime(s["iso"], "%Y-%m-%dT%H:%MZ"))
                                         for s in stamps])))
        products_out[pk] = dict(label=p["label"], days=day_entries)
        status[pk] = st

    main_cycle = cycles["gfs"] or cycles["ifs"]
    manifest = {
        "version": 2,
        "updated_local": now_local.strftime("%-m/%-d/%Y %-I:%M:%S %p"),
        "cycle": main_cycle.strftime("%d %b %Y %HZ") if main_cycle else "n/a",
        "status": status,
        "days_short": [d.strftime("%-d %b") for d in days],
        "days_title": [d.strftime("Planning Forecast: %a, %-d %b %y") for d in days],
        "cpc_range": f"{(start_d + datetime.timedelta(days=8)).strftime('%-d %b')} – "
                     f"{(start_d + datetime.timedelta(days=14)).strftime('%-d %b')}",
        "nhc": {"src": "assets/nhc.png", "aspect": nhc_asp} if nhc_asp else None,
        "cpc_t": {"src": "assets/cpc_t.png", "aspect": cpc_t_asp} if cpc_t_asp else None,
        "cpc_p": {"src": "assets/cpc_p.png", "aspect": cpc_p_asp} if cpc_p_asp else None,
        "models": products_out,
    }
    with open(os.path.join(SITE_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)

    log("\nSummary:")
    for k, s in status.items():
        log(f"  {k:9s} cycle={s['cycle']} ok={s['ok']} fail={s['fail']} cloud_missing={s['cloud_fail']}")
        for e in s["errors"]:
            log(f"       {e}")
    log("[DONE] manifest.json written")


if __name__ == "__main__":
    main()
