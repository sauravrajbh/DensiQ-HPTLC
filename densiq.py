import cv2, numpy as np, pandas as pd
from sklearn.cluster import DBSCAN
from scipy.signal import find_peaks, savgol_filter, peak_widths
from scipy.integrate import trapezoid
from scipy.stats import linregress
import json
from dataclasses import dataclass, asdict
from scipy.signal import find_peaks as _fp
from scipy.ndimage import uniform_filter1d

def detect_spots(gray, y0, y1, x0, x1, thr=50, min_area=60):
    roi = cv2.GaussianBlur(gray[y0:y1, x0:x1], (5, 5), 0).astype(float)
    t = roi.min() + thr / 100 * (roi.max() - roi.min())
    mask = (roi > t).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rows = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw * bh >= min_area:
            rows.append(dict(x1=x + x0, x2=x + bw + x0, y1=y + y0, y2=y + bh + y0))
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    d["cx"] = (d.x1 + d.x2) / 2
    d["cy"] = (d.y1 + d.y2) / 2
    return d.sort_values("cx").reset_index(drop=True)

def analyze(gray, spots, y_front, y_origin):
    spots = spots.copy()
    eps = max((spots.x2 - spots.x1).median() * 0.5, 1)
    spots["lane"] = DBSCAN(eps=eps, min_samples=1).fit_predict(spots[["cx"]]) + 1
    profiles, res = {}, []
    for lane, g in spots.groupby("lane"):
        wd = g.x2.max() - g.x1.min()
        xl = int(g.x1.min() + 0.2 * wd)
        xr = max(int(g.x2.max() - 0.2 * wd), xl + 1)
        prof = gray[int(y_front):int(y_origin), xl:xr].astype(float).mean(axis=1)
        if len(prof) > 11:
            prof = savgol_filter(prof, 11, 3)
        prof = np.clip(prof - np.percentile(prof, 10), 0, None)
        profiles[lane] = prof
        if prof.max() <= 0:
            continue
        pk, _ = find_peaks(prof, prominence=max(5, 0.15 * prof.max()))
        if len(pk) == 0:
            continue
        _, _, left, right = peak_widths(prof, pk, rel_height=0.9)
        for p, l, r in zip(pk, left, right):
            area = trapezoid(prof[int(l):int(np.ceil(r)) + 1])
            res.append(dict(lane=int(lane), peak_y=int(p + y_front),
                            Rf=round((y_origin - (p + y_front)) / (y_origin - y_front), 3),
                            height=round(float(prof[p]), 1), area=round(float(area), 1)))
    cols = ["lane", "peak_y", "Rf", "height", "area"]
    return spots, profiles, pd.DataFrame(res, columns=cols)

def calibrate(results, standards):
    if results.empty:
        return results, None
    main = (results.sort_values("area", ascending=False)
            .drop_duplicates("lane").sort_values("lane").reset_index(drop=True))
    std = main[main.lane.isin(list(standards))].copy()
    std["conc"] = std.lane.map(standards).astype(float)
    if len(std) < 2:
        return main, None
    fit = linregress(std.conc, std.area)
    main["conc_calc"] = ((main.area - fit.intercept) / fit.slope).round(2)
    return main, (fit, std)


# =====================================================================
# Automatic Rf calibration (added). Your original functions are unchanged.
# =====================================================================
# Plate geometry from the report (mm)
PLATE_MM, ORIGIN_MM, FRONT_MM = 100.0, 8.0, 70.0

# Rf windows (centre, tolerance). Quercetin is from the report;
# ellagic acid and piperine are PLACEHOLDERS - set them from your method.
COMPOUNDS = {
    "quercetin":    (0.71, 0.03),
    "ellagic acid": (0.45, 0.05),
    "piperine":     (0.85, 0.05),
}
REFERENCE = "quercetin"


@dataclass
class Calibration:
    y_origin: float
    y_front: float
    method: str
    note: str = ""


def calibrate_ruler(gray, strip_frac=0.12):
    """Find 9 (0.1-0.9) or 11 (0.0-1.0) evenly spaced ticks in a side margin."""
    h, w = gray.shape
    best = None
    for name, sl in (("left", slice(0, int(w * strip_frac))),
                     ("right", slice(w - int(w * strip_frac), w))):
        # ticks may be dark on light or light on dark: try both polarities
        for sign in (1, -1):
            prof = sign * (gray[:, sl].astype(float).mean(axis=1))
            prof = uniform_filter1d(prof, 3)
            prof = prof - uniform_filter1d(prof, max(15, h // 15))
            pk, _ = _fp(prof, prominence=max(3.0, prof.std() * 0.8),
                        distance=max(5, h // 40))
            if len(pk) in (9, 11):
                d = np.diff(pk)
                cv = d.std() / d.mean()
                if cv < 0.12 and (best is None or cv < best[0]):
                    best = (cv, pk, name)
    if best is None:
        return None
    _, p, name = best
    step = np.mean(np.diff(p))
    if len(p) == 11:
        y_or, y_fr = p[-1], p[0]
    else:
        y_or, y_fr = p[-1] + step, p[0] - step
    return Calibration(float(y_or), float(y_fr), "ruler",
                       f"{len(p)} ticks found in {name} margin")


def calibrate_plate(gray):
    """Plate edges -> mm scale (assumes the plate fills the photo height)."""
    rows = uniform_filter1d(gray.astype(float).mean(axis=1), 5)
    thr = (rows.min() + rows.max()) / 2
    mask = rows > thr if rows[len(rows) // 2] > thr else rows < thr
    idx = np.where(mask)[0]
    if len(idx) < len(rows) * 0.3:
        return None
    top, bottom = idx[0], idx[-1]
    ppm = (bottom - top) / PLATE_MM
    return Calibration(float(bottom - ORIGIN_MM * ppm),
                       float(bottom - FRONT_MM * ppm), "plate",
                       f"plate rows {top}-{bottom}, {ppm:.2f} px/mm")


def auto_calibrate(gray):
    return calibrate_ruler(gray) or calibrate_plate(gray)


def save_preset(cal, path="preset.json"):
    json.dump(asdict(cal), open(path, "w"))


def load_preset(path="preset.json"):
    try:
        d = json.load(open(path)); d["method"] = "preset"
        return Calibration(**d)
    except Exception:
        return None


def assign_compounds(results):
    """Add a 'compound' column by Rf window."""
    results = results.copy()
    def name(rf):
        for n, (c, t) in COMPOUNDS.items():
            if abs(rf - c) <= t:
                return n
        return "unassigned"
    results["compound"] = results.Rf.map(name)
    return results


def reference_check(results):
    """Warn if no peak sits in the quercetin window (report reference)."""
    c, t = COMPOUNDS[REFERENCE]
    if results.empty:
        return False, "WARNING: no peaks found, cannot verify calibration."
    hit = results[(results.Rf - c).abs() <= t]
    if len(hit):
        return True, f"OK: {REFERENCE} found at Rf {hit.Rf.iloc[0]:.2f} (expected {c} +/- {t})"
    near = results.iloc[(results.Rf - c).abs().argsort().iloc[0]]
    return False, (f"WARNING: no peak at {REFERENCE} Rf {c} +/- {t}. "
                   f"Nearest is {near.Rf:.2f} - check origin/front calibration.")

        return main, None
    fit = linregress(std.conc, std.area)
    main["conc_calc"] = ((main.area - fit.intercept) / fit.slope).round(2)
    return main, (fit, std)
