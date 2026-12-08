import cv2, numpy as np, pandas as pd
from sklearn.cluster import DBSCAN
from scipy.signal import find_peaks, savgol_filter, peak_widths
from scipy.integrate import trapezoid
from scipy.stats import linregress

SPOT_COLS = ["x1", "x2", "y1", "y2", "cx", "cy"]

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
        return pd.DataFrame(columns=SPOT_COLS)
    d["cx"] = (d.x1 + d.x2) / 2
    d["cy"] = (d.y1 + d.y2) / 2
    return d.sort_values("cx").reset_index(drop=True)

def analyze(gray, spots, y_front, y_origin, x0=0, x1=1, n_lanes=0):
    spots = spots.copy()
    lanes = []  # (lane number, xl, xr)
    if n_lanes and n_lanes > 0:
        edges = np.linspace(x0, x1, n_lanes + 1)
        for i in range(n_lanes):
            wd = edges[i + 1] - edges[i]
            lanes.append((i + 1, int(edges[i] + 0.2 * wd), int(edges[i + 1] - 0.2 * wd)))
        if len(spots):
            spots["lane"] = np.clip(((spots.cx - x0) / (x1 - x0) * n_lanes).astype(int),
                                    0, n_lanes - 1) + 1
        else:
            spots["lane"] = []
    else:
        eps = max((spots.x2 - spots.x1).median() * 0.5, 1)
        spots["lane"] = DBSCAN(eps=eps, min_samples=1).fit_predict(spots[["cx"]]) + 1
        for lane, g in spots.groupby("lane"):
            wd = g.x2.max() - g.x1.min()
            xl = int(g.x1.min() + 0.2 * wd)
            xr = max(int(g.x2.max() - 0.2 * wd), xl + 1)
            lanes.append((lane, xl, xr))

    profiles, res = {}, []
    for lane, xl, xr in lanes:
        xr = max(xr, xl + 1)
        prof = gray[int(y_front):int(y_origin), xl:xr].astype(float).mean(axis=1)
        if len(prof) > 11:
            prof = savgol_filter(prof, 11, 3)
        prof = np.clip(prof - np.percentile(prof, 10), 0, None)
        profiles[lane] = prof
        if prof.max() <= 0:
            continue
        pk, _ = find_peaks(prof, prominence=max(2, 0.15 * prof.max()))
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
        return True, f"OK: {REFERENCE} found at Rf {hit.Rf.iloc[0]:.2f} (expected {c} +/- {t})"
    near = results.iloc[(results.Rf - c).abs().argsort().iloc[0]]
    return False, (f"WARNING: no peak at {REFERENCE} Rf {c} +/- {t}. "
                   f"Nearest is {near.Rf:.2f} - check origin/front calibration.")
