import cv2, numpy as np, pandas as pd
from sklearn.cluster import DBSCAN
from scipy.signal import find_peaks, savgol_filter, peak_widths
from scipy.integrate import trapezoid
from scipy.ndimage import grey_opening
from scipy.stats import linregress

SPOT_COLS = ["x1", "x2", "y1", "y2", "cx", "cy"]

def detect_spots(gray, y0, y1, x0, x1, thr=50, min_area=60):
    # Ensure uint8 for OpenCV
    roi = gray[y0:y1, x0:x1].astype(np.uint8)

    # 1. Calculate local block size (must be odd).
    # It looks at a neighborhood roughly the width of 1/4 of a lane.
    lane_w = (x1 - x0) / 7 if (x1 - x0) > 0 else 50
    block_size = max(15, int(lane_w * 1.5) | 1) # | 1 forces it to be odd

    # 2. ADAPTIVE THRESHOLDING
    # This looks at local pixel neighborhoods. It is perfectly designed 
    # for uneven backgrounds, shadows, and blurry diffuse bands.
    # 'thr' slider is used as the constant 'C' (subtracted from mean).
    # Higher thr = stricter detection (less spots).
    mask = cv2.adaptiveThreshold(
        roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, block_size, max(2, int(thr/2))
    )

    # 3. Cleanup
    # Open removes tiny dust specks. Close merges broken bands together.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rows = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        # Filter out tiny specks and massive edge artifacts
        if min_area <= bw * bh <= (roi.shape[0] * roi.shape[1] * 0.5): 
            pad = 2
            rows.append(dict(
                x1=max(0, x + x0 - pad), x2=min(gray.shape[1], x + bw + x0 + pad),
                y1=max(0, y + y0 - pad), y2=min(gray.shape[0], y + bh + y0 + pad)
            ))

    d = pd.DataFrame(rows)
    if d.empty:
        return pd.DataFrame(columns=SPOT_COLS)
    d["cx"] = (d.x1 + d.x2) / 2
    d["cy"] = (d.y1 + d.y2) / 2
    return d.sort_values("cx").reset_index(drop=True)
def detect_solvent_front(gray):
    """Auto-detects the solvent front / pencil line in the top 40% of the image."""
    h, w = gray.shape
    roi = gray[:int(h*0.40), :]
    
    # Use Canny edge detection to find the pencil line
    edges = cv2.Canny(roi, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, minLineLength=w//4, maxLineGap=20)
    
    if lines is not None:
        y_vals = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            # Look for nearly horizontal lines
            if abs(y2 - y1) < 10: 
                y_vals.append(y1)
        if y_vals:
            # Return the median of detected horizontal lines
            return int(np.median(y_vals))
            
    return int(h * 0.15) # Fallback to default

def analyze(gray, spots, y_front, y_origin, x0=0, x1=1, n_lanes=0):
    spots = spots.copy()
    lanes = []
    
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
        eps = max((spots.x2 - spots.x1).median() * 0.5, 1) if len(spots) else 5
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
            
        # 3. Morphological Baseline Flattening (Better than percentile)
        # grey_opening acts as a rolling minimum, perfectly flattening wavy baselines.
        baseline = grey_opening(prof, size=31)
        prof = np.clip(prof - baseline, 0, None)
        
        profiles[lane] = prof
        
        if prof.max() <= 0:
            continue
            
        # 4. Sensitive Peak Finding
        # Lowered prominence to 4% to catch faint peaks. Added distance to prevent noise splitting.
        prom = max(1.5, 0.04 * prof.max())
        pk, _ = find_peaks(prof, prominence=prom, distance=10)
        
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
