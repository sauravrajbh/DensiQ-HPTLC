import cv2, numpy as np, pandas as pd
from sklearn.cluster import DBSCAN
from scipy.signal import find_peaks, savgol_filter, peak_widths
from scipy.integrate import trapezoid
from scipy.stats import linregress
from scipy.ndimage import grey_opening

SPOT_COLS = ["x1", "x2", "y1", "y2", "cx", "cy", "lane"]

def detect_spots(gray, y0, y1, x0, x1, thr=50, min_area=60):
    roi = gray[y0:y1, x0:x1].astype(np.uint8)
    
    # 1. CLAHE (Contrast Enhancement to make faint spots visible)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    eq = clahe.apply(roi)
    
    # 2. Background Subtraction
    bg = cv2.GaussianBlur(eq, (0, 0), sigmaX=25, sigmaY=25)
    diff = cv2.subtract(eq, bg) 
    
    # 3. Threshold
    _, mask = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)
    
    # 4. Cleanup & Merge broken bands
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 15), np.uint8))
    
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    rows = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw * bh >= min_area:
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
    h, w = gray.shape
    roi = gray[:int(h*0.40), :]
    edges = cv2.Canny(roi, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, minLineLength=w//4, maxLineGap=20)
    if lines is not None:
        y_vals = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if abs(y2 - y1) < 10: 
                y_vals.append(y1)
        if y_vals:
            return int(np.median(y_vals))
    return int(h * 0.15)

def analyze(gray, spots, y_front, y_origin, x0=0, x1=1, n_lanes=0, thr=50):
    spots = spots.copy()
    lanes = []
    
    if n_lanes and n_lanes > 0:
        edges = np.linspace(x0, x1, n_lanes + 1)
        for i in range(n_lanes):
            wd = edges[i + 1] - edges[i]
            lanes.append((i + 1, int(edges[i] + 0.2 * wd), int(edges[i + 1] - 0.2 * wd)))
    else:
        eps = max((spots.x2 - spots.x1).median() * 0.5, 1) if len(spots) else 5
        spots["lane"] = DBSCAN(eps=eps, min_samples=1).fit_predict(spots[["cx"]]) + 1
        for lane, g in spots.groupby("lane"):
            wd = g.x2.max() - g.x1.min()
            xl = int(g.x1.min() + 0.2 * wd)
            xr = max(int(g.x2.max() - 0.2 * wd), xl + 1)
            lanes.append((lane, xl, xr))

    profiles, res = {}, []
    new_spots = [] # We will draw boxes based on the 1D peaks!
    
    for lane, xl, xr in lanes:
        xr = max(xr, xl + 1)
        prof = gray[int(y_front):int(y_origin), xl:xr].astype(float).mean(axis=1)
        
        if len(prof) > 11:
            prof = savgol_filter(prof, 11, 3)
            
        baseline = grey_opening(prof, size=max(31, len(prof) // 8))
        prof = np.clip(prof - baseline, 0, None)
        profiles[lane] = prof
        
        if prof.max() <= 0:
            continue
            
        # Threshold slider directly controls peak prominence
        prom = max(1.5, (thr / 100.0) * prof.max())
        pk, _ = find_peaks(prof, prominence=prom, distance=10)
        
        if len(pk) == 0:
            continue
            
        _, _, left, right = peak_widths(prof, pk, rel_height=0.9)
        for p, l, r in zip(pk, left, right):
            area = trapezoid(prof[int(l):int(np.ceil(r)) + 1])
            res.append(dict(lane=int(lane), peak_y=int(p + y_front),
                            Rf=round((y_origin - (p + y_front)) / (y_origin - y_front), 3),
                            height=round(float(prof[p]), 1), area=round(float(area), 1)))
            
            # Draw a synthetic box exactly at the peak
            new_spots.append(dict(
                x1=xl, x2=xr, 
                y1=max(0, int(p + y_front) - 6), 
                y2=min(gray.shape[0], int(p + y_front) + 6),
                lane=int(lane)
            ))
            
    # If using manual lanes, override the detected spots with the synthetic ones
    if n_lanes and n_lanes > 0:
        if new_spots:
            spots = pd.DataFrame(new_spots)
            spots["cx"] = (spots.x1 + spots.x2) / 2
            spots["cy"] = (spots.y1 + spots.y2) / 2
        else:
            spots = pd.DataFrame(columns=SPOT_COLS)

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

