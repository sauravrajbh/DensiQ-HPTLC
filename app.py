import streamlit as st, cv2, numpy as np, pandas as pd, matplotlib.pyplot as plt
from io import BytesIO
from densiq import (detect_spots, analyze, calibrate, auto_calibrate, Calibration,
                    save_preset, load_preset, assign_compounds, reference_check, COMPOUNDS)

st.set_page_config(page_title="DensiQ", layout="wide")
st.title("DensiQ: HPTLC densitometry")

st.set_page_config(page_title="DensiQ", layout="wide")
st.title("DensiQ: HPTLC densitometry")

st.set_page_config(page_title="DensiQ", layout="wide")
st.title("DensiQ: HPTLC densitometry")

st.set_page_config(page_title="DensiQ", layout="wide")
st.title("DensiQ: HPTLC densitometry")

st.set_page_config(page_title="DensiQ", layout="wide")
st.title("DensiQ: HPTLC densitometry")

up = st.file_uploader("Upload HPTLC plate photo", type=["png", "jpg", "jpeg"])
if up is None:
    st.info("Upload a plate image to begin.")
    st.stop()

gray = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
h, w = gray.shape

sb = st.sidebar
sb.header("Plate settings")

# ---- Rf calibration: auto -> preset -> manual, sliders always available ----
mode = sb.radio("Rf calibration", ["Auto (ruler, then plate edges)", "Saved preset", "Manual"])
cal = None
if mode.startswith("Auto"):
    cal = auto_calibrate(gray)
elif mode == "Saved preset":
    cal = load_preset()
if cal is None:
    if mode != "Manual":
        sb.warning("Auto/preset calibration failed - using manual defaults.")
    cal = Calibration(h * 0.90, h * 0.15, "manual")
sb.caption(f"Method: **{cal.method}**  {cal.note}")

# keys change when the calibration changes, so sliders reset to the new values
k = f"{up.name}_{mode}_{int(cal.y_origin)}_{int(cal.y_front)}"
y_front = sb.slider("Solvent front (y px)", 0, h - 1, int(np.clip(cal.y_front, 0, h - 1)), key="f" + k)
y_origin = sb.slider("Origin (y px)", 0, h - 1, int(np.clip(cal.y_origin, 0, h - 1)), key="o" + k)
if sb.button("Save these settings as preset"):
    save_preset(Calibration(float(y_origin), float(y_front), "preset"))
    sb.success("Saved to preset.json")

x_rng = sb.slider("Plate x-range (px)", 0, w - 1, (int(w * 0.05), int(w * 0.95)))
thr = sb.slider("Detection threshold (%)", 10, 95, 50)
min_area = sb.slider("Min spot area (px2)", 10, 500, 60)

if y_front >= y_origin:
    st.error("Solvent front must be above the origin (smaller y)."); st.stop()

spots = detect_spots(gray, y_front, y_origin, x_rng[0], x_rng[1], thr, min_area)
if spots.empty:
    st.warning("No spots detected. Lower the threshold or adjust the settings.")
    st.stop()
spots, profiles, results = analyze(gray, spots, y_front, y_origin)
results = assign_compounds(results)

# ---- reference check (quercetin 0.71 +/- 0.03) ----
ok, msg = reference_check(results)
(st.success if ok else st.warning)(msg)

c1, c2 = st.columns(2)
fig, ax = plt.subplots(figsize=(6, 5))
ax.imshow(gray, cmap="gray")
for _, r in spots.iterrows():
    ax.add_patch(plt.Rectangle((r.x1, r.y1), r.x2 - r.x1, r.y2 - r.y1, fill=False, ec="yellow", lw=1.5))
    ax.text(r.cx, r.y1 - 4, f"L{int(r.lane)}", color="cyan", ha="center")
ax.axhline(y_origin, c="lime", ls="--"); ax.axhline(y_front, c="red", ls="--"); ax.axis("off")
c1.subheader("Detected spots and lanes"); c1.pyplot(fig)

rf = (y_origin - (np.arange(int(y_origin) - int(y_front)) + int(y_front))) / (y_origin - y_front)
fig2, ax2 = plt.subplots(figsize=(6, 5))
for lane, p in profiles.items():
    ax2.plot(rf[:len(p)], p, label=f"L{lane}")
for name, (c, t) in COMPOUNDS.items():
    ax2.axvspan(c - t, c + t, alpha=0.12)
    ax2.text(c, ax2.get_ylim()[1] * 0.97, name, rotation=90, va="top", fontsize=8)
ax2.set_xlabel("Rf"); ax2.set_ylabel("Intensity"); ax2.legend()
c2.subheader("Densitograms"); c2.pyplot(fig2)

st.subheader("Peak areas and Rf")
st.dataframe(results, use_container_width=True)

st.subheader("Calibration: enter standard concentrations")
lanes = sorted(results.lane.unique())
ed = st.data_editor(pd.DataFrame({"lane": lanes, "standard_conc": [np.nan] * len(lanes)}),
                    disabled=["lane"], hide_index=True)
standards = {int(r.lane): float(r.standard_conc) for r in ed.itertuples() if pd.notna(r.standard_conc)}
main, cal_fit = calibrate(results, standards)
if cal_fit:
    fit, std = cal_fit
    fig3, ax3 = plt.subplots(figsize=(5, 4))
    ax3.scatter(std.conc, std.area)
    xx = np.linspace(std.conc.min(), std.conc.max(), 50)
    ax3.plot(xx, fit.slope * xx + fit.intercept)
    ax3.set_xlabel("Concentration"); ax3.set_ylabel("Peak area")
    ax3.set_title(f"y = {fit.slope:.2f}x + {fit.intercept:.2f}, R2 = {fit.rvalue**2:.4f}")
    st.pyplot(fig3)
else:
    st.info("Enter at least 2 standard concentrations to get a calibration curve.")
st.dataframe(main, use_container_width=True)

buf = BytesIO()
with pd.ExcelWriter(buf, engine="openpyxl") as xw:
    results.to_excel(xw, sheet_name="Peaks", index=False)
    main.to_excel(xw, sheet_name="Summary", index=False)
d1, d2 = st.columns(2)
d1.download_button("Download CSV", main.to_csv(index=False), "DensiQ_results.csv")
d2.download_button("Download Excel", buf.getvalue(), "DensiQ_results.xlsx")

d1, d2 = st.columns(2)
d1.download_button("Download CSV", main.to_csv(index=False), "DensiQ_results.csv")
d2.download_button("Download Excel", buf.getvalue(), "DensiQ_results.xlsx")
