import streamlit as st, cv2, numpy as np, pandas as pd, matplotlib.pyplot as plt
from io import BytesIO
from densiq import detect_spots, analyze, calibrate

# --- MOVED FUNCTION HERE TO PREVENT IMPORT ERROR ---
def detect_solvent_front(gray):
    """Auto-detects the solvent front / pencil line in the top 40% of the image."""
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
# ---------------------------------------------------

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

if 'y_front' not in st.session_state:
    st.session_state.y_front = int(h * 0.15)

if sb.button("🎯 Auto-Detect Solvent Front"):
    st.session_state.y_front = detect_solvent_front(gray)

y_front = sb.slider("Solvent front (y px)", 0, h - 1, st.session_state.y_front)
y_origin = sb.slider("Origin (y px)", 0, h - 1, int(h * 0.90))
x_rng = sb.slider("Plate x-range (px)", 0, w - 1, (int(w * 0.05), int(w * 0.95)))

thr = sb.slider("Spot contrast threshold", 5, 100, 20, help="Lower = detect fainter spots")
min_area = sb.slider("Min spot area (px2)", 5, 200, 15)
n_lanes = sb.number_input("Number of lanes", 0, 30, 7)
dark = sb.checkbox("Dark bands on light plate", value=True)

ana = 255 - gray if dark else gray

spots = detect_spots(ana, y_front, y_origin, x_rng[0], x_rng[1], thr, min_area)
if spots.empty and n_lanes == 0:
    st.warning("No spots detected. Lower the contrast threshold or adjust the settings.")
    st.stop()
    
spots, profiles, results = analyze(ana, spots, y_front, y_origin,
                                   x_rng[0], x_rng[1], int(n_lanes))

c1, c2 = st.columns(2)
fig, ax = plt.subplots(figsize=(6, 5))
ax.imshow(gray, cmap="gray")

for _, r in spots.iterrows():
    ax.add_patch(plt.Rectangle((r.x1, r.y1), r.x2 - r.x1, r.y2 - r.y1, fill=False, ec="yellow", lw=1.5))
    ax.text(r.cx, r.y1 - 4, f"L{int(r.lane)}", color="cyan", ha="center")
    
if n_lanes > 0:
    for xe in np.linspace(x_rng[0], x_rng[1], int(n_lanes) + 1):
        ax.axvline(xe, c="orange", lw=0.5, ls=":")
        
ax.axhline(y_origin, c="lime", ls="--"); ax.axhline(y_front, c="red", ls="--"); ax.axis("off")
c1.subheader("Detected spots and lanes"); c1.pyplot(fig)

rf = (y_origin - (np.arange(y_origin - y_front) + y_front)) / (y_origin - y_front)
fig2, ax2 = plt.subplots(figsize=(6, 5))
for lane, p in profiles.items():
    ax2.plot(rf, p, label=f"L{lane}")
ax2.set_xlabel("Rf"); ax2.set_ylabel("Intensity"); ax2.legend()
c2.subheader("Densitograms"); c2.pyplot(fig2)

st.subheader("Peak areas and Rf")
st.dataframe(results, use_container_width=True)

st.subheader("Calibration: enter standard concentrations")
lanes = sorted(profiles.keys())
ed = st.data_editor(pd.DataFrame({"lane": lanes, "standard_conc": [np.nan] * len(lanes)}),
                    disabled=["lane"], hide_index=True)
standards = {int(r.lane): float(r.standard_conc) for r in ed.itertuples() if pd.notna(r.standard_conc)}
main, cal = calibrate(results, standards)

if cal:
    fit, std = cal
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

