import streamlit as st, cv2, numpy as np, pandas as pd, matplotlib.pyplot as plt
from io import BytesIO
from densiq import detect_spots, analyze, calibrate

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
y_front = sb.slider("Solvent front (y px)", 0, h - 1, int(h * 0.15))
y_origin = sb.slider("Origin (y px)", 0, h - 1, int(h * 0.90))
x_rng = sb.slider("Plate x-range (px)", 0, w - 1, (int(w * 0.05), int(w * 0.95)))
thr = sb.slider("Detection threshold (%)", 10, 95, 50)
min_area = sb.slider("Min spot area (px2)", 10, 500, 60)
n_lanes = sb.number_input("Number of lanes", 0, 30, 7)
dark = sb.checkbox("Dark bands on light plate", value=True)

ana = 255 - gray if dark else gray
spots = detect_spots(ana, y_front, y_origin, x_rng[0], x_rng[1], thr, min_area)
if spots.empty and n_lanes == 0:
    st.warning("No spots detected. Lower the threshold or adjust the settings.")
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
