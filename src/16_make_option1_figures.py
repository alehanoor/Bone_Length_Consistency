"""Figures and side-by-side videos for the new Option 1 (analytic kinematic algorithm). Writes to separate folders so the
earlier graphs and videos are kept:  results/graphs/option1_kinematic/  and  results/videos/option1_kinematic/
  python 16_make_option1_figures.py
Needs: results/tables/final_*_per_sequence.csv and ablation_*_per_sequence.csv (05_evaluate.py) and the
packed test frames in datasets/bone_test (for the videos)."""
# Matplotlib without a window (only saves image files).
import matplotlib; matplotlib.use("Agg")
# Plotting.
import matplotlib.pyplot as plt
# OpenCV (video), numpy (arrays), pandas (tables).
import cv2, numpy as np, pandas as pd
# Project folder, bone list, bone-length function, frame reader.
from common import PROJECT, BONES, bone_lengths, read_frames_txt

# Folders of the predictions and the result tables.
P, T = PROJECT / "results" / "preds", PROJECT / "results" / "tables"
# Output folders for the graphs and the videos.
G, V = PROJECT / "results" / "graphs" / "option1_kinematic", PROJECT / "results" / "videos" / "option1_kinematic"
# Create them if needed.
G.mkdir(parents=True, exist_ok=True); V.mkdir(parents=True, exist_ok=True)
# Display name of every method.
LABEL = {"mediapipe": "MediaPipe", "option1": "Old Option 1 (median lengths)", "mediapipe_cam": "MediaPipe lifted (no fit)",
         "option1_kin": "Option 1: kinematic algorithm", "option1_kin_k2": "Option 1, Kalman setting 2",
         "option1_kin_hand": "+ hand size, angle limits", "option1_kin_webcam": "Option 1, webcam only",
         "wilor": "WiLoR", "wilor_ft": "Option 2a", "wilor_ft_strong": "Option 2b"}
# Colour of every method.
COL = {"mediapipe": "#9e9e9e", "option1": "#c7a26b", "mediapipe_cam": "#bdbdbd", "option1_kin": "#d1495b",
       "option1_kin_k2": "#e48a96", "option1_kin_hand": "#edae49", "option1_kin_webcam": "#f08a4b",
       "wilor": "#00798c", "wilor_ft": "#30638e", "wilor_ft_strong": "#003d5b"}
# Bone 5 = index finger, knuckle to middle joint.
BONE = 5                                                               # index_2, as in the report

# ---------------------------------------------------------------- bar charts
# Two kinds of bar chart: the main comparison and the Option 1 ablation.
for kind, methods in [("final", ["mediapipe", "option1_kin", "option1_kin_webcam", "wilor", "wilor_ft", "wilor_ft_strong"]),
                      ("ablation", ["mediapipe", "option1", "mediapipe_cam", "option1_kin", "option1_kin_k2", "option1_kin_hand", "option1_kin_webcam"])]:
    # For each dataset:
    for ds, title in [("dexycb", "DexYCB, 40 videos"), ("ho3d", "HO3D, 13 videos")]:
        # Per-video scores written by 05_evaluate.py.
        df = pd.read_csv(T / f"{kind}_{ds}_per_sequence.csv")
        # Average every metric over the videos, in the chosen order of methods.
        m = df.groupby("method")[["bone_std_mm", "bone_len_err_mm", "mpjpe_mm", "accel_err_mm"]].mean().reindex(methods)
        # Four charts side by side.
        fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
        # For each metric:
        for c, (k, t) in zip(ax, [("bone_std_mm", "Bone variation (mm)"), ("bone_len_err_mm", "Bone length error (mm)"),
                                   ("mpjpe_mm", "MPJPE (mm)"), ("accel_err_mm", "Jitter (mm)")]):
            # One bar per method.
            c.bar(range(len(methods)), m[k], color=[COL[x] for x in methods])
            # Write the value on top of each bar.
            for i, v in enumerate(m[k]):
                c.text(i, v, f"{v:.2f}" if v < 10 else f"{v:.1f}", ha="center", va="bottom", fontsize=7)
            # Method names under the bars.
            c.set_xticks(range(len(methods))); c.set_xticklabels([LABEL[x] for x in methods], rotation=40, ha="right", fontsize=7)
            # Chart title; hide the top and right borders.
            c.set_title(t, fontsize=9); c.spines[["top", "right"]].set_visible(False)
        # Overall title.
        fig.suptitle(f"{title}: {'main comparison' if kind == 'final' else 'Option 1 ablation'} (shared frames, mean over videos)", fontsize=10)
        # Save the figure.
        plt.tight_layout(); plt.savefig(G / f"bars_{kind}_{ds}.png", dpi=200); plt.close()

# ---------------------------------------------------------------- bone length over time
# Videos for the 'bone length over time' plots.
SEQS = [("ho3d_test", "AP14"), ("ho3d_test", "AP13"), ("ho3d_test", "MPM10"),
        ("dexycb_test", "subject-03__20200820_142529__836212060125"), ("dexycb_test", "subject-03__20200820_135508__836212060125"),
        ("dexycb_test", "subject-03__20200820_142833__836212060125"), ("dexycb_test", "subject-04__20200903_113012__836212060125")]
# Methods shown in those plots.
TIME_M = ["mediapipe", "option1_kin", "option1_kin_webcam", "wilor", "wilor_ft_strong"]
# For each chosen video:
for ds, seq in SEQS:
    # True joints.
    gt = np.load(PROJECT / "data" / ds / seq / "gt.npy")
    # New figure.
    plt.figure(figsize=(9, 3.8))
    # True bone length as a dashed black line.
    plt.plot(1000 * bone_lengths(gt)[:, BONE], "k--", lw=1.5, label="ground truth")
    # For each method:
    for m in TIME_M:
        # its bone length over time.
        plt.plot(1000 * bone_lengths(np.load(P / m / f"{seq}.npy"))[:, BONE], color=COL[m], lw=1.6, label=LABEL[m])
    # Labels and title.
    plt.xlabel("frame"); plt.ylabel("index_2 bone length (mm)"); plt.title(f"{seq.split('__')[0]} {seq.split('__')[1] if '__' in seq else ''}".strip(), fontsize=10)
    # Legend; hide borders.
    plt.legend(fontsize=7, ncol=3); plt.gca().spines[["top", "right"]].set_visible(False); plt.tight_layout()
    # Save the figure.
    plt.savefig(G / f"bone_over_time_{seq}.png", dpi=200); plt.close()

# ---------------------------------------------------------------- side-by-side videos
# Size of one video panel in pixels.
S = 330
# Methods shown in the videos.
VID_M = ["mediapipe", "option1_kin", "option1_kin_webcam", "wilor"]


# One panel: the skeleton seen from the front, centred on the wrist, with the bone length printed.
def panel(x, title, color, ref):
    # White square.
    img = np.full((S, S, 3), 255, np.uint8)
    # Method name at the top.
    cv2.putText(img, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    # Hand found?
    if not np.isnan(x).any():
        # Joints relative to the wrist.
        r = x - x[0]
        # Metres -> pixels (22 cm fits in 80% of the panel); shift down a little.
        pts = (S / 2 + r[:, :2] * (S * 0.8 / 0.22)).astype(int); pts[:, 1] += 40
        # For every bone:
        for p, c in BONES:
            # draw a line.
            cv2.line(img, tuple(int(v) for v in pts[p]), tuple(int(v) for v in pts[c]), color, 3)
        # For every joint:
        for q in pts:
            # draw a black dot.
            cv2.circle(img, tuple(int(v) for v in q), 3, (0, 0, 0), -1)
        # Length of the chosen bone in mm.
        bl = np.linalg.norm(x[BONES[BONE][1]] - x[BONES[BONE][0]]) * 1000
        # Print it next to the true length.
        cv2.putText(img, f"bone {bl:5.1f} mm (true {ref:5.1f})", (8, S - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1)
    # No hand:
    else:
        # write 'no hand'.
        cv2.putText(img, "no hand", (S // 2 - 40, S // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 2)
    # Return the panel.
    return img


# Hex colour '#rrggbb' -> OpenCV colour (blue, green, red).
def bgr(hexc):
    h = hexc.lstrip("#"); return tuple(int(h[i:i + 2], 16) for i in (4, 2, 0))


# Three videos: one HO3D, two DexYCB.
for ds, seq in [SEQS[0], SEQS[3], SEQS[4]]:
    # Folder with the video's frames.
    d = PROJECT / "datasets" / "bone_test" / ds / seq
    # True joints and frame paths.
    gt, frames = np.load(d / "gt.npy"), read_frames_txt(d)
    # Every method's predictions.
    preds = [np.load(P / m / f"{seq}.npy") for m in VID_M]
    # True bone length per frame.
    true_len = 1000 * bone_lengths(gt)[:, BONE]
    # Video writer: 20 fps, panels side by side.
    vw = cv2.VideoWriter(str(V / f"{seq}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (S * (len(preds) + 2), S))
    # For every frame:
    for t, f in enumerate(frames):
        # Camera image + true hand.
        row = [cv2.resize(cv2.imread(f), (S, S)), panel(gt[t], "ground truth", (0, 0, 0), true_len[t])]
        # + one panel per method.
        row += [panel(p[t], LABEL[m], bgr(COL[m]), true_len[t]) for m, p in zip(VID_M, preds)]
        # Write the row as one video frame.
        vw.write(np.hstack(row))
    # Finish the video file.
    vw.release()
    # Save the last frame as a picture too.
    cv2.imwrite(str(G / f"frame_{seq}.png"), np.hstack(row))
# Done.
print("saved graphs in", G, "and videos in", V)
