"""Option 1 live demo (analytic kinematic algorithm): raw MediaPipe 3D (left) vs the bone-length-consistent skeleton (right).

Works with a laptop webcam (depth source C or B), a video file, or a RealSense
camera (depth source A, needs `pyrealsense2`).

Examples (from the project folder):
    python src/17_live_demo_option1.py                          # webcam, geometry depth (C)
    python src/17_live_demo_option1.py --depth foundation       # webcam, Depth Anything V2 (B)
    python src/17_live_demo_option1.py --video clip.mp4 --save-csv out.csv --record out.mp4
    python src/17_live_demo_option1.py --realsense --depth sensor

Keys: q quit · r reset tracker · m toggle mirror view
"""
# Lets type hints name a class before it is defined.
from __future__ import annotations

# argparse: command-line options.
import argparse
# csv: optional output file with every stage per frame.
import csv
# os: file paths.
import os
# sys: exit with a message, and the import path.
import sys
# time: timestamps and the fps counter.
import time

# OpenCV: camera, drawing, window.
import cv2
# numpy: arrays.
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))          # src/ holds hand3d

# Camera model.
from hand3d.camera import Intrinsics  # noqa: E402
# Wrist-depth sources (sensor / foundation model / geometry).
from hand3d.depth_sources import make_depth_source  # noqa: E402
# MediaPipe wrapper.
from hand3d.detector import HandDetector  # noqa: E402
# The Option 1 tracker and its settings.
from hand3d.pipeline import HandTracker, TrackerConfig  # noqa: E402
# Bone-length function (for the text on screen).
from hand3d.skeleton import bone_lengths  # noqa: E402
# Drawing helpers and the rolling bone-length graph.
from hand3d.viz import BoneLengthPlot, draw_3d, put_text  # noqa: E402

# Default calibration file: results/calibration/webcam.json.
DEFAULT_INTR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "calibration", "webcam.json")


# Optional: an Intel RealSense depth camera gives colour + an aligned depth image,
# so the wrist depth is measured instead of estimated.
class RealSenseSource:
    # Open the camera at 640x480, 30 fps.
    def __init__(self, w=640, h=480, fps=30):
        # RealSense library (only needed with --realsense).
        import pyrealsense2 as rs
        # Keep the module.
        self.rs = rs
        # The camera's frame pipeline.
        self.pipe = rs.pipeline()
        # Stream settings.
        cfg = rs.config()
        # Colour stream.
        cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
        # Depth stream (16-bit values).
        cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        # Start the camera.
        prof = self.pipe.start(cfg)
        # Align the depth image to the colour image (same pixel = same point).
        self.align = rs.align(rs.stream.color)
        # The colour camera's built-in calibration.
        i = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        # Turn it into our camera model.
        self.intr = Intrinsics(i.fx, i.fy, i.ppx, i.ppy, w, h)
        # Factor from the raw depth units to millimetres.
        self.depth_scale_mm = prof.get_device().first_depth_sensor().get_depth_scale() * 1000.0

    # Read one frame: colour image + depth map in mm.
    def read(self):
        # Wait for the next frame and align it.
        frames = self.align.process(self.pipe.wait_for_frames())
        # Colour and depth parts.
        c, d = frames.get_color_frame(), frames.get_depth_frame()
        # One of them missing?
        if not c or not d:
            # Then no frame.
            return None, None
        # Colour as an image; depth converted to mm.
        return np.asanyarray(c.get_data()), np.asanyarray(d.get_data()).astype(np.float32) * self.depth_scale_mm

    # Stop the camera.
    def close(self):
        # Stop the pipeline.
        self.pipe.stop()


# The live demo.
def main():
    # Command-line options (the docstring at the top is the help text).
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Webcam number (0 = built-in).
    ap.add_argument("--camera", type=int, default=0)
    # Process a video file instead of the webcam.
    ap.add_argument("--video", help="process a video file instead of the webcam")
    # Use a RealSense camera.
    ap.add_argument("--realsense", action="store_true", help="use a RealSense camera (colour + depth)")
    # Wrist depth source (geometry by default).
    ap.add_argument("--depth", default="geometry", help="sensor (A), foundation (B) or geometry (C)")
    # The user's wrist-to-knuckle length (85 mm by default).
    ap.add_argument("--ref-mm", type=float, default=85.0, help="your wrist-to-middle-knuckle length in mm")
    # Calibration file.
    ap.add_argument("--intrinsics", default=DEFAULT_INTR, help="camera calibration JSON (optional)")
    # Viewing angle if there is no calibration file.
    ap.add_argument("--hfov", type=float, default=60.0, help="horizontal field of view if no calibration file")
    # Requested webcam width.
    ap.add_argument("--width", type=int, default=640)
    # Requested webcam height.
    ap.add_argument("--height", type=int, default=480)
    # Run the foundation depth model only every N frames.
    ap.add_argument("--every-n", type=int, default=3, help="foundation model: run once every N frames")
    # Kalman setting 1, 2 or none.
    ap.add_argument("--kalman", default="k1", choices=["k1", "k2", "none"], help="Kalman setting 1 (main) or 2")
    # Optional CSV output.
    ap.add_argument("--save-csv", help="write all stages per frame to this CSV")
    # Optional video recording.
    ap.add_argument("--record", help="write the side-by-side view to this MP4")
    # Run without showing a window.
    ap.add_argument("--no-window", action="store_true")
    # Read the options.
    args = ap.parse_args()

    # Choose the input: RealSense camera, a video file, or the laptop webcam.
    rs_src = None
    # RealSense?
    if args.realsense:
        # Open it.
        rs_src = RealSenseSource(args.width, args.height)
        # Its own calibration.
        intr = rs_src.intr
        # No OpenCV capture needed.
        cap = None
    # Webcam or video file:
    else:
        # Open it.
        cap = cv2.VideoCapture(args.video if args.video else args.camera)
        # Webcam?
        if not args.video:
            # Ask for the chosen width.
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            # and height.
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        # Read the first frame (to know the image size).
        ok, frame = cap.read()
        # Could not read?
        if not ok:
            # Stop with a message.
            sys.exit("could not read from the camera / video")
        # Image height and width.
        h, w = frame.shape[:2]
        # Saved calibration file exists?
        if os.path.exists(args.intrinsics):
            # Load it, scaled to this resolution.
            intr = Intrinsics.load(args.intrinsics).scaled_to(w, h)
            # Say where it came from.
            print(f"intrinsics from {args.intrinsics}")
        # No calibration:
        else:
            # estimate the focal length from a typical 60-degree viewing angle.
            intr = Intrinsics.from_fov(w, h, args.hfov)
            # Say so.
            print(f"no calibration file; assuming {args.hfov} deg horizontal field of view")

    # Extra option for the foundation model only.
    kw = {"every_n": args.every_n} if args.depth.lower() in ("b", "foundation") else {}
    # Create the wrist-depth source.
    depth_src = make_depth_source(args.depth, ref_mm=args.ref_mm, **kw)
    # Tracker settings: reference length and Kalman setting.
    cfg = TrackerConfig(ref_mm=args.ref_mm, kalman=None if args.kalman == "none" else args.kalman)
    # frames are processed un-mirrored; the window can show a mirrored view
    # The tracker: camera + depth source + settings + MediaPipe.
    tracker = HandTracker(intr, depth_src, cfg, detector=HandDetector(mirrored_input=False))
    # Bottom graph: index-finger bone length of raw MediaPipe vs Option 1.
    plot = BoneLengthPlot(bone_index=5, size=(intr.width * 2, 200))

    # CSV writer, CSV file, video writer (all off by default).
    writer_csv, fcsv, vid = None, None, None
    # CSV output wanted?
    if args.save_csv:
        # Open the file.
        fcsv = open(args.save_csv, "w", newline="")
        # CSV writer.
        writer_csv = csv.writer(fcsv)
        # Columns: frame, time, hand, stage, wrist depth, then x, y, z of all 21 joints.
        header = ["frame", "t", "hand", "stage", "wrist_depth_mm"] + [f"{a}{j}" for j in range(21) for a in "xyz"]
        # Write the header row.
        writer_csv.writerow(header)

    # Show the webcam mirrored (like a mirror), but not a video file or RealSense.
    mirror_view = not args.video and not args.realsense
    # Start time, frame counter, fps.
    t0, n, fps = time.time(), 0, 0.0
    # Time of the previous frame.
    last = t0
    # Frame loop:
    while True:
        # No depth map unless a RealSense gives one.
        depth_mm = None
        # RealSense?
        if rs_src:
            # Read colour + depth.
            bgr, depth_mm = rs_src.read()
            # No frame?
            if bgr is None:
                # Try again.
                continue
        # Webcam / video:
        else:
            # Read the next frame.
            ok, bgr = cap.read()
            # End of the video?
            if not ok:
                # Stop.
                break
        # Time of this frame: real time for the webcam, frame number / fps for a video.
        t = time.time() - t0 if not args.video else n / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
        # OpenCV gives BGR; MediaPipe needs RGB.
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # The whole algorithm for this frame: detect -> wrist depth -> lift to 3D -> filter -> fit bones.
        res = tracker.process(rgb, depth_mm=depth_mm, t=t)
        # Count the frame.
        n += 1
        # Current time.
        now = time.time()
        # From the second frame on:
        if n > 1:
            # Smoothed frames per second.
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-3) if fps else 1.0 / max(now - last, 1e-3)
        # Remember the time.
        last = now

        # Two copies of the image: left = raw MediaPipe, right = Option 1.
        left, right = bgr.copy(), bgr.copy()
        # For every detected hand:
        for hand, r in res.items():
            # Left image: raw MediaPipe lifted to 3D (R0).
            draw_3d(left, r.raw, intr, label=hand)
            # Right image: Option 1 with fixed bones (R2).
            draw_3d(right, r.fitted, intr, label=hand)
            # CSV output?
            if writer_csv:
                # Write all four stages.
                for stage in ("R0", "R1", "R2", "R3"):
                    writer_csv.writerow([n, f"{t:.4f}", hand, stage, f"{r.wrist_depth_mm:.1f}"]
                                        + [f"{v:.2f}" for v in r.stage(stage).ravel()])
        # The hand used for the graph (right hand if there is one).
        main_hand = res.get("right") or res.get("left")
        # Red line: raw MediaPipe (its bones stretch, so it moves).
        plot.add("raw MediaPipe", None if main_hand is None else main_hand.raw, (80, 80, 240))
        # Green line: Option 1 (fixed bones, so it stays flat).
        plot.add("Option 1", None if main_hand is None else main_hand.fitted, (80, 220, 80))

        # Mirrored view?
        if mirror_view:
            # Flip both images.
            left, right = cv2.flip(left, 1), cv2.flip(right, 1)
        # Darken the top of each image so the labels stay readable.
        for img in (left, right):                                   # dark band so the labels stay readable
            img[:58] = (img[:58] * 0.35).astype(np.uint8)
        # Title of the left image.
        put_text(left, "MediaPipe, lifted to 3D", (10, 24))
        # Title of the right image.
        put_text(right, f"Option 1: constant bones - depth {args.depth}", (10, 24))
        # Hand visible?
        if main_hand is not None:
            # Its bone lengths after Option 1.
            L = bone_lengths(main_hand.fitted)
            # Show the wrist depth and the index-finger bone length.
            put_text(right, f"wrist depth {main_hand.wrist_depth_mm:.0f} mm  index bone {L[5]:.1f} mm", (10, 48))
        # Show the frame rate.
        put_text(left, f"{fps:.1f} fps", (10, 48))
        # Final view: the two images side by side, the graph below.
        view = np.vstack([np.hstack([left, right]), plot.render()])
        # Recording wanted and not started yet?
        if vid is None and args.record:
            # Start the video writer with the view's size.
            vid = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 25, (view.shape[1], view.shape[0]))
        # Recording?
        if vid is not None:
            # Write the frame.
            vid.write(view)
        # Window wanted?
        if not args.no_window:
            # Show the view.
            cv2.imshow("hand3d - bone-length consistent tracking", view)
            # Read a key (wait 1 ms).
            k = cv2.waitKey(1) & 0xFF
            # q?
            if k == ord("q"):
                # Quit.
                break
            # r?
            if k == ord("r"):
                # Reset the tracker (forget the filters).
                tracker.reset()
            # m?
            if k == ord("m"):
                # Switch the mirrored view on / off.
                mirror_view = not mirror_view

    # After the loop: close everything that was opened.
    if cap is not None:
        # Release the webcam / video.
        cap.release()
    # RealSense?
    if rs_src:
        # Stop it.
        rs_src.close()
    # CSV file?
    if fcsv:
        # Close it.
        fcsv.close()
    # Video writer?
    if vid is not None:
        # Finish the video file.
        vid.release()
    # Close the window.
    cv2.destroyAllWindows()


# Run main() only when the file is started directly.
if __name__ == "__main__":
    # Start the demo.
    main()
