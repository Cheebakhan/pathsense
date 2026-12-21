"""PathSense - AI navigation assistant for blind and low-vision people.

    python run.py                         live webcam
    python run.py --camera 1              another camera (e.g. a USB webcam)
    python run.py --camera http://192.168.1.5:8080/video   a phone used as a chest camera
    python run.py --video walk.mp4        a recorded video
    python run.py --image room.jpg        one photo: prints what it would say, saves a picture
    python run.py --record demo.mp4       also save the screen as a video (backup for the demo)
"""
import argparse
import sys
from pathlib import Path

import cv2

from pathsense import config as C
from pathsense.config import AppConfig


def run_image(path, args):
    from pathsense.app import PathSense
    from pathsense.planner import danger_score
    from pathsense.scene import describe_scene

    frame = cv2.imread(str(path))
    if frame is None:
        sys.exit(f"Could not read image {path}")
    cfg = AppConfig()
    cfg.zones.stable_frames = 1
    app = PathSense(cfg, voice=not args.no_voice)
    if args.fov:
        app.camera.set_fov(args.fov)
    res = app.process(frame, 0.0)
    print(f"\n{path}: {frame.shape[1]}x{frame.shape[0]}   detect {res.timings['det_ms']:.0f} ms, "
          f"depth {res.timings['depth_ms']:.0f} ms")
    for d in sorted(res.dets, key=lambda d: -danger_score(d)):
        dist = f"{d.distance_m:.1f} m by {d.distance_source}" if d.distance_m is not None else "distance ?"
        print(f"  {d.name:14s} {d.score:.2f}  {dist:22s} angle {d.angle_deg:+.0f} deg  danger {danger_score(d):.2f}")
    print("  zones (m):", [[None if v != v else round(float(v), 1) for v in row] for row in res.zones.distance])
    print("  blocked  :", res.zones.blocked.tolist(), "->", res.zones.instruction)
    print("  cue      :", res.cue.text if res.cue else None)
    print("  describe :", describe_scene(res.dets, res.zones))
    out = C.RESULTS_DIR / f"{Path(path).stem}_pathsense.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), app.render(frame, res))
    print("  saved    :", out)


def main():
    ap = argparse.ArgumentParser(description="PathSense navigation assistant")
    ap.add_argument("--camera", default="0", help="camera number or stream URL (default 0)")
    ap.add_argument("--video", help="process a video file instead of the camera")
    ap.add_argument("--image", nargs="+", help="process one or more photos")
    ap.add_argument("--record", help="save the screen to this .mp4 file")
    ap.add_argument("--no-voice", action="store_true", help="print cues instead of speaking")
    ap.add_argument("--sonar", action="store_true", help="start with sonar beeps on")
    ap.add_argument("--clock", action="store_true", help="say directions as clock positions")
    ap.add_argument("--fov", type=float, help="camera horizontal field of view in degrees")
    ap.add_argument("--headless", action="store_true", help="no window (for testing)")
    ap.add_argument("--max-frames", type=int, help="stop after this many frames")
    args = ap.parse_args()

    if args.image:
        for p in args.image:
            run_image(p, args)
        return

    from pathsense.app import PathSense

    cfg = AppConfig()
    cfg.sonar = args.sonar
    if args.fov:
        cfg.camera.hfov_deg = args.fov
    app = PathSense(cfg, voice=not args.no_voice)
    if args.fov:
        app.camera.set_fov(args.fov)
    if args.clock:
        app.planner.direction_style = "clock"
    source = args.video or args.camera
    n = app.run(source, headless=args.headless, max_frames=args.max_frames,
                record=args.record, video=bool(args.video))
    print(f"Processed {n} frames.")


if __name__ == "__main__":
    main()
