"""Live view of the overhead camera: raw and lens-corrected side by side,
with AprilTag detections on both.

The correction uses the lens calibration (camera_matrix, distortion) saved in
so101_simulation/real_setup.json by `real_setup.py intrinsics`; it is only
valid at the resolution it was measured at (1280x720 here). Every captured
pixel is kept, so the corrected image has curved black borders.

Run:  python test_perception.py [--camera /dev/video2] [--setup path/to/real_setup.json]
      --camera accepts an index (0, 2, ...) or a device path (/dev/video2).
The window can be resized and closed with its X button (or Esc / Q).
S saves a snapshot of both views next to this file.
"""
import argparse
import glob
import json
import time
from pathlib import Path
import cv2
import numpy as np

WINDOW = "Live camera - raw | undistorted"
SETUP = Path(__file__).resolve().parents[4] / "so101_simulation" / "real_setup.json"

# Persistent symlink for the Xitech overhead camera on this machine.
_XITECH_LINK = "/dev/v4l/by-id/usb-Xitech_USB_Camera_20250606105-video-index0"


def find_camera(requested=None):
    """Return the best device to open: the Xitech symlink if present, else
    honour `requested`, else fall back to any camera that gives frames."""
    # If caller explicitly asked for a device, trust it.
    if requested is not None:
        return requested

    # Prefer the Xitech camera by its stable by-id symlink.
    if Path(_XITECH_LINK).exists():
        return _XITECH_LINK

    # Try any other Xitech / USB_Camera by-id link.
    for link in sorted(glob.glob("/dev/v4l/by-id/*")):
        if "index0" in link and ("Xitech" in link or "USB_Camera" in link or "0abd" in link):
            if Path(link).exists():
                return link

    # Last resort: numeric indices that actually give frames.
    for idx in [2, 0, 1, 3, 4]:
        cap = cv2.VideoCapture(idx, cv2.CAP_ANY)
        ok = cap.isOpened()
        if ok:
            ret, _ = cap.read()
            cap.release()
            if ret:
                return idx
        else:
            cap.release()

    return 0  # absolute fallback


def open_camera(index, width, height):
    """Open camera on Linux using CAP_ANY (V4L2) with Xitech auto-discovery."""
    dev = find_camera(index)
    camera = cv2.VideoCapture(dev, cv2.CAP_ANY)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not camera.isOpened():
        raise SystemExit(
            f"Camera {dev!r} could not be opened.\n"
            f"Check: ls /dev/video*  and  v4l2-ctl --list-devices"
        )
    # Flush a few frames so exposure settles.
    for _ in range(5):
        camera.read()
    print(f"Opened camera: {dev} ({int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))})")
    return camera


def undistort_maps(setup_path, size):
    """Pixel maps that straighten the barrel distortion, computed once.
    alpha=1 keeps every captured pixel (black borders where nothing was seen).
    Falls back to a baseline calibration if real_setup.json is missing or has
    no camera_matrix yet."""
    p = Path(setup_path)
    w, h = size

    def _baseline():
        print(f"[NOTE] Using baseline barrel calibration (real_setup.json not found or not calibrated yet).")
        K = np.array([[900.0, 0.0, w / 2.0], [0.0, 900.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.array([-0.18, 0.04, 0.0, 0.0, 0.0], dtype=np.float64)
        new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, size, 1, size)
        return cv2.initUndistortRectifyMap(K, dist, None, new_K, size, cv2.CV_16SC2)

    if not p.is_file():
        return _baseline()

    setup = json.loads(p.read_text())
    if setup.get("camera_matrix") is None:
        return _baseline()

    K = np.array(setup["camera_matrix"], dtype=np.float64)
    distortion = np.array(setup["distortion"], dtype=np.float64)
    calibrated = setup.get("camera", {})
    cal_size = (calibrated.get("width"), calibrated.get("height"))
    if cal_size != (None, None) and cal_size != size:
        print(f"[WARN] Calibration was at {cal_size[0]}x{cal_size[1]}, camera gives {w}x{h}. "
              f"Proceeding anyway (results may be imperfect).")
    new_K, _ = cv2.getOptimalNewCameraMatrix(K, distortion, size, 1, size)
    return cv2.initUndistortRectifyMap(K, distortion, None, new_K, size, cv2.CV_16SC2)


def draw_tags(frame, detector, title):
    corners, ids, _ = detector.detectMarkers(frame)
    seen = [] if ids is None else sorted(int(i) for i in ids.flat)
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids, (0, 255, 0))
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(frame, f"{title}   tags seen: {seen or 'none'}", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, .8, (40, 220, 255), 2, cv2.LINE_AA)
    return seen


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default=None,
                        help="Camera index or device path (default: auto-detect Xitech USB camera)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--setup", default=str(SETUP), help="real_setup.json holding the lens calibration")
    args = parser.parse_args()

    # Convert numeric string to int so find_camera can do index fallback
    if args.camera is not None:
        try:
            args.camera = int(args.camera)
        except ValueError:
            pass  # keep as string path

    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11))
    camera = open_camera(args.camera, args.width, args.height)
    maps = None
    no_calibration = False
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)  # Resizable.
    cv2.resizeWindow(WINDOW, 1600, 450)
    shots = 0
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                time.sleep(.05)
                continue
            if maps is None and not no_calibration:
                try:
                    maps = undistort_maps(args.setup, (frame.shape[1], frame.shape[0]))
                except SystemExit as err:
                    print(f"\n[NOTE] {err}")
                    no_calibration = True
            if maps is not None:
                corrected = cv2.remap(frame, *maps, cv2.INTER_LINEAR)
                draw_tags(frame, detector, "raw")
                draw_tags(corrected, detector, "undistorted")
                view = np.hstack([frame, corrected])
            else:
                draw_tags(frame, detector, "raw (no lens calibration)")
                view = frame
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            # The X button hides the window; stop then rather than reopening it.
            if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("s"):
                shots += 1
                path = Path(__file__).with_name(f"snapshot_{shots}.png")
                cv2.imwrite(str(path), view)
                print("saved", path)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
