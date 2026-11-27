"""Bare-bones MJPEG streamer for the USB camera (curiosity / tuning only).

    sudo systemctl stop fruitapp      # camera is exclusive
    python3 stream.py --width 640 --height 480 --fps 15 --port 8080

Then open http://<pi-ip>:8080 — it's a plain multipart MJPEG stream, so the
browser renders it natively with no JavaScript.

No inference, no models, no Flask. Ctrl-C to stop.
"""
import argparse
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2

CFG = {}

PAGE = (b"<!doctype html><html><head><meta name=viewport "
        b"content='width=device-width,initial-scale=1'></head>"
        b"<body style='margin:0;background:#111;text-align:center'>"
        b"<img src='/stream' style='width:100%;max-width:1280px'></body></html>")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith("/stream"):
            self.send_response(200)
            self.send_header("Content-Type",
                             "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            cap = CFG["cap"]
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        time.sleep(0.05)
                        continue
                    ok, buf = cv2.imencode(".jpg", frame,
                                           [cv2.IMWRITE_JPEG_QUALITY, CFG["q"]])
                    if not ok:
                        continue
                    b = buf.tobytes()
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(b"Content-Length: %d\r\n\r\n" % len(b))
                    self.wfile.write(b)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                return
        elif self.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(PAGE)))
            self.end_headers()
            self.wfile.write(PAGE)
        else:
            self.send_response(404)
            self.end_headers()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--q", type=int, default=80)
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.cam, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit("camera did not open")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"streaming {w}x{h} @ {args.fps}fps on port {args.port}")
    CFG["cap"], CFG["q"] = cap, args.q

    # single-threaded: one viewer at a time, no concurrent camera reads
    HTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
