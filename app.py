"""Snapshot web UI for the fruit cascade on a Raspberry Pi Zero 2 W.

Endpoints
    GET /            auto-refreshing page (view on a phone)
    GET /snap        annotated JPEG
                     ?model=cascade|gate|expert   (default cascade)
                     ?full=1                     640x480 instead of 320x240
                     ?q=70                       JPEG quality
    GET /health      JSON with temp, throttled, fps

Run
    python3 app.py --gate gate_ssm_ptq.tflite --expert expert_ssm_ptq.tflite \
                   --labels gate_ssm_ptq_labels.json --th 0.90
"""
import argparse
import json
import subprocess
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, request
from ai_edge_litert.interpreter import Interpreter

app = Flask(__name__)
CFG = {}
LOCK = threading.Lock()


class Model:
    def __init__(self, path, threads):
        self.it = Interpreter(path, num_threads=threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.h = int(self.inp["shape"][1])
        self.w = int(self.inp["shape"][2])
        self.scale, self.zero = self.out["quantization"]

    def probs(self, bgr):
        x = cv2.resize(bgr, (self.w, self.h))
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
        x = x.astype(self.inp["dtype"])[None]
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()
        logits = self.it.get_tensor(self.out["index"]).flatten().astype(np.float32)
        logits = logits * self.scale + self.zero
        p = np.exp(logits - logits.max())
        return p / p.sum()


def vc(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True).strip()
    except Exception:
        return "n/a"


def apply_ctrls():
    """Fixed white balance: auto-WB drifts warm under indoor light and turns
    green limes yellow. Re-applied on every (re)open because v4l2 controls
    reset when the device is reopened."""
    dev = f"/dev/video{CFG.get('cam_index', 0)}"
    for c in ["white_balance_automatic=0",
              "white_balance_temperature=4950",
              "power_line_frequency=1"]:
        subprocess.call(["v4l2-ctl", "-d", dev, "--set-ctrl", c],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def open_cam():
    cap = cv2.VideoCapture(CFG.get("cam_index", 0), cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CFG.get("cam_w", 320))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG.get("cam_h", 240))
    cap.set(cv2.CAP_PROP_FPS, CFG.get("cam_fps", 30))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # keep the queue shallow -> low lag
    apply_ctrls()
    for _ in range(4):                    # flush whatever is already queued
        cap.grab()
    return cap


def grab():
    if CFG.get("images"):
        path = CFG["images"][CFG["idx"] % len(CFG["images"])]
        CFG["idx"] += 1
        frame = cv2.imread(path)
        if frame is None:
            raise RuntimeError(f"cannot read {path}")
        return frame

    cap = CFG.get("cap")
    if cap is not None:
        cap.grab()                      # step past the queued (stale) frame
        for _ in range(3):
            ok, frame = cap.read()
            if ok and frame is not None:
                return frame
            time.sleep(0.05)

    # device stalled or disappeared: try one reopen (camera may have been
    # replugged, or simply not enumerated yet at boot)
    try:
        cap.release()
    except Exception:
        pass
    CFG["cap"] = open_cam()
    for _ in range(5):
        ok, frame = CFG["cap"].read()
        if ok and frame is not None:
            print("camera reopened", flush=True)
            return frame
        time.sleep(0.2)
    raise RuntimeError("camera unavailable")


def classify(frame, which):
    gate, expert = CFG["gate"], CFG["expert"]
    lat = {}
    if which in ("cascade", "gate"):
        t = time.perf_counter()
        p = gate.probs(frame)
        lat["gate"] = (time.perf_counter() - t) * 1000
        name, conf, src = CFG["classes"][int(p.argmax())], float(p.max()), "gate"
        if which == "cascade" and conf < CFG["th"]:
            t = time.perf_counter()
            p = expert.probs(frame)
            lat["expert"] = (time.perf_counter() - t) * 1000
            name, conf, src = CFG["classes"][int(p.argmax())], float(p.max()), "expert"
    else:
        t = time.perf_counter()
        p = expert.probs(frame)
        lat["expert"] = (time.perf_counter() - t) * 1000
        name, conf, src = CFG["classes"][int(p.argmax())], float(p.max()), "expert"
    return name, conf, src, p, lat


def annotate(frame, name, conf, src, lat):
    out = frame.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, h - 46), (w, h), (0, 0, 0), -1)
    cv2.putText(out, f"{name} {conf*100:.1f}%  [{src}]", (8, h - 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
    ms = " ".join(f"{k}:{v:.0f}ms" for k, v in lat.items())
    cv2.putText(out, f"{ms}  {CFG['fps']:.1f}fps", (8, h - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    return out


@app.route("/snap")
def snap():
    which = request.args.get("model", "cascade")
    full = request.args.get("full") == "1"
    q = int(request.args.get("q", 70))

    now = time.perf_counter()
    if (CFG.get("last_jpeg") is not None and
            now - CFG.get("last_t", 0) < CFG.get("min_interval", 0.0)):
        return Response(CFG["last_jpeg"], mimetype="image/jpeg",
                        headers={"Cache-Control": "no-store"})

    try:
        with LOCK:
            frame = grab()
            t0 = time.perf_counter()
            name, conf, src, p, lat = classify(frame, which)
            out = annotate(frame, name, conf, src, lat)
        if not full:
            out = cv2.resize(out, (320, 240))
        CFG["fps"] = 0.9 * CFG.get("fps", 0) + 0.1 / max(time.perf_counter() - t0, 1e-3)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        if not ok:
            raise RuntimeError("encode failed")
        CFG["last_jpeg"] = buf.tobytes()
        CFG["last_t"] = time.perf_counter()
        CFG["errors"] = 0
    except Exception as e:
        CFG["errors"] = CFG.get("errors", 0) + 1
        print("snap error:", e, flush=True)
        if CFG.get("last_jpeg") is not None:
            # serve the last good frame so the page keeps working
            return Response(CFG["last_jpeg"], mimetype="image/jpeg",
                            headers={"Cache-Control": "no-store"})
        # nothing cached yet: return a placeholder instead of a 500
        ph = np.zeros((240, 320, 3), np.uint8)
        cv2.putText(ph, "camera unavailable", (30, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        ok, buf = cv2.imencode(".jpg", ph)
        return Response(buf.tobytes(), mimetype="image/jpeg",
                        headers={"Cache-Control": "no-store"})

    return Response(CFG["last_jpeg"], mimetype="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.route("/health")
def health():
    return {
        "temp": vc("vcgencmd measure_temp"),
        "throttled": vc("vcgencmd get_throttled"),
        "fps": round(CFG.get("fps", 0), 2),
        "threshold": CFG["th"],
        "classes": CFG["classes"],
    }


@app.route("/")
def index():
    return """<!doctype html><html><head><meta name="viewport"
    content="width=device-width, initial-scale=1"><title>Fruit cascade</title>
    <style>body{background:#111;color:#eee;font-family:system-ui;margin:0;
    text-align:center}img{width:100%;max-width:640px;image-rendering:auto}
    a{color:#9cf;margin:0 6px}</style></head><body>
    <h3>Fruit cascade</h3>
    <img id="v" src="/snap">
    <p><a href="?m=cascade">cascade</a><a href="?m=gate">gate</a>
    <a href="?m=expert">expert</a></p>
    <script>
    const q=new URLSearchParams(location.search);
    const m=q.get('m')||'cascade';
    const v=document.getElementById('v');
    function tick(){v.src='/snap?model='+m+'&t='+Date.now();}
    v.onload=()=>setTimeout(tick, 250);
    v.onerror=()=>setTimeout(tick, 1500);
    tick();
    </script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", default="gate_ssm_ptq.tflite")
    ap.add_argument("--expert", default="expert_ssm_ptq.tflite")
    ap.add_argument("--labels", default="gate_ssm_ptq_labels.json")
    ap.add_argument("--th", type=float, default=0.90)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--min-interval", type=float, default=0.0,
                    help="minimum seconds between inferences; 0 = every request")
    ap.add_argument("--images", default=None,
                    help="serve frames from a folder instead of the camera")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    CFG["classes"] = json.load(open(args.labels))
    CFG["th"] = args.th
    CFG["fps"] = 0.0
    CFG["min_interval"] = args.min_interval
    CFG["last_t"] = 0.0
    CFG["last_jpeg"] = None
    CFG["idx"] = 0
    print("classes:", CFG["classes"])

    print("loading gate (2 threads)...")
    CFG["gate"] = Model(args.gate, 2)
    print("loading expert (2 threads)...")
    CFG["expert"] = Model(args.expert, 2)

    CFG["cam_index"] = args.cam
    CFG["cam_w"], CFG["cam_h"], CFG["cam_fps"] = args.width, args.height, args.fps

    if args.images:
        import glob as _glob
        CFG["images"] = sorted(
            f for f in _glob.glob(f"{args.images}/*")
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
        CFG["idx"] = 0
        if not CFG["images"]:
            raise SystemExit(f"no images in {args.images}")
        print(f"image mode: {len(CFG['images'])} frames from {args.images}")
    else:
        cap = open_cam()
        if not cap.isOpened():
            # do not exit: systemd/service should keep serving and retry
            print("camera did not open at startup; will retry on request",
                  flush=True)
        CFG["cap"] = cap
        CFG["images"] = None
        print(f"camera {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
              f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
              f"@{cap.get(cv2.CAP_PROP_FPS):.0f}fps")

    print(f"serving on http://0.0.0.0:{args.port}")
    app.run(host="0.0.0.0", port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
