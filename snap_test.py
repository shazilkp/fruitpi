"""Minimal camera + model test on the Pi. No web server.

    # 1. capture only
    python3 snap_test.py --n 30

    # 2. capture + gate
    python3 snap_test.py --n 30 --gate gate_ssm_ptq.tflite --labels gate_ssm_ptq_labels.json

    # 3. capture + gate + expert
    python3 snap_test.py --n 30 --gate gate_ssm_ptq.tflite --labels gate_ssm_ptq_labels.json \
        --expert expert_ssm_ptq.tflite --th 0.90

Prints per-frame capture/infer time, the prediction, and temperature/throttle
state every 10 frames. Saves the last annotated frame to snap_last.jpg.
"""
import argparse
import json
import subprocess
import time

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter


def vc(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True).strip()
    except Exception:
        return "n/a"


class Model:
    def __init__(self, path, threads):
        self.it = Interpreter(path, num_threads=threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.h = int(self.inp["shape"][1])
        self.w = int(self.inp["shape"][2])
        self.s, self.z = self.out["quantization"]

    def probs(self, bgr):
        x = cv2.cvtColor(cv2.resize(bgr, (self.w, self.h)), cv2.COLOR_BGR2RGB)
        x = x.astype(self.inp["dtype"])[None]
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()
        lg = (self.it.get_tensor(self.out["index"]).flatten().astype(np.float32) - self.z) * self.s
        p = np.exp(lg - lg.max())
        return p / p.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--gate")
    ap.add_argument("--expert")
    ap.add_argument("--labels")
    ap.add_argument("--th", type=float, default=0.90)
    args = ap.parse_args()

    labels = json.load(open(args.labels)) if args.labels else None

    def open_cam():
        c = cv2.VideoCapture(args.cam, cv2.CAP_V4L2)
        c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        c.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        c.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        c.set(cv2.CAP_PROP_FPS, args.fps)
        return c

    cap = open_cam()
    print(f"camera opened: {cap.isOpened()}  "
          f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
          f"@{cap.get(cv2.CAP_PROP_FPS):.0f}fps")

    # warm up; tolerate a stalled device by reopening once
    for attempt in range(2):
        ok = False
        for _ in range(5):
            r, f = cap.read()
            if r and f is not None:
                ok = True
                break
        if ok:
            break
        print("warmup stalled, reopening camera")
        cap.release()
        time.sleep(1.0)
        cap = open_cam()

    if args.gate:
        print("loading gate (2 threads)...")
        gate = Model(args.gate, 2)
    if args.expert:
        print("loading expert (2 threads)...")
        expert = Model(args.expert, 2)

    cap_ms, inf_ms = [], []
    esc = 0
    for i in range(args.n):
        t = time.perf_counter()
        ok, frame = cap.read()
        if not ok or frame is None:
            print(f"{i:3d} capture stalled, reopening camera")
            cap.release()
            time.sleep(1.0)
            cap = open_cam()
            ok, frame = cap.read()
            if not ok or frame is None:
                print(f"{i:3d} capture FAILED")
                continue
        cap_ms.append((time.perf_counter() - t) * 1000)

        line = f"{i:3d} cap={cap_ms[-1]:5.1f}ms"
        if args.gate:
            t = time.perf_counter()
            p = gate.probs(frame)
            g_ms = (time.perf_counter() - t) * 1000
            lab, conf, src = labels[int(p.argmax())], float(p.max()), "gate"

            if args.expert and conf < args.th:
                t = time.perf_counter()
                p = expert.probs(frame)
                e_ms = (time.perf_counter() - t) * 1000
                lab, conf, src = labels[int(p.argmax())], float(p.max()), "expert"
                inf_ms.append(g_ms + e_ms)
                esc += 1
                line += f" gate={g_ms:5.1f} expert={e_ms:5.1f}ms"
            else:
                inf_ms.append(g_ms)
                line += f" infer={g_ms:5.1f}ms"
            line += f"  {lab} {conf*100:.1f}% [{src}]"

            cv2.putText(frame, f"{lab} {conf*100:.1f}% [{src}]", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        print(line, flush=True)

        if (i + 1) % 10 == 0:
            print(f"    {vc('vcgencmd measure_temp')}  {vc('vcgencmd get_throttled')}",
                  flush=True)

    cv2.imwrite("snap_last.jpg", frame)
    if cap_ms:
        c = np.array(cap_ms); i_ = np.array(inf_ms) if inf_ms else np.array([0.0])
        print(f"\ncapture mean={c.mean():.1f}ms p95={np.percentile(c,95):.1f}ms")
        if inf_ms:
            print(f"infer   mean={i_.mean():.1f}ms p95={np.percentile(i_,95):.1f}ms "
                  f"escalated={esc}/{args.n}")
    cap.release()


if __name__ == "__main__":
    main()
