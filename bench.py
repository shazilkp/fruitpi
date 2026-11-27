"""Latency + prediction check for the exported fruit models on the Pi.

    python3 bench.py real_out_640

Times set_tensor+invoke only (no image load, no resize) so the numbers are
comparable to the earlier mobilenet measurements.
"""
import glob
import json
import sys
import time

import numpy as np
from PIL import Image
from ai_edge_litert.interpreter import Interpreter

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def bench(model_path, labels_path, folder, threads, repeats=3):
    labels = json.load(open(labels_path))
    it = Interpreter(model_path, num_threads=threads)
    it.allocate_tensors()
    ii, oo = it.get_input_details()[0], it.get_output_details()[0]
    h, w = int(ii["shape"][1]), int(ii["shape"][2])
    s, z = oo["quantization"]

    files = sorted(f for f in glob.glob(f"{folder}/*") if f.lower().endswith(EXTS))
    if not files:
        sys.exit(f"no images in {folder}")

    def to_input(path):
        a = np.array(Image.open(path).convert("RGB").resize((w, h)), np.float32)
        if ii["dtype"] == np.float32:
            a = a / 127.5 - 1.0          # MobileNetV2 preprocessing, not in the graph
        return a.astype(ii["dtype"])[None]

    imgs = [to_input(f) for f in files]

    for x in imgs[:3]:
        it.set_tensor(ii["index"], x)
        it.invoke()

    ts = []
    for _ in range(repeats):
        for x in imgs:
            t = time.perf_counter()
            it.set_tensor(ii["index"], x)
            it.invoke()
            ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts)

    name = model_path.split("/")[-1]
    print(f"\n{name}  {w}x{h}  threads={threads}  n={len(ts)}  quant={oo['quantization']}")
    print(f"  mean={ts.mean():.2f}ms  median={np.median(ts):.2f}ms  "
          f"p95={np.percentile(ts, 95):.2f}ms  min={ts.min():.2f}ms")

    print("  predictions:")
    for f, x in zip(files, imgs):
        it.set_tensor(ii["index"], x)
        it.invoke()
        lg = (it.get_tensor(oo["index"]).flatten().astype(np.float32) - z) * s
        p = np.exp(lg - lg.max())
        p /= p.sum()
        top = p.argsort()[-2:][::-1]
        print(f"    {f.split('/')[-1][:26]:26s} " +
              ", ".join(f"{labels[k]} {p[k] * 100:.1f}%" for k in top))


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "samples"
    import os
    bench("gate_ssm_ptq.tflite", "gate_ssm_ptq_labels.json", folder, 1)
    bench("gate_ssm_ptq.tflite", "gate_ssm_ptq_labels.json", folder, 2)
    bench("expert_ssm_ptq.tflite", "expert_ssm_ptq_labels.json", folder, 2)
    if os.path.exists("gate_ssm_ptq_fp32.tflite"):
        bench("gate_ssm_ptq_fp32.tflite", "gate_ssm_ptq_labels.json", folder, 2)
    if os.path.exists("expert_ssm_ptq_fp32.tflite"):
        bench("expert_ssm_ptq_fp32.tflite", "expert_ssm_ptq_labels.json", folder, 2)
