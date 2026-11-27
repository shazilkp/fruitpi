"""Cascade: cheap gate model -> escalate ambiguous frames to an expert.

Two modes:
  * fruit model (default): --labels labels.json, N-class logits, softmax applied
  * ImageNet stock models: --imagenet, masks the 1000-way output to 5 fruits

Usage:
    python3 cascade_eval.py <image_dir> --labels labels.json \
        --gate gate.tflite --expert expert.tflite [--time]

    python3 cascade_eval.py <image_dir> --imagenet --time
"""
import argparse
import glob
import json
import os
import time

import numpy as np
from PIL import Image
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:                      # Colab: use tf.lite instead
    from tensorflow.lite.python.interpreter import Interpreter

IMAGENET_FRUITS = {
    "banana": 955,
    "orange": 951,
    "lemon": 952,
    "pineapple": 954,
    "strawberry": 950,
}
# Defaults: measured on the Pi for the deployed pair.
LAT = {"gate": 3.68, "expert": 8.14}


class Model:
    """Wraps an interpreter and returns a normalized probability vector.

    logits=False: the model already outputs (quantized) softmax probabilities,
                  e.g. the Coral ImageNet models. Quantization leaves the sum at
                  ~0.91, which is harmless because we renormalize.
    logits=True:  the model outputs logits (heads trained with from_logits=True),
                  so a softmax is applied here.
    """

    def __init__(self, path, indices=None, logits=False):
        self.it = Interpreter(path, num_threads=2)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.h = int(self.inp["shape"][1])
        self.w = int(self.inp["shape"][2])
        self.scale, self.zero = self.out["quantization"]
        self.indices = indices
        self.logits = logits

    def probs(self, img):
        x = np.expand_dims(np.array(img.resize((self.w, self.h)), self.inp["dtype"]), 0)
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()
        raw = self.it.get_tensor(self.out["index"]).flatten().astype(np.float32)
        p = raw * self.scale + self.zero

        if self.logits:
            p = np.exp(p - p.max())

        if self.indices is not None:            # ImageNet -> fruit mask
            p = p[self.indices]

        s = p.sum()
        return p / s if s > 0 else np.full(len(p), 1.0 / len(p))


def load_dataset(root, names):
    xs, ys = [], []
    for ci, name in enumerate(names):
        files = sorted(glob.glob(os.path.join(root, name, "*")))
        if not files:
            raise SystemExit(f"no images for class {name!r} in {root}")
        for f in files:
            xs.append(Image.open(f).convert("RGB"))
            ys.append(ci)
    return xs, np.array(ys)


def predict(model, xs):
    out, times = [], []
    for im in xs:
        t = time.perf_counter()
        out.append(model.probs(im))
        times.append((time.perf_counter() - t) * 1000.0)
    conf = np.array([p.max() for p in out])
    pred = np.array([p.argmax() for p in out])
    return pred, conf, np.array(times)


def calibrate_per_class(pred, conf, correct, folds, target_prec):
    th = np.ones(int(pred.max()) + 1)
    for c in range(len(th)):
        m = (pred == c) & folds
        if m.sum() == 0:
            continue
        best = 1.0
        for t in np.unique(conf[m]):
            acc_m = m & (conf >= t)
            if acc_m.sum() and correct[acc_m].mean() >= target_prec:
                best = float(t)
                break
        th[c] = best
    return th


def calibrate_global(pred, conf, correct, folds, target_prec):
    for t in np.unique(conf[folds]):
        if folds.sum() and (conf[folds] >= t).sum():
            acc_m = folds & (conf >= t)
            if correct[acc_m].mean() >= target_prec:
                return float(t)
    return 1.0


def run_cascade(pred_g, conf_g, pred_e, th):
    accept = conf_g >= (th[pred_g] if np.ndim(th) else th)
    return np.where(accept, pred_g, pred_e), accept


def mean_lat(esc):
    return LAT["gate"] + esc * (LAT["expert"] + LAT["gate"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--labels", default=None, help="labels.json for a fruit model")
    ap.add_argument("--imagenet", action="store_true", help="use ImageNet fruit mask")
    ap.add_argument("--gate", default="models/gate_ssm_ptq.tflite")
    ap.add_argument("--expert", default="models/expert_ssm_ptq.tflite")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--target", type=float, default=0.95)
    ap.add_argument("--lat-gate", type=float, default=None,
                    help="gate latency in ms (default: measured 3.68)")
    ap.add_argument("--lat-expert", type=float, default=None,
                    help="expert latency in ms (default: measured 8.14)")
    args = ap.parse_args()

    if not args.imagenet and not args.labels:
        raise SystemExit("pass --labels labels.json (fruit model) or --imagenet")

    if args.imagenet:
        names = list(IMAGENET_FRUITS)
        idx = [IMAGENET_FRUITS[n] for n in names]
        use_logits = False
    else:
        names = json.load(open(args.labels))
        idx = None
        use_logits = True

    xs, y = load_dataset(args.data, names)
    gate = Model(args.gate, idx, use_logits)
    expert = Model(args.expert, idx, use_logits)
    print(f"images={len(xs)} classes={names} gate={gate.w}x{gate.h} expert={expert.w}x{expert.h}")

    for _ in range(3):
        gate.probs(xs[0]); expert.probs(xs[0])

    pg, cg, tg = predict(gate, xs)
    pe, ce, te = predict(expert, xs)
    cg_ok, ce_ok = pg == y, pe == y

    if args.lat_gate is not None:
        LAT["gate"] = args.lat_gate
    if args.lat_expert is not None:
        LAT["expert"] = args.lat_expert
    if args.time:
        LAT["gate"], LAT["expert"] = float(tg.mean()), float(te.mean())
        print(f"measured: gate={LAT['gate']:.2f}ms expert={LAT['expert']:.2f}ms "
              f"(p95 {np.percentile(tg,95):.2f}/{np.percentile(te,95):.2f})")

    print(f"\n gate only   acc={(pg==y).mean()*100:6.2f}%  lat={LAT['gate']:6.2f}ms")
    print(f" expert only acc={(pe==y).mean()*100:6.2f}%  lat={LAT['expert']:6.2f}ms")

    rng = np.random.RandomState(0)
    folds = np.array_split(rng.permutation(len(xs)), 5)
    res = {k: [] for k in ["g_acc", "g_esc", "g_lat", "p_acc", "p_esc", "p_lat"]}
    ncls = len(names)

    for held in folds:
        cal = np.ones(len(xs), bool); cal[held] = False
        m = np.zeros(len(xs), bool); m[held] = True
        ths = [("g", calibrate_global(pg, cg, cg_ok, cal, args.target)),
               ("p", calibrate_per_class(pg, cg, cg_ok, cal, args.target))]
        for tag, th in ths:
            pred, acc = run_cascade(pg, cg, pe, th)
            esc = 1 - acc[m].mean()
            res[f"{tag}_acc"].append((pred[m] == y[m]).mean() * 100)
            res[f"{tag}_esc"].append(esc * 100)
            res[f"{tag}_lat"].append(mean_lat(esc))

    print(f"\n cascade (5-fold CV, target precision {args.target:.0%})")
    for tag, k in [("global threshold", "g"), ("per-class thresholds", "p")]:
        print(f"  {tag:22s} acc={np.mean(res[k+'_acc']):6.2f}%  "
              f"escalate={np.mean(res[k+'_esc']):5.1f}%  "
              f"mean_lat={np.mean(res[k+'_lat']):6.2f}ms")

    print("\n threshold sweep (global, in-sample)")
    print("   t     acc%   escalate%   mean_lat_ms")
    for t in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
        pred, acc = run_cascade(pg, cg, pe, t)
        print(f"  {t:4.2f}  {(pred==y).mean()*100:6.2f}  {(1-acc.mean())*100:8.1f}  "
              f"{mean_lat(1-acc.mean()):10.2f}")

    print("\n per-class gate accuracy")
    for i, n in enumerate(names):
        m = y == i
        print(f"  {n:12s} {100*(pg[m]==y[m]).mean():6.2f}%  conf={cg[m].mean():.3f}")


if __name__ == "__main__":
    main()
