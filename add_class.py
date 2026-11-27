"""Add a fruit class on-device without training (prototype / nearest-mean).

The backbone is frozen; a class is represented by the mean of its L2-normalised
embeddings. Adding a class is one mean over a handful of shots.

Examples
    # capture 10 shots of a new fruit ('mango') from the camera
    python3 add_class.py --add mango --shots 10

    # or build it from a folder of images
    python3 add_class.py --add mango --from-dir ~/shots/mango

    # classify every image in a folder
    python3 add_class.py --classify ~/exp/real_out_640

    # k-shot curve on a labelled folder (<dir>/<class>/*.jpg)
    python3 add_class.py --eval ~/exp/cam --ks 1,5,10,20

Prototypes live in prototypes.npz next to this script.
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

HERE = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.join(HERE, "prototypes.npz")
EMBED = os.path.join(HERE, "models", "gate_ssm_ptq_embed.tflite")
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# ---------------------------------------------------------------- embedding
class Embedder:
    def __init__(self, path):
        self.it = Interpreter(path, num_threads=2)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.h = int(self.inp["shape"][1])
        self.w = int(self.inp["shape"][2])
        self.f32 = self.inp["dtype"] == np.float32

    def __call__(self, bgr):
        x = cv2.cvtColor(cv2.resize(bgr, (self.w, self.h)), cv2.COLOR_BGR2RGB)
        x = x.astype(np.float32)
        if self.f32:
            x = x / 127.5 - 1.0
        self.it.set_tensor(self.inp["index"], x[None].astype(self.inp["dtype"]))
        self.it.invoke()
        v = self.it.get_tensor(self.out["index"]).flatten().astype(np.float32)
        n = np.linalg.norm(v)
        return v / n if n > 0 else v


# ---------------------------------------------------------------- storage
def load_protos():
    if not os.path.exists(PROTO):
        return [], np.zeros((0, 1280), np.float32)
    d = np.load(PROTO, allow_pickle=True)
    return list(d["classes"]), d["vectors"].astype(np.float32)


def save_protos(classes, vectors):
    np.savez(PROTO, classes=np.array(classes, dtype=object), vectors=vectors)
    print(f"saved {len(classes)} classes -> {PROTO} "
          f"({vectors.nbytes/1024:.1f} KB)")


# ---------------------------------------------------------------- camera
def open_cam(index=0, w=320, h=240, fps=30):
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(5):
        cap.grab()
    return cap


def capture_shots(shots):
    cap = open_cam()
    if not cap.isOpened():
        sys.exit("camera did not open")
    print(f"capturing {shots} shots — hold the fruit, press SPACE (needs a display)")
    got = []
    while len(got) < shots:
        ok, f = cap.read()
        if not ok:
            continue
        show = f.copy()
        cv2.putText(show, f"{len(got)}/{shots}  SPACE=capture  Q=quit", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imshow("add class", show)
        k = cv2.waitKey(1) & 0xFF
        if k == 32:
            got.append(f)
        elif k == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    return got


# ---------------------------------------------------------------- commands
def cmd_add(args):
    emb = Embedder(args.embed)
    classes, vectors = load_protos()

    if args.from_dir:
        files = sorted(f for f in glob.glob(f"{args.from_dir}/*") if f.lower().endswith(EXTS))
        imgs = [cv2.imread(f) for f in files]
        imgs = [i for i in imgs if i is not None]
        print(f"{len(imgs)} images from {args.from_dir}")
    else:
        imgs = capture_shots(args.shots)

    if not imgs:
        sys.exit("no images")

    E = np.stack([emb(i) for i in imgs])
    mean = E.mean(0)
    mean /= np.linalg.norm(mean) + 1e-9

    if args.add in classes:
        vectors[classes.index(args.add)] = mean
        print(f"updated '{args.add}' from {len(imgs)} shots")
    else:
        classes.append(args.add)
        vectors = np.vstack([vectors, mean[None]]) if len(vectors) else mean[None]
        print(f"added '{args.add}' from {len(imgs)} shots")

    save_protos(classes, vectors)

    # how separable is it from the other classes?
    if len(vectors) > 1:
        others = np.delete(vectors, classes.index(args.add), axis=0)
        if len(others):
            print(f"  max cosine to another prototype: {(others @ mean).max():.3f}")


def cmd_classify(args):
    emb = Embedder(args.embed)
    classes, vectors = load_protos()
    if not classes:
        sys.exit("no prototypes yet — run --add first")

    files = sorted(f for f in glob.glob(f"{args.classify}/*") if f.lower().endswith(EXTS))
    for f in files:
        img = cv2.imread(f)
        if img is None:
            continue
        v = emb(img)
        s = vectors @ v
        order = np.argsort(s)[::-1][:2]
        best = s[order[0]]
        tag = "unknown" if best < args.threshold else classes[order[0]]
        print(f"{os.path.basename(f)[:26]:26s} {tag:10s} "
              f"({classes[order[0]]} {s[order[0]]:.3f}, "
              f"{classes[order[1]]} {s[order[1]]:.3f})")


def cmd_eval(args):
    """k-shot curve: first k images per class are support, the rest are queries."""
    emb = Embedder(args.embed)
    ks = [int(k) for k in args.ks.split(",")]
    cls = sorted(d for d in os.listdir(args.eval) if os.path.isdir(f"{args.eval}/{d}"))
    cache = {}
    for c in cls:
        files = sorted(f for f in glob.glob(f"{args.eval}/{c}/*") if f.lower().endswith(EXTS))
        embs = []
        for f in files:
            img = cv2.imread(f)
            if img is not None:
                embs.append(emb(img))
        cache[c] = np.stack(embs) if embs else np.zeros((0, 1280), np.float32)
        print(f"{c}: {len(embs)} images")

    for k in ks:
        protos, names = [], []
        for c in cls:
            if len(cache[c]) < k + 1:
                continue
            names.append(c)
            p = cache[c][:k].mean(0)
            protos.append(p / (np.linalg.norm(p) + 1e-9))
        if not names:
            continue
        P = np.stack(protos)
        ok = tot = 0
        for ci, c in enumerate(names):
            q = cache[c][k:]
            if not len(q):
                continue
            pred = (q @ P.T).argmax(1)
            ok += int((pred == ci).sum())
            tot += len(q)
        print(f"k={k:2d}  acc={100*ok/max(tot,1):5.1f}%  (n={tot}, {len(names)} classes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", default=EMBED)
    ap.add_argument("--add", metavar="NAME")
    ap.add_argument("--shots", type=int, default=10)
    ap.add_argument("--from-dir")
    ap.add_argument("--classify", metavar="DIR")
    ap.add_argument("--eval", metavar="DIR")
    ap.add_argument("--ks", default="1,5,10,20")
    ap.add_argument("--threshold", type=float, default=0.75)
    args = ap.parse_args()

    if args.add:
        cmd_add(args)
    elif args.classify:
        cmd_classify(args)
    elif args.eval:
        cmd_eval(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
