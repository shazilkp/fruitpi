# %% [markdown]
# # Fruit classifier on Pi Zero 2 W — Colab training pipeline
#
# Run the blocks in order. Models are written to Google Drive so a disconnect
# does not lose work.
#
# Block 1 setup -> 2 datasets -> 3 eval helper -> 4 train/export -> 5 train pair
# -> 6 domain-gap table -> 7 try your own photos

# %% [markdown]
# ## Block 1 — Setup

# %%
!pip -q install tensorflow-model-optimization

import os, json, glob, shutil, random
import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot
from google.colab import drive
from PIL import Image, ImageOps

drive.mount("/content/drive")
OUT = "/content/drive/MyDrive/fruit5"
os.makedirs(OUT, exist_ok=True)

tf.keras.utils.set_random_seed(0)
CLASSES = ["banana", "lemon", "orange", "pineapple", "strawberry"]
print(tf.__version__, "| output dir:", OUT)


# %% [markdown]
# ## Block 2 — Datasets
#
# `data_ssm`     real photos, 500 train / 50 val / 50 test per class (primary)
# `data_studio`  Fruits-360 white-background cut-outs (comparison only)

# %%
def find_dir(*patterns):
    for p in patterns:
        hits = glob.glob(p, recursive=True)
        if hits:
            return sorted(hits)[0]
    return None


import kagglehub
SSM = kagglehub.dataset_download("shadikfaysal/fruit-and-vegetables-ssm")
print("SSM:", SSM, os.listdir(SSM))

MAP = {"Banana": "banana", "Green Lemon": "lemon", "Orange": "orange",
       "Pineapple": "pineapple", "Strawberry": "strawberry"}
SPLITS = [("train", "train"), ("validation", "val"), ("test", "test")]

shutil.rmtree("data_ssm", ignore_errors=True)
for src, dst in SPLITS:
    for s, d in MAP.items():
        os.makedirs(f"data_ssm/{dst}/{d}", exist_ok=True)
        for f in os.listdir(f"{SSM}/{src}/{s}"):
            shutil.copy(f"{SSM}/{src}/{s}/{f}", f"data_ssm/{dst}/{d}/{f}")

for dst in ["train", "val", "test"]:
    print(dst, {d: len(os.listdir(f"data_ssm/{dst}/{d}")) for d in MAP.values()})


# %%
F360 = find_dir("/kaggle/input/**/fruits-360_100x100/fruits-360",
                os.path.expanduser("~/.cache/kagglehub/**/fruits-360_100x100/fruits-360"))
print("Fruits-360:", F360)

if F360:
    def studio_label(d):
        s = d.lower()
        if "pepper" in s or "tomato" in s or "peeled" in s:
            return None
        for key in CLASSES:
            if s.startswith(key):
                return key
        return None

    random.seed(0)
    shutil.rmtree("data_studio", ignore_errors=True)
    for split, mode in [("Training", "train"), ("Test", "test")]:
        for d in sorted(os.listdir(f"{F360}/{split}")):
            lab = studio_label(d)
            if not lab:
                continue
            files = sorted(os.listdir(f"{F360}/{split}/{d}"))
            random.shuffle(files)
            for i, f in enumerate(files):
                sub = mode
                if mode == "train" and i < int(0.15 * len(files)):
                    sub = "val"
                dst = f"data_studio/{sub}/{lab}"
                os.makedirs(dst, exist_ok=True)
                shutil.copy(f"{F360}/{split}/{d}/{f}", f"{dst}/{d}__{f}")
    print("studio:", {s: {c: len(os.listdir(f'data_studio/{s}/{c}')) for c in CLASSES}
                      for s in ["train", "val", "test"]})


# %% [markdown]
# ## Block 2c — Normalise images to RGB
#
# Part of the SSM set is grayscale/CMYK or corrupt, which makes
# `image_dataset_from_directory` fail with "Number of channels requested does
# not match input". This writes a clean copy as RGB JPEG.

# %%
def sanitize(src_root, dst_root, classes):
    shutil.rmtree(dst_root, ignore_errors=True)
    bad = []
    for split in ["train", "val", "test"]:
        for c in classes:
            s_dir, d_dir = f"{src_root}/{split}/{c}", f"{dst_root}/{split}/{c}"
            os.makedirs(d_dir, exist_ok=True)
            for f in os.listdir(s_dir):
                try:
                    im = Image.open(f"{s_dir}/{f}").convert("RGB")
                    im.save(f"{d_dir}/{os.path.splitext(f)[0]}.jpg", "JPEG", quality=95)
                except Exception as e:
                    bad.append((f"{s_dir}/{f}", str(e)[:60]))
    print("unreadable:", len(bad))
    for b in bad[:5]:
        print("  ", b)


sanitize("data_ssm", "data_ssm_rgb", CLASSES)
for split in ["train", "val", "test"]:
    print(split, {c: len(os.listdir(f"data_ssm_rgb/{split}/{c}")) for c in CLASSES})


# %% [markdown]
# ## Block 3 — Evaluate an exported model on a folder
#
# Models have `from_logits=True` heads, so the softmax happens here.

# %%
_MODELS = {}


def make_interp(path, threads=2):
    """ai_edge_litert on the Pi, tf.lite in Colab."""
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter(path, num_threads=threads)
    except ImportError:
        return tf.lite.Interpreter(model_path=path, num_threads=threads)


def eval_tflite(path, data_dir, labels, verbose=False):
    if path not in _MODELS:
        it = make_interp(path, 2)
        it.allocate_tensors()
        _MODELS[path] = it
    it = _MODELS[path]

    ii, oo = it.get_input_details()[0], it.get_output_details()[0]
    h, w = int(ii["shape"][1]), int(ii["shape"][2])
    s, z = oo["quantization"]

    ok = tot = 0
    for ci, c in enumerate(labels):
        for f in sorted(glob.glob(f"{data_dir}/{c}/*")):
            x = np.array(Image.open(f).convert("RGB").resize((w, h)), ii["dtype"])[None]
            it.set_tensor(ii["index"], x)
            it.invoke()
            p = (it.get_tensor(oo["index"]).flatten().astype(np.float32) - z) * s
            pred = int(np.exp(p - p.max()).argmax())
            ok += int(pred == ci)
            tot += 1
            if verbose and pred != ci:
                print("  miss:", f, "->", labels[pred])
    return 100 * ok / max(tot, 1)


# %% [markdown]
# ## Block 4 — Train + optional QAT + INT8 export
#
# Four things in here are load-bearing:
# * `base.output` is used as a tensor, so no nested Keras Model exists and
#   `tfmot.quantize_model` works.
# * Every base layer is frozen explicitly; in a flat graph `base.trainable`
#   does not propagate, and unfrozen BatchNorm would wreck the pretrained stats.
# * Normalization lives in the dataset pipeline; the exported TFLite takes raw
#   `uint8` pixels and maps them internally.
# * Fine-tuning skips BatchNorm, which is what keeps training stable on small
#   real-photo sets.

# %%
def train_qat_export(alpha, img, name, mode="qat", data_dir="data_ssm_rgb",
                     epochs_head=5, epochs_ft=2, epochs_qat=2, qat_lr=1e-5):
    tr = tf.keras.utils.image_dataset_from_directory(
        f"{data_dir}/train", image_size=(img, img), batch_size=32, label_mode="int")
    va = tf.keras.utils.image_dataset_from_directory(
        f"{data_dir}/val", image_size=(img, img), batch_size=32, label_mode="int")
    te = tf.keras.utils.image_dataset_from_directory(
        f"{data_dir}/test", image_size=(img, img), batch_size=32,
        label_mode="int", shuffle=False)

    classes = tr.class_names
    n = {c: len(os.listdir(f"{data_dir}/train/{c}")) for c in classes}
    total, ncls = sum(n.values()), len(classes)
    cw = {i: total / (ncls * n[c]) for i, c in enumerate(classes)}
    print(name, classes)

    def prep(ds):
        return ds.map(
            lambda x, y: (tf.keras.applications.mobilenet_v2.preprocess_input(
                tf.cast(x, tf.float32)), y),
            num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

    tr_p, va_p, te_p = prep(tr), prep(va), prep(te)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(img, img, 3), include_top=False, weights="imagenet", alpha=alpha)
    for l in base.layers:
        l.trainable = False

    x = base.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    m = tf.keras.Model(base.input, tf.keras.layers.Dense(ncls)(x))

    assert not any(isinstance(l, tf.keras.Model) for l in m.layers), "nested model"

    loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss, metrics=["accuracy"])
    m.fit(tr_p, validation_data=va_p, epochs=epochs_head, class_weight=cw)
    print(f"{name} float val:  {m.evaluate(va_p, verbose=0)[1]:.4f}")
    print(f"{name} float test: {m.evaluate(te_p, verbose=0)[1]:.4f}")

    if epochs_ft > 0:
        for l in base.layers:
            l.trainable = False
        for l in base.layers[-int(len(base.layers) * 0.33):]:
            if not isinstance(l, tf.keras.layers.BatchNormalization):
                l.trainable = True
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss=loss, metrics=["accuracy"])
        m.fit(tr_p, validation_data=va_p, epochs=epochs_ft, class_weight=cw)
        print(f"{name} float val after ft: {m.evaluate(va_p, verbose=0)[1]:.4f}")

    target = m
    if mode == "qat":
        target = tfmot.quantization.keras.quantize_model(m)
        target.compile(optimizer=tf.keras.optimizers.Adam(qat_lr), loss=loss,
                       metrics=["accuracy"])
        target.fit(tr_p, validation_data=va_p, epochs=epochs_qat, class_weight=cw)
        print(f"{name} QAT val:    {target.evaluate(va_p, verbose=0)[1]:.4f}")
        print(f"{name} QAT test:   {target.evaluate(te_p, verbose=0)[1]:.4f}")

    def rep():
        for xb, _ in tr.take(200):
            yield [tf.keras.applications.mobilenet_v2.preprocess_input(
                tf.cast(xb, tf.float32))]

    conv = tf.lite.TFLiteConverter.from_keras_model(target)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.uint8
    conv.inference_output_type = tf.uint8
    tflite = conv.convert()

    path = f"{OUT}/{name}.tflite"
    open(path, "wb").write(tflite)
    json.dump(classes, open(f"{OUT}/{name}_labels.json", "w"))

    acc = eval_tflite(path, f"{data_dir}/test", classes)
    print(f"{name} [{mode}] {len(tflite)/1e6:.2f}MB int8 test: {acc:.2f}%")
    print(f"saved: {path}")
    return m, path


# %% [markdown]
# ## Block 5 — Train the pair on real photos

# %%
m_gate, p_gate = train_qat_export(
    alpha=0.35, img=96, name="gate_ssm", mode="qat",
    data_dir="data_ssm_rgb", epochs_head=5, epochs_ft=2)

# %%
m_exp, p_exp = train_qat_export(
    alpha=0.5, img=128, name="expert_ssm", mode="qat",
    data_dir="data_ssm_rgb", epochs_head=5, epochs_ft=2)


# %% [markdown]
# ## Block 6 — Domain-gap comparison
#
# Studio-trained vs real-trained, both evaluated on the real test set.

# %%
studio = f"{OUT}/expert_05_128_qat.tflite"
real = f"{OUT}/expert_ssm.tflite"

if os.path.exists(studio):
    print("studio-trained on real photos :",
          f"{eval_tflite(studio, 'data_ssm_rgb/test', CLASSES):.2f}%")
print("real-trained on real photos   :",
      f"{eval_tflite(real, 'data_ssm_rgb/test', CLASSES):.2f}%")
if F360 and os.path.exists("data_studio/test"):
    print("real-trained on studio photos :",
          f"{eval_tflite(real, 'data_studio/test', CLASSES):.2f}%")
    print("studio-trained on studio      :",
          f"{eval_tflite(studio, 'data_studio/test', CLASSES):.2f}%")


# %% [markdown]
# ## Block 7 — Try your own uploaded photos

# %%
from google.colab import files

up = files.upload()

MODEL = f"{OUT}/expert_ssm.tflite"
labels = json.load(open(f"{OUT}/expert_ssm_labels.json"))

it = make_interp(MODEL, 2)
it.allocate_tensors()
ii, oo = it.get_input_details()[0], it.get_output_details()[0]
h, w = int(ii["shape"][1]), int(ii["shape"][2])
s, z = oo["quantization"]

for name in up:
    im = ImageOps.exif_transpose(Image.open(name)).convert("RGB")
    x = np.array(im.resize((w, h)), ii["dtype"])[None]
    it.set_tensor(ii["index"], x)
    it.invoke()
    p = (it.get_tensor(oo["index"]).flatten().astype(np.float32) - z) * s
    p = np.exp(p - p.max()); p /= p.sum()
    top = p.argsort()[-3:][::-1]
    print(f"{name:30s} " + ", ".join(f"{labels[k]} {p[k]*100:.1f}%" for k in top))
