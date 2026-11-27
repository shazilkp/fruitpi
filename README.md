# fruitpi

Five-class fruit classification on a **Raspberry Pi Zero 2 W** with a USB webcam,
INT8 TFLite models, and a two-model inference cascade.

Classes: `banana`, `lemon`, `orange`, `pineapple`, `strawberry`.

The point of the project is not the classifier itself — it is measuring what
inference actually costs on a 512 MB, in-order ARM board, and using that
measurement to design the pipeline.

---

## Results

All timings measured on the Pi Zero 2 W (Debian 13, aarch64, LiteRT 2.3.0 /
XNNPACK, INT8, 2 inference threads, `set_tensor + invoke`).

| model | input | size | mean latency |
|---|---|---|---|
| MobileNetV2 1.0 (baseline) | 224² | 3.5 MB | 67.1 ms |
| MobileNetV2 1.0, FP32 | 224² | 14 MB | 190.4 ms |
| **gate** (α=0.35) | 96² | 0.62 MB | **3.68 ms** |
| **expert** (α=0.5) | 128² | 0.97 MB | **8.14 ms** |

Cascade (gate first, expert only when the gate is unsure):

| config | accuracy (250 real photos) | escalation | mean latency |
|---|---|---|---|
| gate only | 99.2% | — | 3.68 ms |
| expert only | 100.0% | 100% | 8.14 ms |
| cascade, global threshold | 99.2% | 4.0% | 4.15 ms |
| **cascade, per-class thresholds** | **100.0%** | **2.4%** | **3.96 ms** |

Same accuracy as the expert at roughly half the latency. Per-class thresholds
matter: a global threshold stalls at 99.2% even when calibrated for 100%
accepted precision.

Other findings worth knowing:

* **Width and resolution dominate** latency on this board (67 → 16 → 4 ms), not
  architecture. `mobilenet_edgetpu` was **2.6× slower** than MobileNetV2 here
  because its blocks target the Edge TPU, not an in-order A53.
* **QAT is task-dependent.** On studio cut-outs, QAT recovered a 10-point
  post-training-quantization loss (89.98% → 100%). On fine-tuned real photos it
  *lost* 6 points (99.2% → 93.2%) because the short schedule did not converge.
  The deployed models use PTQ.
* **Data domain dominates accuracy.** A model trained on segmented studio images
  scored 100% in-distribution, then called a real pineapple `strawberry 99%`.
  A stock ImageNet model got that same image right.
* **The camera loop is capture-bound, not compute-bound.** At 640×480 the UVC
  cadence (62 ms/frame at 15 fps) dominates everything; at 320×240 capture costs
  ~3 ms and the gate runs in ~6.5 ms end-to-end.

---

## Repository layout

```
app.py                  Flask web UI: camera -> cascade -> annotated JPEG
install_app_service.sh  installs a systemd unit so the UI starts at boot
snap_test.py            incremental camera test (capture -> +gate -> +expert)
bench.py                per-model latency + predictions over an image folder
cascade_eval.py         per-class calibration, 5-fold CV, threshold sweep
add_class.py            prototype (few-shot) class addition — experimental
stream.py               plain MJPEG streamer, for camera/colour debugging
colab_fruit_pipeline.ipynb  training: datasets, MobileNetV2, PTQ/QAT, INT8 export
models/                 deployed INT8 models + class labels
samples/                five real photographs for quick evaluation
```

---

## Quick start on the Pi

```bash
sudo apt update && sudo apt install -y python3-venv v4l-utils
python3 -m venv ~/.venv && source ~/.venv/bin/activate
pip install ai-edge-litert numpy pillow opencv-python-headless flask

git clone https://github.com/<you>/fruitpi.git ~/fruitpi
cd ~/fruitpi

# single-frame sanity check (no web layer)
python3 snap_test.py --n 5 --gate models/gate_ssm_ptq.tflite \
    --labels models/gate_ssm_ptq_labels.json

# full cascade
python3 snap_test.py --n 10 --gate models/gate_ssm_ptq.tflite \
    --labels models/gate_ssm_ptq_labels.json \
    --expert models/expert_ssm_ptq.tflite --th 0.90

# web UI
python3 app.py --gate models/gate_ssm_ptq.tflite \
    --expert models/expert_ssm_ptq.tflite \
    --labels models/gate_ssm_ptq_labels.json --th 0.90
# open http://<pi-ip>:8000
```

Latency check without a camera:

```bash
python3 bench.py samples
```

Autostart:

```bash
sudo bash install_app_service.sh     # run from the directory holding the models
```

Two operational notes learned the hard way:

* **Boot with the camera unplugged, attach it afterwards.** On a marginal 5 V
  supply the board can fail to reach multi-user with a USB camera drawing
  inrush current at boot.
* The UVC device occasionally drops off the bus after repeated open/close
  cycles. `app.py` serves the last good frame and reopens the camera on the next
  request; `systemctl restart fruitapp` fixes anything worse.

---

## Training (Colab)

`colab_fruit_pipeline.ipynb` is self-contained: it downloads
[fruits-360](https://www.kaggle.com/datasets/moltean/fruits) and
[Fruit and Vegetables SSM](https://www.kaggle.com/datasets/shadikfaysal/fruit-and-vegetables-ssm),
normalises images to RGB, fine-tunes MobileNetV2 (α=0.35 @ 96² and α=0.5 @ 128²),
optionally applies QAT, and exports INT8 `.tflite` files plus class labels.

```python
train_qat_export(alpha=0.35, img=96,  name="gate_ssm",   mode="ptq")
train_qat_export(alpha=0.5,  img=128, name="expert_ssm", mode="ptq")
```

The exported graph accepts raw `uint8` pixels and normalises internally, so the
Pi side needs no preprocessing beyond a resize.

---

## Notes on the cascade

`E[latency] = L_gate + P(escalate) × (L_expert + L_gate)`

Thresholds are calibrated **per class** on 4/5 of the labelled data to reach a
target precision on accepted samples, then evaluated on the held-out fifth.
A single global threshold degenerates to "never escalate" once overall
precision already clears the target — that is the ablation behind the design.

---

## Limitations

* Camera-domain accuracy is not measured; evaluation uses product photography.
* Calibration and evaluation share the same 250-image split (via 5-fold CV).
* Sustained runs are limited by supply stability; a powered USB hub is required
  for long camera sessions.
* The few-shot `add_class.py` works at 96% (k=5) on trained categories but does
  not generalise to unseen classes with a task-specialised embedding.

---

## Credits

Structure and hardware setup follow
[driedler/rpi0_tflite_picamera](https://github.com/driedler/rpi0_tflite_picamera)
(a Pi Zero 1 project on Python 3.7 / `picamera`). This repository targets
Raspberry Pi Zero 2 W on current Raspberry Pi OS with LiteRT.
