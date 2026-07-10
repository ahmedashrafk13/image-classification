"""
Flask web server for the Galaxy Morphology Classifier.
Serves the frontend and exposes a REST API for inference.

Routes:
  GET  /                  serve the UI
  GET  /api/status        model load state, checkpoint info
  GET  /api/classes       class names + descriptions
  POST /api/predict       multipart image → JSON predictions
  POST /api/reload        re-scan checkpoints directory and reload
"""

import io
import json
import os

import torch
from flask import Flask, jsonify, render_template, request, send_from_directory, abort
from PIL import Image

from src.dataset import CLASS_NAMES, NUM_CLASSES, get_transforms
from src.model import build_model
from src.tta import tta_logits

app = Flask(
    __name__,
    template_folder="web/templates",
    static_folder="web/static",
)

CHECKPOINTS_DIR = os.path.join("results", "checkpoints")
PLOTS_DIR       = os.path.join("results", "plots")
# Candidate checkpoints, in preference order for tie-breaking only. The actual
# selection picks whichever of these exists with the highest recorded val_acc —
# so the best model is always served regardless of which experiment produced it.
CHECKPOINT_CANDIDATES = ["exp1_best.pth", "exp2_best.pth", "exp3_best.pth"]

EXP_LABELS = {
    "exp1": "Exp 1 — Baseline",
    "exp2": "Exp 2 — Adv Augmentation",
    "exp3": "Exp 3 — Progressive",
}

# Final test-set results for each experiment (from the training run). These
# drive the "Model Performance" section of the UI; the plot files live in
# results/plots/ and are served via /plots/<file>.
EXPERIMENTS = [
    {
        "id": "exp1",
        "name": "Baseline",
        "subtitle": "Head-only · basic aug · StepLR",
        "test_acc": 45.10,
        "macro_auc": 0.873,
        "trainable": "1.2%",
        "best": False,
        "plots": {
            "curves":    "exp1_baseline_curves.png",
            "confusion": "exp1_baseline_confusion.png",
            "auc":       "exp1_baseline_auc.png",
        },
    },
    {
        "id": "exp2",
        "name": "Advanced Augmentation",
        "subtitle": "Fine-tune · heavy aug · CosineAnnealingLR",
        "test_acc": 76.38,
        "macro_auc": 0.966,
        "trainable": "94.0%",
        "best": True,
        "plots": {
            "curves":    "exp2_adv_aug_curves.png",
            "confusion": "exp2_adv_aug_confusion.png",
            "auc":       "exp2_adv_aug_auc.png",
        },
    },
    {
        "id": "exp3",
        "name": "Progressive Unfreezing",
        "subtitle": "OneCycleLR · Mixup · RandAugment",
        "test_acc": 73.68,
        "macro_auc": 0.958,
        "trainable": "up to 100%",
        "best": False,
        "plots": {
            "curves":    "exp3_progressive_curves.png",
            "confusion": "exp3_progressive_confusion.png",
            "auc":       "exp3_progressive_auc.png",
        },
    },
]

CLASS_DESCRIPTIONS = [
    "Irregular structure showing signs of gravitational disturbance or tidal interaction.",
    "Two or more galaxies actively in the process of merging together.",
    "Elliptical galaxy with a perfectly round, featureless smooth luminosity profile.",
    "Slightly elongated elliptical galaxy — between round and cigar-shaped smooth.",
    "Highly elongated smooth galaxy resembling a cigar or edge-on lens.",
    "Spiral galaxy featuring a prominent straight stellar bar through its nucleus.",
    "Spiral galaxy with tightly wound arms and no central bar structure.",
    "Spiral galaxy with loosely wound, wide-open arms and no central bar.",
    "Thin disk galaxy viewed edge-on, lacking a prominent central bulge component.",
    "Edge-on disk galaxy with a clearly visible boxy or rounded central bulge.",
]

_model = None
_device = None
_model_info: dict = {"loaded": False}
# Temperature for calibrated confidences (analyze.py fits it on the validation
# set and writes results/calibration.json). T=1.0 — plain softmax — until then.
_temperature = 1.0


def _load_temperature() -> float:
    path = os.path.join("results", "calibration.json")
    try:
        with open(path) as f:
            return float(json.load(f)["temperature"])
    except (OSError, KeyError, ValueError):
        return 1.0


def try_load_model() -> bool:
    global _model, _device, _model_info, _temperature

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    _temperature = _load_temperature()

    # Load every available candidate's metadata and rank by recorded val_acc,
    # so the strongest model wins even when it isn't the highest-numbered
    # experiment (e.g. Exp 2 outperforming Exp 3).
    found = []
    for name in CHECKPOINT_CANDIDATES:
        path = os.path.join(CHECKPOINTS_DIR, name)
        if not os.path.exists(path):
            continue
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            found.append((name, path, ckpt))
        except Exception as exc:
            print(f"[GalaxyNet] Failed to read {path}: {exc}")

    # Highest val_acc first; CHECKPOINT_CANDIDATES order breaks exact ties.
    found.sort(key=lambda item: float(item[2].get("val_acc", 0)), reverse=True)

    for name, path, ckpt in found:
        try:
            m = build_model(num_classes=NUM_CLASSES, freeze_mode="full")
            m.load_state_dict(ckpt["model_state"])
            m.to(_device).eval()
            _model = m
            _model_info = {
                "loaded": True,
                "checkpoint": name,
                "experiment": EXP_LABELS.get(name.replace("_best.pth", ""), name),
                "val_acc": round(float(ckpt.get("val_acc", 0)) * 100, 2),
                "epoch": ckpt.get("epoch"),
                "device": str(_device),
                "tta": "8-view dihedral",
                "calibrated": _temperature != 1.0,
                "temperature": round(_temperature, 3),
            }
            print(f"[GalaxyNet] Model loaded: {path} (val acc {_model_info['val_acc']}%)")
            return True
        except Exception as exc:
            print(f"[GalaxyNet] Failed to load {path}: {exc}")
            continue

    _model = None
    _model_info = {"loaded": False, "reason": "No checkpoint found in results/checkpoints/"}
    print("[GalaxyNet] No checkpoint found — run train.py first.")
    return False


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def api_status():
    return jsonify(_model_info)


@app.get("/plots/<path:filename>")
def serve_plot(filename):
    """Serve generated result plots from results/plots/."""
    if not os.path.exists(os.path.join(PLOTS_DIR, filename)):
        abort(404)
    return send_from_directory(PLOTS_DIR, filename)


@app.get("/api/experiments")
def api_experiments():
    """Experiment metrics + the subset of result plots that actually exist."""
    out = []
    for exp in EXPERIMENTS:
        available = {
            kind: f"/plots/{fname}"
            for kind, fname in exp["plots"].items()
            if os.path.exists(os.path.join(PLOTS_DIR, fname))
        }
        out.append({**exp, "plots": available})
    return jsonify(out)


@app.get("/api/classes")
def api_classes():
    return jsonify([
        {
            "id": i,
            "name": CLASS_NAMES[i],
            "description": CLASS_DESCRIPTIONS[i],
        }
        for i in range(NUM_CLASSES)
    ])


@app.post("/api/predict")
def api_predict():
    if _model is None:
        return jsonify({
            "error": "No trained model available. Run train.py to generate a checkpoint."
        }), 503

    if "image" not in request.files or not request.files["image"].filename:
        return jsonify({"error": "No image file provided."}), 400

    try:
        img_bytes = request.files["image"].read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        orig_size = img.size
    except Exception:
        return jsonify({"error": "Could not decode image. Upload PNG, JPG, or WEBP."}), 400

    transform = get_transforms("val", img_size=224)
    tensor = transform(img).unsqueeze(0).to(_device)

    # Average logits over the 8 dihedral views (galaxies have no preferred
    # orientation), then temperature-scale so confidences are calibrated.
    with torch.no_grad():
        logits = tta_logits(_model, tensor)
        probs = torch.softmax(logits / _temperature, dim=1)[0].cpu().tolist()

    ranked = sorted(range(NUM_CLASSES), key=lambda i: probs[i], reverse=True)

    predictions = [
        {
            "rank": rank + 1,
            "class_id": idx,
            "class_name": CLASS_NAMES[idx],
            "description": CLASS_DESCRIPTIONS[idx],
            "probability": round(probs[idx], 6),
            "pct": round(probs[idx] * 100, 2),
        }
        for rank, idx in enumerate(ranked)
    ]

    return jsonify({
        "predictions": predictions,
        "image_size": list(orig_size),
        "model_info": _model_info,
    })


@app.post("/api/reload")
def api_reload():
    ok = try_load_model()
    return jsonify(_model_info), 200 if ok else 503


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    try_load_model()
    print("[GalaxyNet] Starting on http://localhost:5000")
    app.run(debug=False, port=5000, host="0.0.0.0")
