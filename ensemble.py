# =============================================================================
# Alzheimer's Detection — Ensemble Model
# Combines: MobileNetV2 (LukeCheugh MRI) + EfficientNetB0 (OASIS MRI)
# FIXED: Correct preprocessing for each model
#   MobileNetV2    → rescale=1./255
#   EfficientNetB0 → preprocess_input (EfficientNet's own normalization)
# =============================================================================

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess

from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, accuracy_score
)

# ── Config ────────────────────────────────────────────────────────────────────
MOBILENET_PATH    = "models/mobilenet_model.h5"
EFFICIENTNET_PATH = "models/efficientnet_model.h5"
IMAGE_SIZE        = (224, 224)

# Class labels — both models use same mapping
CLASS_NAMES = {0: "Alzheimer", 1: "Normal"}

# Weighted average — MobileNetV2 gets higher weight (94% vs 77% accuracy)
MOBILENET_WEIGHT    = 0.8  # Increased weight to stop EfficientNet from dominating
EFFICIENTNET_WEIGHT = 0.2

# ── Load Both Models ──────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  Loading Both Models")
print("="*55)

print("\n   Loading MobileNetV2...")
mobilenet_model = load_model(MOBILENET_PATH)
print(f"   ✅ MobileNetV2 loaded → {MOBILENET_PATH}")

print("\n   Loading EfficientNetB0...")
efficientnet_model = load_model(EFFICIENTNET_PATH)
print(f"   ✅ EfficientNetB0 loaded → {EFFICIENTNET_PATH}")

# ── Preprocessing Functions ───────────────────────────────────────────────────
# KEY FIX: Each model needs its own preprocessing
def preprocess_for_mobilenet(img_array):
    """
    MobileNetV2 was trained with rescale=1./255
    So divide pixels by 255 to get values between 0 and 1
    """
    return img_array / 255.0

def preprocess_for_efficientnet(img_array):
    """
    EfficientNetB0 was trained with preprocess_input
    Uses its own normalization formula — NOT rescale=1./255
    """
    return efficientnet_preprocess(img_array.copy())

# ── Single Image Prediction Function ─────────────────────────────────────────
def predict_single_image(img_path):
    """
    Takes an image path and returns ensemble prediction.
    This is the MAIN function used by Flask app.
    """
    # Load and resize image
    img       = image.load_img(img_path, target_size=IMAGE_SIZE)
    img_array = image.img_to_array(img)
    img_batch = np.expand_dims(img_array, axis=0)  # (1, 224, 224, 3)

    # KEY FIX: Preprocess separately for each model
    mobilenet_input    = preprocess_for_mobilenet(img_batch.copy())
    efficientnet_input = preprocess_for_efficientnet(img_batch.copy())

    # Get predictions from each model
    mobilenet_pred    = float(mobilenet_model.predict(mobilenet_input,       verbose=0)[0][0])
    efficientnet_pred = float(efficientnet_model.predict(efficientnet_input, verbose=0)[0][0])

    # Weighted average ensemble
    ensemble_score = (MOBILENET_WEIGHT    * mobilenet_pred +
                      EFFICIENTNET_WEIGHT * efficientnet_pred)

    # Final decision
    predicted_class = CLASS_NAMES[1] if ensemble_score >= 0.45 else CLASS_NAMES[0]
    confidence      = ensemble_score if ensemble_score >= 0.45 else 1 - ensemble_score

    return {
        "mobilenet_pred"        : round(mobilenet_pred,    4),
        "efficientnet_pred"     : round(efficientnet_pred, 4),
        "ensemble_score"        : round(ensemble_score,    4),
        "predicted_class"       : predicted_class,
        "confidence_percent"    : round(confidence * 100,          2),
        "alzheimer_probability" : round((1 - ensemble_score) * 100, 2),
        "normal_probability"    : round(ensemble_score * 100,       2),
    }

# ── Test on sample images from all folders ────────────────────────────────────
print("\n" + "="*55)
print("  Testing Ensemble on Sample Images")
print("="*55)

test_dirs = {
    "LukeCheugh MRI — Alzheimer" : "data/MRI/Alzheimer/",
    "LukeCheugh MRI — Normal"    : "data/MRI/Normal/",
    "OASIS MRI — Alzheimer"      : "data/OASIS/Alzheimer/",
    "OASIS MRI — Normal"         : "data/OASIS/Normal/",
}

all_true = []
all_pred = []

for label, folder in test_dirs.items():
    if not os.path.exists(folder):
        print(f"\n   ⚠️  Folder not found: {folder} — skipping")
        continue

    imgs = [f for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))][:5]

    if not imgs:
        print(f"\n   ⚠️  No images in {folder}")
        continue

    true_label = "Alzheimer" if "Alzheimer" in label else "Normal"

    print(f"\n   Testing : {label}")
    print(f"   {'Image':<35} {'MobileNet':>10} {'EfficientNet':>13} {'Ensemble':>10} {'Result':>14}")
    print("   " + "-"*85)

    for img_name in imgs:
        img_path = os.path.join(folder, img_name)
        result   = predict_single_image(img_path)
        correct  = "✅" if result["predicted_class"] == true_label else "❌"

        print(f"   {img_name:<35} "
              f"{result['mobilenet_pred']:>9.3f}  "
              f"{result['efficientnet_pred']:>12.3f}  "
              f"{result['ensemble_score']:>9.3f}  "
              f"{result['predicted_class']:>10} {correct}")

        all_true.append(0 if true_label == "Alzheimer" else 1)
        all_pred.append(0 if result["predicted_class"] == "Alzheimer" else 1)

# ── Overall Test Results ──────────────────────────────────────────────────────
if all_true:
    print("\n" + "="*55)
    print("  Overall Ensemble Test Results")
    print("="*55)

    acc  = accuracy_score(all_true, all_pred)
    prec = precision_score(all_true, all_pred, zero_division=0)
    rec  = recall_score(all_true, all_pred, zero_division=0)
    f1   = 2 * prec * rec / (prec + rec + 1e-8)

    correct = sum(1 for t, p in zip(all_true, all_pred) if t == p)

    print(f"\n   Total images tested : {len(all_true)}")
    print(f"   Correct predictions : {correct}")
    print(f"   Accuracy            : {acc  * 100:.1f}%")
    print(f"   Precision           : {prec * 100:.1f}%")
    print(f"   Recall              : {rec  * 100:.1f}%")
    print(f"   F1 Score            : {f1   * 100:.1f}%")

    # Confusion matrix
    cm           = confusion_matrix(all_true, all_pred)
    target_names = ["Alzheimer", "Normal"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Ensemble Model — Results", fontsize=14, fontweight="bold")

    # Confusion matrix plot
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        ax=axes[0],
        linewidths=0.5,
        linecolor="white"
    )
    axes[0].set_title("Confusion Matrix")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    # Model accuracy comparison bar chart
    models     = ["MobileNetV2\n(LukeCheugh)", "EfficientNetB0\n(OASIS)", "Ensemble\n(Combined)"]
    accuracies = [94, 77, round(acc * 100, 1)]
    colors     = ["#2196F3", "#FF5722", "#4CAF50"]

    bars = axes[1].bar(models, accuracies, color=colors,
                       width=0.5, edgecolor="white", linewidth=1.5)
    axes[1].set_title("Model Accuracy Comparison")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim([0, 100])
    axes[1].grid(axis="y", alpha=0.3)
    for bar, a in zip(bars, accuracies):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{a}%", ha="center", fontweight="bold"
        )

    plt.tight_layout()
    chart_path = "models/ensemble_results.png"
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\n   Chart saved → {chart_path}")

# ── Ensemble Strategy Summary ─────────────────────────────────────────────────
print("\n" + "="*55)
print("  Ensemble Strategy")
print("="*55)
print(f"""
   Method  : Weighted Average Ensemble

   Model 1 : MobileNetV2    weight={MOBILENET_WEIGHT}  accuracy=94%
   Model 2 : EfficientNetB0 weight={EFFICIENTNET_WEIGHT}  accuracy=77%

   Preprocessing (KEY):
     MobileNetV2    → pixel / 255.0
     EfficientNetB0 → efficientnet.preprocess_input()

   Formula:
     Score = ({MOBILENET_WEIGHT} × MobileNetV2) + ({EFFICIENTNET_WEIGHT} × EfficientNetB0)
     Score >= 0.5 → Normal
     Score  < 0.5 → Alzheimer
""")

print("="*55)
print("✅ Ensemble Complete!")
print("="*55)
print("""
── Next Steps ───────────────────────────────────────
   ✅ Step 1 DONE : MobileNetV2    on MRI dataset
   ✅ Step 2 DONE : EfficientNetB0 on OASIS dataset
   ✅ Step 3 DONE : ensemble.py    combining both
   🔜 Step 4 NEXT : app.py         Flask web app
────────────────────────────────────────────────────
""")