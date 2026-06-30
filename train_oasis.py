# =============================================================================
# Alzheimer's Detection using OASIS MRI Dataset
# Model: EfficientNetB0 (Transfer Learning)
# FIXED VERSION:
#   - No fine tuning phase (was destroying the model)
#   - Base fully frozen (stable training)
#   - Lower learning rate (1e-3 warmup trick for EfficientNet)
#   - Smaller batch size (32)
#   - More epochs with higher patience
# =============================================================================

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import (
    GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras import regularizers

from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, accuracy_score
)
from sklearn.utils.class_weight import compute_class_weight

# ── Reproducibility ───────────────────────────────────────────────────────────
tf.random.set_seed(42)
np.random.seed(42)

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR        = "data/OASIS/"
MODEL_SAVE_DIR  = "models/"
MODEL_SAVE_PATH = os.path.join(MODEL_SAVE_DIR, "efficientnet_model.h5")

IMAGE_SIZE       = (224, 224)
BATCH_SIZE       = 32        # reduced from 64 — more stable for EfficientNet
EPOCHS           = 15        # more epochs — frozen base learns head properly
LR               = 1e-3     # higher LR works better when base is fully frozen
VAL_SPLIT        = 0.2

STEPS_PER_EPOCH  = 300      # 300 x 32 = 9600 images per epoch
VALIDATION_STEPS = 80

os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# ── Data Generators ───────────────────────────────────────────────────────────
# KEY FIX: Use EfficientNet's own preprocess_input instead of rescale=1/255
# EfficientNetB0 expects pixel values in [0, 255] range with its own normalization
print("\n" + "="*55)
print("  STEP 1: Loading OASIS Dataset")
print("="*55)

def preprocess_fn(img):
    return preprocess_input(img)

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_fn,
    validation_split=VAL_SPLIT,
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest"
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_fn,
    validation_split=VAL_SPLIT
)

train_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training",
    shuffle=True,
    seed=42
)

val_generator = val_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation",
    shuffle=False,
    seed=42
)

class_index_map = {v: k for k, v in train_generator.class_indices.items()}

print(f"\n   Class Mapping        : {train_generator.class_indices}")
print(f"   Total train images   : {train_generator.samples}")
print(f"   Total val images     : {val_generator.samples}")
print(f"   Batch size           : {BATCH_SIZE}")
print(f"   Steps per epoch      : {STEPS_PER_EPOCH} ({STEPS_PER_EPOCH * BATCH_SIZE} images/epoch)")
print(f"   Validation steps     : {VALIDATION_STEPS}")

print("\n   Class distribution (training):")
unique_train, counts_train = np.unique(train_generator.classes, return_counts=True)
for cls, cnt in zip(unique_train, counts_train):
    print(f"     {class_index_map[cls]:12s} : {cnt} images")

# ── Class Weights ─────────────────────────────────────────────────────────────
classes = np.unique(train_generator.classes)
class_weights_values = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_generator.classes
)
class_weights = dict(zip(classes, class_weights_values))

print("\n   Class Weights:")
for cls, w in class_weights.items():
    print(f"     {class_index_map[cls]:12s} : {w:.4f}")

# ── Build Model ───────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  STEP 2: Building EfficientNetB0 Model")
print("  KEY FIX: Base fully frozen — no fine tuning")
print("="*55)

base_model = EfficientNetB0(
    input_shape=(*IMAGE_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

# KEY FIX: Keep base FULLY FROZEN
# Fine tuning was the cause of model collapse in previous runs
base_model.trainable = False

print(f"\n   Total base layers  : {len(base_model.layers)}")
print(f"   Base trainable     : False (fully frozen) ")

# Simpler head — fewer parameters = less overfitting on medical data
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(128, activation="relu",
          kernel_regularizer=regularizers.l2(0.01))(x)
x = Dropout(0.5)(x)
out = Dense(1, activation="sigmoid")(x)

model = Model(base_model.input, out)

model.compile(
    optimizer=Adam(learning_rate=LR),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

trainable_params = sum(
    tf.size(w).numpy() for w in model.trainable_weights
)
print(f"   Total params       : {model.count_params():,}")
print(f"   Trainable params   : {trainable_params:,} (head only)")

# ── Callbacks ─────────────────────────────────────────────────────────────────
callbacks = [
    EarlyStopping(
        monitor="val_accuracy",
        patience=6,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=3,
        min_lr=1e-7,
        verbose=1
    ),
]

# ── Training ──────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  STEP 3: Training EfficientNetB0")
print(f"  {EPOCHS} epochs — base fully frozen — stable training")
print("="*55)

history = model.fit(
    train_generator,
    steps_per_epoch=STEPS_PER_EPOCH,
    validation_data=val_generator,
    validation_steps=VALIDATION_STEPS,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# ── Evaluation ────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  STEP 4: Evaluation")
print("="*55)

val_generator.reset()
pred_prob = model.predict(val_generator, verbose=1)
true = val_generator.classes

print(f"\n   Prediction Stats:")
print(f"     Min  : {np.min(pred_prob):.4f}")
print(f"     Max  : {np.max(pred_prob):.4f}")
print(f"     Mean : {np.mean(pred_prob):.4f}")
print(f"     Std  : {np.std(pred_prob):.4f}")

# Check model collapse
if np.std(pred_prob) < 0.01:
    print("\n   ⚠️  Model collapse detected — std too low.")
    print("   This means EfficientNetB0 ImageNet features")
    print("   are not compatible with your data.")
    print("   Recommendation: Switch to MobileNetV2.")
else:
    print("\n    Predictions are spread — model learned successfully!")

# ── Threshold Search ──────────────────────────────────────────────────────────
best_threshold = 0.5
best_f1 = -1

print("\n   Threshold Search:")
for t in np.arange(0.2, 0.81, 0.05):
    t = round(t, 2)
    p = (pred_prob > t).astype(int).flatten()
    if len(np.unique(p)) < 2:
        continue
    pr = precision_score(true, p, zero_division=0)
    rc = recall_score(true, p, zero_division=0)
    f1 = 2 * pr * rc / (pr + rc + 1e-8)
    print(f"     threshold={t:.2f} → Precision={pr:.2f}  Recall={rc:.2f}  F1={f1:.2f}")
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = t

print(f"\n    Best threshold : {best_threshold}")

# ── Final Metrics ─────────────────────────────────────────────────────────────
pred      = (pred_prob > best_threshold).astype(int).flatten()
acc       = accuracy_score(true, pred)
precision = precision_score(true, pred, zero_division=0)
recall    = recall_score(true, pred, zero_division=0)
f1        = 2 * precision * recall / (precision + recall + 1e-8)

target_names = [class_index_map[0], class_index_map[1]]

print("\n" + "="*55)
print("  FINAL RESULTS — EfficientNetB0 on OASIS")
print("="*55)
print(f"   Accuracy   : {acc * 100:.2f}%")
print(f"   Precision  : {precision * 100:.2f}%")
print(f"   Recall     : {recall * 100:.2f}%")
print(f"   F1 Score   : {f1 * 100:.2f}%")
print(f"   Threshold  : {best_threshold}")
print("="*55)

print("\n   Full Classification Report:\n")
print(classification_report(true, pred, target_names=target_names, zero_division=0))

# ── Save ──────────────────────────────────────────────────────────────────────
model.save(MODEL_SAVE_PATH)
print(f"\n    Model saved → {MODEL_SAVE_PATH}")

# ── Plots ─────────────────────────────────────────────────────────────────────
print("\n   Generating plots...")

ep_range = range(1, len(history.history["accuracy"]) + 1)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle(
    "EfficientNetB0 — Alzheimer Detection on OASIS MRI Dataset",
    fontsize=13, fontweight="bold"
)

# Accuracy
axes[0].plot(ep_range, history.history["accuracy"],
             marker="o", color="#2196F3", linewidth=2, label="Train")
axes[0].plot(ep_range, history.history["val_accuracy"],
             marker="s", color="#FF5722", linewidth=2,
             linestyle="--", label="Validation")
axes[0].set_title("Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)
axes[0].set_ylim([0, 1.05])
axes[0].xaxis.set_major_locator(plt.MaxNLocator(integer=True))

# Loss
axes[1].plot(ep_range, history.history["loss"],
             marker="o", color="#4CAF50", linewidth=2, label="Train")
axes[1].plot(ep_range, history.history["val_loss"],
             marker="s", color="#9C27B0", linewidth=2,
             linestyle="--", label="Validation")
axes[1].set_title("Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[1].xaxis.set_major_locator(plt.MaxNLocator(integer=True))

# Confusion Matrix
cm = confusion_matrix(true, pred)
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=target_names,
    yticklabels=target_names,
    ax=axes[2],
    linewidths=0.5,
    linecolor="white"
)
axes[2].set_title(f"Confusion Matrix (threshold={best_threshold})")
axes[2].set_xlabel("Predicted")
axes[2].set_ylabel("Actual")

plt.tight_layout()
graph_path = os.path.join(MODEL_SAVE_DIR, "efficientnet_oasis_graphs.png")
plt.savefig(graph_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"   Graph saved → {graph_path}")

# ── Final Summary ─────────────────────────────────────────────────────────────
print("\n" + "="*55)
print(" All Done!")
print("="*55)
print(f"   Dataset    : OASIS MRI")
print(f"   Model      : EfficientNetB0")
print(f"   Accuracy   : {acc * 100:.2f}%")
print(f"   Precision  : {precision * 100:.2f}%")
print(f"   Recall     : {recall * 100:.2f}%")
print(f"   F1 Score   : {f1 * 100:.2f}%")
print(f"   Model      : {MODEL_SAVE_PATH}")
print(f"   Graph      : {graph_path}")
print("="*55)
print("""
── Next Steps ───────────────────────────────────────
    Step 1 DONE : MobileNetV2    on MRI dataset
    Step 2 DONE : EfficientNetB0 on OASIS dataset
    Step 3 NEXT : ensemble.py   (combine both models)
    Step 4      : app.py        (Flask web app)
────────────────────────────────────────────────────
""")