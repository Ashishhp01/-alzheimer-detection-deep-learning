# =============================================================================
# Alzheimer's Detection using MRI Images
# Model: MobileNetV2 (Transfer Learning)
# Classes: Alzheimer vs Normal
# =============================================================================

# ── Imports ──────────────────────────────────────────────────────────────────
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ── Reproducibility ───────────────────────────────────────────────────────────
tf.random.set_seed(42)
np.random.seed(42)

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_DIR        = "data/MRI/"          # Root folder with class subfolders
MODEL_SAVE_DIR  = "models/"
MODEL_SAVE_PATH = os.path.join(MODEL_SAVE_DIR, "mobilenet_model.h5")

IMAGE_SIZE      = (224, 224)
BATCH_SIZE      = 32
EPOCHS          = 10
LEARNING_RATE   = 1e-4
VALIDATION_SPLIT = 0.20

CLASS_NAMES     = ["Alzheimer", "Normal"]   # Must match subfolder names exactly

# ── Create output directory ───────────────────────────────────────────────────
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# ── Data Generators ───────────────────────────────────────────────────────────
print("\n[1/5] Setting up data generators...")

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=VALIDATION_SPLIT,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1,
)

# Validation data: only rescale, no augmentation
val_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=VALIDATION_SPLIT,
)

train_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",          # binary: Alzheimer=0, Normal=1 (alphabetical)
    subset="training",
    shuffle=True,
    seed=42,
)

val_generator = val_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation",
    shuffle=False,
    seed=42,
)

print(f"   Training samples   : {train_generator.samples}")
print(f"   Validation samples : {val_generator.samples}")
print(f"   Class indices      : {train_generator.class_indices}")

# ── Build Model ───────────────────────────────────────────────────────────────
print("\n[2/5] Building model with MobileNetV2 base...")

# Load pretrained MobileNetV2 without top classification layers
base_model = MobileNetV2(
    input_shape=(*IMAGE_SIZE, 3),
    include_top=False,             # Remove original classifier
    weights="imagenet",            # Use ImageNet pretrained weights
)

# Freeze all base layers (transfer learning)
base_model.trainable = False
print(f"   Base model layers  : {len(base_model.layers)}")
print(f"   Trainable params   : {base_model.count_params():,} (all frozen)")

# Add custom classification head
x = base_model.output
x = GlobalAveragePooling2D()(x)          # Reduce spatial dimensions
x = BatchNormalization()(x)              # Stabilise activations
x = Dense(256, activation="relu")(x)    # First dense layer
x = Dropout(0.4)(x)                     # Regularisation
x = Dense(128, activation="relu")(x)    # Second dense layer
x = Dropout(0.3)(x)
output = Dense(1, activation="sigmoid")(x)  # Binary output (0=Alzheimer, 1=Normal)

model = Model(inputs=base_model.input, outputs=output)

# ── Compile ───────────────────────────────────────────────────────────────────
model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

print("\n── Model Summary ──")
model.summary()

# ── Callbacks ─────────────────────────────────────────────────────────────────
callbacks = [
    EarlyStopping(
        monitor="val_accuracy",
        patience=4,
        restore_best_weights=True,
        verbose=1,
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1,
    ),
]

# ── Training ──────────────────────────────────────────────────────────────────
print("\n[3/5] Training model...")

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    callbacks=callbacks,
    verbose=1,
)

# ── Results ───────────────────────────────────────────────────────────────────
print("\n[4/5] Training complete. Results:")
print("─" * 45)

final_train_acc = history.history["accuracy"][-1]
final_val_acc   = history.history["val_accuracy"][-1]
final_train_loss = history.history["loss"][-1]
final_val_loss   = history.history["val_loss"][-1]

print(f"   Final Training Accuracy   : {final_train_acc * 100:.2f}%")
print(f"   Final Validation Accuracy : {final_val_acc * 100:.2f}%")
print(f"   Final Training Loss       : {final_train_loss:.4f}")
print(f"   Final Validation Loss     : {final_val_loss:.4f}")
print("─" * 45)

# Best epoch info
best_epoch = np.argmax(history.history["val_accuracy"]) + 1
best_val_acc = max(history.history["val_accuracy"])
print(f"   Best Epoch (val_accuracy) : Epoch {best_epoch} → {best_val_acc * 100:.2f}%")

# ── Save Model ────────────────────────────────────────────────────────────────
model.save(MODEL_SAVE_PATH)
print(f"\n   Model saved → {MODEL_SAVE_PATH}")

# ── Plot Graphs ───────────────────────────────────────────────────────────────
print("\n[5/5] Plotting accuracy and loss graphs...")

epochs_range = range(1, len(history.history["accuracy"]) + 1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Alzheimer Detection – MobileNetV2 Training", fontsize=14, fontweight="bold")

# — Accuracy Plot —
axes[0].plot(epochs_range, history.history["accuracy"],
             marker="o", color="#2196F3", linewidth=2, label="Train Accuracy")
axes[0].plot(epochs_range, history.history["val_accuracy"],
             marker="s", color="#FF5722", linewidth=2, linestyle="--", label="Val Accuracy")
axes[0].set_title("Model Accuracy", fontsize=12)
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)
axes[0].set_ylim([0, 1.05])
axes[0].xaxis.set_major_locator(plt.MaxNLocator(integer=True))

# — Loss Plot —
axes[1].plot(epochs_range, history.history["loss"],
             marker="o", color="#4CAF50", linewidth=2, label="Train Loss")
axes[1].plot(epochs_range, history.history["val_loss"],
             marker="s", color="#9C27B0", linewidth=2, linestyle="--", label="Val Loss")
axes[1].set_title("Model Loss", fontsize=12)
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[1].xaxis.set_major_locator(plt.MaxNLocator(integer=True))

plt.tight_layout()
graph_path = os.path.join(MODEL_SAVE_DIR, "training_graphs.png")
plt.savefig(graph_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"   Graph saved → {graph_path}")

print("\n✅ Done! Everything completed successfully.")
print(f"   Model : {MODEL_SAVE_PATH}")
print(f"   Graph : {graph_path}")