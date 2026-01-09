import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint

# -----------------------------
# Paths
# -----------------------------
TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/validation"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# -----------------------------
# Image generators with strong augmentation
# -----------------------------
train_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    zoom_range=0.3,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode="nearest"
)

val_gen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_data = train_gen.flow_from_directory(
    TRAIN_DIR,
    target_size=(224,224),
    batch_size=32,
    class_mode="binary",
    shuffle=True
)

val_data = val_gen.flow_from_directory(
    VAL_DIR,
    target_size=(224,224),
    batch_size=32,
    class_mode="binary",
    shuffle=False
)

# -----------------------------
# Class distribution & class weights
# -----------------------------
print("Class indices:", train_data.class_indices)
counts = np.bincount(train_data.classes)
print("Train class distribution:", counts)

# Compute class weights if imbalance exists
try:
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(train_data.classes)
    cw = compute_class_weight('balanced', classes=classes, y=train_data.classes)
    class_weight = {i: float(w) for i, w in enumerate(cw)}
    print("Using class_weight:", class_weight)
except Exception:
    class_weight = None
    print("Class weight calculation failed — proceeding without class_weight")

# -----------------------------
# Load base MobileNetV2 model
# -----------------------------
base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224,224,3))
base_model.trainable = False  # freeze base

# -----------------------------
# Custom classifier on top
# -----------------------------
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=base_model.input, outputs=output)

# Compile model
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# -----------------------------
# Callbacks
# -----------------------------
callbacks = [
    ModelCheckpoint(os.path.join(MODEL_DIR, "best_model.h5"), save_best_only=True, monitor="val_loss"),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1),
    EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True, verbose=1)
]

# -----------------------------
# Training parameters
# -----------------------------
batch_size = train_data.batch_size
steps_per_epoch = max(1, train_data.samples // batch_size)
validation_steps = max(1, val_data.samples // val_data.batch_size)

initial_epochs = 10
fine_tune_epochs = 20

# -----------------------------
# 1) Train top layers with base frozen
# -----------------------------
print(f"Training for {initial_epochs} epochs with base frozen...")
history1 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=initial_epochs,
    steps_per_epoch=steps_per_epoch,
    validation_steps=validation_steps,
    class_weight=class_weight,
    callbacks=callbacks
)

# -----------------------------
# 2) Fine-tune top layers of MobileNetV2
# -----------------------------
print("Unfreezing top layers for fine-tuning...")
base_model.trainable = True
for layer in base_model.layers[:-50]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print(f"Fine-tuning for {fine_tune_epochs} epochs...")
history2 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=initial_epochs + fine_tune_epochs,
    initial_epoch=history1.epoch[-1] + 1,
    steps_per_epoch=steps_per_epoch,
    validation_steps=validation_steps,
    class_weight=class_weight,
    callbacks=callbacks
)

# -----------------------------
# Save final model
# -----------------------------
final_model_path = os.path.join(MODEL_DIR, "fracture_model.h5")
model.save(final_model_path)
print(f"✅ Model training completed & saved: {final_model_path}")

# -----------------------------
# Optional: Validation report
# -----------------------------
try:
    from sklearn.metrics import classification_report, confusion_matrix

    steps = int(np.ceil(val_data.samples / val_data.batch_size))
    y_prob = model.predict(val_data, steps=steps)
    y_pred = (y_prob > 0.5).astype(int).ravel()
    y_true = val_data.classes[:len(y_pred)]

    print("\nValidation Classification Report:")
    print(classification_report(y_true, y_pred, target_names=list(val_data.class_indices.keys())))
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))
except Exception:
    pass
