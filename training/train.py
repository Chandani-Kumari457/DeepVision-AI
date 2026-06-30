import os
import tensorflow as tf

from models.efficientnet_model import build_model
from training.data_loader import load_datasets

# ==========================
# Create Model Save Directory
# ==========================

os.makedirs("models/saved_models", exist_ok=True)

# ==========================
# Load Dataset
# ==========================

train_dataset, valid_dataset, test_dataset = load_datasets()

# ==========================
# Build Model
# ==========================

model = build_model()

# ==========================
# Callbacks
# ==========================

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath="models/saved_models/best_model.keras",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.2,
    patience=2,
    verbose=1
)

# ==========================
# Train Model
# ==========================

history = model.fit(
    train_dataset,
    validation_data=valid_dataset,
    epochs=1,
    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ]
)

print("\nTraining Completed Successfully!")