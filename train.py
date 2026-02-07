# train.py
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping
from label_map import load_label_map

# -------------------------
# Paths
# -------------------------
train_path = "Dataset/Train"
test_path  = "Dataset/Test"

# -------------------------
# Load label map
# -------------------------
label_map = load_label_map()  # {0: "Speed limit 20 km/h", ...}
num_classes = len(label_map)
print("Loaded Label Map:")
for k, v in label_map.items():
    print(f"{k}: {v}")

# -------------------------
# ImageDataGenerators with augmentation
# -------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.15,
    shear_range=0.15,
    brightness_range=[0.7, 1.3]
)

test_datagen = ImageDataGenerator(rescale=1./255)

# -------------------------
# Class indices mapping (folder names 0–42)
# -------------------------
class_indices = {str(i): i for i in range(num_classes)}

# -------------------------
# Load datasets
# -------------------------
train_generator = train_datagen.flow_from_directory(
    train_path,
    target_size=(64, 64),  # MobileNetV2 prefers at least 64x64
    batch_size=32,
    class_mode='categorical',
    classes=list(class_indices.keys())
)

test_generator = test_datagen.flow_from_directory(
    test_path,
    target_size=(64, 64),
    batch_size=32,
    class_mode='categorical',
    classes=list(class_indices.keys())
)

# -------------------------
# MobileNetV2 Base Model
# -------------------------
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(64,64,3))
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.5)(x)
predictions = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Freeze base model initially
for layer in base_model.layers:
    layer.trainable = False

# -------------------------
# Compile model
# -------------------------
model.compile(
    optimizer=Adam(1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -------------------------
# Callbacks
# -------------------------
early_stop = EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True)

# -------------------------
# Train model
# -------------------------
epochs = 20
history = model.fit(
    train_generator,
    epochs=epochs,
    validation_data=test_generator,
    callbacks=[early_stop]
)

# -------------------------
# Unfreeze some layers and fine-tune (optional)
# -------------------------
for layer in base_model.layers[-50:]:
    layer.trainable = True

model.compile(
    optimizer=Adam(1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

fine_tune_epochs = 20
history_ft = model.fit(
    train_generator,
    epochs=fine_tune_epochs,
    validation_data=test_generator,
    callbacks=[early_stop]
)

# -------------------------
# Save the trained model
# -------------------------
model.save('traffic_sign_model.h5')
print("Model saved as traffic_sign_model.h5")
