import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
import json
import os

# Caminho do dataset
dataset_path = "C:\\Users\\casto\\OneDrive\\Área de Trabalho\\Codes\\BalatroCam\\data"
models_dir = "C:\\Users\\casto\\OneDrive\\Área de Trabalho\\Codes\\BalatroCam\\models"

# Gerador de dados (lê as imagens e aplica aumentos)
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1
)

# Carregar dados de treino e validação
train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(128, 128),
    batch_size=8,
    subset='training'
)

val_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(128, 128),
    batch_size=8,
    subset='validation'
)

# Salvar mapeamento classe->índice para uso na inferência
os.makedirs(models_dir, exist_ok=True)
class_indices_path = os.path.join(models_dir, "class_indices.json")
with open(class_indices_path, "w", encoding="utf-8") as f:
    json.dump(train_data.class_indices, f, ensure_ascii=False, indent=2)

# Modelo CNN simples
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(train_data.num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# --- Preparar callbacks e pesos de classe ---
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
from collections import Counter

try:
    counts = Counter(train_data.classes)
    total = sum(counts.values())
    num_classes = train_data.num_classes
    class_weights = {i: total / (num_classes * counts.get(i, 1)) for i in range(num_classes)}
except Exception:
    class_weights = None

checkpoint_path = os.path.join(models_dir, "card_classifier_model_best.h5")
csv_log_path = os.path.join(models_dir, "training_log.csv")

callbacks = [
    ModelCheckpoint(checkpoint_path, monitor='val_loss', save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1),
    CSVLogger(csv_log_path)
]

# Treinar
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=30,
    callbacks=callbacks,
    class_weight=class_weights
)

# Salvar o modelo final (e manter o melhor salvo pelo ModelCheckpoint)
final_model_path = os.path.join(models_dir, "card_classifier_model.h5")
model.save(final_model_path)

# Salvar o histórico de treino como JSON (opcional, fácil para plotagens)
try:
    history_path = os.path.join(models_dir, "training_history.json")
    with open(history_path, 'w', encoding='utf-8') as fh:
        json.dump(history.history, fh, ensure_ascii=False, indent=2)
except Exception:
    pass
