import os
import argparse
import json
import numpy as np
import cv2

from tensorflow.keras.models import load_model


MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "card_classifier_model.h5")
MODEL_PATH = os.path.normpath(MODEL_PATH)
CLASS_INDICES_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "class_indices.json")
CLASS_INDICES_PATH = os.path.normpath(CLASS_INDICES_PATH)
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
DATA_DIR = os.path.normpath(DATA_DIR)


def find_first_image(root_dir):
    exts = (".png", ".jpg", ".jpeg", ".bmp")
    for base, dirs, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith(exts):
                return os.path.join(base, f)
    return None


def load_classes_from_json(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    classes = [None] * len(d)
    for label, idx in d.items():
        classes[int(idx)] = label
    return classes


def preprocess_image_cv2(img_path, target_size=(128, 128)):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Imagem não encontrada: {img_path}")
    # converter BGR -> RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    arr = img.astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr, img


def main():
    parser = argparse.ArgumentParser(description="Teste rápido de inferência do classificador de cartas")
    parser.add_argument("--image", "-i", help="Caminho para a imagem de teste (opcional). Se ausente, usa a primeira imagem em data/)")
    parser.add_argument("--show", action="store_true", help="Mostrar imagem com predição (janela OpenCV)")
    args = parser.parse_args()

    img_path = args.image
    if not img_path:
        img_path = find_first_image(DATA_DIR)
        if not img_path:
            print("Nenhuma imagem encontrada em data/. Por favor, forneça --image caminho.")
            return

    print(f"Usando imagem: {img_path}")

    # carregar modelo
    if not os.path.exists(MODEL_PATH):
        print(f"Modelo não encontrado em: {MODEL_PATH}")
        return
    model = load_model(MODEL_PATH)

    # carregar classes
    classes = load_classes_from_json(CLASS_INDICES_PATH)
    if classes is None:
        print("Aviso: class_indices.json não encontrado; usando índices numéricos como rótulos")

    # preprocessar
    x, img_rgb = preprocess_image_cv2(img_path)

    preds = model.predict(x)
    probs = preds.flatten()
    top_idx = np.argsort(probs)[::-1]

    print("Top-3 previsões:")
    for i in range(min(3, len(probs))):
        idx = int(top_idx[i])
        label = classes[idx] if classes and idx < len(classes) else str(idx)
        print(f"  {i+1}. {label}: {probs[idx]:.4f}")

    if args.show:
        # mostrar imagem com label
        best = int(top_idx[0])
        best_label = classes[best] if classes and best < len(classes) else str(best)
        best_prob = probs[best]
        display = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(display, f"{best_label} ({best_prob:.2f})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
        cv2.imshow("Teste inference", display)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
