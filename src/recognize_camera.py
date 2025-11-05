
import cv2
import numpy as np
import os
import json
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Caminhos
MODEL_PATH = "C:\\Users\\casto\\OneDrive\\Área de Trabalho\\Codes\\BalatroCam\\models\\card_classifier_model.h5"
CLASS_INDICES_PATH = "C:\\Users\\casto\\OneDrive\\Área de Trabalho\\Codes\\BalatroCam\\models\\class_indices.json"

# Tentar reutilizar função de warp do módulo detect_and_warp
try:
    from detect_and_warp import four_point_transform
except Exception:
    # fallback: define uma implementação mínima (mesma lógica de detect_and_warp)
    import numpy as _np
    def order_points(pts):
        rect = _np.zeros((4,2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[_np.argmin(s)]
        rect[2] = pts[_np.argmax(s)]
        diff = _np.diff(pts, axis=1)
        rect[1] = pts[_np.argmin(diff)]
        rect[3] = pts[_np.argmax(diff)]
        return rect
    def four_point_transform(image, pts, w=200, h=300):
        rect = order_points(pts)
        dst = _np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]], dtype="float32")
        M = cv2.getPerspectiveTransform(rect, dst)
        warp = cv2.warpPerspective(image, M, (w,h))
        return warp

# Carregar modelo
model = load_model(MODEL_PATH)

# Carregar mapeamento de classes gerado durante o treino (se existir)
if os.path.exists(CLASS_INDICES_PATH):
    with open(CLASS_INDICES_PATH, "r", encoding="utf-8") as f:
        class_indices = json.load(f)
    # inverter dict para lista index->label
    classes = [None] * len(class_indices)
    for label, idx in class_indices.items():
        classes[int(idx)] = label
else:
    # fallback: rótulos genéricos (pode não corresponder ao modelo treinado)
    classes = ["B_joker", "R_joker", "J_spades", "K_spades", "Q_spades",]

# Iniciar webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Erro: não foi possível acessar a câmera.")
    exit()

print("Pressione 'q' para sair.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Erro ao capturar frame.")
        break

    # Redimensionar a janela da câmera (opcional)
    frame = cv2.resize(frame, (960, 720))

    # Converter para escala de cinza
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    # Detectar contornos
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 5000:
            continue  # ignorar contornos pequenos

        # Aproximar o contorno
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)

        # Procurar contornos com 4 lados (possíveis cartas)
        if len(approx) == 4:
            # Usar a transformação de perspectiva (warp) para obter a mesma aparência do treino
            pts = approx.reshape(4, 2).astype("float32")
            try:
                warp = four_point_transform(frame, pts, w=200, h=300)
            except Exception:
                # fallback para bounding rect se algo falhar
                x, y, w, h = cv2.boundingRect(approx)
                warp = frame[y:y+h, x:x+w]

            card_resized = cv2.resize(warp, (128, 128))

            # Converter BGR -> RGB para corresponder ao pipeline do ImageDataGenerator
            # (Keras/TensorFlow load_img usa RGB; OpenCV carrega BGR por padrão)
            try:
                card_rgb = cv2.cvtColor(card_resized, cv2.COLOR_BGR2RGB)
            except Exception:
                # se por algum motivo a conversão falhar, fallback para a imagem original
                card_rgb = card_resized

            # Preprocessar imagem para o modelo
            img_array = image.img_to_array(card_rgb)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0

            # Fazer previsão
            predictions = model.predict(img_array)
            idx = int(np.argmax(predictions))
            prob = float(np.max(predictions))
            predicted_label = classes[idx] if idx < len(classes) else "Desconhecido"

            # Aplicar limiar de confiança
            CONFIDENCE_THRESHOLD = 0.5
            if prob < CONFIDENCE_THRESHOLD:
                display_label = f"Desconhecido ({prob:.2f})"
            else:
                display_label = f"{predicted_label} ({prob:.2f})"

            # Mostrar resultado: desenhar caixa e label
            # se usamos warp sem bbox, desenhar apenas o label na posição do primeiro ponto
            x, y, wbox, hbox = cv2.boundingRect(approx)
            cv2.putText(frame, display_label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                        1.0, (0, 255, 0), 2)
            cv2.rectangle(frame, (x, y), (x+wbox, y+hbox), (0, 255, 0), 2)

    cv2.imshow("BalatroCam - Reconhecimento de Cartas", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
