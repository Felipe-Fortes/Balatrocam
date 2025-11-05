# src/collect_labeled.py
import cv2
import numpy as np
import imutils
import os
import time

def order_points(pts):
    rect = np.zeros((4,2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def four_point_transform(image, pts, w=200, h=300):
    rect = order_points(pts)
    dst = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    warp = cv2.warpPerspective(image, M, (w,h))
    return warp

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Não foi possível abrir a webcam")
        return

    ensure_dir("data")

    print("Pressione 's' para salvar o recorte atual. 'q' para sair.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = imutils.resize(frame, width=900)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        edged = cv2.Canny(blur, 50, 150)

        cnts = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = imutils.grab_contours(cnts)
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)

        cards = []
        for c in cnts:
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) == 4 and cv2.contourArea(approx) > 3000:
                pts = approx.reshape(4,2)
                warp = four_point_transform(frame, pts, w=200, h=300)
                cards.append((pts, warp))
                cv2.drawContours(frame, [approx], -1, (0,255,0), 2)

        if len(cards) > 0:
            cv2.imshow("Carta recortada (primeira)", cards[0][1])

        cv2.imshow("Frame", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s') and len(cards) > 0:
            label = input("Digite o rótulo para essa carta (ex: A_spades, 10_hearts): ").strip()
            if label == "":
                print("Rótulo vazio — cancelado.")
                continue
            folder = os.path.join("data", label)
            ensure_dir(folder)
            fname = f"{int(time.time()*1000)}.png"
            path = os.path.join(folder, fname)
            cv2.imwrite(path, cards[0][1])
            print(f"Salvo: {path}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
