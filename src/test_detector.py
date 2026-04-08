import cv2
import os
from detection.detector import EPIDetector

detector = EPIDetector()

pasta = "data/samples"

for arquivo in os.listdir(pasta):
    caminho = os.path.join(pasta, arquivo)

    img = cv2.imread(caminho)
    if img is None:
        continue

    detections = detector.detect(img)
    img = detector.draw_detections(img)

    cv2.imshow("Resultado", img)
    cv2.waitKey(0)

cv2.destroyAllWindows()