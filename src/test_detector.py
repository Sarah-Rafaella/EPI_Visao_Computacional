import cv2
from detection.detector import EPIDetector

detector = EPIDetector()

imagem = cv2.imread("data/samples/test.jpg")

detections = detector.detect(imagem)

print(detections)

imagem_com_caixa = detector.draw_detections(imagem)

cv2.imshow("Resultado", imagem_com_caixa)
cv2.waitKey(0)
cv2.destroyAllWindows()