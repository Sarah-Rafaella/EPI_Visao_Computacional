from ultralytics import YOLO
import cv2
import os

class EPIDetector:
    def __init__(self, model_path='yolov8n.pt'):
        self.model = YOLO(model_path)
        self.conf_threshold = 0.36
        # Criamos o objeto CLAHE para melhorar o contraste
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        print(f"Modelo carregado: {model_path}")

    def detect(self, frame):
        results = self.model.track(frame, persist=True, verbose=False, conf=self.conf_threshold, iou=0.6)
        return results

    def detect_in_crop(self, crop_img):
        # MELHORIA: Se a imagem for cinza, aplica CLAHE para o capacete "saltar" do fundo
        if len(crop_img.shape) == 2: # Se for cinza
            crop_img = self.clahe.apply(crop_img)
            crop_img = cv2.cvtColor(crop_img, cv2.COLOR_GRAY2BGR)
        
        results = self.model(crop_img, verbose=False, conf=0.3)
        return results

    def process_results(self, results):
        detections = []
        for r in results:
            if r.boxes:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    label = self.model.names[cls].lower().strip()
                    track_id = int(box.id[0]) if box.id is not None else None
                    
                    detections.append({
                        'bbox': (x1, y1, x2, y2),
                        'label': label,
                        'conf': conf,
                        'id': track_id
                    })
        return detections
