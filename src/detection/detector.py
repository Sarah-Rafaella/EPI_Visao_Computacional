from ultralytics import YOLO
import os

class EPIDetector:
    """
    Classe responsável pelo carregamento e execução do modelo YOLOv8.
    """
    def __init__(self, model_path='yolov8n.pt'):
    
        self.model = YOLO(model_path)
        
        self.conf_threshold = 0.45
        print(f"Modelo carregado: {model_path}")
        print(f"Classes disponíveis: {self.model.names}")

    def detect(self, frame):
        """
        Executa a detecção com rastreamento (tracking).
        """
        results = self.model.track(frame, persist=True, verbose=False, conf=self.conf_threshold, iou = 0.6)
        return results

    def process_results(self, results):

        detections = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                # Coordenadas
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                # Confiança e Classe
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = self.model.names[cls].lower().strip()
                
                # ID de rastreamento
                track_id = int(box.id[0]) if box.id is not None else None
                
                detections.append({
                    'bbox': (x1, y1, x2, y2),
                    'label': label,
                    'conf': conf,
                    'id': track_id
                })
        return detections
