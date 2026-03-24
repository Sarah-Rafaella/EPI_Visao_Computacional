from ultralytics import YOLO

class EPIDetector:
    def __init__(self, model_path = "models/yolo_model.pt"):
        self.model = YOLO(model_path)

    def detect(self, frame):
        results = self.model(frame)

        detections = []

        for box in results[0].boxes:
            classe_id = int(box.cls[0])
            nome_classe = self.model.names[classe_id]

            detections.append({
                "classe": nome_classe,
                "confianca": float(box.conf[0]),
                "bbox": box.xyxy[0].tolist()
            })

        return detections

    def draw_detections(self, frame):
        results = self.model(frame)
        annotated_frame = results[0].plot()
        return annotated_frame