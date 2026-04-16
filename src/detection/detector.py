from ultralytics import YOLO
import cv2
import os

CLASS_NAME_MAP = {
    'person': 'person', 'Person': 'person',
    'helmet': 'helmet', 'Helmet': 'helmet',
    'no helmet': 'no helmet', 'No helmet': 'no helmet', 'Non-Helmet': 'no helmet',
    'vest': 'vest', 'Vest': 'vest',
    'glove': 'glove', 'Gloves': 'glove',
    'shoes': 'shoes', 'Shoes': 'shoes', 'Safety_shoes': 'shoes', 'NoSafety_shoes': 'no shoes',
    'bare-arms': 'bare-arms'
}

def normalize_class_name(name):
    return CLASS_NAME_MAP.get(name.strip(), name.lower())

class EPIDetector:
    def __init__(self, model_path='yolov8n.pt'):
        self.model = YOLO(model_path)
        self.conf_threshold = 0.005

    def detect(self, frame):
        return self.model.track(frame, persist=True, verbose=False, conf=self.conf_threshold, iou=0.6)

    def process_results(self, results):
        detections = []
        for r in results:
            if r.boxes:
                for box in r.boxes:
                    label = normalize_class_name(self.model.names[int(box.cls[0])])
                    detections.append({
                        'bbox': box.xyxy[0].tolist(),
                        'label': label,
                        'conf': float(box.conf[0]),
                        'id': int(box.id[0]) if box.id is not None else None
                    })
        return detections