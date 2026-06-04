from ultralytics import YOLO
import cv2
import os
import numpy as np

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
    def __init__(self, model_path='yolov8n.pt', pose_model_path='yolov8n-pose.pt'):
        self.model = YOLO(model_path)
        try:
            self.pose_model = YOLO(pose_model_path)
        except Exception as e:
            print(f"Erro ao carregar modelo de pose: {e}. Usando yolov8n-pose.pt padrão.")
            self.pose_model = YOLO('yolov8n-pose.pt')

    def detect(self, frame):
        return self.model.track(frame, persist=True, verbose=False, conf=0.25, iou=0.45)

    def get_poses(self, frame):
        return self.pose_model(frame, verbose=False)

    def verify_evidence(self, frame, person_bbox=None, keypoints=None):
        """
        Double-check melhorado:
        - Usa os keypoints da pose para recortar apenas a região da CABEÇA, não a bbox inteira.
        - Se a cabeça estiver fora do frame (pessoa cortada), retorna has_helmet=True
          para NÃO confirmar a infração (benefício da dúvida).
        - Aumenta o limiar de confiança do crop para reduzir falsos positivos.
        """
        frame_h, frame_w = frame.shape[:2]

        if person_bbox is not None:
            x1, y1, x2, y2 = [int(v) for v in person_bbox]
            h = y2 - y1
            w = x2 - x1

        if keypoints is not None:
            head_pts = keypoints[0:5]
            valid_pts = head_pts[head_pts[:, 2] > 0.3]
            if len(valid_pts) > 0:
                hcx = float(valid_pts[:, 0].mean())
                hcy = float(valid_pts[:, 1].mean())
                margin_w = max(w * 0.4, 40)
                margin_h = max(w * 0.5, 45)
                crop_x1 = max(0, int(hcx - margin_w))
                crop_y1 = max(0, int(hcy - margin_h))
                crop_x2 = min(frame_w, int(hcx + margin_w))
                crop_y2 = min(frame_h, int(hcy + margin_h * 0.3))
                crop_h = crop_y2 - crop_y1
                crop_w = crop_x2 - crop_x1
                if crop_h >= 20 and crop_w >= 20:
                    frame_analise = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                    results = self.model.predict(frame_analise, verbose=False, conf=0.30, iou=0.4)
                    detections = self.process_results(results)
                    has_helmet = any(d['label'] == 'helmet' for d in detections)
                    return has_helmet, detections    

            if y1 < frame_h * 0.05:
                print(f"[DOUBLE-CHECK] Cabeça próxima da borda superior — infração descartada (pessoa cortada).")
                return True, []  # has_helmet=True = não confirma infração

            crop_y1 = max(0, y1 - int(h * 0.20))
            crop_y2 = min(frame_h, y1 + int(h * 0.30))
            crop_x1 = max(0, x1 - int(w * 0.15))
            crop_x2 = min(frame_w, x2 + int(w * 0.15))

            crop_h = crop_y2 - crop_y1
            crop_w = crop_x2 - crop_x1
            if crop_h < 20 or crop_w < 20:
                print(f"[DOUBLE-CHECK] Crop muito pequeno ({crop_w}x{crop_h}) — infração descartada.")
                return True, []

            frame_analise = frame[crop_y1:crop_y2, crop_x1:crop_x2]
        else:
            frame_analise = frame

        # Usa confiança maior (0.30) para o double-check
        results = self.model.predict(frame_analise, verbose=False, conf=0.30, iou=0.4)
        detections = self.process_results(results)

        has_helmet = any(d['label'] == 'helmet' for d in detections)
        return has_helmet, detections

    def process_results(self, results):
        detections = []
        for r in results:
            if r.boxes:
                for box in r.boxes:
                    class_id = int(box.cls[0])
                    raw_label = self.model.names[class_id]
                    label = normalize_class_name(raw_label)
                    track_id = int(box.id[0]) if box.id is not None else None
                    detections.append({
                        'bbox': box.xyxy[0].tolist(),
                        'label': label,
                        'conf': float(box.conf[0]),
                        'id': track_id
                    })
        return detections

    def draw_skeleton(self, frame, pose_results):
        for r in pose_results:
            if r.keypoints is not None:
                for kpts in r.keypoints.data:
                    for kp in kpts:
                        x, y, conf = kp
                        if conf > 0.5:
                            cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 0), -1)
                    connections = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12)]
                    for start, end in connections:
                        if kpts[start][2] > 0.5 and kpts[end][2] > 0.5:
                            pt1 = (int(kpts[start][0]), int(kpts[start][1]))
                            pt2 = (int(kpts[end][0]), int(kpts[end][1]))
                            cv2.line(frame, pt1, pt2, (0, 255, 255), 2)
        return frame