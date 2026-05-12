from ultralytics import YOLO
import cv2
import os
import numpy as np

# Mapeamento de classes para garantir compatibilidade entre modelos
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
        # Carrega o modelo de pose
        try:
            self.pose_model = YOLO(pose_model_path)
        except Exception as e:
            print(f"Erro ao carregar modelo de pose: {e}. Usando yolov8n-pose.pt padrão.")
            self.pose_model = YOLO('yolov8n-pose.pt')
            
        # Limiar para o vídeo em tempo real
        self.conf_threshold = 0.35

    def detect(self, frame):
        # Usando track para manter IDs no vídeo
        return self.model.track(frame, persist=True, verbose=False, conf=self.conf_threshold, iou=0.5)

    def get_poses(self, frame):
        """
        Detecta os pontos do corpo (esqueleto) no frame.
        """
        return self.pose_model(frame, verbose=False)

    def verify_evidence(self, frame, person_bbox=None):
        """
        Analisa um frame estático para confirmar a infração.
        Se person_bbox for fornecido, recorta a região da cabeça antes de analisar,
        reduzindo falsos negativos causados por contexto da cena.
        Usa confiança menor (0.25) para capturar capacetes que o vídeo perdeu.
        """
        frame_analise = frame
        if person_bbox is not None:
            x1, y1, x2, y2 = [int(v) for v in person_bbox]
            h = y2 - y1
            w = x2 - x1
            # Recorta a região da cabeça: 40% superior da bbox com margem extra de 20%
            crop_y1 = max(0, y1 - int(h * 0.15))
            crop_y2 = min(frame.shape[0], y1 + int(h * 0.40))
            crop_x1 = max(0, x1 - int(w * 0.20))
            crop_x2 = min(frame.shape[1], x2 + int(w * 0.20))
            frame_analise = frame[crop_y1:crop_y2, crop_x1:crop_x2]

        results = self.model.predict(frame_analise, verbose=False, conf=0.25, iou=0.4)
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
                    
                    # Garantir que temos um ID, se não tiver track
                    track_id = int(box.id[0]) if box.id is not None else None
                    
                    detections.append({
                        'bbox': box.xyxy[0].tolist(),
                        'label': label,
                        'conf': float(box.conf[0]),
                        'id': track_id
                    })
        return detections

    def draw_skeleton(self, frame, pose_results):
        """
        Desenha o esqueleto detectado no frame para facilitar a identificação visual.
        """
        for r in pose_results:
            if r.keypoints is not None:
                for kpts in r.keypoints.data:
                    # kpts é [17, 3] (x, y, conf)
                    for kp in kpts:
                        x, y, conf = kp
                        if conf > 0.5:
                            cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 0), -1)
                    
                    # Desenhar conexões principais (ex: ombros para cotovelos)
                    # Índices: 5-6 (ombros), 7-8 (cotovelos), 9-10 (pulsos)
                    connections = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12)]
                    for start, end in connections:
                        if kpts[start][2] > 0.5 and kpts[end][2] > 0.5:
                            pt1 = (int(kpts[start][0]), int(kpts[start][1]))
                            pt2 = (int(kpts[end][0]), int(kpts[end][1]))
                            cv2.line(frame, pt1, pt2, (0, 255, 255), 2)
        return frame