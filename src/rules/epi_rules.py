import numpy as np

class EPIRules:
    def __init__(self, debounce_frames=15):
        self.infraction_counters = {}
        self.inconclusive_counters = {}
        self.debounce_frames = debounce_frames
        self.inconclusive_limit = 10

    def _head_visivel(self, kpts, frame_h, frame_w):
        """
        Retorna True se pelo menos 2 dos 5 keypoints da cabeça estiverem
        dentro dos limites do frame com confiança aceitável.
        Isso evita falso positivo quando a pessoa está cortada pelo enquadramento.
        """
        if kpts is None:
            return False
        head_pts = kpts[0:5]
        validos = 0
        for kp in head_pts:
            x, y, conf = float(kp[0]), float(kp[1]), float(kp[2])
            if conf > 0.2 and 5 < x < (frame_w - 5) and 5 < y < (frame_h - 5):
                validos += 1
        return validos >= 2

    def check_infraction_individual(self, detections, pose_results=None, frame_shape=None):
        people = {}
        active_ids = []

        # frame_shape = (H, W) — passado pelo main.py para checar visibilidade
        frame_h = frame_shape[0] if frame_shape else 9999
        frame_w = frame_shape[1] if frame_shape else 9999

        # 1. Identificar pessoas
        for det in detections:
            label = det["label"].lower().strip()
            if label == "person":
                pid = det["id"] if det["id"] is not None else f"temp_{len(people)}"
                active_ids.append(pid)
                people[pid] = {"bbox": det["bbox"], "has_helmet": False, "keypoints": None}

        # 2. Associar Keypoints às pessoas via IoU
        if pose_results:
            for r in pose_results:
                if r.keypoints is not None and r.boxes is not None:
                    for i, kpts in enumerate(r.keypoints.data):
                        pose_bbox = r.boxes.xyxy[i].tolist()
                        best_pid = None
                        best_iou = 0.3
                        for pid, pdata in people.items():
                            iou = self.calculate_iou(pose_bbox, pdata["bbox"])
                            if iou > best_iou:
                                best_iou = iou
                                best_pid = pid
                        if best_pid:
                            people[best_pid]["keypoints"] = kpts

        self.infraction_counters = {pid: c for pid, c in self.infraction_counters.items() if pid in active_ids}
        self.inconclusive_counters = {pid: c for pid, c in self.inconclusive_counters.items() if pid in active_ids}

        results = {}
        for pid, pdata in people.items():
            px1, py1, px2, py2 = pdata["bbox"]
            kpts = pdata.get("keypoints")

            # --- NOVO: ignorar pessoa cuja cabeça não está visível no frame ---
            # Se os keypoints da cabeça estão fora do frame ou com baixa confiança,
            # não é possível avaliar o EPI — não gera infração.
            if not self._head_visivel(kpts, frame_h, frame_w):
                # Reseta o contador para não acumular frames invisíveis
                self.infraction_counters[pid] = 0
                results[pid] = ("FORA DE ENQUADRAMENTO", True, pdata["bbox"], False, None)
                continue

            # --- Montar ROI da cabeça ---
            if kpts is not None and kpts[0][2] > 0.3:
                head_pts = kpts[0:5]
                valid_head_pts = head_pts[head_pts[:, 2] > 0.3]

                if len(valid_head_pts) > 0:
                    hcx = float(valid_head_pts[:, 0].mean())
                    hcy = float(valid_head_pts[:, 1].mean())
                    p_w = px2 - px1
                    roi_size_w = max(p_w * 0.75, 60)
                    roi_size_h = max(p_w * 0.80, 65)
                    s_x1 = hcx - roi_size_w / 2
                    s_y1 = hcy - roi_size_h
                    s_x2 = hcx + roi_size_w / 2
                    s_y2 = hcy + roi_size_h * 0.2
                else:
                    s_x1, s_y1, s_x2, s_y2 = px1, py1 - (py2 - py1) * 0.2, px2, py1 + (py2 - py1) * 0.4
            else:
                p_w = px2 - px1
                p_h = py2 - py1
                s_x1 = px1 - p_w * 0.2
                s_y1 = py1 - p_h * 0.25
                s_x2 = px2 + p_w * 0.2
                s_y2 = py1 + p_h * 0.4

            has_helmet_detected = False
            no_helmet_detected  = False
            helmet_bbox_for_person = None

            for det in detections:
                label = det["label"].lower().strip()
                if label in ["helmet", "capacete", "no helmet", "sem_capacete", "no_helmet"]:
                    hx1, hy1, hx2, hy2 = det["bbox"]
                    hcx_det = (hx1 + hx2) / 2
                    hcy_det = (hy1 + hy2) / 2
                    if s_x1 <= hcx_det <= s_x2 and s_y1 <= hcy_det <= s_y2:
                        if label in ["helmet", "capacete"]:
                            has_helmet_detected = True
                            helmet_bbox_for_person = det["bbox"]
                        else:
                            no_helmet_detected = True

            # Lógica de decisão
            if has_helmet_detected:
                visual_status = True
            elif no_helmet_detected:
                visual_status = False
            else:
                visual_status = None  # nada detectado na ROI = sem capacete

            if visual_status is True:
                msg = "EPI OK"
                self.infraction_counters[pid] = 0
                self.inconclusive_counters[pid] = 0
                is_new_log = False
            elif visual_status is False:
                msg = "SEM EPI"
                self.inconclusive_counters[pid] = 0
                self.infraction_counters[pid] = self.infraction_counters.get(pid, 0) + 1
                is_new_log = self.infraction_counters[pid] == self.debounce_frames
            else:
                self.inconclusive_counters[pid] = self.inconclusive_counters.get(pid, 0) + 1
                if self.inconclusive_counters[pid] >= self.inconclusive_limit:
                    msg = "SEM EPI"
                    self.infraction_counters[pid] = self.infraction_counters.get(pid, 0) + 1
                    is_new_log = self.infraction_counters[pid] == self.debounce_frames
                else:
                    msg = "VERIFICANDO..."
                    is_new_log = False

            final_bbox = helmet_bbox_for_person if (visual_status and helmet_bbox_for_person) else pdata["bbox"]
            results[pid] = (msg, visual_status, final_bbox, is_new_log, kpts)

        return results

    def calculate_iou(self, boxA, boxB):
        xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)
        boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
        boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)
        return interArea / float(boxAArea + boxBArea - interArea)