import numpy as np

class EPIRules:
    def __init__(self, debounce_frames=15):
        self.infraction_counters = {} 
        self.debounce_frames = debounce_frames
        
    def check_infraction_individual(self, detections, pose_results=None):
        people = {}
        active_ids = []
        
        # 1. Identificar pessoas
        for det in detections:
            label = det["label"].lower().strip()
            if label == "person":
                pid = det["id"] if det["id"] is not None else f"temp_{len(people)}"
                active_ids.append(pid)
                people[pid] = {"bbox": det["bbox"], "has_helmet": False, "keypoints": None}

        # 2. Associar Keypoints (Pose) às pessoas baseada na BBox
        if pose_results:
            for r in pose_results:
                if r.keypoints is not None and r.boxes is not None:
                    for i, kpts in enumerate(r.keypoints.data):
                        pose_bbox = r.boxes.xyxy[i].tolist()
                        # Encontrar qual pessoa tem a bbox mais próxima
                        best_pid = None
                        best_iou = 0.5 # Mínimo de intersecção
                        
                        for pid, pdata in people.items():
                            iou = self.calculate_iou(pose_bbox, pdata["bbox"])
                            if iou > best_iou:
                                best_iou = iou
                                best_pid = pid
                        
                        if best_pid:
                            people[best_pid]["keypoints"] = kpts

        self.infraction_counters = {pid: c for pid, c in self.infraction_counters.items() if pid in active_ids}
        
        results = {}
        for pid, pdata in people.items():
            px1, py1, px2, py2 = pdata["bbox"]
            kpts = pdata.get("keypoints")

            # Lógica do Professor: Usar pontos reais do corpo
            if kpts is not None and kpts[0][2] > 0.5: # Ponto 0 é o nariz/cabeça
                # Se temos pose, focamos a busca ao redor do ponto da cabeça (índices 0-4)
                head_pts = kpts[0:5]
                valid_head_pts = head_pts[head_pts[:, 2] > 0.5]
                
                if len(valid_head_pts) > 0:
                    hcx = float(valid_head_pts[:, 0].mean())
                    hcy = float(valid_head_pts[:, 1].mean())
                    # ROI dinâmica baseada na escala da pessoa
                    # Aumentamos para 60% da largura para cobrir capacetes em ângulos
                    roi_size_w = (px2 - px1) * 0.6
                    roi_size_h = (px2 - px1) * 0.5
                    s_x1, s_y1 = hcx - roi_size_w, hcy - roi_size_h
                    s_x2, s_y2 = hcx + roi_size_w, hcy + roi_size_h
                else:
                    # Fallback para ROI padrão se pontos da cabeça estiverem ocultos
                    s_x1, s_y1, s_x2, s_y2 = px1, py1 - (py2-py1)*0.1, px2, py1 + (py2-py1)*0.3
            else:
                # Fallback: ROI clássica baseada no topo da BBox
                p_w = px2 - px1
                p_h = py2 - py1
                margem_x = p_w * 0.4
                margem_y = p_h * 0.2
                s_x1, s_y1 = px1 - margem_x, py1 - margem_y
                s_x2, s_y2 = px2 + margem_x, py1 + p_h * 0.5

            has_helmet_detected = False
            no_helmet_detected = False
            helmet_bbox_for_person = None

            for det in detections:
                label = det["label"].lower().strip()
                if label in ["helmet", "no helmet"]:
                    hx1, hy1, hx2, hy2 = det["bbox"]
                    hcx_det, hcy_det = (hx1 + hx2) / 2, (hy1 + hy2) / 2

                    if s_x1 <= hcx_det <= s_x2 and s_y1 <= hcy_det <= s_y2:
                        if label == "helmet":
                            has_helmet_detected = True
                            helmet_bbox_for_person = det["bbox"]
                        elif label == "no helmet":
                            no_helmet_detected = True
                            break 
            
            if no_helmet_detected:
                visual_status = False
            elif has_helmet_detected:
                visual_status = True
            else:
                visual_status = False

            msg = "EPI OK" if visual_status else "SEM EPI"
            
            if visual_status:
                self.infraction_counters[pid] = 0
                is_new_log = False
            else:
                self.infraction_counters[pid] = self.infraction_counters.get(pid, 0) + 1
                is_new_log = self.infraction_counters[pid] == self.debounce_frames
            
            final_bbox = helmet_bbox_for_person if (visual_status and helmet_bbox_for_person) else pdata["bbox"]
            results[pid] = (msg, visual_status, final_bbox, is_new_log)
                
        return results

    def calculate_iou(self, boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)
        boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
        boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)
        iou = interArea / float(boxAArea + boxBArea - interArea)
        return iou