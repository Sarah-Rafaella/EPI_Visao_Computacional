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
                        best_pid = None
                        best_iou = 0.3 # Reduzi um pouco para ser mais tolerante na associação
                        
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

            # --- AJUSTE DE PRECISÃO NA ROI ---
            if kpts is not None and kpts[0][2] > 0.3: # Reduzi confiança do ponto para 0.3
                head_pts = kpts[0:5]
                valid_head_pts = head_pts[head_pts[:, 2] > 0.3]
                
                if len(valid_head_pts) > 0:
                    hcx = float(valid_head_pts[:, 0].mean())
                    hcy = float(valid_head_pts[:, 1].mean())
                    
                    # Aumentamos a ROI para cima e para os lados
                    # O capacete fica ACIMA dos olhos, então subimos o topo da ROI
                    p_w = px2 - px1
                    roi_size_w = p_w * 0.75 # Mais largo (era 0.6)
                    roi_size_h = p_w * 0.80 # Mais alto para pegar o topo do capacete
                    
                    s_x1, s_y1 = hcx - roi_size_w/2, hcy - roi_size_h
                    s_x2, s_y2 = hcx + roi_size_w/2, hcy + roi_size_h * 0.2
                else:
                    # Fallback melhorado
                    s_x1, s_y1, s_x2, s_y2 = px1, py1 - (py2-py1)*0.2, px2, py1 + (py2-py1)*0.4
            else:
                # Fallback clássico mais generoso no topo
                p_w = px2 - px1
                p_h = py2 - py1
                s_x1, s_y1 = px1 - p_w*0.2, py1 - p_h*0.25
                s_x2, s_y2 = px2 + p_w*0.2, py1 + p_h*0.4

            has_helmet_detected = False
            no_helmet_detected = False
            helmet_bbox_for_person = None

            for det in detections:
                label = det["label"].lower().strip()
                # Aceita variações de nomes que o modelo pode gerar
                if label in ["helmet", "capacete", "no helmet", "sem_capacete", "no_helmet"]:
                    hx1, hy1, hx2, hy2 = det["bbox"]
                    hcx_det, hcy_det = (hx1 + hx2) / 2, (hy1 + hy2) / 2

                    if s_x1 <= hcx_det <= s_x2 and s_y1 <= hcy_det <= s_y2:
                        if label in ["helmet", "capacete"]:
                            has_helmet_detected = True
                            helmet_bbox_for_person = det["bbox"]
                        else:
                            no_helmet_detected = True
            
            # Lógica de decisão final
            if has_helmet_detected:
                visual_status = True # Se achou capacete, tá OK
            elif no_helmet_detected:
                visual_status = False # Se achou "sem capacete", é infração
            else:
                visual_status = False # Se não achou nada na cabeça, por segurança é infração
            
            # --- FIM DOS AJUSTES ---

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
        xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)
        boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
        boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)
        return interArea / float(boxAArea + boxBArea - interArea)