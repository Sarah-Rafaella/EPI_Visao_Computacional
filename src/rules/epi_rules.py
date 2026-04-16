class EPIRules:
    def __init__(self, debounce_frames=15):
        self.infraction_counters = {} 
        self.debounce_frames = debounce_frames
        
    def check_infraction_individual(self, detections):
        people = {}
        active_ids = []
        
        for det in detections:
            label = det["label"].lower().strip()
            if label == "person":
                pid = det["id"] if det["id"] is not None else f"temp_{len(people)}"
                active_ids.append(pid)
                people[pid] = {"bbox": det["bbox"], "has_helmet": False}

        self.infraction_counters = {pid: c for pid, c in self.infraction_counters.items() if pid in active_ids}
        
        results = {}
        for pid, pdata in people.items():
            px1, py1, px2, py2 = pdata["bbox"]

            # Aumenta a margem para cobrir a área da cabeça de forma mais abrangente
            p_w = px2 - px1
            p_h = py2 - py1
            margem_x = p_w * 0.4  # Aumenta a margem horizontal
            margem_y = p_h * 0.2  # Aumenta a margem vertical, focando na parte superior
            
            # Define a região de interesse para a cabeça (parte superior da pessoa)
            # Aumentamos o ROI para 50% da altura da pessoa para garantir que capacetes em pessoas inclinadas sejam detectados
            s_x1, s_y1 = px1 - margem_x, py1 - margem_y
            s_x2, s_y2 = px2 + margem_x, py1 + p_h * 0.5 # Aumentado de 0.3 para 0.5

            has_helmet_detected = False
            no_helmet_detected = False
            helmet_bbox_for_person = None

            for det in detections:
                label = det["label"].lower().strip()
                
                if label in ["helmet", "no helmet"]:
                    hx1, hy1, hx2, hy2 = det["bbox"]
                    # Calcula o centro da bbox do capacete
                    hcx, hcy = (hx1 + hx2) / 2, (hy1 + hy2) / 2

                    # Verifica se o centro do capacete está dentro da região de interesse da cabeça da pessoa
                    if s_x1 <= hcx <= s_x2 and s_y1 <= hcy <= s_y2:
                        if label == "helmet":
                            has_helmet_detected = True
                            helmet_bbox_for_person = det["bbox"]
                        elif label == "no helmet":
                            no_helmet_detected = True
                            break 
            
            if no_helmet_detected:
                visual_status = False # Infração clara (modelo detectou 'no helmet')
            elif has_helmet_detected:
                visual_status = True  # Capacete detectado
            else:
                visual_status = False # Nem capacete, nem 'no helmet' detectado na área

            msg = "EPI OK" if visual_status else "SEM EPI"
            
            if visual_status:
                self.infraction_counters[pid] = 0
                is_new_log = False
            else:
                self.infraction_counters[pid] = self.infraction_counters.get(pid, 0) + 1
                is_new_log = self.infraction_counters[pid] == self.debounce_frames
            
            # Se o capacete foi detectado, usamos a bbox dele para desenhar o círculo.
            # Se não, usamos a bbox da pessoa para o alerta de infração.
            final_bbox = helmet_bbox_for_person if (visual_status and helmet_bbox_for_person) else pdata["bbox"]
            results[pid] = (msg, visual_status, final_bbox, is_new_log)
                
        return results