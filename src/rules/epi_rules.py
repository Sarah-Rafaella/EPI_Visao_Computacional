class EPIRules:
    def __init__(self, debounce_frames=15):
        self.infraction_counters = {} 
        self.debounce_frames = debounce_frames
        
    def check_infraction_individual(self, detections):
        people = {}
        active_ids = []
        
        for det in detections:
            label = det['label'].lower().strip()
            if label == 'person':
                pid = det['id'] if det['id'] is not None else f"temp_{len(people)}"
                active_ids.append(pid)
                people[pid] = {'bbox': det['bbox'], 'has_helmet': False}

        self.infraction_counters = {pid: c for pid, c in self.infraction_counters.items() if pid in active_ids}
        
        results = {}
        for pid, pdata in people.items():
            px1, py1, px2, py2 = pdata["bbox"]

            p_w = px2 - px1
            p_h = py2 - py1
            margem = max(p_w, p_h) * 0.3 
            
            s_x1, s_y1 = px1 - margem, py1 - margem
            s_x2, s_y2 = px2 + margem, py2 + margem

            has_helmet_detected = False
            no_helmet_detected = False
            helmet_bbox_for_person = None

            for det in detections:
                label = det["label"].lower().strip()
                
                if label in ["helmet", "no helmet"]:
                    hx1, hy1, hx2, hy2 = det["bbox"]
                    hcx, hcy = (hx1 + hx2) / 2, (hy1 + hy2) / 2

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
            
            final_bbox = helmet_bbox_for_person if visual_status else pdata["bbox"]
            results[pid] = (msg, visual_status, final_bbox, is_new_log)
                
        return results