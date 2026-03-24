class EPIRules:
    """
    Classe responsável pela lógica de negócio do sistema de EPI.
    Garante sincronia visual 100% entre cor e texto.
    """
    def __init__(self, debounce_frames=15):
        self.infraction_counters = {} 
        self.debounce_frames = debounce_frames
        
    def check_infraction_individual(self, detections):
        people = {}
        helmets = []
        
        # 1. Separar pessoas e capacetes (Comparação Exata)
        active_ids = []
        for det in detections:
            label = det['label'].lower().strip()
            if label == 'person':
                pid = det['id'] if det['id'] is not None else f"temp_{len(people)}"
                active_ids.append(pid)
                people[pid] = {'bbox': det['bbox'], 'has_helmet': False}
            elif label == 'helmet':
                helmets.append(det['bbox'])
        
        # Limpa contadores de quem saiu da cena
        self.infraction_counters = {pid: c for pid, c in self.infraction_counters.items() if pid in active_ids}
        
        results = {}
        for pid, pdata in people.items():
            px1, py1, px2, py2 = pdata['bbox']

            # --- ADICIONE ESTAS DUAS LINHAS ABAIXO ---
            p_width = px2 - px1
            p_height = py2 - py1
            # -----------------------------------------

            margem_x = p_width * 0.2
            margem_y = p_height * 0.2

            # A nova área de busca engloba o corpo todo + margens
            search_x1, search_y1 = px1 - margem_x, py1 - margem_y
            search_x2, search_y2 = px2 + margem_x, py2 + margem_y

            for h_bbox in helmets:
                hx1, hy1, hx2, hy2 = h_bbox
                hcx, hcy = (hx1 + hx2) / 2, (hy1 + hy2) / 2
                
                # Verifica se o centro do capacete está dentro da área expandida da pessoa
                if search_x1 <= hcx <= search_x2 and search_y1 <= hcy <= search_y2:
                    pdata['has_helmet'] = True
                    break
            
            # --- CORREÇÃO DE SINCRONIA ---
            # O status visual (cor e texto) agora é 100% instantâneo
            visual_status = pdata['has_helmet']
            msg = "EPI OK" if visual_status else "SEM EPI"
            
            # O log de infração (salvar foto) continua usando o debounce para ser profissional
            if visual_status:
                self.infraction_counters[pid] = 0
                is_new_log = False
            else:
                self.infraction_counters[pid] = self.infraction_counters.get(pid, 0) + 1
                # Só gera o log (is_new_log = True) no momento exato em que atinge o limite
                is_new_log = self.infraction_counters[pid] == self.debounce_frames
            
            # Retorna: (Mensagem, Status Visual, BBox, Flag para Log)
            results[pid] = (msg, visual_status, pdata['bbox'], is_new_log)
                
        return results
