import cv2
import sys
import os
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../')))

from src.video.camera import VideoCapture
from src.detection.detector import EPIDetector
from src.rules.epi_rules import EPIRules

def run_system(source='video_teste.mp4', model_name='ppe.pt'):
    """
    Função principal para detecção de EPI individual.
    """
    # Verifica se o modelo especializado existe, senão usa o padrão e avisa.
    model_path = model_name if os.path.exists(model_name) else 'yolov8n.pt'
    if model_path == 'yolov8n.pt':
        print("\nAVISO: Usando modelo padrão (yolov8n.pt).")
        print("Para detectar CAPACETES com precisão, baixe um modelo de EPI (PPE) e salve como 'ppe.pt'.")
    
    video = VideoCapture(source)
    detector = EPIDetector(model_path=model_path) 
    rules = EPIRules()
    
    print(f"\nIniciando o sistema com o modelo: {model_path}")
    print("Pressione 'q' para sair.")
    
    while True:
    
        frame_color = video.get_frame()
        if frame_color is None:
            break
            
        frame_gray = cv2.cvtColor(frame_color, cv2.COLOR_BGR2GRAY)
        
        frame_blurred = cv2.GaussianBlur(frame_gray, (3, 3), 0)
        
        frame_to_detect = cv2.cvtColor(frame_blurred, cv2.COLOR_GRAY2BGR)
        
        results = detector.detect(frame_to_detect)
        detections = detector.process_results(results)
        
        for det in detections:
            if det['label'] == 'person':
                x1, y1, x2, y2 = map(int, det['bbox'])
                
                y_start = max(0, y1 - 40)
                head_h = int((y2 - y1) * 0.4)
                head_crop = frame_gray[y_start:y1+head_h, x1:x2]
                
                if head_crop.size > 0:
                    crop_results = detector.detect_in_crop(head_crop)
                    
                    for r in crop_results:
                        for b in r.boxes:
                            if detector.model.names[int(b.cls[0])].lower() == 'helmet':
                                hx1, hy1, hx2, hy2 = b.xyxy[0].tolist()
                                detections.append({
                                    'bbox': (x1 + hx1, y_start + hy1, x1 + hx2, y_start + hy2),
                                    'label': 'helmet',
                                    'conf': float(b.conf[0]),
                                    'id': None
                                })

        # Ele só vai dar "SEM EPI" se a pessoa ficar sem capacete por 15 frames seguidos!
        individual_results = rules.check_infraction_individual(detections)

        for pid, (msg, status, bbox, is_new) in individual_results.items():

            video.draw_alert_individual(frame_to_detect, bbox, msg, status)
            
            if is_new:
                log_infraction(frame_color.copy(), pid, bbox, msg)

        video.display_frame(frame_to_detect)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

            
    video.release()
    print("Sistema encerrado com sucesso.")

if __name__ == "__main__":

    def log_infraction(frame, pid, bbox, msg):
        if not os.path.exists("evidencias"):
            os.makedirs("evidencias")
            
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        filename = f"evidencias/infracao_{pid}_{timestamp}.jpg"
        
        cv2.imwrite(filename, frame)
        
        with open("relatorio_epi.csv", "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')};{pid};{msg};{filename}\n")
        print(f"ALERTA: Evidência em CORES salva em {filename}")

     #run_system(source='video_teste.mp4', model_name='ppe.pt'), source= 0, model_name='ppe.pt' para abrir com a webcam
    run_system(source='data/models/src/videoTeste/video_teste.mp4', model_name='data/models/src/ppe.pt')
