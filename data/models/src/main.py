import cv2
import sys
import os
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../')))

from src.video.camera import VideoCapture
from src.detection.detector import EPIDetector
from src.rules.epi_rules import EPIRules

def log_infraction(frame, pid, bbox, msg):
    if not os.path.exists("evidencias"):
        os.makedirs("evidencias")
        
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    filename = f"evidencias/infracao_{pid}_{timestamp}.jpg"
    
    cv2.imwrite(filename, frame)
    
    with open("relatorio_epi.csv", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')};{pid};{msg};{filename}\n")
    print(f"ALERTA: Evidência em CORES salva em {filename}")

def run_system(source='video_teste.mp4', model_name='ppe.pt'):
    """
    Função principal para detecção de EPI individual.
    """
    # Tenta usar o modelo fornecido, se não existir, tenta ppe2.pt (melhor performance), depois ppe.pt, e por fim o padrão
    if os.path.exists(model_name):
        model_path = model_name
    elif os.path.exists('ppe2.pt'):
        model_path = 'ppe2.pt'
    elif os.path.exists('ppe.pt'):
        model_path = 'ppe.pt'
    else:
        model_path = 'yolov8n.pt'
    if model_path == 'yolov8n.pt':
        print("\nAVISO: Usando modelo padrão (yolov8n.pt).")
        print("Para detectar CAPACETES com precisão, baixe um modelo de EPI (PPE) e salve como 'ppe.pt'.")
    
    video = VideoCapture(source)
    detector = EPIDetector(model_path=model_path) 
    rules = EPIRules()
    
    print(f"\nIniciando o sistema com o modelo: {model_path}")
    print("Pressione 'q' para sair.")
    
    while True:
        frame = video.get_frame()
        if frame is None:
            break
            
        results = detector.detect(frame)
        detections = detector.process_results(results)
        
        individual_results = rules.check_infraction_individual(detections)

        for pid, (msg, status, bbox, is_new) in individual_results.items():
            video.draw_alert_individual(frame, bbox, msg, status)
            
            if is_new:
                log_infraction(frame.copy(), pid, bbox, msg)

        video.display_frame(frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    video.release()
    print("Sistema encerrado com sucesso.")

if __name__ == "__main__":
    video_path = os.path.join(os.path.dirname(__file__), 'videoTeste', 'video_teste.mp4')
    model_path = os.path.join(os.path.dirname(__file__), 'ppe2.pt')
    run_system(source=video_path, model_name=model_path)