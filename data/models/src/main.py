import cv2
import sys
import os
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../')))

from src.video.camera import VideoCapture
from src.detection.detector import EPIDetector
from src.rules.epi_rules import EPIRules

def log_infraction(frame, pid, bbox, msg, detector):
    """
    Realiza uma segunda análise minuciosa em um frame estático antes de salvar a evidência.
    """
    # 1. Faz o Double-Check na imagem capturada com confiança menor
    has_helmet, _ = detector.verify_evidence(frame)
    
    if has_helmet:
        print(f"INFO: Infração descartada para ID {pid} após Double-Check (Capacete detectado na foto).")
        return

    # 2. Se confirmou que realmente não tem EPI, salva a evidência
    if not os.path.exists("evidencias"):
        os.makedirs("evidencias")
        
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    filename = f"evidencias/infracao_{pid}_{timestamp}.jpg"
    
    # Adicionar marcação visual de confirmação na foto salva
    cv2.putText(frame, "INFRAÇÃO CONFIRMADA", (int(bbox[0]), int(bbox[1]-10)), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), (0, 0, 255), 3)
    
    cv2.imwrite(filename, frame)
    
    with open("relatorio_epi.csv", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')};{pid};{msg};{filename}\n")
    print(f"ALERTA CONFIRMADO: Evidência salva em {filename}")

def run_system(source='video_teste.mp4', model_name='ppe2.pt'):
    """
    Função principal com integração de Pose Estimation e Double-Check.
    """
    # Lógica de seleção de modelo de detecção
    if os.path.exists(model_name):
        model_path = model_name
    elif os.path.exists('ppe2.pt'):
        model_path = 'ppe2.pt'
    else:
        model_path = 'yolov8n.pt'
    
    video = VideoCapture(source)
    # Inicializa detector com modelo de pose
    detector = EPIDetector(model_path=model_path, pose_model_path='yolov8n-pose.pt') 
    rules = EPIRules()
    
    print(f"\nSistema iniciado com Pose Estimation e Double-Check.")
    print(f"Modelo EPI: {model_path}")
    print("Pressione 'q' para sair.")
    
    while True:
        frame = video.get_frame()
        if frame is None:
            break
            
        # 1. Detecção de EPIs e Pessoas
        results = detector.detect(frame)
        detections = detector.process_results(results)
        
        # 2. Detecção de Pose (Esqueleto)
        pose_results = detector.get_poses(frame)
        
        # 3. Desenha o esqueleto no frame
        frame = detector.draw_skeleton(frame, pose_results)
        
        # 4. Aplica regras usando BBoxes e Pose
        individual_results = rules.check_infraction_individual(detections, pose_results)

        for pid, (msg, status, bbox, is_new) in individual_results.items():
            video.draw_alert_individual(frame, bbox, msg, status)
            
            if is_new:
                #Analisa a foto novamente antes de salvar
                log_infraction(frame.copy(), pid, bbox, msg, detector)

        video.display_frame(frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    video.release()
    print("Sistema encerrado.")

if __name__ == "__main__":
    current_dir = os.path.dirname(__file__)
    video_path = os.path.join(current_dir, 'videoTeste', 'video_teste_2.mp4')
    # Verifica se o vídeo existe, se não usa 0 para webcam
    if not os.path.exists(video_path):
        print(f"Vídeo não encontrado em {video_path}, tentando webcam...")
        video_path = 0
        
    model_path = os.path.join(current_dir, 'ppe2.pt')
    run_system(source=video_path, model_name=model_path)