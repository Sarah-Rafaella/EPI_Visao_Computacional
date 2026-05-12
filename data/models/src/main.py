import cv2
import sys
import os
import time
from collections import deque

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../')))

from src.video.camera import VideoCapture
from src.detection.detector import EPIDetector
from src.rules.epi_rules import EPIRules
# Integração com o sistema de notificações do amigo
from src.interface.notificacao import enviar_se_importante
from src.rules.rules_engine import Alerta, NIVEL_PERIGO


def log_infraction(frame_inicial, frames_followup, pid, bbox, msg, detector):
    """
    Double-Check com janela de frames:
    Analisa o frame da infração + os próximos 5 frames capturados.
    Só confirma a infração se a MAIORIA dos frames não tiver capacete
    (votação: pelo menos 4 de 6 frames sem capacete).
    Usa ROI recortada da cabeça para reduzir falsos negativos de contexto.
    """
    todos_frames = [frame_inicial] + list(frames_followup)
    MINIMO_CONFIRMACOES = 4  # de 6 frames analisados

    votos_sem_capacete = 0
    melhor_frame = frame_inicial  # frame preferencial para salvar como evidência

    for i, f in enumerate(todos_frames):
        has_helmet, _ = detector.verify_evidence(f, person_bbox=bbox)
        if not has_helmet:
            votos_sem_capacete += 1
            if i > 0:
                # Prefere um frame de follow-up (mais estável) para evidência
                melhor_frame = f
        else:
            print(f"INFO: Frame {i+1}/6 descartou infração para ID {pid} (capacete detectado).")

    if votos_sem_capacete < MINIMO_CONFIRMACOES:
        print(f"INFO: Infração DESCARTADA para ID {pid} "
              f"({votos_sem_capacete}/6 frames sem capacete, mínimo {MINIMO_CONFIRMACOES}).")
        return False

    print(f"INFO: Infração CONFIRMADA para ID {pid} "
          f"({votos_sem_capacete}/6 frames sem capacete).")

    # Salva evidência com o melhor frame
    if not os.path.exists("evidencias"):
        os.makedirs("evidencias")

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    filename = f"evidencias/infracao_{pid}_{timestamp}.jpg"

    frame_salvar = melhor_frame.copy()
    cv2.putText(frame_salvar, "INFRAÇÃO CONFIRMADA", (int(bbox[0]), int(bbox[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.rectangle(frame_salvar, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), (0, 0, 255), 3)

    cv2.imwrite(filename, frame_salvar)

    with open("relatorio_epi.csv", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')};{pid};{msg};{filename}\n")
    print(f"ALERTA CONFIRMADO: Evidência salva em {filename}")
    return True


def run_system(source='video_teste.mp4', model_name='ppe2.pt'):
    """
    Função principal com Pose Estimation, Double-Check por janela de frames e notificações.
    """
    if os.path.exists(model_name):
        model_path = model_name
    elif os.path.exists('ppe2.pt'):
        model_path = 'ppe2.pt'
    else:
        model_path = 'yolov8n.pt'

    video    = VideoCapture(source)
    detector = EPIDetector(model_path=model_path, pose_model_path='yolov8n-pose.pt')
    rules    = EPIRules()

    print(f"\nSistema iniciado com Pose Estimation e Double-Check por janela de frames.")
    print(f"Modelo EPI: {model_path}")
    print("Pressione 'q' para sair.")

    FOLLOWUP_FRAMES = 5  # frames coletados após a infração para votação

    # Infrações pendentes aguardando frames de follow-up
    # pid -> {"frame_inicial", "bbox", "msg", "followup": deque}
    pendentes: dict = {}

    while True:
        frame = video.get_frame()
        if frame is None:
            break

        # 1. Detecção de EPIs e Pessoas
        results    = detector.detect(frame)
        detections = detector.process_results(results)

        # 2. Detecção de Pose (Esqueleto)
        pose_results = detector.get_poses(frame)

        # 3. Esqueleto visual
        frame = detector.draw_skeleton(frame, pose_results)

        # 4. Regras individuais
        individual_results = rules.check_infraction_individual(detections, pose_results)

        for pid, (msg, status, bbox, is_new) in individual_results.items():
            video.draw_alert_individual(frame, bbox, msg, status)

            # Nova infração detectada pelo debounce → registra como pendente
            if is_new and pid not in pendentes:
                pendentes[pid] = {
                    "frame_inicial": frame.copy(),
                    "bbox": bbox,
                    "msg": msg,
                    "followup": deque(maxlen=FOLLOWUP_FRAMES),
                }

        # Acumula frames de follow-up para cada infração pendente
        for pid in list(pendentes.keys()):
            p = pendentes[pid]
            p["followup"].append(frame.copy())

            # Quando tiver os 5 frames de follow-up, executa o double-check
            if len(p["followup"]) >= FOLLOWUP_FRAMES:
                confirmado = log_infraction(
                    p["frame_inicial"],
                    p["followup"],
                    pid,
                    p["bbox"],
                    p["msg"],
                    detector,
                )
                if confirmado:
                    alerta = Alerta(nivel=NIVEL_PERIGO, mensagem=f"ALERTA: Pessoa {pid} detectada SEM CAPACETE!")
                    enviar_se_importante(alerta)

                del pendentes[pid]

        video.display_frame(frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video.release()
    print("Sistema encerrado.")


if __name__ == "__main__":
    current_dir = os.path.dirname(__file__)
    video_path = os.path.join(current_dir, 'videoTeste', 'video_teste.mp4')
    if not os.path.exists(video_path):
        print(f"Vídeo não encontrado em {video_path}, tentando webcam...")
        video_path = 0

    model_path = os.path.join(current_dir, 'ppe2.pt')
    run_system(source=video_path, model_name=model_path)