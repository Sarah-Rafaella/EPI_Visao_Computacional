import cv2
import sys
import os
import time
from collections import deque

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../')))

from src.video.camera import VideoCapture
from src.detection.detector import EPIDetector
from src.rules.epi_rules import EPIRules
from src.interface.notificacao import enviar_se_importante
from src.interface.backend_client import registrar_infracao_backend
from src.rules.rules_engine import Alerta, NIVEL_PERIGO

EVIDENCIAS_DIR = "evidencias"
FRAME_ATUAL    = os.path.join(EVIDENCIAS_DIR, "frame_atual.jpg")


def salvar_frame_atual(frame):
    if not os.path.exists(EVIDENCIAS_DIR):
        os.makedirs(EVIDENCIAS_DIR)
    cv2.imwrite(FRAME_ATUAL, frame)


def log_infraction(frame_inicial, frames_followup, pid, bbox, msg, detector, keypoints=None):
    todos_frames = [frame_inicial] + list(frames_followup)
    # Aumentado para 5/6 para reduzir falso positivo no double-check
    MINIMO_CONFIRMACOES = 5

    votos_sem_capacete = 0
    melhor_frame = frame_inicial

    for i, f in enumerate(todos_frames):
        has_helmet, _ = detector.verify_evidence(f, person_bbox=bbox, keypoints=keypoints)
        if not has_helmet:
            votos_sem_capacete += 1
            if i > 0:
                melhor_frame = f
        else:
            print(f"INFO: Frame {i+1}/6 descartou infração para ID {pid} (capacete detectado).")

    if votos_sem_capacete < MINIMO_CONFIRMACOES:
        print(f"INFO: Infração DESCARTADA para ID {pid} "
              f"({votos_sem_capacete}/6 frames sem capacete, mínimo {MINIMO_CONFIRMACOES}).")
        return None

    print(f"INFO: Infração CONFIRMADA para ID {pid} ({votos_sem_capacete}/6 frames sem capacete).")

    if not os.path.exists(EVIDENCIAS_DIR):
        os.makedirs(EVIDENCIAS_DIR)

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    filename  = os.path.join(EVIDENCIAS_DIR, f"infracao_{pid}_{timestamp}.jpg")

    frame_salvar = melhor_frame.copy()
    cv2.imwrite(filename, frame_salvar)

    with open("relatorio_epi.csv", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')};{pid};{msg};{filename}\n")

    print(f"ALERTA CONFIRMADO: Evidência salva em {filename}")
    return filename


def run_system(source='video_teste.mp4', model_name='ppe2.pt'):
    if os.path.exists(model_name):
        model_path = model_name
    elif os.path.exists('ppe2.pt'):
        model_path = 'ppe2.pt'
    else:
        model_path = 'yolov8n.pt'

    video    = VideoCapture(source)
    detector = EPIDetector(model_path=model_path, pose_model_path='yolov8n-pose.pt')
    rules    = EPIRules()

    print(f"\nSistema SafeVision iniciado. Modelo: {model_path}")
    print(f"Frames sendo salvos para o Dashboard em tempo real (sem janela local).")
    print("Pressione Ctrl+C para encerrar.\n")

    FOLLOWUP_FRAMES = 5
    pendentes: dict = {}
    frame_count = 0

# --- NOVO MÉTODO PARA CHECAR VISIBILIDADE DA CABEÇA ---
    start_time = time.time()

    while True:
        frame = video.get_frame()
        if frame is None:
            break

        results            = detector.detect(frame)
        detections         = detector.process_results(results)
        pose_results       = detector.get_poses(frame)
        frame_limpo        = frame.copy()
        frame              = detector.draw_skeleton(frame, pose_results)

        # Passa frame.shape para checar visibilidade da cabeça
        individual_results = rules.check_infraction_individual(
            detections, pose_results, frame_shape=frame.shape[:2]
        )

        for pid, (msg, status, bbox, is_new, kpts) in individual_results.items():
            # Não desenha alerta para pessoas fora de enquadramento
            if msg != "FORA DE ENQUADRAMENTO":
                video.draw_alert_individual(frame, bbox, msg, status)
            if is_new and pid not in pendentes:
                pendentes[pid] = {
                    "frame_inicial": frame_limpo.copy(),
                    "bbox":     bbox,
                    "msg":      msg,
                    "keypoints": kpts,
                    "followup": deque(maxlen=FOLLOWUP_FRAMES),
                }

        for pid in list(pendentes.keys()):
            p = pendentes[pid]
            p["followup"].append(frame_limpo.copy())

            if len(p["followup"]) >= FOLLOWUP_FRAMES:
                filename = log_infraction(
                    p["frame_inicial"],
                    p["followup"],
                    pid,
                    p["bbox"],
                    p["msg"],
                    detector,
                    keypoints=p.get("keypoints")
                )
                if filename:
                    alerta = Alerta(nivel=NIVEL_PERIGO, mensagem=f"ALERTA: Pessoa {pid} detectada SEM CAPACETE!")
                    enviar_se_importante(alerta)
                    registrar_infracao_backend(
                        pessoa_id=pid,
                        mensagem=p["msg"],
                        evidencia_path=filename,
                        camera_id="camera-1",
                    )

                del pendentes[pid]

        frame_count += 1
        if frame_count % 3 == 0:
            salvar_frame_atual(frame)
        if frame_count % 30 == 0:
            print(f"FPS: {frame_count / (time.time() - start_time):.1f}")    

    video.release()
    print("Sistema encerrado.")


if __name__ == "__main__":
    current_dir = os.path.dirname(__file__)
    video_path  = os.path.join(current_dir, 'videoTeste', 'video_teste.mp4')
    if not os.path.exists(video_path):
        print(f"Vídeo não encontrado em {video_path}, tentando webcam...")
        video_path = 0
    model_path = os.path.join(current_dir, 'ppe2.pt')
    run_system(source=video_path, model_name=model_path)