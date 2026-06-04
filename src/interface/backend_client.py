import requests
import os

BACKEND_URL = os.environ.get("SAFEVISION_BACKEND_URL", "http://localhost:8080")
CAMERA_ID   = os.environ.get("SAFEVISION_CAMERA_ID",   "camera-1")

def registrar_infracao_backend(pessoa_id: int, mensagem: str, evidencia_path: str, camera_id: str = None) -> bool:
    payload = {
        "pessoaId":      pessoa_id,
        "mensagem":      mensagem,
        "evidenciaPath": evidencia_path,
        "cameraId":      camera_id or CAMERA_ID,
    }
    try:
        r = requests.post(f"{BACKEND_URL}/api/internal/infracoes", json=payload, timeout=5)
        if r.status_code == 200:
            print(f"[BACKEND] Infração registrada: pessoa {pessoa_id}")
            return True
        print(f"[BACKEND] Erro HTTP {r.status_code}: {r.text}")
        return False
    except requests.exceptions.ConnectionError:
        print(f"[BACKEND] Sem conexão com {BACKEND_URL}. Infração salva só localmente.")
        return False
    except Exception as e:
        print(f"[BACKEND] Erro: {e}")
        return False
