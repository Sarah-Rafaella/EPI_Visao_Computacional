import requests
from src.rules.rules_engine import NIVEL_OK, NIVEL_AVISO, NIVEL_PERIGO

CANAL = "epi-visao-artur"

ICONE = {
    NIVEL_OK:     "white_check_mark",
    NIVEL_AVISO:  "warning",
    NIVEL_PERIGO: "rotating_light",
}

PRIORIDADE = {
    NIVEL_OK:     "low",
    NIVEL_AVISO:  "default",
    NIVEL_PERIGO: "urgent",
}


def enviar_notificacao(alerta) -> bool:
    try:
        requests.post(
            f"https://ntfy.sh/{CANAL}",
            data=alerta.mensagem.encode("utf-8"),
            headers={
                "Title":    "Monitoramento de EPIs",
                "Priority": PRIORIDADE.get(alerta.nivel, "default"),
                "Tags":     ICONE.get(alerta.nivel, "bell"),
            },
            timeout=5,
        )
        return True
    except requests.exceptions.ConnectionError:
        print("[NOTIFICACAO] Sem conexao com a internet.")
        return False
    except Exception as e:
        print(f"[NOTIFICACAO] Erro ao enviar: {e}")
        return False


def enviar_se_importante(alerta) -> None:
    if alerta.nivel in (NIVEL_AVISO, NIVEL_PERIGO):
        enviar_notificacao(alerta)
