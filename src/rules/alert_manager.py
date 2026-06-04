import time
from collections import deque
from src.rules.rules_engine import Alerta, NIVEL_PERIGO, NIVEL_AVISO, NIVEL_OK

COOLDOWN = {
    NIVEL_PERIGO: 3,   
    NIVEL_AVISO:  10,   
    NIVEL_OK:     30,   
}

class GerenciadorDeAlertas:
    def __init__(self):
        self._ultimo_alerta: dict[str, float] = {}   
        self.historico: deque = deque(maxlen=100)

    def processar(self, alertas: list) -> list:
        agora = time.time()
        para_exibir = []
        for alerta in alertas:
            ultimo = self._ultimo_alerta.get(alerta.nivel, 0)
            if agora - ultimo >= COOLDOWN.get(alerta.nivel, 5):
                self._ultimo_alerta[alerta.nivel] = agora
                self.historico.append(alerta)
                para_exibir.append(alerta)
        return para_exibir
