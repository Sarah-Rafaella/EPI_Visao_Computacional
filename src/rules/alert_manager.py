import time
from collections import deque
from src.rules.rules_engine import Alerta, NIVEL_PERIGO, NIVEL_AVISO, NIVEL_OK

COOLDOWN = {
    NIVEL_PERIGO: 3,   
    NIVEL_AVISO:  10,   
    NIVEL_OK:     30,   
}

HISTORICO_MAX = 100     


class GerenciadorDeAlertas:

    def __init__(self):
        self._ultimo_alerta: dict[str, float] = {}   
        self.historico: deque = deque(maxlen=HISTORICO_MAX)

    def processar(self, alertas: list) -> list:
        agora = time.time()
        para_exibir = []

        for alerta in alertas:
            ultimo = self._ultimo_alerta.get(alerta.nivel, 0)
            cooldown = COOLDOWN.get(alerta.nivel, 5)

            if agora - ultimo >= cooldown:
                self._ultimo_alerta[alerta.nivel] = agora
                self.historico.append(alerta)
                para_exibir.append(alerta)

        return para_exibir

    def resumo(self) -> dict:
        contagem = {NIVEL_OK: 0, NIVEL_AVISO: 0, NIVEL_PERIGO: 0}
        for a in self.historico:
            contagem[a.nivel] = contagem.get(a.nivel, 0) + 1
        return contagem

    def limpar_historico(self):
        self.historico.clear()
        self._ultimo_alerta.clear()
