from dataclasses import dataclass, field
from typing import Optional
import time


CONFIANCA_MINIMA = 0.5   
CLASSES_PESSOA   = {"person"}   
CLASSES_CAPACETE = {"helmet"}   
CLASSES_SEM_CAP  = {"no_helmet", "no helmet", "sem_capacete"} 


NIVEL_OK      = "OK"
NIVEL_AVISO   = "AVISO"
NIVEL_PERIGO  = "PERIGO"


@dataclass
class Alerta:
    nivel:     str
    mensagem:  str
    timestamp: float = field(default_factory=time.time)

    def __str__(self):
        hora = time.strftime("%H:%M:%S", time.localtime(self.timestamp))
        return f"[{hora}] [{self.nivel}] {self.mensagem}"


class MotorDeRegras:

    def analisar(self, deteccoes: list[dict]) -> list[Alerta]:
        if not deteccoes:
            return [Alerta(NIVEL_OK, "Nenhuma detecção no frame.")]

        deteccoes_validas = self._filtrar_confianca(deteccoes)

        tem_pessoa   = self._tem_classe(deteccoes_validas, CLASSES_PESSOA)
        tem_capacete = self._tem_classe(deteccoes_validas, CLASSES_CAPACETE)
        sem_capacete = self._tem_classe(deteccoes_validas, CLASSES_SEM_CAP)

        alertas = []

        if tem_pessoa and sem_capacete:
            alertas.append(Alerta(
                NIVEL_PERIGO,
                "⛔ PESSOA SEM CAPACETE detectada! Risco de segurança."
            ))

        elif tem_pessoa and not tem_capacete and not sem_capacete:
            alertas.append(Alerta(
                NIVEL_AVISO,
                "⚠️  Pessoa detectada, mas nenhum capacete identificado. Verifique a cena."
            ))

        elif tem_pessoa and tem_capacete:
            alertas.append(Alerta(
                NIVEL_OK,
                "✅ Pessoa com capacete detectada. Segurança OK."
            ))

        elif not tem_pessoa and tem_capacete:
            alertas.append(Alerta(
                NIVEL_AVISO,
                "Capacete detectado, mas nenhuma pessoa no frame."
            ))

        else:
            alertas.append(Alerta(
                NIVEL_OK,
                "Área monitorada sem pessoas no momento."
            ))

        return alertas

    def _filtrar_confianca(self, deteccoes: list[dict]) -> list[dict]:
        return [
            d for d in deteccoes
            if d.get("confianca", 1.0) >= CONFIANCA_MINIMA
        ]

    def _tem_classe(self, deteccoes: list[dict], classes_alvo: set[str]) -> bool:
        return any(
            d.get("classe", "").lower() in classes_alvo
            for d in deteccoes
        )
#testando