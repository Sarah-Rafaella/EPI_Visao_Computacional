from dataclasses import dataclass, field
import time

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
