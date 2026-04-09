import os
import time
from src.rules.rules_engine import Alerta, NIVEL_OK, NIVEL_AVISO, NIVEL_PERIGO


COR = {
    NIVEL_OK:     "\033[92m",   # verde
    NIVEL_AVISO:  "\033[93m",   # amarelo
    NIVEL_PERIGO: "\033[91m",   # vermelho
}
RESET   = "\033[0m"
NEGRITO = "\033[1m"
CINZA   = "\033[90m"


def exibir_alertas(alertas: list) -> None:
    for alerta in alertas:
        cor = COR.get(alerta.nivel, "")
        hora = time.strftime("%H:%M:%S", time.localtime(alerta.timestamp))
        print(f"{cor}{NEGRITO}[{alerta.nivel}]{RESET} {CINZA}{hora}{RESET}  {alerta.mensagem}")


def exibir_cabecalho() -> None:
    largura = 52
    print("\n" + "=" * largura)
    print(f"{'SISTEMA DE MONITORAMENTO DE EPIs':^{largura}}")
    print(f"{'Deteccao de capacetes em tempo real':^{largura}}")
    print("=" * largura + "\n")


def exibir_resumo(resumo: dict) -> None:
    print("\n" + "-" * 40)
    print(f"{NEGRITO}Resumo da sessao:{RESET}")
    for nivel, count in resumo.items():
        cor = COR.get(nivel, "")
        print(f"  {cor}{nivel:<8}{RESET}: {count} ocorrencia(s)")
    print("-" * 40 + "\n")


def limpar_tela() -> None:
    os.system("cls" if os.name == "nt" else "clear")
