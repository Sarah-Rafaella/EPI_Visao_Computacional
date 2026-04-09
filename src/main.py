from src.rules.rules_engine import MotorDeRegras
from src.rules.alert_manager import GerenciadorDeAlertas
from src.interface.display import exibir_alertas, exibir_cabecalho, exibir_resumo


def main():
    exibir_cabecalho()

    motor       = MotorDeRegras()
    gerenciador = GerenciadorDeAlertas()

    print("Rodando em modo de simulacao...\n")

    cenarios = [
        ("Pessoa com capacete",           [{"classe": "person",    "confianca": 0.95},
                                           {"classe": "helmet",    "confianca": 0.88}]),
        ("Pessoa SEM capacete",           [{"classe": "person",    "confianca": 0.92},
                                           {"classe": "no_helmet", "confianca": 0.85}]),
        ("Pessoa, capacete nao visto",    [{"classe": "person",    "confianca": 0.78}]),
        ("Area vazia",                    []),
    ]

    import time
    for descricao, deteccoes in cenarios:
        print(f"Cenario: {descricao}")
        alertas  = motor.analisar(deteccoes)
        visiveis = gerenciador.processar(alertas)
        exibir_alertas(visiveis if visiveis else alertas)
        time.sleep(0.3)

    exibir_resumo(gerenciador.resumo())


if __name__ == "__main__":
    main()
