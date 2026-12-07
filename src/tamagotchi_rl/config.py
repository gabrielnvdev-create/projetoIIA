"""
Parâmetros padrão do projeto, com a ORIGEM de cada valor.

Manter os valores aqui (e não espalhados pelo código) facilita a interface de
demonstração, os testes e a reprodução dos experimentos.

Legenda da origem:
    [PITCH]    valor definido explicitamente no pitch do grupo
    [SUPOSIÇÃO] valor escolhido pela implementação porque o pitch não o define
"""

from dataclasses import dataclass


@dataclass
class Config:
    # --- Aprendizado (Q-learning / SARSA) ---------------------------------
    alpha: float = 0.3          # [PITCH] "TAXA DE APRENDIZADO α=0.3"
    gamma: float = 0.9          # [SUPOSIÇÃO] o pitch usa γ na fórmula, mas não dá o valor
    epsilon: float = 0.10       # [PITCH] "POLÍTICA ε-GREEDY: EXPLORAÇÃO 10%"
    q_init: float = 0.0         # [SUPOSIÇÃO] tabela Q começa zerada ("não sabe nada");
                                #   1.0 = inicialização otimista (melhoria avaliada no E6)

    # --- Exploração alternativa (para comparação na interface) ------------
    ucb_c: float = 1.0          # [SUPOSIÇÃO] constante de exploração do UCB1 (Aula 09)
    softmax_tau: float = 0.10   # [SUPOSIÇÃO] temperatura da política softmax

    # --- Recompensa ---------------------------------------------------------
    reward_treat: float = 1.0   # [PITCH] "RECOMPENSA: +1.00 BISCOITO"
    penalty_wrong: float = 0.0  # [PITCH] erros têm reforço "0.0 (Neutro)" na tabela Q do pitch

    # --- Ambiente -----------------------------------------------------------
    max_steps: int = 5          # [SUPOSIÇÃO] tentativas por comando antes de desistir
    distraction_prob: float = 0.0  # [SUPOSIÇÃO] chance de o cachorro se distrair (0 = determinístico)

    # --- Memória que enfraquece ("sem treino contínuo, os pesos decaem") ---
    decay_rate: float = 0.02    # [SUPOSIÇÃO] fração do peso perdida por episódio sem treinar o comando
    recall_threshold: float = 0.05  # [SUPOSIÇÃO] abaixo disso o cachorro "não lembra" e hesita

    # --- Progressão por fases (currículo) ----------------------------------
    use_curriculum: bool = True     # [PITCH] "Progressão por fases" (ensinar um truque de cada vez)
    mastery_threshold: float = 0.8  # [SUPOSIÇÃO] desempenho para liberar o próximo truque
                                    #   (regra fixa: taxa de acerto; Adestrador IA: nota)
    mastery_window: int = 20        # [SUPOSIÇÃO] janela (episódios) usada para medir o domínio
    review_prob: float = 0.3        # [SUPOSIÇÃO] chance de revisar um truque antigo

    # --- Quem escolhe o comando de cada sessão (segundo agente) -----------
    trainer_mode: str = "ia"        # "ia" = Adestrador IA (padrão) | "fases" = regra fixa | "aleatorio"
    trainer_strategy: str = "ucb1"  # [SUPOSIÇÃO] exploração do adestrador: "ucb1" (Aula 09) ou "epsilon"
    trainer_c: float = 0.3          # [SUPOSIÇÃO] constante do UCB1 do adestrador
    trainer_epsilon: float = 0.2    # [SUPOSIÇÃO] exploração do adestrador no modo ε-greedy
    trainer_alpha: float = 0.3      # [SUPOSIÇÃO] taxa das médias móveis de nota e progresso
    trainer_discount: float = 0.97  # [SUPOSIÇÃO] quanto a contagem de treinos "se apaga" a cada sessão
                                    #   (escolhido nas sementes de validação: 0.95–0.99 dão 100% de retenção)
    trainer_min_sessions: int = 5   # [SUPOSIÇÃO] sessões mínimas de um truque antes de o adestrador
                                    #   liberar o próximo (com nota ≥ mastery_threshold)

    seed: int = 42
