"""
MÉTRICAS DE DESEMPENHO.

A orientação pede métricas "sempre que possível" (os exemplos dela — nós
expandidos, custo do caminho, tempo — são de busca). Para aprendizado por
reforço adaptamos:

* Taxa de acerto (teste)      — política gulosa (sem exploração, sem aprender)
                                testada em TODOS os pares (comando, postura).
* Custo do caminho            — nº de ações até o biscoito, comparado com o
                                mínimo encontrado pela BFS (oracle.py).
* Lacuna de otimalidade       — passos do agente − passos ótimos.
* Recompensa média (treino)   — média móvel do biscoito por episódio.
* Episódios até convergir     — 1º episódio em que a média móvel de acerto
                                atinge o limiar.
* Tempo de execução           — segundos de treino.

As avaliações NÃO alteram o agente: usam um gerador aleatório próprio e não
chamam learn().
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .agents import TabularAgent
from .environment import ACTIONS, COMMANDS, POSTURES, DogEnvironment, is_feasible, transition, TARGET_ACTION, state_index
from .oracle import optimal_plan


@dataclass
class EvalReport:
    success_rate: float
    mean_steps: float          # média de passos nos episódios bem-sucedidos
    optimality_gap: float      # média (passos − ótimo) nos episódios bem-sucedidos
    optimal_rate: float        # fração dos pares em que o agente fez o caminho ótimo
    per_command: dict          # comando -> taxa de acerto


def greedy_rollout(agent: TabularAgent, command: str, posture: str, max_steps: int,
                   rng: np.random.Generator) -> tuple[list[str], bool]:
    """Caminho que o agente segue, sem explorar, num ambiente determinístico. Não aprende."""
    path, p = [], posture
    for _ in range(max_steps):
        a = agent.decide(state_index(command, p), greedy=True, rng=rng).action
        name = ACTIONS[a]
        path.append(name)
        if name == TARGET_ACTION[command] and is_feasible(p, name):
            return path, True
        p = transition(p, name)
    return path, False


def evaluate(agent: TabularAgent, max_steps: int = 5, commands=COMMANDS, repeats: int = 1,
             seed: int = 12345) -> EvalReport:
    """Teste exaustivo: todos os pares (comando, postura) × `repeats`."""
    rng = np.random.default_rng(seed)
    succ, steps, gaps, optimal = [], [], [], []
    per_cmd = {}
    for c in commands:
        cs = []
        for p in POSTURES:
            best = len(optimal_plan(c, p))
            for _ in range(repeats):
                path, ok = greedy_rollout(agent, c, p, max_steps, rng)
                cs.append(ok)
                if ok:
                    steps.append(len(path))
                    gaps.append(len(path) - best)
                    optimal.append(len(path) == best)
                else:
                    optimal.append(False)
        per_cmd[c] = float(np.mean(cs))
        succ.extend(cs)
    return EvalReport(
        success_rate=float(np.mean(succ)),
        mean_steps=float(np.mean(steps)) if steps else float("nan"),
        optimality_gap=float(np.mean(gaps)) if gaps else float("nan"),
        optimal_rate=float(np.mean(optimal)),
        per_command=per_cmd,
    )


def moving_average(x, window: int = 20) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return x
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty(len(x))
    for i in range(len(x)):
        lo = max(0, i + 1 - window)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def episodes_to_convergence(successes, threshold: float = 0.9, window: int = 20) -> int | None:
    """Primeiro episódio (1-indexado) com média móvel de acerto ≥ limiar e janela cheia."""
    ma = moving_average(successes, window)
    for i in range(window - 1, len(ma)):
        if ma[i] >= threshold:
            return i + 1
    return None


def q_table_frame(agent: TabularAgent):
    """Tabela Q legível (pandas) para a interface e para o relatório."""
    import pandas as pd

    idx = [f"{c} | {p}" for c in COMMANDS for p in POSTURES]
    return pd.DataFrame(agent.Q, index=idx, columns=list(ACTIONS))
