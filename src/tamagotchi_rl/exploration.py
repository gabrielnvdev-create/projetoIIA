"""
POLÍTICAS DE EXPLORAÇÃO: como o agente equilibra explorar (testar algo novo)
e aproveitar (usar o que já aprendeu).

* EpsilonGreedy — a política do pitch (10% de exploração).
* UCB1          — Upper Confidence Bound, visto na Aula 09 (seleção do MCTS):
                  prefere ações pouco testadas até ter confiança nelas.
* Softmax       — sorteia ações com probabilidade proporcional a exp(Q/τ).

Todas devolvem (índice da ação, modo), onde modo ∈ {"explorou", "aproveitou"}
alimenta a interpretabilidade da interface ("por que o cachorro fez isso?").
"""

from __future__ import annotations

import math

import numpy as np


def argmax_random_tie(values: np.ndarray, rng: np.random.Generator) -> int:
    """argmax com desempate aleatório (no início todos os Q valem 0 → escolha caótica)."""
    best = np.flatnonzero(values == values.max())
    return int(rng.choice(best))


class Explorer:
    name = "base"

    def select(self, q_row, counts_row, rng) -> tuple[int, str]:
        raise NotImplementedError

    def end_episode(self) -> None:
        """Gancho para estratégias que mudam ao longo do tempo (ex.: decaimento de ε)."""

    def describe(self) -> str:
        return self.name


class EpsilonGreedy(Explorer):
    name = "ε-greedy"

    def __init__(self, epsilon: float = 0.1, decay: float = 1.0, min_epsilon: float = 0.0):
        self.epsilon = epsilon
        self.decay = decay            # 1.0 = ε fixo (como no pitch)
        self.min_epsilon = min_epsilon

    def select(self, q_row, counts_row, rng):
        if rng.random() < self.epsilon:
            return int(rng.integers(len(q_row))), "explorou"
        return argmax_random_tie(q_row, rng), "aproveitou"

    def end_episode(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.decay)

    def describe(self):
        return f"ε-greedy (ε={self.epsilon:.2f})"


class UCB1(Explorer):
    """a* = argmax_a [ Q(s,a) + c·sqrt( ln N(s) / N(s,a) ) ]; ações nunca testadas vêm primeiro."""

    name = "UCB1"

    def __init__(self, c: float = 1.0):
        self.c = c

    def select(self, q_row, counts_row, rng):
        untried = np.flatnonzero(counts_row == 0)
        if untried.size:
            return int(rng.choice(untried)), "explorou"
        total = counts_row.sum()
        bonus = self.c * np.sqrt(math.log(total) / counts_row)
        a = argmax_random_tie(q_row + bonus, rng)
        mode = "aproveitou" if q_row[a] == q_row.max() else "explorou"
        return a, mode

    def describe(self):
        return f"UCB1 (c={self.c:.2f})"


class Softmax(Explorer):
    name = "softmax"

    def __init__(self, tau: float = 0.1):
        self.tau = max(tau, 1e-6)

    def select(self, q_row, counts_row, rng):
        z = (q_row - q_row.max()) / self.tau
        p = np.exp(z)
        p /= p.sum()
        a = int(rng.choice(len(q_row), p=p))
        mode = "aproveitou" if q_row[a] == q_row.max() else "explorou"
        return a, mode

    def describe(self):
        return f"softmax (τ={self.tau:.2f})"


def make_explorer(kind: str, epsilon=0.1, ucb_c=1.0, tau=0.1, epsilon_decay=1.0) -> Explorer:
    kind = kind.lower()
    if kind in ("epsilon", "ε-greedy", "epsilon-greedy", "egreedy"):
        return EpsilonGreedy(epsilon, decay=epsilon_decay)
    if kind == "ucb1":
        return UCB1(ucb_c)
    if kind == "softmax":
        return Softmax(tau)
    raise ValueError(f"Política de exploração desconhecida: {kind}")
