"""
SEGUNDO AGENTE: O ADESTRADOR.

O cachorro (agents.py) aprende QUAL AÇÃO fazer para cada comando.
O adestrador aprende QUAL COMANDO TREINAR em cada momento.

Ele não conhece a tabela Q do cachorro: só vê o resultado de cada sessão
(ganhou o biscoito? em quantas tentativas?), como um adestrador de verdade.
A ideia vem do Teacher-Student Curriculum Learning (Matiisen et al., 2020):
treinar mais o que está melhorando mais rápido e voltar ao que está piorando
(esquecimento). O sinal de recompensa do adestrador é o PROGRESSO DE
APRENDIZADO do cachorro, não o biscoito.

Para cada comando c, o adestrador guarda:
    nota[c]      média móvel do desempenho do cachorro em c (0 a 1)
    progresso[c] média móvel da VARIAÇÃO da nota; positiva = melhorando,
                 negativa = piorando (esquecendo)
    N[c]         quantas vezes treinou c

Escolha do comando (problema de bandido multibraço):
    UCB1 (Aula 09):  argmax_c  |progresso[c]| + c_ucb · sqrt( ln N_total / N[c] )
    ε-greedy:        com prob. ε um comando ao acaso, senão argmax |progresso[c]|

O valor absoluto faz o adestrador se interessar tanto por um truque que está
sendo aprendido quanto por um que está sendo esquecido.

Desempenho de uma sessão (o que o adestrador observa):
    1 / tentativas se o cachorro ganhou o biscoito, 0 caso contrário.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .environment import COMMANDS


@dataclass
class TrainerDecision:
    """Por que o adestrador escolheu esse comando (para a interface explicar)."""

    command: str
    mode: str      # "novo" (nunca treinado), "progresso", "explorou"
    scores: dict   # comando -> valor usado na escolha


class AdestradorAgent:
    name = "Adestrador IA"

    def __init__(self, strategy: str = "ucb1", c: float = 0.3, epsilon: float = 0.2,
                 alpha: float = 0.3, rng: np.random.Generator | None = None):
        self.strategy = strategy
        self.c = c
        self.epsilon = epsilon
        self.alpha = alpha  # taxa das médias móveis (pondera mais o recente: o cachorro muda)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.nota = {cmd: 0.0 for cmd in COMMANDS}
        self.progresso = {cmd: 0.0 for cmd in COMMANDS}
        self.N = {cmd: 0 for cmd in COMMANDS}
        self.last: TrainerDecision | None = None

    # ------------------------------------------------------------- decisão
    def scores(self, available) -> dict:
        total = max(1, sum(self.N[c] for c in available))
        out = {}
        for cmd in available:
            value = abs(self.progresso[cmd])
            if self.strategy == "ucb1" and self.N[cmd] > 0:
                value += self.c * math.sqrt(math.log(total) / self.N[cmd])
            out[cmd] = value
        return out

    def choose(self, available) -> TrainerDecision:
        available = list(available)
        untried = [c for c in available if self.N[c] == 0]
        if untried:
            cmd = untried[self.rng.integers(len(untried))]
            self.last = TrainerDecision(cmd, "novo", self.scores(available))
            return self.last
        sc = self.scores(available)
        if self.strategy == "epsilon" and self.rng.random() < self.epsilon:
            cmd = available[self.rng.integers(len(available))]
            self.last = TrainerDecision(cmd, "explorou", sc)
            return self.last
        best = max(sc.values())
        ties = [c for c in available if sc[c] == best]
        cmd = ties[self.rng.integers(len(ties))]
        self.last = TrainerDecision(cmd, "progresso", sc)
        return self.last

    # ---------------------------------------------------------- aprendizado
    def observe(self, command: str, success: bool, steps: int) -> float:
        """Atualiza a nota e o progresso do comando treinado; devolve a recompensa do adestrador."""
        score = (1.0 / steps) if (success and steps > 0) else 0.0
        old = self.nota[command]
        if self.N[command] == 0:
            new = score  # primeira observação: a nota começa no que foi visto
            delta = score
        else:
            new = old + self.alpha * (score - old)
            delta = new - old
        self.nota[command] = new
        self.progresso[command] += self.alpha * (delta - self.progresso[command])
        self.N[command] += 1
        return delta

    def reset(self) -> None:
        for d in (self.nota, self.progresso):
            for k in d:
                d[k] = 0.0
        for k in self.N:
            self.N[k] = 0
        self.last = None
