"""
PROGRESSÃO POR FASES (pitch: "domínio gradual de comandos em cadeia:
reconhecer o nome, 'senta', 'rola' e novos truques").

O treinador automático começa só com o primeiro comando. Quando o cachorro
acerta o comando mais novo em pelo menos `mastery_threshold` das últimas
`mastery_window` tentativas, o próximo truque é liberado. Truques antigos
continuam sendo revisados de vez em quando (`review_prob`), o que combate a
memória que enfraquece.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .environment import COMMANDS


class Curriculum:
    def __init__(
        self,
        order: tuple[str, ...] = COMMANDS,
        mastery_threshold: float = 0.8,
        mastery_window: int = 20,
        review_prob: float = 0.3,
    ):
        self.order = tuple(order)
        self.mastery_threshold = mastery_threshold
        self.mastery_window = mastery_window
        self.review_prob = review_prob
        self.unlocked = 1
        self.history = {c: deque(maxlen=mastery_window) for c in self.order}
        self.unlock_log: list[tuple[str, int]] = [(self.order[0], 0)]  # (comando, episódio)

    @property
    def phase(self) -> int:
        return self.unlocked

    @property
    def active(self) -> tuple[str, ...]:
        return self.order[: self.unlocked]

    @property
    def newest(self) -> str:
        return self.order[self.unlocked - 1]

    @property
    def finished(self) -> bool:
        return self.unlocked == len(self.order) and self.mastered(self.newest)

    def next_command(self, rng: np.random.Generator) -> str:
        if self.unlocked > 1 and rng.random() < self.review_prob:
            return self.order[rng.integers(self.unlocked - 1)]
        return self.newest

    def success_rate(self, command: str) -> float:
        h = self.history[command]
        return sum(h) / len(h) if h else 0.0

    def mastered(self, command: str) -> bool:
        h = self.history[command]
        return len(h) == self.mastery_window and self.success_rate(command) >= self.mastery_threshold

    def record(self, command: str, success: bool, episode: int) -> bool:
        """Registra o resultado; devolve True se um novo truque foi liberado."""
        if command in self.history:
            self.history[command].append(bool(success))
        if self.unlocked < len(self.order) and command == self.newest and self.mastered(command):
            self.unlocked += 1
            self.unlock_log.append((self.newest, episode))
            return True
        return False
