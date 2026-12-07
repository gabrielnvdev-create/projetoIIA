"""
AGENTES: o "cérebro" do cachorro.

Os agentes não conhecem as regras do ambiente (não sabem que rolar exige estar
deitado nem qual ação cada comando pede). Eles só observam o estado, escolhem
uma ação e recebem uma recompensa. Todo o conhecimento fica na TABELA Q:
Q[s, a] = quanto vale executar a ação a no estado s.

* QLearningAgent — algoritmo do pitch (off-policy):
      Q(s,a) ← Q(s,a) + α [ r + γ · max_a' Q(s',a') − Q(s,a) ]
* SarsaAgent     — variante on-policy (usa a ação que de fato vai executar):
      Q(s,a) ← Q(s,a) + α [ r + γ · Q(s',a') − Q(s,a) ]
* RandomAgent    — linha de base sem aprendizado, para comparar.

Extra do pitch — "memória que enfraquece": decay() multiplica os pesos dos
comandos não treinados por (1 − taxa). Como multiplicar uma linha inteira não
muda qual ação é a maior, usamos também um LIMIAR DE LEMBRANÇA: se o maior Q
do estado ficar abaixo do limiar, o cachorro "não lembra" e hesita (age ao
acaso). É uma decisão de modelagem nossa, documentada em docs/modelagem.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .exploration import EpsilonGreedy, Explorer, argmax_random_tie


@dataclass
class Decision:
    """Registro de uma escolha, usado pela interface para explicar o comportamento."""

    action: int
    mode: str            # "explorou" | "aproveitou" | "hesitou" | "aleatório"
    q_values: np.ndarray


class TabularAgent:
    algorithm = "base"

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float = 0.3,
        gamma: float = 0.9,
        explorer: Explorer | None = None,
        recall_threshold: float = 0.0,
        rng: np.random.Generator | None = None,
        q_init: float = 0.0,
    ):
        self.n_states, self.n_actions = n_states, n_actions
        self.alpha, self.gamma = alpha, gamma
        self.explorer = explorer if explorer is not None else EpsilonGreedy(0.1)
        self.recall_threshold = recall_threshold
        self.rng = rng if rng is not None else np.random.default_rng()
        # q_init > 0 = inicialização otimista: toda ação "parece boa" até ser testada,
        # o que força o agente a experimentar todas antes de fixar um caminho.
        self.q_init = q_init
        self.Q = np.full((n_states, n_actions), float(q_init))
        self.N = np.zeros((n_states, n_actions), dtype=int)  # visitas (UCB1 e interpretabilidade)
        self.updates = 0

    # -- escolha de ação -------------------------------------------------------
    def remembers(self, s: int) -> bool:
        return self.Q[s].max() >= self.recall_threshold

    def decide(self, s: int, greedy: bool = False, rng: np.random.Generator | None = None) -> Decision:
        rng = rng if rng is not None else self.rng
        q = self.Q[s].copy()
        if self.recall_threshold > 0 and not self.remembers(s):
            # Memória fraca demais: hesita e tenta qualquer coisa.
            return Decision(int(rng.integers(self.n_actions)), "hesitou", q)
        if greedy:
            return Decision(argmax_random_tie(q, rng), "aproveitou", q)
        a, mode = self.explorer.select(q, self.N[s], rng)
        return Decision(a, mode, q)

    def act(self, s: int, greedy: bool = False) -> int:
        return self.decide(s, greedy).action

    # -- aprendizado -------------------------------------------------------------
    def td_target(self, r: float, s2: int, done: bool, a2: int | None) -> float:
        raise NotImplementedError

    def learn(self, s: int, a: int, r: float, s2: int, done: bool) -> Decision | None:
        """
        Atualiza Q(s,a) e devolve a PRÓXIMA decisão (ou None se o episódio acabou).

        A ordem importa: o Q-learning atualiza e depois escolhe; o SARSA escolhe
        a próxima ação antes, pois ela entra na própria atualização.
        """
        raise NotImplementedError

    def _apply(self, s, a, target):
        self.N[s, a] += 1
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])
        self.updates += 1

    # -- memória que enfraquece ---------------------------------------------------
    def decay(self, states, rate: float) -> None:
        if rate > 0 and len(states):
            self.Q[list(states)] *= (1.0 - rate)

    def end_episode(self) -> None:
        self.explorer.end_episode()

    def reset(self) -> None:
        self.Q[:] = self.q_init
        self.N[:] = 0
        self.updates = 0


class QLearningAgent(TabularAgent):
    algorithm = "Q-learning"

    def learn(self, s, a, r, s2, done):
        target = r if done else r + self.gamma * self.Q[s2].max()
        self._apply(s, a, target)
        return None if done else self.decide(s2)


class SarsaAgent(TabularAgent):
    algorithm = "SARSA"

    def learn(self, s, a, r, s2, done):
        nxt = None if done else self.decide(s2)
        target = r if done else r + self.gamma * self.Q[s2, nxt.action]
        self._apply(s, a, target)
        return nxt


class RandomAgent(TabularAgent):
    """Não aprende nada: escolhe sempre ao acaso. Serve de linha de base."""

    algorithm = "Aleatório"

    def decide(self, s, greedy=False, rng=None):
        rng = rng if rng is not None else self.rng
        return Decision(int(rng.integers(self.n_actions)), "aleatório", self.Q[s].copy())

    def learn(self, s, a, r, s2, done):
        self.N[s, a] += 1
        return None if done else self.decide(s2)


ALGORITHMS = {
    "Q-learning": QLearningAgent,
    "SARSA": SarsaAgent,
    "Aleatório": RandomAgent,
}


def make_agent(name: str, n_states: int, n_actions: int, **kwargs) -> TabularAgent:
    if name not in ALGORITHMS:
        raise ValueError(f"Algoritmo desconhecido: {name}")
    return ALGORITHMS[name](n_states, n_actions, **kwargs)
