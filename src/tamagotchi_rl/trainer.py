"""
TREINADOR: liga agente e ambiente (o laço percepção → ação → recompensa).

Dois modos:
* AUTOMÁTICO — o ambiente faz o papel do dono e dá o biscoito sozinho quando
  o truque certo é executado. Usado nos experimentos e no "treino rápido".
* MANUAL     — o usuário dá o comando e decide se o cachorro merece o
  biscoito (pitch: "Você dá o comando. O cachorro tenta uma ação, recebe um
  biscoito quando acerta e ajusta seu comportamento").

Ao fim de cada episódio, os comandos que NÃO foram treinados sofrem o
decaimento de memória.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .agents import Decision, TabularAgent
from .curriculum import Curriculum
from .environment import ACTIONS, COMMANDS, DogEnvironment, state_index, states_of_command
from .oracle import optimal_steps


@dataclass
class EpisodeResult:
    episode: int
    command: str
    start_posture: str
    actions: list = field(default_factory=list)   # nomes das ações executadas
    modes: list = field(default_factory=list)     # explorou / aproveitou / hesitou
    total_reward: float = 0.0
    success: bool = False
    steps: int = 0
    optimal_steps: int = 0
    unlocked: str | None = None                   # truque liberado neste episódio (currículo)


class Trainer:
    def __init__(
        self,
        env: DogEnvironment,
        agent: TabularAgent,
        curriculum: Curriculum | None = None,
        decay_rate: float = 0.0,
        rng: np.random.Generator | None = None,
    ):
        self.env, self.agent, self.curriculum = env, agent, curriculum
        self.decay_rate = decay_rate
        self.rng = rng if rng is not None else np.random.default_rng()
        self.history: list[EpisodeResult] = []
        self.train_seconds = 0.0
        self.config = None  # preenchido por factory.build (Config usada)
        self._manual: dict | None = None

    # ------------------------------------------------------------------ util
    def _pick_command(self) -> str:
        if self.curriculum is not None:
            return self.curriculum.next_command(self.rng)
        return COMMANDS[self.rng.integers(len(COMMANDS))]

    def _forget_others(self, trained: str) -> None:
        if self.decay_rate <= 0:
            return
        others = [s for c in COMMANDS if c != trained for s in states_of_command(c)]
        self.agent.decay(others, self.decay_rate)

    def _close_episode(self, res: EpisodeResult) -> EpisodeResult:
        self.agent.end_episode()
        self._forget_others(res.command)
        if self.curriculum is not None:
            unlocked_before = self.curriculum.unlocked
            if self.curriculum.record(res.command, res.success, res.episode):
                res.unlocked = self.curriculum.order[unlocked_before]
        self.history.append(res)
        return res

    # ------------------------------------------------------------ modo automático
    def run_episode(self, command: str | None = None, posture: str | None = None) -> EpisodeResult:
        command = command or self._pick_command()
        s = self.env.reset(command, posture)
        res = EpisodeResult(len(self.history) + 1, command, self.env.posture,
                            optimal_steps=optimal_steps(command, self.env.posture))
        decision: Decision | None = self.agent.decide(s)
        while decision is not None:
            step = self.env.step(decision.action)
            res.actions.append(step.info["executed"])
            res.modes.append(decision.mode)
            res.total_reward += step.reward
            # Truncamento (fim das tentativas) não é estado terminal de verdade:
            # o agente continua usando o valor de s' (bootstrap); só o biscoito encerra "de verdade".
            decision = self.agent.learn(s, decision.action, step.reward, step.state, step.terminated)
            s = step.state
            if step.terminated or step.truncated:
                res.success = step.terminated  # sucesso = recebeu o biscoito
                decision = None
        res.steps = len(res.actions)
        return self._close_episode(res)

    def train(self, n_episodes: int, callback=None) -> list[EpisodeResult]:
        t0 = time.perf_counter()
        out = []
        for _ in range(n_episodes):
            r = self.run_episode()
            out.append(r)
            if callback is not None:
                callback(r)
        self.train_seconds += time.perf_counter() - t0
        return out

    # --------------------------------------------------------------- modo manual
    def manual_start(self, command: str, posture: str | None = None) -> None:
        s = self.env.reset(command, posture)
        self._manual = {
            "s": s,
            "decision": self.agent.decide(s),
            "result": EpisodeResult(len(self.history) + 1, command, self.env.posture,
                                    optimal_steps=optimal_steps(command, self.env.posture)),
            "last_step": None,
        }

    @property
    def manual_active(self) -> bool:
        return self._manual is not None

    def manual_try(self) -> dict:
        """O cachorro tenta uma ação (ainda sem recompensa). Devolve o que ele fez."""
        m = self._manual
        if m is None:
            raise RuntimeError("Dê um comando primeiro (manual_start).")
        d: Decision = m["decision"]
        before = self.env.posture
        info = {
            "action": ACTIONS[d.action],
            "mode": d.mode,
            "q_values": d.q_values,
            "posture_before": before,
            "state": m["s"],
        }
        m["pending"] = d
        return info

    def manual_feedback(self, treat: bool) -> EpisodeResult | None:
        """O usuário dá (ou não) o biscoito. Devolve o episódio se ele terminou."""
        m = self._manual
        if m is None or "pending" not in m:
            raise RuntimeError("O cachorro ainda não tentou nada (manual_try).")
        d: Decision = m.pop("pending")
        reward = self.env.reward_treat if treat else -self.env.penalty_wrong
        step = self.env.step(d.action, reward_override=reward)
        res: EpisodeResult = m["result"]
        res.actions.append(step.info["executed"])
        res.modes.append(d.mode)
        res.total_reward += step.reward
        nxt = self.agent.learn(m["s"], d.action, step.reward, step.state, step.terminated)
        m["s"], m["decision"], m["last_step"] = step.state, nxt, step
        if step.terminated or step.truncated:
            res.steps = len(res.actions)
            res.success = step.terminated
            self._manual = None
            return self._close_episode(res)
        return None
