"""
AMBIENTE: o "mundo" do cachorro.

Este módulo não sabe nada sobre como o agente aprende. Ele só responde à
pergunta: "se o cachorro está nesta postura, recebeu este comando e executou
esta ação, o que acontece?" (modelo de transição + recompensa).

Modelagem (ver docs/modelagem.md):
    * Estado  s = (comando atual, postura atual do cachorro)
    * Ações   = ficar parado, sentar, deitar, rolar, dar a pata  (lista do pitch)
    * Recompensa = +1 biscoito quando a ação pedida é executada; 0 caso contrário

Por que a postura faz parte do estado? Porque alguns truques exigem uma
sequência ("comandos em cadeia", no pitch): para ROLAR o cachorro precisa
estar deitado; para DAR A PATA precisa estar sentado. Assim existe um
"caminho até a recompensa" e o fator de desconto γ da equação de Bellman
passa a ter efeito.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Vocabulário do mundo
# ---------------------------------------------------------------------------
COMMANDS: tuple[str, ...] = ("nome", "senta", "deita", "rola", "pata")
ACTIONS: tuple[str, ...] = ("ficar_parado", "sentar", "deitar", "rolar", "dar_a_pata")
POSTURES: tuple[str, ...] = ("em_pe", "sentado", "deitado")

# Rótulos legíveis para a interface
COMMAND_LABELS = {
    "nome": "chamar pelo nome",
    "senta": '"senta"',
    "deita": '"deita"',
    "rola": '"rola"',
    "pata": '"dá a pata"',
}
ACTION_LABELS = {
    "ficar_parado": "ficar parado (atenção)",
    "sentar": "sentar",
    "deitar": "deitar",
    "rolar": "rolar",
    "dar_a_pata": "dar a pata",
}
POSTURE_LABELS = {"em_pe": "em pé", "sentado": "sentado", "deitado": "deitado"}

# Ação que cada comando pede.
# SUPOSIÇÃO: ao ouvir o próprio nome, o comportamento desejado é parar e prestar
# atenção ("ficar parado"); o pitch cita "reconhecer o nome" sem dizer a ação.
TARGET_ACTION = {
    "nome": "ficar_parado",
    "senta": "sentar",
    "deita": "deitar",
    "rola": "rolar",
    "pata": "dar_a_pata",
}

# Pré-condições: em quais posturas cada ação é fisicamente possível.
PRECONDITION = {
    "ficar_parado": set(POSTURES),
    "sentar": set(POSTURES),
    "deitar": set(POSTURES),
    "rolar": {"deitado"},       # só rola quem está deitado
    "dar_a_pata": {"sentado"},  # só dá a pata quem está sentado
}

# Efeito na postura (None = mantém a postura atual).
EFFECT = {
    "ficar_parado": None,
    "sentar": "sentado",
    "deitar": "deitado",
    "rolar": "deitado",
    "dar_a_pata": "sentado",
}

N_COMMANDS, N_ACTIONS, N_POSTURES = len(COMMANDS), len(ACTIONS), len(POSTURES)
N_STATES = N_COMMANDS * N_POSTURES


def state_index(command: str, posture: str) -> int:
    """Converte (comando, postura) no índice da linha da tabela Q."""
    return COMMANDS.index(command) * N_POSTURES + POSTURES.index(posture)


def state_from_index(s: int) -> tuple[str, str]:
    """Inverso de state_index."""
    return COMMANDS[s // N_POSTURES], POSTURES[s % N_POSTURES]


def states_of_command(command: str) -> list[int]:
    """Todas as linhas da tabela Q que pertencem a um comando (uma por postura)."""
    return [state_index(command, p) for p in POSTURES]


def is_feasible(posture: str, action: str) -> bool:
    return posture in PRECONDITION[action]


def transition(posture: str, action: str) -> str:
    """Modelo de transição determinístico: nova postura após a ação."""
    if not is_feasible(posture, action):
        return posture  # não conseguiu executar: fica como estava
    effect = EFFECT[action]
    return posture if effect is None else effect


@dataclass
class StepResult:
    state: int
    reward: float
    terminated: bool   # truque executado (recebeu biscoito)
    truncated: bool    # acabaram as tentativas
    info: dict = field(default_factory=dict)


class DogEnvironment:
    """Ambiente episódico: cada episódio = um comando dado pelo treinador."""

    def __init__(
        self,
        reward_treat: float = 1.0,
        penalty_wrong: float = 0.0,
        max_steps: int = 5,
        distraction_prob: float = 0.0,
        rng: np.random.Generator | None = None,
    ):
        self.reward_treat = reward_treat
        self.penalty_wrong = penalty_wrong
        self.max_steps = max_steps
        self.distraction_prob = distraction_prob
        self.rng = rng if rng is not None else np.random.default_rng()
        self.command: str = COMMANDS[0]
        self.posture: str = "em_pe"
        self.steps = 0

    # -- ciclo do episódio ---------------------------------------------------
    def reset(self, command: str, posture: str | None = None) -> int:
        """Inicia um episódio: o treinador dá `command`; a postura inicial é sorteada se omitida."""
        if command not in COMMANDS:
            raise ValueError(f"Comando desconhecido: {command}")
        self.command = command
        self.posture = posture if posture is not None else POSTURES[self.rng.integers(N_POSTURES)]
        self.steps = 0
        return self.state

    @property
    def state(self) -> int:
        return state_index(self.command, self.posture)

    def reward_for(self, posture_before: str, action: str) -> float:
        """Recompensa do 'treinador automático' (simula a pessoa que dá o biscoito)."""
        correct = action == TARGET_ACTION[self.command] and is_feasible(posture_before, action)
        return self.reward_treat if correct else -self.penalty_wrong

    def step(self, action_idx: int, reward_override: float | None = None) -> StepResult:
        """
        Executa uma ação.

        `reward_override` é usado no MODO MANUAL: a recompensa vem do usuário
        (deu ou não deu o biscoito) em vez da regra automática.
        """
        intended = ACTIONS[action_idx]
        executed = intended
        distracted = False
        # Ambiente opcionalmente estocástico: às vezes o cachorro se distrai.
        if self.distraction_prob > 0 and self.rng.random() < self.distraction_prob:
            executed = ACTIONS[self.rng.integers(N_ACTIONS)]
            distracted = executed != intended

        before = self.posture
        feasible = is_feasible(before, executed)
        self.posture = transition(before, executed)
        self.steps += 1

        if reward_override is None:
            reward = self.reward_for(before, executed)
            terminated = reward > 0
        else:
            reward = float(reward_override)
            terminated = reward > 0  # deu biscoito = truque aceito

        truncated = (not terminated) and self.steps >= self.max_steps
        info = {
            "intended": intended,
            "executed": executed,
            "feasible": feasible,
            "distracted": distracted,
            "posture_before": before,
            "posture_after": self.posture,
        }
        return StepResult(self.state, reward, terminated, truncated, info)
