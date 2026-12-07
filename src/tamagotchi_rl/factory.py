"""
Monta um experimento completo (ambiente + agente + treinador) a partir de uma
Config. Usado pela interface, pelos experimentos e pelos testes, para que os
três usem exatamente a mesma montagem.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .adestrador import AdestradorAgent
from .agents import make_agent
from .config import Config
from .curriculum import Curriculum
from .environment import N_ACTIONS, N_STATES, DogEnvironment
from .exploration import make_explorer
from .trainer import Trainer


def build(cfg: Config | None = None, algorithm: str = "Q-learning", exploration: str = "epsilon",
          epsilon_decay: float = 1.0, **overrides) -> Trainer:
    cfg = replace(cfg or Config(), **overrides)
    root = np.random.default_rng(cfg.seed)
    # Geradores independentes: mudar o ambiente não altera a sequência do agente e vice-versa.
    env_rng, agent_rng, trainer_rng = (np.random.default_rng(s) for s in root.integers(0, 2**32, 3))
    adestrador_rng = np.random.default_rng(root.integers(0, 2**32))
    env = DogEnvironment(cfg.reward_treat, cfg.penalty_wrong, cfg.max_steps, cfg.distraction_prob, env_rng)
    explorer = make_explorer(exploration, epsilon=cfg.epsilon, ucb_c=cfg.ucb_c, tau=cfg.softmax_tau,
                             epsilon_decay=epsilon_decay)
    agent = make_agent(algorithm, N_STATES, N_ACTIONS, alpha=cfg.alpha, gamma=cfg.gamma,
                       explorer=explorer, recall_threshold=cfg.recall_threshold, rng=agent_rng,
                       q_init=cfg.q_init)
    curriculum = (Curriculum(mastery_threshold=cfg.mastery_threshold, mastery_window=cfg.mastery_window,
                             review_prob=cfg.review_prob) if cfg.use_curriculum else None)
    adestrador = AdestradorAgent(cfg.trainer_strategy, cfg.trainer_c, cfg.trainer_epsilon, cfg.trainer_alpha,
                                 adestrador_rng, gradual=cfg.use_curriculum,
                                 mastery_threshold=cfg.mastery_threshold, min_sessions=cfg.trainer_min_sessions,
                                 count_discount=cfg.trainer_discount)
    trainer = Trainer(env, agent, curriculum, cfg.decay_rate, trainer_rng,
                      adestrador=adestrador, trainer_mode=cfg.trainer_mode)
    trainer.config = cfg
    return trainer
