"""Testes do núcleo: ambiente, oráculo BFS, agentes, currículo, treinador e métricas."""

import numpy as np
import pytest

from tamagotchi_rl.agents import QLearningAgent, RandomAgent, SarsaAgent
from tamagotchi_rl.curriculum import Curriculum
from tamagotchi_rl.environment import (
    ACTIONS, COMMANDS, N_ACTIONS, N_STATES, POSTURES, DogEnvironment,
    state_from_index, state_index, transition,
)
from tamagotchi_rl.exploration import UCB1, EpsilonGreedy, Softmax
from tamagotchi_rl.factory import build
from tamagotchi_rl.metrics import episodes_to_convergence, evaluate, moving_average
from tamagotchi_rl.oracle import optimal_plan, optimal_steps
from tamagotchi_rl.render import sprite, svg

A = {name: i for i, name in enumerate(ACTIONS)}


# ----------------------------------------------------------------- ambiente
def test_state_index_roundtrip():
    for c in COMMANDS:
        for p in POSTURES:
            assert state_from_index(state_index(c, p)) == (c, p)
    assert N_STATES == 15 and N_ACTIONS == 5


def test_preconditions_and_transitions():
    assert transition("em_pe", "rolar") == "em_pe"        # não consegue rolar em pé
    assert transition("deitado", "rolar") == "deitado"
    assert transition("em_pe", "dar_a_pata") == "em_pe"   # não dá a pata em pé
    assert transition("deitado", "sentar") == "sentado"
    assert transition("sentado", "ficar_parado") == "sentado"


def test_reward_only_for_requested_trick():
    env = DogEnvironment(rng=np.random.default_rng(0))
    env.reset("senta", "em_pe")
    r = env.step(A["deitar"])
    assert r.reward == 0 and not r.terminated
    r = env.step(A["sentar"])
    assert r.reward == 1 and r.terminated


def test_chain_needed_for_roll():
    env = DogEnvironment(rng=np.random.default_rng(0))
    env.reset("rola", "em_pe")
    assert env.step(A["rolar"]).reward == 0          # em pé: falha
    assert env.step(A["deitar"]).reward == 0         # passo intermediário
    assert env.step(A["rolar"]).terminated           # agora sim


def test_truncation_after_max_steps():
    env = DogEnvironment(max_steps=3, rng=np.random.default_rng(0))
    env.reset("pata", "em_pe")
    results = [env.step(A["ficar_parado"]) for _ in range(3)]
    assert results[-1].truncated and not results[-1].terminated


def test_manual_reward_override():
    env = DogEnvironment(rng=np.random.default_rng(0))
    env.reset("senta", "em_pe")
    r = env.step(A["deitar"], reward_override=1.0)   # o usuário decidiu premiar
    assert r.reward == 1.0 and r.terminated


# --------------------------------------------------------------- oráculo BFS
def test_bfs_optimal_plans():
    assert optimal_plan("rola", "em_pe") == ("deitar", "rolar")
    assert optimal_plan("rola", "deitado") == ("rolar",)
    assert optimal_plan("pata", "deitado") == ("sentar", "dar_a_pata")
    assert all(optimal_steps(c, p) <= 2 for c in COMMANDS for p in POSTURES)


# ------------------------------------------------------------------ agentes
def test_q_learning_update_matches_formula():
    ag = QLearningAgent(N_STATES, N_ACTIONS, alpha=0.3, gamma=0.9, rng=np.random.default_rng(0))
    s, s2 = 0, 1
    ag.Q[s2] = [0, 0.5, 0, 0, 0]
    ag.learn(s, 2, 0.0, s2, done=False)
    assert ag.Q[s, 2] == pytest.approx(0.3 * (0 + 0.9 * 0.5 - 0))
    ag.learn(s, 2, 1.0, s2, done=True)                # terminal: sem bootstrap
    q = 0.3 * 0.45
    assert ag.Q[s, 2] == pytest.approx(q + 0.3 * (1.0 - q))


def test_sarsa_uses_next_action():
    ag = SarsaAgent(N_STATES, N_ACTIONS, alpha=1.0, gamma=1.0,
                    explorer=EpsilonGreedy(0.0), rng=np.random.default_rng(0))
    ag.Q[1] = [0, 0.7, 0, 0, 0]
    nxt = ag.learn(0, 0, 0.0, 1, done=False)
    assert nxt.action == 1 and ag.Q[0, 0] == pytest.approx(0.7)


def test_random_agent_does_not_learn():
    ag = RandomAgent(N_STATES, N_ACTIONS, rng=np.random.default_rng(0))
    ag.learn(0, 1, 1.0, 1, done=True)
    assert not ag.Q.any()


def test_decay_and_recall_threshold():
    ag = QLearningAgent(N_STATES, N_ACTIONS, recall_threshold=0.05, rng=np.random.default_rng(0))
    ag.Q[0] = [0, 0.9, 0, 0, 0]
    assert ag.decide(0, greedy=True).mode == "aproveitou"
    for _ in range(200):
        ag.decay([0], 0.02)
    assert ag.Q[0, 1] < 0.05
    assert ag.decide(0, greedy=True).mode == "hesitou"   # "esqueceu" o truque


def test_explorers_return_valid_actions():
    rng = np.random.default_rng(1)
    q = np.array([0.1, 0.9, 0.0, 0.2, 0.3])
    counts = np.array([3, 5, 0, 1, 2])
    for ex in (EpsilonGreedy(0.1), UCB1(1.0), Softmax(0.1)):
        a, mode = ex.select(q, counts, rng)
        assert 0 <= a < 5 and mode in ("explorou", "aproveitou")
    assert UCB1().select(q, counts, rng)[0] == 2          # ação nunca testada primeiro
    assert EpsilonGreedy(0.0).select(q, counts, rng) == (1, "aproveitou")


# ---------------------------------------------------------------- currículo
def test_curriculum_unlocks_in_order():
    cur = Curriculum(mastery_threshold=0.8, mastery_window=5)
    for ep in range(5):
        cur.record("nome", True, ep)
    assert cur.active == ("nome", "senta")


# ------------------------------------------------------ treino + métricas
def test_q_learning_learns_all_tricks():
    t = build(seed=7)
    t.train(800)
    rep = evaluate(t.agent, max_steps=t.env.max_steps)
    assert rep.success_rate == 1.0
    assert rep.optimal_rate >= 0.8


def test_random_baseline_is_worse():
    t = build(seed=7, algorithm="Aleatório", use_curriculum=False)
    t.train(200)
    assert evaluate(t.agent).success_rate < 0.9


def test_manual_mode_loop():
    t = build(seed=3, use_curriculum=False)
    t.manual_start("senta", "em_pe")
    done = None
    for _ in range(10):
        info = t.manual_try()
        done = t.manual_feedback(treat=(info["action"] == "sentar"))
        if done is not None:
            break
    assert done is not None and len(t.history) == 1


def test_metric_helpers():
    assert moving_average([1, 0, 1, 1], 2).tolist() == [1.0, 0.5, 0.5, 1.0]
    assert episodes_to_convergence([0] * 10 + [1] * 30, threshold=0.9, window=10) == 19


def test_evaluation_does_not_change_agent():
    t = build(seed=5)
    t.train(100)
    q, n = t.agent.Q.copy(), t.agent.N.copy()
    evaluate(t.agent)
    assert np.array_equal(q, t.agent.Q) and np.array_equal(n, t.agent.N)


def test_reproducible_with_seed():
    a, b = build(seed=11), build(seed=11)
    a.train(150), b.train(150)
    assert np.array_equal(a.agent.Q, b.agent.Q)


def test_render_svg():
    for pose in ("em_pe", "sentado", "deitado", "rolar", "dar_a_pata", "ficar_parado"):
        rows = sprite(pose)
        assert len(rows) == 16 and all(len(r) == 16 for r in rows)
    assert svg("sentado", "biscoito").startswith("<svg")


def test_training_time_is_measured_per_episode():
    t = build(seed=1)
    t.run_episode()   # a interface usa run_episode diretamente
    assert t.train_seconds > 0


# ------------------------------------------------------------ adestrador
from tamagotchi_rl.adestrador import AdestradorAgent  # noqa: E402


def test_adestrador_tries_every_command_first():
    ad = AdestradorAgent(rng=np.random.default_rng(0))
    seen = set()
    for _ in range(len(COMMANDS)):
        d = ad.choose(COMMANDS)
        assert d.mode == "novo"
        seen.add(d.command)
        ad.observe(d.command, success=False, steps=5)
    assert seen == set(COMMANDS)
    assert ad.choose(COMMANDS).mode != "novo"


def test_adestrador_progress_sign():
    ad = AdestradorAgent(rng=np.random.default_rng(0))
    ad.observe("senta", False, 5)
    for _ in range(3):
        ad.observe("senta", True, 1)        # melhorando
    assert ad.progresso["senta"] > 0
    for _ in range(5):
        ad.observe("senta", False, 5)       # piorando (esquecendo)
    assert ad.progresso["senta"] < 0


def test_adestrador_only_chooses_available():
    ad = AdestradorAgent(rng=np.random.default_rng(0))
    for _ in range(20):
        assert ad.choose(("nome", "senta")).command in ("nome", "senta")
        ad.observe("nome", True, 1)


def test_ia_trainer_teaches_all_tricks():
    t = build(seed=7, trainer_mode="ia")
    t.train(400)
    assert evaluate(t.agent, max_steps=t.env.max_steps).success_rate == 1.0
    assert all(r.trainer is not None for r in t.history)


def test_session_score_is_fair_for_every_posture():
    """Um cachorro perfeito tira 1.0 em qualquer postura inicial (a nota não depende do sorteio)."""
    from tamagotchi_rl.oracle import optimal_steps
    for c in COMMANDS:
        for p in ("em_pe", "sentado", "deitado"):
            best = optimal_steps(c, p)
            assert AdestradorAgent.session_score(True, best, best) == 1.0
            assert AdestradorAgent.session_score(True, best + 2, best) < 1.0
    assert AdestradorAgent.session_score(False, 5, 1) == 0.0


def test_ia_adestrador_decides_when_to_unlock():
    """No modo IA quem libera truque novo é o adestrador, não a regra fixa das fases."""
    t = build(seed=3, trainer_mode="ia")
    assert t.available_commands() == ("nome",)
    t.train(300)
    assert [c for c, _ in t.unlock_log] == list(COMMANDS)
    assert t.unlock_log is t.adestrador.unlock_log
    assert t.curriculum.unlocked == 1          # a regra fixa ficou parada


def test_adestrador_suggest_has_no_side_effects():
    ad = AdestradorAgent(rng=np.random.default_rng(0))
    for c in COMMANDS:
        ad.observe(c, True, 1)
    state = (dict(ad.N), dict(ad.nota), ad.rng.bit_generator.state)
    ad.suggest(COMMANDS)
    assert state == (dict(ad.N), dict(ad.nota), ad.rng.bit_generator.state)


def test_stale_trick_gets_review_bonus():
    """Truque sem treino há muito tempo ganha bônus de revisão (contagem que se apaga)."""
    ad = AdestradorAgent(rng=np.random.default_rng(0), gradual=False)
    for _ in range(10):
        for c in COMMANDS:
            ad.observe(c, True, 1)
    before = ad.scores(COMMANDS)["nome"]
    for _ in range(40):
        for c in COMMANDS[1:]:
            ad.observe(c, True, 1)
    assert ad.scores(COMMANDS)["nome"] > before
    assert ad.suggest(COMMANDS).command == "nome"


def test_adestrador_explains_its_choice():
    ad = AdestradorAgent(rng=np.random.default_rng(0), gradual=False)
    d = ad.choose(COMMANDS)
    assert d.mode == "novo" and "novo" in d.reason
    sem_bonus = AdestradorAgent(c=0.0, rng=np.random.default_rng(0), gradual=False)
    sem_bonus.observe("senta", True, 1)
    for _ in range(4):
        sem_bonus.observe("senta", False, 5)        # nota caindo
    sc = sem_bonus.scores(["senta", "nome"])
    assert "caindo" in sem_bonus.explain("senta", "progresso", sc)
    assert "único" in sem_bonus.explain("senta", "progresso", {"senta": 0.1})
    so_bonus = AdestradorAgent(rng=np.random.default_rng(0), gradual=False)
    so_bonus.observe("rola", False, 5)                 # truque novo, nota baixa, pouco treinado
    for _ in range(6):
        so_bonus.observe("senta", True, 1)
    sc = so_bonus.scores(["rola", "senta"])
    assert "abaixo de 0,8" in so_bonus.explain("rola", "progresso", sc)
    t = build(seed=2, trainer_mode="ia")
    t.train(50)
    assert all(r.trainer.reason for r in t.history)


def test_manual_session_is_marked_and_can_be_cancelled():
    t = build(seed=0)
    t.manual_start("senta", "em_pe")
    t.manual_try()
    r = t.manual_feedback(True)
    assert r is not None and r.source == "manual"
    t.manual_start("rola", "em_pe")
    t.manual_try()
    t.run_episode()                         # treino automático abandona a sessão manual
    assert not t.manual_active and t.history[-1].source == "auto"
