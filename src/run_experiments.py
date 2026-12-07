"""
EXPERIMENTOS DE VALIDAÇÃO E TESTE.

Executar:  python src/run_experiments.py      (≈ 1 minuto)
Saídas:    results/*.csv  e  assets/*.png

Protocolo (para não "escolher o resultado"):
* Sementes de VALIDAÇÃO (0–9)    → usadas só na análise de sensibilidade (α, ε, γ).
* Sementes de TESTE (100–129)    → usadas para reportar os resultados finais.
* "Teste" = política gulosa (sem exploração, sem aprender) avaliada em TODOS
  os 15 pares (comando, postura), 5 vezes cada, a cada 10 episódios de treino.

E1  Q-learning × SARSA × Aleatório (configuração padrão do projeto)
E2  Sensibilidade a α, ε e γ (sementes de validação)
E3  Memória que enfraquece: retenção sem treino e re-treino
E4  Políticas de exploração: ε-greedy × UCB1 × softmax
E5  Progressão por fases (currículo) × todos os comandos desde o início
E6  Melhoria: inicialização otimista da tabela Q
E7  Segundo agente: Adestrador IA × regra fixa (fases) × comando aleatório
    (+ ablação: Adestrador IA sem a "contagem que se apaga")
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tamagotchi_rl.factory import build  # noqa: E402
from tamagotchi_rl.metrics import evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, ASSETS = ROOT / "results", ROOT / "assets"
RESULTS.mkdir(exist_ok=True)
ASSETS.mkdir(exist_ok=True)

VAL_SEEDS = list(range(0, 10))
TEST_SEEDS = list(range(100, 130))
EPISODES, EVAL_EVERY = 400, 10
REPEATS = 5  # cada par (comando, postura) é testado 5 vezes: mede também acertos por sorte

# --- estilo dos gráficos (fundo escuro, coerente com a identidade visual do pitch)
SURFACE, TEXT, MUTED, GRID = "#141a15", "#e8f5ea", "#9fb3a4", "#2a352c"
SERIES = ["#338ced", "#e76624", "#00a888"]  # ordem fixa; cor segue a entidade
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 2,
})


def curve(seed: int, eps=EPISODES, **kw) -> tuple[np.ndarray, float, object]:
    """Treina e devolve a curva de acerto no teste (a cada EVAL_EVERY episódios).
    E1–E6 estudam o CACHORRO com o adestrador de regra fixa (fases), para isolar
    o efeito do algoritmo dele; o E7 compara os adestradores."""
    kw = {"trainer_mode": "fases", **kw}
    t = build(seed=seed, **kw)
    pts = []
    for _ in range(eps // EVAL_EVERY):
        t.train(EVAL_EVERY)
        pts.append(evaluate(t.agent, max_steps=t.env.max_steps, repeats=REPEATS).success_rate)
    return np.array(pts), t.train_seconds, t


def first_full(c: np.ndarray) -> float:
    """Episódios até a primeira avaliação com 100% de acerto (NaN se nunca)."""
    idx = np.flatnonzero(c >= 1.0)
    return float((idx[0] + 1) * EVAL_EVERY) if idx.size else float("nan")


def plot_curves(groups: dict, title: str, fname: str, note: str = ""):
    x = np.arange(1, EPISODES // EVAL_EVERY + 1) * EVAL_EVERY
    fig, ax = plt.subplots(figsize=(9, 5))
    # a ablação ("sem revisão") fica só na tabela: na média de 30 sementes ela coincide com o
    # Adestrador IA; a diferença aparece em quantas sementes o cachorro esquece algum truque
    for i, (name, arr) in enumerate(list(groups.items())[:len(SERIES)]):
        m, s = arr.mean(0), arr.std(0)
        ax.fill_between(x, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), color=SERIES[i], alpha=0.15, lw=0)
        ax.plot(x, m, color=SERIES[i], label=name)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, x[-1] * 1.02)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("episódios de treino")
    ax.set_ylabel("acerto no teste (15 pares comando×postura)")
    ax.set_title(title, loc="left")
    ax.legend(loc="lower right")
    if note:
        fig.text(0.01, 0.01, note, color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ASSETS / fname, dpi=160)
    plt.close(fig)


def e1_algorithms():
    rows, groups = [], {}
    for algo in ["Q-learning", "SARSA", "Aleatório"]:
        cs = []
        for sd in TEST_SEEDS:
            c, secs, t = curve(sd, algorithm=algo)
            rep = evaluate(t.agent, max_steps=t.env.max_steps, repeats=REPEATS)
            cs.append(c)
            rows.append({"algoritmo": algo, "seed": sd, "ep_ate_100pct": first_full(c),
                         "acerto_final": rep.success_rate, "caminhos_otimos_final": rep.optimal_rate,
                         "passos_medios_final": rep.mean_steps, "tempo_treino_s": secs})
        groups[algo] = np.array(cs)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "e1_algoritmos.csv", index=False)
    plot_curves(groups, "E1 · Q-learning aprende os 5 truques; o agente aleatório não",
                "e1_curvas_algoritmos.png",
                f"Média ± desvio-padrão em {len(TEST_SEEDS)} sementes de teste · α=0,3 · ε=0,1 · γ=0,9 · currículo e esquecimento ligados")
    return df


def e2_sensitivity():
    rows = []
    grids = {"alpha": [0.05, 0.1, 0.3, 0.5, 0.9], "epsilon": [0.0, 0.05, 0.1, 0.3, 0.5],
             "gamma": [0.0, 0.5, 0.9, 0.99]}
    for param, values in grids.items():
        for v in values:
            for sd in VAL_SEEDS:
                c, _, t = curve(sd, **{param: v})
                rep = evaluate(t.agent, max_steps=t.env.max_steps, repeats=REPEATS)
                rows.append({"parametro": param, "valor": v, "seed": sd, "ep_ate_100pct": first_full(c),
                             "acerto_final": rep.success_rate, "caminhos_otimos_final": rep.optimal_rate})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "e2_sensibilidade.csv", index=False)
    summ = df.groupby(["parametro", "valor"]).agg(
        ep_ate_100pct_mediana=("ep_ate_100pct", "median"),
        nunca_100pct=("ep_ate_100pct", lambda s: int(s.isna().sum())),
        acerto_final=("acerto_final", "mean"),
        caminhos_otimos=("caminhos_otimos_final", "mean")).reset_index()
    summ.to_csv(RESULTS / "e2_resumo.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    labels = {"alpha": "α (taxa de aprendizado)", "epsilon": "ε (exploração)", "gamma": "γ (desconto)"}
    for ax, p in zip(axes, ["alpha", "epsilon", "gamma"]):
        s = summ[summ.parametro == p]
        xs = [str(v).replace(".", ",") for v in s.valor]
        ax.bar(xs, s.acerto_final, color=SERIES[0], width=0.6)
        for i, v in enumerate(s.acerto_final):
            ax.text(i, v + 0.02, f"{v:.0%}", ha="center", color=TEXT, fontsize=10)
        ax.set_title(labels[p], loc="left", fontsize=12)
        ax.set_ylim(0, 1.12)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("acerto no teste após 400 episódios")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.suptitle("E2 · Sensibilidade: com γ=0 nenhuma semente chegou a 100% (as sequências ficam sem valor)",
                 x=0.01, ha="left", fontweight="bold")
    fig.text(0.01, 0.01, f"Média em {len(VAL_SEEDS)} sementes de validação; demais parâmetros no padrão",
             color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(ASSETS / "e2_sensibilidade.png", dpi=160)
    plt.close(fig)
    return summ


def e3_memory():
    """Treina sem currículo/esquecimento, depois simula dias sem treino e re-treina."""
    horizons = [0, 25, 50, 75, 100, 125, 150, 200]
    rows = []
    for thr in [0.0, 0.05, 0.10]:
        for sd in TEST_SEEDS:
            t = build(seed=sd, use_curriculum=False, decay_rate=0.0, recall_threshold=thr, trainer_mode="fases")
            t.train(EPISODES)
            q0 = t.agent.Q.copy()
            for h in horizons:
                t.agent.Q[:] = q0 * (1 - 0.02) ** h  # h episódios sem treino a 2%/episódio
                rows.append({"limiar": thr, "seed": sd, "episodios_sem_treino": h,
                             "acerto": evaluate(t.agent, max_steps=t.env.max_steps, repeats=REPEATS).success_rate})
    df = pd.DataFrame(rows)
    # re-treino depois de 200 episódios parado (limiar padrão 0,05)
    relearn = []
    for sd in TEST_SEEDS:
        t = build(seed=sd, use_curriculum=False, decay_rate=0.0, trainer_mode="fases")
        t.train(EPISODES)
        t.agent.Q *= (1 - 0.02) ** 200
        n = 0
        while evaluate(t.agent, max_steps=t.env.max_steps, repeats=REPEATS).success_rate < 1.0 and n < 1000:
            t.train(5)
            n += 5
        fresh = build(seed=sd, use_curriculum=False, decay_rate=0.0, trainer_mode="fases")
        m = 0
        while evaluate(fresh.agent, max_steps=fresh.env.max_steps, repeats=REPEATS).success_rate < 1.0 and m < 1000:
            fresh.train(5)
            m += 5
        relearn.append({"seed": sd, "episodios_reaprender": n, "episodios_do_zero": m})
    df.to_csv(RESULTS / "e3_memoria.csv", index=False)
    rl = pd.DataFrame(relearn)
    rl.to_csv(RESULTS / "e3_reaprendizado.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    names = {0.0: "sem limiar (0)", 0.05: "limiar 0,05 (padrão)", 0.10: "limiar 0,10"}
    for i, thr in enumerate([0.0, 0.05, 0.10]):
        g = df[df.limiar == thr].groupby("episodios_sem_treino").acerto.mean()
        ax.plot(g.index, g.values, color=SERIES[i], marker="o", markersize=7, label=names[thr])
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, 205)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("episódios sem treino (decaimento de 2% por episódio)")
    ax.set_ylabel("acerto no teste")
    ax.set_title("E3 · A memória só enfraquece de verdade com o limiar de lembrança", loc="left")
    ax.legend(loc="lower left")
    fig.text(0.01, 0.01, f"Média em {len(TEST_SEEDS)} sementes de teste, após 400 episódios de treino",
             color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ASSETS / "e3_memoria.png", dpi=160)
    plt.close(fig)
    return df, rl


def e4_exploration():
    rows, groups = [], {}
    for name, kind in [("ε-greedy (ε=0,1)", "epsilon"), ("UCB1 (c=1)", "ucb1"), ("softmax (τ=0,1)", "softmax")]:
        cs = []
        for sd in TEST_SEEDS:
            c, _, t = curve(sd, exploration=kind)
            rep = evaluate(t.agent, max_steps=t.env.max_steps, repeats=REPEATS)
            cs.append(c)
            rows.append({"exploracao": name, "seed": sd, "ep_ate_100pct": first_full(c),
                         "acerto_final": rep.success_rate, "caminhos_otimos_final": rep.optimal_rate})
        groups[name] = np.array(cs)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "e4_exploracao.csv", index=False)
    plot_curves(groups, "E4 · Políticas de exploração (Q-learning)", "e4_exploracao.png",
                f"Média ± desvio-padrão em {len(TEST_SEEDS)} sementes de teste")
    return df


def e5_curriculum():
    rows, groups = [], {}
    for name, cur in [("com fases (currículo)", True), ("todos os comandos desde o início", False)]:
        cs = []
        for sd in TEST_SEEDS:
            c, _, t = curve(sd, use_curriculum=cur)
            rep = evaluate(t.agent, max_steps=t.env.max_steps, repeats=REPEATS)
            cs.append(c)
            rows.append({"modo": name, "seed": sd, "ep_ate_100pct": first_full(c),
                         "acerto_final": rep.success_rate, "caminhos_otimos_final": rep.optimal_rate})
        groups[name] = np.array(cs)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "e5_curriculo.csv", index=False)
    plot_curves(groups, "E5 · As fases deixam o aprendizado total mais lento (ganho é didático)",
                "e5_curriculo.png", f"Média ± desvio-padrão em {len(TEST_SEEDS)} sementes de teste")
    return df


def e6_optimistic():
    """Melhoria proposta: inicialização otimista da tabela Q (Q0 = 1)."""
    rows, groups = [], {}
    for name, q0 in [("Q0 = 0 (padrão)", 0.0), ("Q0 = 1 (otimista)", 1.0)]:
        cs = []
        for sd in TEST_SEEDS:
            c, _, t = curve(sd, q_init=q0, use_curriculum=False)
            rep = evaluate(t.agent, max_steps=t.env.max_steps, repeats=REPEATS)
            cs.append(c)
            rows.append({"inicializacao": name, "seed": sd, "ep_ate_100pct": first_full(c),
                         "acerto_final": rep.success_rate, "caminhos_otimos_final": rep.optimal_rate,
                         "passos_medios_final": rep.mean_steps})
        groups[name] = np.array(cs)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "e6_otimista.csv", index=False)
    s = df.groupby("inicializacao").caminhos_otimos_final.mean()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(list(s.index), s.values, color=SERIES[:2], width=0.55)
    for i, v in enumerate(s.values):
        ax.text(i, v + 0.02, f"{v:.0%}", ha="center", color=TEXT, fontsize=12)
    ax.set_ylim(0, 1.12)
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("caminhos ótimos (BFS) após 400 ep.")
    ax.set_title("E6 · Melhoria: Q otimista reduz caminhos longos", loc="left")
    fig.text(0.01, 0.01, f"Média em {len(TEST_SEEDS)} sementes de teste · sem currículo", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ASSETS / "e6_otimista.png", dpi=160)
    plt.close(fig)
    return df


def e7_adestrador():
    """Quem escolhe o comando: o Adestrador IA, a regra fixa das fases ou o acaso.
    600 episódios, com fases e esquecimento ligados (o cenário em que revisar importa)."""
    eps = 600
    modes = [("Adestrador IA", dict(trainer_mode="ia", trainer_strategy="ucb1")),
             ("Regra fixa (fases)", dict(trainer_mode="fases")),
             ("Comando aleatório", dict(trainer_mode="aleatorio")),
             # ablação: o mesmo adestrador sem a "contagem que se apaga" (UCB1 clássico)
             ("Adestrador IA sem revisão", dict(trainer_mode="ia", trainer_strategy="ucb1", trainer_discount=1.0))]
    rows, groups = [], {}
    for name, kw in modes:
        cs = []
        for sd in TEST_SEEDS:
            c, _, t = curve(sd, eps=eps, **kw)
            cs.append(c)
            first = first_full(c)
            after = c[int(first // EVAL_EVERY):] if not np.isnan(first) else np.array([np.nan])
            rows.append({"adestrador": name, "seed": sd, "ep_ate_100pct": first,
                         "ep_ultimo_truque": t.unlock_log[-1][1] if len(t.unlock_log) == 5 else np.nan,
                         "acerto_medio_ep200_600": float(c[20:].mean()),
                         "aval_em_100pct_ep200_600": float((c[20:] >= 1.0).mean()),
                         "esqueceu_algum_truque_ep200_600": bool((c[20:] < 1.0).any()),
                         "acerto_final": float(c[-1])})
        groups[name] = np.array(cs)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "e7_adestrador.csv", index=False)

    x = np.arange(1, eps // EVAL_EVERY + 1) * EVAL_EVERY
    fig, ax = plt.subplots(figsize=(9, 5))
    # a ablação ("sem revisão") fica só na tabela: na média de 30 sementes ela coincide com o
    # Adestrador IA; a diferença aparece em quantas sementes o cachorro esquece algum truque
    for i, (name, arr) in enumerate(list(groups.items())[:len(SERIES)]):
        m, s = arr.mean(0), arr.std(0)
        ax.fill_between(x, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), color=SERIES[i], alpha=0.15, lw=0)
        ax.plot(x, m, color=SERIES[i], label=name)
    ax.set_xlim(0, eps)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("episódios de treino")
    ax.set_ylabel("acerto no teste do cachorro")
    ax.set_title("E7 · Com o Adestrador IA, o cachorro aprende antes e não esquece", loc="left")
    ax.set_ylim(0.4, 1.02)
    ax.legend(loc="lower right")
    fig.text(0.01, 0.01, f"Média ± desvio-padrão em {len(TEST_SEEDS)} sementes de teste · fases e esquecimento ligados",
             color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ASSETS / "e7_adestrador.png", dpi=160)
    plt.close(fig)
    return df


def summarize(df, key):
    return df.groupby(key).agg(
        ep_ate_100pct_mediana=("ep_ate_100pct", "median"),
        ep_ate_100pct_p25=("ep_ate_100pct", lambda s: s.quantile(0.25)),
        ep_ate_100pct_p75=("ep_ate_100pct", lambda s: s.quantile(0.75)),
        nunca_100pct=("ep_ate_100pct", lambda s: int(s.isna().sum())),
        acerto_final=("acerto_final", "mean"),
        caminhos_otimos=("caminhos_otimos_final", "mean"),
    ).round(3)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    d1 = e1_algorithms()
    s1 = summarize(d1, "algoritmo")
    s1["tempo_treino_ms_medio"] = (d1.groupby("algoritmo").tempo_treino_s.mean() * 1000).round(1)
    s1["passos_medios_final"] = d1.groupby("algoritmo").passos_medios_final.mean().round(3)
    print("\nE1\n", s1)
    s1.to_csv(RESULTS / "e1_resumo.csv")
    print("\nE2\n", e2_sensitivity())
    d3, rl = e3_memory()
    print("\nE3\n", d3.groupby(["limiar", "episodios_sem_treino"]).acerto.mean().unstack(0).round(3))
    print("re-treino (mediana): reaprender", rl.episodios_reaprender.median(), "| do zero", rl.episodios_do_zero.median())
    s4 = summarize(e4_exploration(), "exploracao")
    print("\nE4\n", s4)
    s4.to_csv(RESULTS / "e4_resumo.csv")
    s5 = summarize(e5_curriculum(), "modo")
    print("\nE5\n", s5)
    s5.to_csv(RESULTS / "e5_resumo.csv")
    d6 = e6_optimistic()
    s6 = summarize(d6, "inicializacao")
    s6["passos_medios_final"] = d6.groupby("inicializacao").passos_medios_final.mean().round(3)
    print("\nE6\n", s6)
    s6.to_csv(RESULTS / "e6_resumo.csv")
    d7 = e7_adestrador()
    s7 = d7.groupby("adestrador").agg(
        ep_ate_100pct_mediana=("ep_ate_100pct", "median"),
        nunca_100pct=("ep_ate_100pct", lambda s: int(s.isna().sum())),
        ep_ultimo_truque_mediana=("ep_ultimo_truque", "median"),
        acerto_medio_ep200_600=("acerto_medio_ep200_600", "mean"),
        aval_em_100pct_ep200_600=("aval_em_100pct_ep200_600", "mean"),
        acerto_final=("acerto_final", "mean")).round(3)
    print("\nE7\n", s7)
    s7.to_csv(RESULTS / "e7_resumo.csv")
