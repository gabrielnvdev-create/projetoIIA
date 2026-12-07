"""
INTERFACE DE DEMONSTRAÇÃO (Streamlit) — camada de apresentação.

Executar:  streamlit run src/app.py

Este arquivo só desenha telas e repassa cliques. Toda a lógica de IA está no
pacote `tamagotchi_rl` (ambiente, agentes, treinador, métricas), conforme a
separação pedida na orientação do projeto.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import streamlit as st

from tamagotchi_rl.config import Config
from tamagotchi_rl.environment import (
    ACTION_LABELS, ACTIONS, COMMAND_LABELS, COMMANDS, POSTURE_LABELS, POSTURES,
    TARGET_ACTION, is_feasible, state_from_index, transition,
)
from tamagotchi_rl.factory import build
from tamagotchi_rl.metrics import evaluate, greedy_rollout, moving_average, q_table_frame
from tamagotchi_rl.oracle import optimal_plan
from tamagotchi_rl.render import svg

st.set_page_config(page_title="Tamagotchi RL", page_icon="🐶", layout="wide")

MODE_TEXT = {
    "explorou": "🎲 **Explorou**: testou uma ação ao acaso para descobrir algo novo.",
    "aproveitou": "🎯 **Aproveitou**: escolheu a ação de maior valor na tabela Q.",
    "hesitou": "❓ **Hesitou**: a memória deste truque está fraca (abaixo do limiar), então chutou.",
    "aleatório": "🎲 **Aleatório**: este agente de linha de base não aprende, sempre chuta.",
}


def pose_for(action: str, posture_before: str) -> str:
    """Qual desenho mostrar depois de uma ação (se ela era impossível, ele fica como estava)."""
    if not is_feasible(posture_before, action):
        return posture_before
    if action in ("rolar", "dar_a_pata", "ficar_parado"):
        return action
    return transition(posture_before, action)


def try_caption(action: str, posture_before: str) -> str:
    if is_feasible(posture_before, action):
        return f"tentou: {ACTION_LABELS[action]}"
    return f"tentou {ACTION_LABELS[action]}: não conseguiu"


def show_dog(slot, pose: str, emote: str | None = None, caption: str = "") -> None:
    slot.markdown(svg(pose, emote, scale=12, caption=caption), unsafe_allow_html=True)


# ------------------------------------------------------------------ barra lateral
def sidebar_config() -> tuple[Config, str, str, float]:
    st.sidebar.header("⚙️ Configuração do agente")
    d = Config()
    algorithm = st.sidebar.selectbox("Algoritmo", ["Q-learning", "SARSA", "Aleatório"],
                                     help="Q-learning é o algoritmo do pitch. SARSA e Aleatório servem para comparar.")
    exploration_label = st.sidebar.selectbox("Política de exploração", ["ε-greedy", "UCB1", "softmax"])
    exploration = {"ε-greedy": "epsilon", "UCB1": "ucb1", "softmax": "softmax"}[exploration_label]

    st.sidebar.subheader("Aprendizado")
    alpha = st.sidebar.slider("α: taxa de aprendizado", 0.01, 1.0, d.alpha, 0.01)
    gamma = st.sidebar.slider("γ: desconto do futuro", 0.0, 0.99, d.gamma, 0.01)
    q_init = st.sidebar.slider("Valor inicial da tabela Q (otimismo)", 0.0, 1.0, d.q_init, 0.1,
                               help="0 = começa sem saber nada (padrão). 1 = otimista: testa tudo antes de fixar um caminho.")
    epsilon, eps_decay, ucb_c, tau = d.epsilon, 1.0, d.ucb_c, d.softmax_tau
    if exploration == "epsilon":
        epsilon = st.sidebar.slider("ε: chance de explorar", 0.0, 1.0, d.epsilon, 0.01)
        eps_decay = st.sidebar.slider("Decaimento de ε por episódio (1 = fixo)", 0.90, 1.0, 1.0, 0.005)
    elif exploration == "ucb1":
        ucb_c = st.sidebar.slider("c (UCB1)", 0.0, 3.0, d.ucb_c, 0.1)
    else:
        tau = st.sidebar.slider("τ: temperatura (softmax)", 0.01, 1.0, d.softmax_tau, 0.01)

    st.sidebar.subheader("Recompensa e ambiente")
    penalty = st.sidebar.slider("Bronca por erro (recompensa negativa)", 0.0, 1.0, d.penalty_wrong, 0.05,
                                help="0 = como no pitch (erro é neutro).")
    max_steps = st.sidebar.slider("Tentativas por comando", 2, 10, d.max_steps)
    distraction = st.sidebar.slider("Chance de distração (ambiente estocástico)", 0.0, 0.5, d.distraction_prob, 0.05)

    st.sidebar.subheader("🎓 Adestrador (segundo agente)")
    trainer_label = st.sidebar.selectbox(
        "Quem escolhe o comando no treino automático",
        ["Adestrador IA", "Regra fixa (fases)", "Aleatório"],
        help="O Adestrador IA aprende qual truque treinar: o que mais está melhorando ou piorando.")
    trainer_mode = {"Adestrador IA": "ia", "Regra fixa (fases)": "fases", "Aleatório": "aleatorio"}[trainer_label]
    trainer_strategy, trainer_c = d.trainer_strategy, d.trainer_c
    if trainer_mode == "ia":
        trainer_strategy = {"UCB1": "ucb1", "ε-greedy": "epsilon"}[
            st.sidebar.selectbox("Exploração do adestrador", ["UCB1", "ε-greedy"])]
        if trainer_strategy == "ucb1":
            trainer_c = st.sidebar.slider("c do adestrador (UCB1)", 0.0, 1.0, d.trainer_c, 0.05)

    st.sidebar.subheader("Memória e fases")
    decay = st.sidebar.slider("Esquecimento por episódio sem treino", 0.0, 0.10, d.decay_rate, 0.005)
    recall = st.sidebar.slider("Limiar de lembrança", 0.0, 0.5, d.recall_threshold, 0.01)
    curriculum = st.sidebar.checkbox("Progressão por fases (currículo)", d.use_curriculum)
    seed = int(st.sidebar.number_input("Semente aleatória", 0, 10_000, d.seed))

    cfg = Config(alpha=alpha, gamma=gamma, epsilon=epsilon, q_init=q_init, ucb_c=ucb_c, softmax_tau=tau,
                 penalty_wrong=penalty, max_steps=max_steps, distraction_prob=distraction,
                 decay_rate=decay, recall_threshold=recall, use_curriculum=curriculum, seed=seed,
                 trainer_mode=trainer_mode, trainer_strategy=trainer_strategy, trainer_c=trainer_c)
    return cfg, algorithm, exploration, eps_decay


def new_trainer(cfg, algorithm, exploration, eps_decay):
    st.session_state.trainer = build(cfg, algorithm=algorithm, exploration=exploration, epsilon_decay=eps_decay)
    st.session_state.test_curve = []      # (episódio, taxa de acerto no teste)
    st.session_state.last = None          # última interação no modo manual
    st.session_state.signature = (cfg, algorithm, exploration, eps_decay)


cfg, algorithm, exploration, eps_decay = sidebar_config()
signature = (cfg, algorithm, exploration, eps_decay)
if "trainer" not in st.session_state:
    new_trainer(*signature)
if st.sidebar.button("🔄 Aplicar e reiniciar"):
    new_trainer(*signature)
if st.session_state.signature != signature:
    st.sidebar.warning("Parâmetros alterados. Clique em **Aplicar** para reiniciar com eles.")

trainer = st.session_state.trainer
agent, env = trainer.agent, trainer.env

# ------------------------------------------------------------------ cabeçalho
TRAINER_NAMES = {"ia": "Adestrador IA", "fases": "regra fixa (fases)", "aleatorio": "comando aleatório"}
st.title("🐶 Tamagotchi RL: um cachorro que aprende com você")
st.caption("Não programamos o cachorro para sentar. Programamos o cachorro para **aprender** a sentar. "
           f"Cachorro: **{agent.algorithm}** · {agent.explorer.describe()} · α={agent.alpha} · γ={agent.gamma} · "
           f"Adestrador: **{TRAINER_NAMES[trainer.trainer_mode]}**")

h1, h2, h3, h4 = st.columns(4)
h1.metric("Episódios de treino", len(trainer.history))
recent = [r.success for r in trainer.history[-50:]]
h2.metric("Acerto nos últimos 50", f"{np.mean(recent):.0%}" if recent else "–")
if trainer.curriculum is not None:
    h3.metric("Fase do currículo", f"{trainer.curriculum.phase}/{len(COMMANDS)}",
              help="Truques liberados: " + ", ".join(trainer.curriculum.active))
else:
    h3.metric("Fase do currículo", "desligado")
h4.metric("Atualizações da tabela Q", agent.updates)

tab_manual, tab_auto, tab_mind, tab_teacher, tab_metrics, tab_about = st.tabs(
    ["🍪 Treinar você mesmo", "⚡ Treino automático ao vivo", "🧠 Mente do cachorro", "🎓 Mente do adestrador",
     "📊 Métricas", "ℹ️ Sobre"]
)

TRAINER_MODE_TEXT = {
    "novo": "ainda não tinha treinado esse truque nenhuma vez",
    "progresso": "é onde o cachorro mais está mudando (melhorando ou esquecendo)",
    "explorou": "sorteou um truque para checar (exploração do adestrador)",
}

# ======================================================= 1. MODO MANUAL
with tab_manual:
    st.subheader("Você dá o comando, o cachorro tenta, você decide se ele ganha o biscoito")
    if trainer.adestrador is not None and trainer.adestrador.N and sum(trainer.adestrador.N.values()) > 0:
        sug = trainer.adestrador.choose(trainer.available_commands())
        st.caption(f"🎓 Sugestão do Adestrador IA: treine **{COMMAND_LABELS[sug.command]}**, porque {TRAINER_MODE_TEXT[sug.mode]}.")
    left, right = st.columns([1, 1.3])
    with left:
        command = st.selectbox("Comando", COMMANDS, format_func=lambda c: COMMAND_LABELS[c], key="manual_cmd")
        posture = st.selectbox("Postura inicial", ["(sortear)"] + list(POSTURES),
                               format_func=lambda p: POSTURE_LABELS.get(p, p), key="manual_posture")
        b1, b2 = st.columns(2)
        if b1.button("📣 Dar o comando"):
            trainer.manual_start(command, None if posture == "(sortear)" else posture)
            st.session_state.last = {"phase": "comando"}
        if trainer.manual_active and b2.button("🐾 Cachorro, tente!"):
            st.session_state.last = {"phase": "tentou", **trainer.manual_try()}

        last = st.session_state.last
        dog_slot = st.empty()
        if trainer.manual_active and last and last.get("phase") == "tentou":
            a = last["action"]
            feasible = is_feasible(last["posture_before"], a)
            show_dog(dog_slot, pose_for(a, last["posture_before"]), "atencao" if feasible else "duvida",
                     try_caption(a, last["posture_before"]))
            if not feasible:
                need = "deitado" if a == "rolar" else "sentado"
                st.caption(f"Para {ACTION_LABELS[a]}, ele precisa estar {need}. Mesmo assim, você decide se premia.")
            c1, c2 = st.columns(2)
            treat = c1.button("🍪 Dar biscoito (+1)", type="primary")
            no_treat = c2.button("✋ Sem biscoito")
            if treat or no_treat:
                s, ai = last["state"], ACTIONS.index(a)
                old = float(agent.Q[s, ai])
                ended = trainer.manual_feedback(treat=treat)
                new = float(agent.Q[s, ai])
                st.session_state.last = {"phase": "feedback", "action": a, "state": s, "old": old, "new": new,
                                         "treat": treat, "ended": ended, "posture_before": last["posture_before"]}
                st.rerun()
        elif last and last.get("phase") == "feedback":
            emote = "biscoito" if last["treat"] else "duvida"
            show_dog(dog_slot, pose_for(last["action"], last["posture_before"]), emote,
                     "nham!" if last["treat"] else "hmm...")
        else:
            show_dog(dog_slot, env.posture, None, POSTURE_LABELS[env.posture])

        if trainer.manual_active:
            st.info(f"Comando ativo: **{COMMAND_LABELS[env.command]}** · tentativa {env.steps + 1} de {env.max_steps}. "
                    "Clique em **Cachorro, tente!**")
        elif last and last.get("ended") is not None:
            ep = last["ended"]
            st.success(f"Episódio encerrado: {'ganhou o biscoito' if ep.success else 'acabaram as tentativas'} "
                       f"em {ep.steps} passo(s) (o mínimo possível era {ep.optimal_steps}).")

    with right:
        st.markdown("#### Por que ele fez isso?")
        last = st.session_state.last
        if last and "state" in last:
            s = last["state"]
            c, p = state_from_index(s)
            st.caption(f"Estado: comando **{COMMAND_LABELS[c]}**, postura **{POSTURE_LABELS[p]}**")
            qdf = pd.DataFrame({"Q(s, a)": agent.Q[s]}, index=[ACTION_LABELS[x] for x in ACTIONS])
            st.bar_chart(qdf)
            if last.get("phase") == "tentou":
                st.markdown(MODE_TEXT.get(last["mode"], last["mode"]))
            if last.get("phase") == "feedback":
                r = env.reward_treat if last["treat"] else (-env.penalty_wrong or 0.0)
                st.markdown("**Atualização do Q-learning que acabou de acontecer:**")
                st.latex(r"Q(s,a) \leftarrow Q(s,a) + \alpha\,[\,r + \gamma \max_{a'} Q(s',a') - Q(s,a)\,]")
                st.code(f"Q({c}|{p}, {last['action']}): {last['old']:.3f} → {last['new']:.3f}   "
                        f"(r = {r:+.1f}, α = {agent.alpha}, γ = {agent.gamma})")
        else:
            st.write("Dê um comando e peça para o cachorro tentar. Aqui aparecem os valores da tabela Q "
                     "do estado atual e o motivo da escolha (explorar × aproveitar).")
        st.caption(f"Ação correta para cada comando, que só você e o ambiente sabem: "
                   + "; ".join(f"{COMMAND_LABELS[c]} → {ACTION_LABELS[TARGET_ACTION[c]]}" for c in COMMANDS))

# ================================================== 2. TREINO AUTOMÁTICO
with tab_auto:
    st.subheader("O treinador automático dá o biscoito sozinho. Veja o caos virar convergência")
    a1, a2, a3 = st.columns(3)
    n_eps = a1.number_input("Episódios", 10, 5000, 300, 10)
    delay = a2.slider("Pausa entre quadros (s)", 0.0, 0.5, 0.05, 0.01)
    every = a3.number_input("Atualizar a tela a cada N episódios", 1, 200, 5)
    go = st.button("▶️ Treinar", type="primary")

    col_dog, col_chart = st.columns([1, 2])
    dog_live, log_live = col_dog.empty(), col_dog.empty()
    chart_live = col_chart.empty()

    def draw_curves():
        hist = trainer.history
        if not hist:
            chart_live.info("Nenhum episódio ainda.")
            return
        df = pd.DataFrame({
            "acerto no treino (média móvel 20)": moving_average([r.success for r in hist], 20),
        }, index=range(1, len(hist) + 1))
        if st.session_state.test_curve:
            tc = pd.DataFrame(st.session_state.test_curve, columns=["ep", "acerto no teste (todos os truques)"]).set_index("ep")
            df = df.join(tc, how="left").interpolate(limit_area="inside")
        chart_live.line_chart(df)

    if go:
        for i in range(int(n_eps)):
            r = trainer.run_episode()
            if (i + 1) % int(every) == 0 or i == n_eps - 1:
                rep = evaluate(agent, max_steps=env.max_steps, repeats=5)
                st.session_state.test_curve.append((len(trainer.history), rep.success_rate))
                last_a = r.actions[-1]
                before = r.start_posture
                for x in r.actions[:-1]:
                    before = transition(before, x)
                show_dog(dog_live, pose_for(last_a, before), "biscoito" if r.success else "duvida",
                         f"ep {r.episode}: {r.command}")
                log_live.markdown(
                    f"**Comando:** {COMMAND_LABELS[r.command]} · início **{POSTURE_LABELS[r.start_posture]}**  \n"
                    f"**Tentativas:** {' → '.join(ACTION_LABELS[x] for x in r.actions)}  \n"
                    f"**Resultado:** {'🍪 biscoito' if r.success else '✗ sem biscoito'} "
                    f"({r.steps} passo(s), ótimo = {r.optimal_steps})"
                    + (f"  \n🎓 **Adestrador IA** escolheu {COMMAND_LABELS[r.command]}: {TRAINER_MODE_TEXT[r.trainer.mode]}"
                       if r.trainer is not None else f"  \nComando escolhido por: {TRAINER_NAMES[trainer.trainer_mode]}")
                    + (f"  \n🎉 **Novo truque liberado: {COMMAND_LABELS[r.unlocked]}**" if r.unlocked else "")
                )
                draw_curves()
                if delay:
                    time.sleep(delay)
        st.rerun()
    else:
        show_dog(dog_live, env.posture, None, "pronto para treinar")
        draw_curves()

# ======================================================= 3. MENTE DO CACHORRO
with tab_mind:
    st.subheader("Tabela Q: a memória do cachorro")
    st.caption("Linhas = estados (comando | postura); colunas = ações. Quanto mais verde, mais o cachorro "
               "acredita que a ação leva ao biscoito.")
    qt = q_table_frame(agent)
    try:
        st.dataframe(qt.style.background_gradient(cmap="Greens", axis=None).format("{:.2f}"),
                     height=560)
    except Exception:  # sem matplotlib, mostra sem cores
        st.dataframe(qt.round(2), height=560)

    st.subheader("Caminho aprendido × caminho ótimo (BFS)")
    st.caption("A busca em largura (Aula 04) conhece as regras e calcula o menor caminho até o biscoito. "
               "O agente não conhece as regras: o caminho dele veio só de tentativa, erro e biscoito.")
    rows = []
    rng = np.random.default_rng(0)
    for c in COMMANDS:
        for p in POSTURES:
            path, ok = greedy_rollout(agent, c, p, env.max_steps, rng)
            best = optimal_plan(c, p)
            rows.append({
                "comando": COMMAND_LABELS[c], "postura inicial": POSTURE_LABELS[p],
                "caminho do agente": " → ".join(ACTION_LABELS[x] for x in path),
                "caminho ótimo (BFS)": " → ".join(ACTION_LABELS[x] for x in best),
                "situação": "✅ ótimo" if ok and len(path) == len(best) else ("🟡 acerta, mas longo" if ok else "❌ não aprendeu"),
            })
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    with st.expander("Quantas vezes cada ação foi testada em cada estado (contagem de visitas)"):
        st.dataframe(pd.DataFrame(agent.N, index=qt.index, columns=qt.columns))

# ===================================================== 3b. MENTE DO ADESTRADOR
with tab_teacher:
    st.subheader("O segundo agente: o adestrador que aprende a ensinar")
    st.caption("O adestrador não vê a tabela Q do cachorro. Ele só observa o resultado de cada sessão "
               "(biscoito ou não, em quantas tentativas) e aprende em qual truque vale a pena insistir. "
               "Ideia do Teacher-Student Curriculum Learning: treinar o que mais está melhorando e "
               "voltar ao que está sendo esquecido.")
    ad = trainer.adestrador
    if ad is None or sum(ad.N.values()) == 0:
        st.info("Ainda não houve sessões. Treine pelo modo automático ou manual.")
    else:
        available = trainer.available_commands()
        sc = ad.scores(available)
        df_t = pd.DataFrame({
            "nota do cachorro (0 a 1)": [ad.nota[c] for c in COMMANDS],
            "progresso recente": [ad.progresso[c] for c in COMMANDS],
            "valor para o adestrador": [sc.get(c, float("nan")) for c in COMMANDS],
            "sessões treinadas": [ad.N[c] for c in COMMANDS],
            "liberado": ["sim" if c in available else "ainda não" for c in COMMANDS],
        }, index=[COMMAND_LABELS[c] for c in COMMANDS])
        st.dataframe(df_t.style.format({"nota do cachorro (0 a 1)": "{:.2f}", "progresso recente": "{:+.3f}",
                                        "valor para o adestrador": "{:.3f}"}))
        st.bar_chart(pd.DataFrame({"sessões treinadas": [ad.N[c] for c in COMMANDS]},
                                  index=[COMMAND_LABELS[c] for c in COMMANDS]))
        st.markdown(
            f"**Como ele escolhe** ({'UCB1' if ad.strategy == 'ucb1' else 'ε-greedy'}): valor = |progresso recente|"
            + (f" + {ad.c} · √(ln N / N do truque)" if ad.strategy == "ucb1" else f", e explora ao acaso {ad.epsilon:.0%} das vezes")
            + ". Progresso positivo = o cachorro está aprendendo; negativo = está esquecendo. "
              "Nos dois casos o truque merece treino.")
        if trainer.trainer_mode != "ia":
            st.warning("No momento, quem escolhe o comando no treino automático é a "
                       f"**{TRAINER_NAMES[trainer.trainer_mode]}**. O adestrador está só observando.")

# ============================================================== 4. MÉTRICAS
with tab_metrics:
    st.subheader("Desempenho de teste (política sem exploração, todos os comandos e posturas)")
    rep = evaluate(agent, max_steps=env.max_steps, repeats=5)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Taxa de acerto (teste)", f"{rep.success_rate:.0%}")
    m2.metric("Caminhos ótimos", f"{rep.optimal_rate:.0%}")
    m3.metric("Passos médios até o biscoito", "–" if np.isnan(rep.mean_steps) else f"{rep.mean_steps:.2f}")
    m4.metric("Tempo total de treino", f"{trainer.train_seconds*1000:.0f} ms")
    st.bar_chart(pd.DataFrame({"acerto": rep.per_command}).rename(index=COMMAND_LABELS))

    if trainer.history:
        hist = trainer.history
        st.markdown("**Treino:** recompensa média por episódio "
                    f"{np.mean([r.total_reward for r in hist]):.2f} · passos médios "
                    f"{np.mean([r.steps for r in hist]):.2f} · exploração em "
                    f"{np.mean([m == 'explorou' for r in hist for m in r.modes]):.0%} das escolhas.")

    st.subheader("Memória que enfraquece")
    st.caption("Simula um período sem nenhum treino: todos os pesos decaem. Depois, treine de novo e compare.")
    days = st.slider("Episódios sem treino a simular", 10, 300, 100, 10)
    if st.button("⏩ Passar um tempo sem treinar"):
        before = evaluate(agent, max_steps=env.max_steps, repeats=5).success_rate
        rate = trainer.decay_rate if trainer.decay_rate > 0 else Config().decay_rate
        for _ in range(int(days)):
            agent.decay(range(agent.n_states), rate)
        after = evaluate(agent, max_steps=env.max_steps, repeats=5).success_rate
        st.warning(f"Acerto no teste: {before:.0%} → {after:.0%} após {days} episódios sem treino "
                   f"(decaimento de {rate:.1%} por episódio, limiar de lembrança {agent.recall_threshold}).")

# ================================================================= 5. SOBRE
with tab_about:
    st.markdown("""
**O que é:** uma ferramenta didática para *ver* um agente de aprendizado por reforço aprender.
O cachorro começa sem saber nada (tabela Q zerada), erra muito, recebe biscoitos quando acerta
e converge para a ação certa.

**Dois agentes**

| PEAS | 🐶 Cachorro (Q-learning) | 🎓 Adestrador IA (bandido de progresso) |
|---|---|---|
| **P**erformance | biscoitos; acertar com poucas tentativas | o cachorro dominar e manter todos os truques |
| **E**nvironment | 5 comandos × 3 posturas; rolar exige estar deitado, dar a pata exige estar sentado | o cachorro (outro agente) e os truques liberados |
| **A**tuadores | ficar parado, sentar, deitar, rolar, dar a pata | escolher o comando da sessão; dar ou negar o biscoito |
| **S**ensores | comando ouvido, a própria postura, o biscoito | resultado de cada sessão: biscoito? em quantas tentativas? |

**Como ler as telas:** *🍪 Treinar você mesmo* é o modo do pitch, em que você é o treinador.
*⚡ Treino automático* acelera milhares de tentativas, com o Adestrador IA escolhendo os comandos.
*🧠 Mente do cachorro* mostra a tabela Q e compara o caminho aprendido com o ótimo da BFS.
*🎓 Mente do adestrador* mostra o que o segundo agente aprendeu sobre o cachorro.
*📊 Métricas* traz o desempenho de teste.

Documentação completa: `README.md` e `docs/modelagem.md`.
""")
