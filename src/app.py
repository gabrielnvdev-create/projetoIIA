"""
INTERFACE DE DEMONSTRAÇÃO (Streamlit) — camada de apresentação.

Executar:  streamlit run src/app.py

Este arquivo só desenha a tela e repassa cliques. Toda a lógica de IA está no
pacote `tamagotchi_rl` (ambiente, agentes, treinador, métricas), conforme a
separação pedida na orientação do projeto.

Uma tela só, com os dois agentes lado a lado:

    ┌──────────────────────────┐      ┌──────────────────────────┐
    │ 🎓 Adestrador IA (ensina) │  →   │ 🐶 Cachorro (aprende)     │
    │ escolheu o truque X       │  ←   │ fez a ação Y              │
    │ por quê + notas           │      │ por quê + memória (Q)     │
    └──────────────────────────┘      └──────────────────────────┘
      [Treinar] [Pausar] [Passar um tempo] [Recomeçar]
      números (prova, truques ensinados, episódios)
      log: o que cada um fez
      ▸ Detalhes técnicos (configurações, gráficos, tabela Q, métricas, glossário)

No modo "Você treina", o lado do adestrador vira os seus botões.
"""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st

from tamagotchi_rl.config import Config
from tamagotchi_rl.environment import (
    ACTION_LABELS, ACTIONS, COMMAND_LABELS, COMMANDS, POSTURE_LABELS, POSTURES,
    TARGET_ACTION, is_feasible, state_index, transition,
)
from tamagotchi_rl.factory import build
from tamagotchi_rl.metrics import evaluate, greedy_rollout, q_table_frame
from tamagotchi_rl.oracle import optimal_plan
from tamagotchi_rl.render import svg

st.set_page_config(page_title="Tamagotchi RL", page_icon="🐶", layout="wide")

# ------------------------------------------------------------------ textos fixos
DOG_REASON = {
    "aproveitou": "era a ação de maior valor na memória dele",
    "explorou": "testou uma ação ao acaso para descobrir algo novo (exploração, 10% das vezes)",
    "hesitou": "a memória desse truque estava fraca, então ele chutou",
    "aleatório": "este cachorro de comparação não aprende, só chuta",
}
TRAINER_NAMES = {"ia": "Adestrador IA", "fases": "regra fixa (fases)", "aleatorio": "sorteio"}
SPEEDS = {"Devagar (para explicar)": (0.35, 1), "Normal": (0.06, 1), "Rápido": (0.0, 10)}
MODE_IA, MODE_YOU = "🎓 Adestrador IA treina", "🙋 Você treina"
SHORT_LABELS = {"nome": "nome", "senta": "senta", "deita": "deita", "rola": "rola", "pata": "pata"}
FORGET_EPISODES = 150   # quanto tempo o botão "Passar um tempo" simula (E3: a queda vem entre 125 e 150)


def br(x: float, nd: int = 2) -> str:
    """Número no formato brasileiro (vírgula)."""
    return f"{x:.{nd}f}".replace(".", ",")


def pose_for(action: str, posture_before: str) -> str:
    """Qual desenho mostrar depois de uma ação (se ela era impossível, ele fica como estava)."""
    if not is_feasible(posture_before, action):
        return posture_before
    if action in ("rolar", "dar_a_pata", "ficar_parado"):
        return action
    return transition(posture_before, action)


def posture_before_last(ep) -> str:
    """Postura do cachorro logo antes da última ação de um episódio."""
    p = ep.start_posture
    for a in ep.actions[:-1]:
        p = transition(p, a)
    return p


def memory_line(agent, command: str, posture: str) -> str:
    """As 3 ações de maior valor na tabela Q para (comando, postura)."""
    q = agent.Q[state_index(command, posture)]
    top = np.argsort(-q, kind="stable")[:3]
    return " · ".join(f"{ACTION_LABELS[ACTIONS[i]].split(' (')[0]} {br(q[i])}" for i in top)


# ------------------------------------------------------------------ estado da sessão
def default_settings() -> dict:
    return {"cfg": Config(), "algorithm": "Q-learning", "exploration": "epsilon", "eps_decay": 1.0,
            "per_click": 100, "speed": "Normal"}


def new_trainer() -> None:
    s = st.session_state.settings
    st.session_state.trainer = build(s["cfg"], algorithm=s["algorithm"], exploration=s["exploration"],
                                     epsilon_decay=s["eps_decay"])
    st.session_state.test_curve = []   # (episódio, acerto na prova)
    st.session_state.attempt = None    # tentativa do cachorro esperando o seu biscoito (modo Você treina)
    st.session_state.feedback = None   # efeito do último biscoito dado por você
    st.session_state.flash = None      # aviso curto (ex.: depois de "Passar um tempo")


if "settings" not in st.session_state:
    st.session_state.settings = default_settings()
if "trainer" not in st.session_state:
    new_trainer()

trainer = st.session_state.trainer
agent, env, ad = trainer.agent, trainer.env, trainer.adestrador
settings = st.session_state.settings


def record_test_point() -> float:
    rate = evaluate(agent, max_steps=env.max_steps, repeats=5).success_rate
    st.session_state.test_curve.append((len(trainer.history), rate))
    return rate


# ------------------------------------------------------------------ peças da tela
def trick_status(c: str, available, manual: bool = False) -> tuple[float, str]:
    if ad.N[c] == 0:
        if manual:
            return 0.0, "ainda não treinado"
        return 0.0, ("novo" if c in available else "ainda não ensinado")
    if not manual and c not in available:
        return 0.0, "ainda não ensinado"
    nota = ad.nota[c]
    return nota, ("aprendido" if nota >= ad.mastery_threshold else "aprendendo")


def draw_notas(title: str, manual: bool = False) -> None:
    st.markdown(f"**{title}**")
    available = trainer.available_commands()
    for c in COMMANDS:
        nota, status = trick_status(c, available, manual)
        label = f"{COMMAND_LABELS[c]} · " + (f"{br(nota)} · {status}" if status in ("aprendido", "aprendendo")
                                             else status)
        st.progress(float(min(max(nota, 0.0), 1.0)), text=label)


def next_trick_text() -> str:
    if trainer.ia_in_charge:
        if ad.unlocked >= len(ad.order):
            return "Todos os truques já foram ensinados. Agora ele revisa o que precisa."
        nxt, newest = ad.order[ad.unlocked], ad.newest
        return (f"Próximo truque: {COMMAND_LABELS[nxt]}, quando a nota de {COMMAND_LABELS[newest]} "
                f"chegar a {br(ad.mastery_threshold, 1)} (agora: {br(ad.nota[newest])}).")
    if trainer.curriculum is not None:
        return "Regra fixa: libera o próximo truque com 80% de acerto em 20 tentativas."
    return "Todos os truques liberados desde o início."


def draw_trainer_card() -> None:
    """Cartão do agente que ENSINA (modo Adestrador IA treina)."""
    last = trainer.history[-1] if trainer.history else None
    if trainer.ia_in_charge:
        st.caption("Agente 1 · ensina")
        st.markdown("#### 🎓 Adestrador IA")
        if last is None:
            st.write("Clique em **▶️ Treinar**. Ele vai escolher o primeiro truque e decidir sozinho "
                     "o que ensinar, quando revisar e quando passar para o próximo.")
        elif last.trainer is not None:
            st.caption("Escolheu treinar")
            st.markdown(f"### {COMMAND_LABELS[last.command]}")
            st.write(f"**Por quê:** {last.trainer.reason}.")
        else:
            st.caption("Último comando")
            st.markdown(f"### {COMMAND_LABELS[last.command]}")
            st.write("**Por quê:** foi você quem escolheu, no modo Você treina.")
    else:
        st.caption("Quem escolhe o comando (modo de comparação)")
        st.markdown(f"#### 📋 {TRAINER_NAMES[trainer.trainer_mode].capitalize()}")
        if last is not None:
            st.markdown(f"### {COMMAND_LABELS[last.command]}")
        st.write("O Adestrador IA está só observando e dando notas. Para vê-lo decidir, escolha "
                 "**Adestrador IA** em Detalhes técnicos › Configurações.")
    draw_notas("Notas que ele dá a cada truque")
    st.caption(next_trick_text())


def draw_dog_card() -> None:
    """Cartão do agente que APRENDE, depois de um episódio automático (ou no início)."""
    st.caption("Agente 2 · aprende")
    st.markdown("#### 🐶 Cachorro")
    last = trainer.history[-1] if trainer.history else None
    if last is None:
        st.markdown(svg(env.posture, None, scale=13, caption="pronto para aprender"), unsafe_allow_html=True)
        st.write("Ele ainda não sabe nada: a memória dele (tabela Q) está zerada.")
        return
    before = posture_before_last(last)
    a = last.actions[-1]
    st.markdown(svg(pose_for(a, before), "biscoito" if last.success else "duvida", scale=13,
                    caption=f"ouviu {COMMAND_LABELS[last.command]}"), unsafe_allow_html=True)
    path = " → ".join(ACTION_LABELS[x].split(" (")[0] for x in last.actions)
    result = "🍪 ganhou o biscoito" if last.success else "✗ sem biscoito"
    st.markdown(f"**Fez:** {path} → {result}")
    if last.success:
        extra = ("na 1ª tentativa, o melhor possível" if last.steps == last.optimal_steps == 1 else
                 "pelo caminho mais curto" if last.steps == last.optimal_steps else
                 f"em {last.steps} tentativas (o mínimo era {last.optimal_steps})")
        st.caption(f"Acertou {extra}. Começou {POSTURE_LABELS[last.start_posture]}.")
    else:
        st.caption(f"Acabaram as {last.steps} tentativas. Começou {POSTURE_LABELS[last.start_posture]}.")
    st.write(f"**Por quê:** {DOG_REASON.get(last.modes[-1], last.modes[-1])}.")
    st.caption(f"Memória (tabela Q) para {COMMAND_LABELS[last.command]}, {POSTURE_LABELS[before]}: "
               f"{memory_line(agent, last.command, before)}")


def draw_numbers() -> None:
    rate = evaluate(agent, max_steps=env.max_steps, repeats=5).success_rate
    c1, c2, c3 = st.columns(3)
    c1.metric("Acerto na prova", f"{rate:.0%}",
              help="Prova sem ajuda: todos os 5 truques, em todas as 3 posturas, sem testar nada ao acaso.")
    c2.metric("Truques ensinados", f"{len(trainer.available_commands())} de {len(COMMANDS)}",
              help="Quem decide quando ensinar um truque novo é o Adestrador IA.")
    c3.metric("Episódios", len(trainer.history),
              help="Um episódio é uma sessão: um comando, até 5 tentativas, com ou sem biscoito.")


def draw_log(n: int = 8) -> None:
    st.markdown("**O que cada um fez**")
    if not trainer.history:
        st.caption("Ainda não houve sessões.")
        return
    rows = []
    for r in reversed(trainer.history[-n:]):
        if r.source == "manual":
            who = "você escolheu"
        elif r.trainer is not None:
            who = r.trainer.reason
        else:
            who = TRAINER_NAMES[trainer.trainer_mode]
        teacher = f"{COMMAND_LABELS[r.command]}: {who}"
        if r.unlocked:
            teacher += f" · 🎉 liberou {COMMAND_LABELS[r.unlocked]}"
        dog = " → ".join(ACTION_LABELS[x].split(" (")[0] for x in r.actions)
        dog += " · 🍪 biscoito" if r.success else " · ✗ sem biscoito"
        rows.append(f"| {r.episode} | {teacher} | {dog} |")
    # tabela em markdown: quebra linha em vez de cortar o texto em tela estreita
    st.markdown("| # | 🎓 Adestrador | 🐶 Cachorro |\n|---|---|---|\n" + "\n".join(rows))


# ------------------------------------------------------------------ cabeçalho
h1, h2 = st.columns([3, 2])
with h1:
    st.title("🐶 Tamagotchi RL")
    st.caption("Um adestrador que aprende a ensinar e um cachorro que aprende truques. "
               "Não programamos o cachorro para sentar: programamos o cachorro para aprender a sentar.")
with h2:
    st.write("")
    mode = st.radio("Quem treina", [MODE_IA, MODE_YOU], horizontal=True, key="mode",
                    help="Adestrador IA treina: o segundo agente faz tudo sozinho. "
                         "Você treina: você dá o comando e decide se o cachorro ganha o biscoito.")

if mode == MODE_IA and trainer.manual_active:      # voltou do modo manual com uma sessão pela metade
    trainer.manual_cancel()
    st.session_state.attempt = None

episode_slot = st.empty()
episode_slot.caption(f"Episódio {len(trainer.history)}" if trainer.history else "Nenhum episódio ainda")

left, mid, right = st.columns([10, 1, 10])
with mid:
    st.markdown("<div style='text-align:center;font-size:30px;line-height:1;margin-top:220px'>→<br><br><br>←</div>",
                unsafe_allow_html=True)

go = False
if mode == MODE_IA:
    teacher_slot, dog_slot = left.empty(), right.empty()
    with teacher_slot.container(border=True):
        draw_trainer_card()
    with dog_slot.container(border=True):
        draw_dog_card()

    b1, b2, b3, b4 = st.columns(4)
    go = b1.button("▶️ Treinar", type="primary", width="stretch",
                   help=f"O Adestrador IA treina o cachorro por {settings['per_click']} episódios.")
    b2.button("⏸️ Pausar", width="stretch", help="Interrompe o treino. O que já foi aprendido fica.")
    if b3.button("⏳ Passar um tempo", width="stretch",
                 help=f"Simula {FORGET_EPISODES} episódios sem nenhum treino: a memória enfraquece."):
        before_rate = evaluate(agent, max_steps=env.max_steps, repeats=5).success_rate
        rate = trainer.decay_rate if trainer.decay_rate > 0 else Config().decay_rate
        for _ in range(FORGET_EPISODES):
            agent.decay(range(agent.n_states), rate)
        after_rate = record_test_point()
        st.session_state.flash = (f"Passaram {FORGET_EPISODES} episódios sem treino: o acerto na prova foi de "
                                  f"{before_rate:.0%} para {after_rate:.0%}. Clique em Treinar e veja o "
                                  "adestrador perceber as notas caindo e revisar os truques.")
        st.rerun()
    if b4.button("🔄 Recomeçar", width="stretch", help="Um cachorro e um adestrador novos, que não sabem nada."):
        new_trainer()
        st.rerun()
else:
    # ------------------------------------------------------------ modo VOCÊ TREINA
    with left.container(border=True):
        st.caption("Agente 1 · ensina")
        st.markdown("#### 🙋 Você é o adestrador")
        st.write("**1. Escolha o comando:**")
        cols = st.columns(3) + st.columns(3)[:2]      # 3 botões na 1ª linha, 2 na 2ª (cabe em tela estreita)
        for col, c in zip(cols, COMMANDS):
            if col.button(SHORT_LABELS[c], key=f"cmd_{c}", width="stretch"):
                trainer.manual_start(c)
                st.session_state.attempt = {**trainer.manual_try(), "try_n": 1}
                st.session_state.feedback = None
                st.rerun()
        att = st.session_state.attempt
        if att is not None and trainer.manual_active:
            right_one = TARGET_ACTION[env.command]
            st.write(f"**2. Ele merece o biscoito?** *(o certo para {COMMAND_LABELS[env.command]} é "
                     f"{ACTION_LABELS[right_one]}, mas quem decide é você)*")
            y, n = st.columns(2)
            treat = y.button("🍪 Dar biscoito", type="primary", width="stretch")
            no_treat = n.button("✋ Sem biscoito", width="stretch")
            if treat or no_treat:
                s, ai = att["state"], ACTIONS.index(att["action"])
                old = float(agent.Q[s, ai])
                ended = trainer.manual_feedback(treat=bool(treat))
                st.session_state.feedback = {"action": att["action"], "command": env.command if ended is None
                                             else ended.command, "posture": att["posture_before"],
                                             "old": old, "new": float(agent.Q[s, ai]), "treat": bool(treat),
                                             "ended": ended}
                if ended is None:
                    st.session_state.attempt = {**trainer.manual_try(), "try_n": env.steps + 1}
                else:
                    st.session_state.attempt = None
                    record_test_point()
                st.rerun()
        if ad is not None and sum(ad.N.values()) > 0:
            sug = ad.suggest(trainer.available_commands())
            st.caption(f"🎓 Dica do Adestrador IA: treine {COMMAND_LABELS[sug.command]}, porque {sug.reason}.")
        draw_notas("Notas que o Adestrador IA dá (ele observa você treinando)", manual=True)

    with right.container(border=True):
        st.caption("Agente 2 · aprende")
        st.markdown("#### 🐶 Cachorro")
        att, fb = st.session_state.attempt, st.session_state.feedback
        if att is not None and trainer.manual_active:
            a, before = att["action"], att["posture_before"]
            feasible = is_feasible(before, a)
            cap = f"tentou: {ACTION_LABELS[a].split(' (')[0]}" if feasible else "não conseguiu!"
            st.markdown(svg(pose_for(a, before), "atencao" if feasible else "duvida", scale=13, caption=cap),
                        unsafe_allow_html=True)
            st.markdown(f"**Ouviu** {COMMAND_LABELS[env.command]} estando {POSTURE_LABELS[before]} · "
                        f"tentativa {att['try_n']} de {env.max_steps}")
            if not feasible:
                st.caption(f"Tentou {ACTION_LABELS[a].split(' (')[0]}, mas não conseguiu: rolar só funciona "
                           "deitado e dar a pata só funciona sentado.")
            st.write(f"**Por quê:** {DOG_REASON.get(att['mode'], att['mode'])}.")
            st.caption(f"Memória (tabela Q) para {COMMAND_LABELS[env.command]}, {POSTURE_LABELS[before]}: "
                       f"{memory_line(agent, env.command, before)}")
        elif fb is not None and fb["ended"] is not None:
            ep = fb["ended"]
            st.markdown(svg(pose_for(fb["action"], fb["posture"]), "biscoito" if fb["treat"] else "duvida",
                            scale=13, caption="nham!" if fb["treat"] else "hmm..."), unsafe_allow_html=True)
            st.markdown("**Sessão encerrada:** " + (f"ganhou o biscoito em {ep.steps} tentativa(s) "
                                                    f"(o mínimo era {ep.optimal_steps})." if ep.success
                                                    else "acabaram as tentativas."))
            st.caption("Escolha outro comando à esquerda para continuar.")
        else:
            st.markdown(svg(env.posture, None, scale=13, caption=POSTURE_LABELS[env.posture]),
                        unsafe_allow_html=True)
            st.write("Escolha um comando à esquerda. O cachorro vai tentar uma ação, e você decide se ela "
                     "merece biscoito.")
        if fb is not None:
            change = fb["new"] - fb["old"]
            verb = "subiu" if change > 1e-9 else ("caiu" if change < -1e-9 else "não mudou")
            what = "o seu último biscoito" if fb["treat"] else "o seu último “sem biscoito”"
            st.info(f"**O que ele aprendeu com {what}:** o valor de "
                    f"*{ACTION_LABELS[fb['action']].split(' (')[0]}* {verb} ({br(fb['old'])} → {br(fb['new'])}).")

if st.session_state.flash:
    st.info(st.session_state.flash)

numbers_slot = st.empty()
with numbers_slot.container():
    draw_numbers()
log_slot = st.empty()
with log_slot.container():
    draw_log()

# ------------------------------------------------------------------ detalhes técnicos
with st.expander("Detalhes técnicos: configurações, gráficos, tabela Q, métricas e glossário"):
    t_cfg, t_graf, t_q, t_met, t_glo = st.tabs(
        ["⚙️ Configurações", "📈 Gráficos", "🧠 Tabela Q", "📊 Métricas", "📖 Glossário e PEAS"])

    with t_cfg:
        cur = settings["cfg"]
        with st.form("config"):
            st.caption("Os valores padrão são os do pitch (ou suposições documentadas). "
                       "Ao aplicar, o treino recomeça do zero.")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Os dois agentes**")
                trainer_label = st.selectbox("Quem escolhe o comando", ["Adestrador IA", "Regra fixa (fases)",
                                             "Sorteio"], index={"ia": 0, "fases": 1, "aleatorio": 2}[cur.trainer_mode],
                                             help="Regra fixa e sorteio existem só para comparar com o Adestrador IA.")
                algorithm = st.selectbox("Como o cachorro aprende", ["Q-learning", "SARSA", "Aleatório"],
                                         index=["Q-learning", "SARSA", "Aleatório"].index(settings["algorithm"]))
                expl_label = st.selectbox("Exploração do cachorro", ["ε-greedy", "UCB1", "softmax"],
                                          index=["epsilon", "ucb1", "softmax"].index(settings["exploration"]))
                curriculum = st.checkbox("Ensinar um truque de cada vez (fases)", cur.use_curriculum)
            with c2:
                st.markdown("**Aprendizado do cachorro**")
                alpha = st.slider("α: taxa de aprendizado", 0.01, 1.0, cur.alpha, 0.01,
                                  help="Quanto cada biscoito muda a opinião dele (0,3 no pitch).")
                gamma = st.slider("γ: importância do futuro", 0.0, 0.99, cur.gamma, 0.01,
                                  help="Faz valer a pena deitar antes de rolar. 0 = só liga para o biscoito imediato.")
                epsilon = st.slider("ε: chance de testar algo ao acaso", 0.0, 1.0, cur.epsilon, 0.01)
                q_init = st.slider("Valor inicial da tabela Q", 0.0, 1.0, cur.q_init, 0.1,
                                   help="1 = otimista: testa todas as ações antes de escolher um caminho.")
            with c3:
                st.markdown("**Memória, ambiente e tela**")
                decay = st.slider("Esquecimento por episódio sem treino", 0.0, 0.10, cur.decay_rate, 0.005)
                penalty = st.slider("Bronca por erro", 0.0, 1.0, cur.penalty_wrong, 0.05,
                                    help="0 = como no pitch: errar só não ganha biscoito.")
                per_click = st.number_input("Episódios por clique em Treinar", 10, 2000, settings["per_click"], 10)
                speed = st.selectbox("Velocidade da animação", list(SPEEDS), index=list(SPEEDS).index(settings["speed"]))
                seed = int(st.number_input("Semente aleatória", 0, 10_000, cur.seed,
                                           help="Mesma semente = mesmo resultado."))
            if st.form_submit_button("🔄 Aplicar e recomeçar", type="primary"):
                st.session_state.settings = {
                    "cfg": replace(cur, alpha=alpha, gamma=gamma, epsilon=epsilon, q_init=q_init,
                                   decay_rate=decay, penalty_wrong=penalty, use_curriculum=curriculum, seed=seed,
                                   trainer_mode={"Adestrador IA": "ia", "Regra fixa (fases)": "fases",
                                                 "Sorteio": "aleatorio"}[trainer_label]),
                    "algorithm": algorithm,
                    "exploration": {"ε-greedy": "epsilon", "UCB1": "ucb1", "softmax": "softmax"}[expl_label],
                    "eps_decay": 1.0, "per_click": int(per_click), "speed": speed,
                }
                new_trainer()
                st.rerun()
        st.caption(f"Agora: cachorro com {agent.algorithm} ({agent.explorer.describe()}, α={br(agent.alpha, 2)}, "
                   f"γ={br(agent.gamma, 2)}) · quem escolhe o comando: {TRAINER_NAMES[trainer.trainer_mode]}.")

    with t_graf:
        if st.session_state.test_curve:
            st.markdown("**Acerto na prova ao longo do treino**")
            st.caption("Prova sem ajuda: todos os truques, todas as posturas. Não começa em zero porque, "
                       "com 5 tentativas, até chutando ele às vezes acerta.")
            tc = pd.DataFrame(st.session_state.test_curve, columns=["episódio", "acerto na prova"])
            st.line_chart(tc.drop_duplicates("episódio", keep="last").set_index("episódio"))
        if ad is not None and ad.history:
            st.markdown("**Nota que o adestrador dá a cada truque**")
            st.caption("Sobe quando o cachorro aprende. Quedinhas pequenas são normais: em 10% das tentativas "
                       "ele testa algo ao acaso e gasta tentativas a mais.")
            hdf = pd.DataFrame(ad.history).set_index("episodio")
            notas = hdf[[f"nota_{c}" for c in COMMANDS]]
            notas.columns = [COMMAND_LABELS[c] for c in COMMANDS]
            st.line_chart(notas)
            st.markdown("**Quantas sessões de cada truque**")
            st.bar_chart(pd.DataFrame({"sessões": [ad.N[c] for c in COMMANDS]},
                                      index=[COMMAND_LABELS[c] for c in COMMANDS]))
        if not st.session_state.test_curve and not (ad is not None and ad.history):
            st.caption("Treine um pouco para ver os gráficos.")

    with t_q:
        st.caption("Cada linha é uma situação (comando ouvido | postura). Cada coluna é uma ação. O número é "
                   "quanto o cachorro acha que aquela ação leva ao biscoito: começa em 0 e chega perto de 1.")
        qt = q_table_frame(agent)
        qt.index = [f"{COMMAND_LABELS[c]} | {POSTURE_LABELS[p]}" for c in COMMANDS for p in POSTURES]
        qt.columns = [ACTION_LABELS[a].split(" (")[0] for a in ACTIONS]
        try:
            st.dataframe(qt.style.background_gradient(cmap="Greens", axis=None).format("{:.2f}"), height=560)
        except Exception:  # sem matplotlib, mostra sem cores
            st.dataframe(qt.round(2), height=560)
        st.markdown("**Caminho que ele aprendeu × melhor caminho possível (BFS)**")
        st.caption("A busca em largura (Aula 04) conhece as regras e calcula o menor caminho. Ela não ajuda o "
                   "cachorro: só serve de gabarito para medir.")
        rows, rng = [], np.random.default_rng(0)
        for c in COMMANDS:
            for p in POSTURES:
                path, ok = greedy_rollout(agent, c, p, env.max_steps, rng)
                best = optimal_plan(c, p)
                rows.append({"comando": COMMAND_LABELS[c], "começa": POSTURE_LABELS[p],
                             "caminho do cachorro": " → ".join(ACTION_LABELS[x].split(" (")[0] for x in path),
                             "melhor caminho (BFS)": " → ".join(ACTION_LABELS[x].split(" (")[0] for x in best),
                             "situação": ("✅ ideal" if ok and len(path) == len(best)
                                          else ("🟡 acerta, mas dá voltas" if ok else "❌ ainda não aprendeu"))})
        st.dataframe(pd.DataFrame(rows), hide_index=True)

    with t_met:
        rep = evaluate(agent, max_steps=env.max_steps, repeats=5)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Taxa de acerto (prova)", f"{rep.success_rate:.0%}")
        m2.metric("Caminhos ideais", f"{rep.optimal_rate:.0%}", help="Acertos pelo menor número de ações (igual à BFS).")
        m3.metric("Tentativas até o biscoito", "–" if np.isnan(rep.mean_steps) else br(rep.mean_steps),
                  help="Média quando acerta. O melhor possível é 1,27.")
        m4.metric("Tempo de treino", f"{trainer.train_seconds * 1000:.0f} ms")
        st.bar_chart(pd.DataFrame({"acerto na prova": rep.per_command}).rename(index=COMMAND_LABELS))
        if trainer.history:
            hist = trainer.history
            st.caption(f"No treino: {br(np.mean([r.total_reward for r in hist]))} biscoito por episódio · "
                       f"{br(np.mean([r.steps for r in hist]))} tentativas por episódio · testou algo ao acaso em "
                       f"{np.mean([m == 'explorou' for r in hist for m in r.modes]):.0%} das escolhas.")

    with t_glo:
        st.markdown("""
| Termo | O que significa aqui |
|---|---|
| **Agente** | quem percebe o ambiente e age. Aqui são dois: o Adestrador IA e o cachorro. |
| **Aprendizado por reforço** | aprender por tentativa e erro, guiado por recompensas (o biscoito). |
| **Episódio** | uma sessão: um comando, até 5 tentativas, termina com ou sem biscoito. |
| **Tabela Q** | a memória do cachorro: para cada situação e ação, quanto ele acha que aquilo dá biscoito. |
| **Q-learning** | a regra que atualiza a tabela Q depois de cada tentativa (algoritmo do pitch). |
| **α, γ, ε** | tamanho de cada mudança de opinião (0,3) · valor dos passos que levam ao biscoito (0,9) · chance de testar algo ao acaso (10%). |
| **Nota** | o que o adestrador observa: 1 = acertou pelo caminho mais curto; 0 = errou. |
| **Progresso** | quanto a nota está mudando: subindo = aprendendo; caindo = esquecendo. |
| **Revisão** | o adestrador volta a truques pouco treinados nas últimas sessões, antes que sejam esquecidos (UCB1, Aula 09). |
| **Prova** | teste sem ajuda: todos os truques, todas as posturas, sem exploração. |
| **BFS** | busca em largura (Aula 04): calcula o melhor caminho possível, só para medir. |

| PEAS | 🎓 Adestrador IA | 🐶 Cachorro |
|---|---|---|
| **Desempenho** | o cachorro dominar e manter todos os truques | ganhar biscoitos com poucas tentativas |
| **Ambiente** | o cachorro (outro agente, que aprende e esquece) | 5 comandos × 3 posturas; rolar exige deitado, dar a pata exige sentado |
| **Atuadores** | escolher o comando; dar ou negar o biscoito; liberar truque novo | ficar parado, sentar, deitar, rolar, dar a pata |
| **Sensores** | resultado de cada sessão: ganhou? em quantas tentativas? | comando ouvido, a própria postura, o biscoito |

Ambiente **multiagente cooperativo** (Aula 02). Documentação completa: `README.md` e `docs/modelagem.md`.
""")

# ------------------------------------------------------------------ treino animado (fica no fim do script,
# para a tela inteira já estar desenhada; clicar em Pausar interrompe este laço)
if go:
    st.session_state.flash = None
    delay, every = SPEEDS[settings["speed"]]
    n = int(settings["per_click"])
    for i in range(n):
        trainer.run_episode()
        if (i + 1) % every == 0 or i == n - 1:
            record_test_point()
            episode_slot.caption(f"Episódio {len(trainer.history)} · treinando ({i + 1} de {n})")
            with teacher_slot.container(border=True):
                draw_trainer_card()
            with dog_slot.container(border=True):
                draw_dog_card()
            with numbers_slot.container():
                draw_numbers()
            with log_slot.container():
                draw_log()
            if delay:
                time.sleep(delay)
    st.rerun()
