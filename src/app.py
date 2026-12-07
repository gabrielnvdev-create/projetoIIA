"""
INTERFACE DE DEMONSTRAÇÃO (Streamlit) — camada de apresentação.

Executar:  streamlit run src/app.py

Este arquivo só desenha telas e repassa cliques. Toda a lógica de IA está no
pacote `tamagotchi_rl` (ambiente, agentes, treinador, métricas), conforme a
separação pedida na orientação do projeto.

Organização da tela:
    barra lateral  → configurações (as básicas à mostra, as avançadas recolhidas)
    topo           → o ciclo dos dois agentes + guia "Comece aqui"
    abas           → 🍪 você treina · ⚡ o Adestrador IA treina · 🧠 mente do cachorro ·
                     🎓 mente do adestrador · 📊 métricas · 📖 glossário e PEAS
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import streamlit as st

from tamagotchi_rl.config import Config
from tamagotchi_rl.environment import (
    ACTION_LABELS, ACTIONS, COMMAND_LABELS, COMMANDS, POSTURE_LABELS, POSTURES,
    TARGET_ACTION, is_feasible, state_from_index, state_index, transition,
)
from tamagotchi_rl.factory import build
from tamagotchi_rl.metrics import evaluate, greedy_rollout, moving_average, q_table_frame
from tamagotchi_rl.oracle import optimal_plan
from tamagotchi_rl.render import svg

st.set_page_config(page_title="Tamagotchi RL", page_icon="🐶", layout="wide")

# ------------------------------------------------------------------ textos
MODE_TEXT = {
    "explorou": "🎲 **Explorou**: testou uma ação ao acaso para descobrir algo novo "
                "(ε-greedy: isso acontece em 10% das vezes).",
    "aproveitou": "🎯 **Aproveitou**: escolheu a ação com o maior valor na tabela Q, "
                  "ou seja, a que ele acha que mais dá biscoito.",
    "hesitou": "❓ **Hesitou**: a memória deste truque está fraca (abaixo do limiar de lembrança), "
               "então ele chutou uma ação qualquer.",
    "aleatório": "🎲 **Aleatório**: este agente de comparação não aprende, sempre chuta.",
}
TRAINER_MODE_TEXT = {
    "novo": "é um truque que ele ainda não tinha treinado nenhuma vez",
    "progresso": "é onde treinar agora rende mais (o cachorro está melhorando, esquecendo, "
                 "ou faz tempo que não treina esse truque)",
    "explorou": "sorteou um truque para conferir (exploração do adestrador)",
}
TRAINER_NAMES = {"ia": "Adestrador IA", "fases": "regra fixa (fases)", "aleatorio": "comando aleatório"}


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


def update_formula(algorithm: str) -> str:
    if algorithm == "SARSA":
        return r"Q(s,a) \leftarrow Q(s,a) + \alpha\,[\,r + \gamma\, Q(s',a') - Q(s,a)\,]"
    return r"Q(s,a) \leftarrow Q(s,a) + \alpha\,[\,r + \gamma \max_{a'} Q(s',a') - Q(s,a)\,]"


# ------------------------------------------------------------------ barra lateral
def sidebar_config() -> tuple[Config, str, str, float]:
    d = Config()
    sb = st.sidebar
    sb.header("⚙️ Configurações")
    sb.caption("Mudou algo? Clique em **🔄 Aplicar e reiniciar** no fim desta barra. "
               "Os valores padrão são os do pitch (ou suposições documentadas).")

    algorithm = sb.selectbox(
        "🐶 Como o cachorro aprende", ["Q-learning", "SARSA", "Aleatório"],
        help="Q-learning é o algoritmo do pitch. SARSA é uma variante parecida. "
             "Aleatório não aprende nada e serve só de comparação.")
    trainer_label = sb.selectbox(
        "🎓 Quem adestra no treino automático", ["Adestrador IA", "Regra fixa (fases)", "Aleatório"],
        help="Adestrador IA (padrão): o segundo agente, que aprende o que treinar e quando ensinar "
             "um truque novo. Regra fixa: a versão antiga, que segue um roteiro. Aleatório: sorteia. "
             "As duas últimas existem só para comparar.")
    trainer_mode = {"Adestrador IA": "ia", "Regra fixa (fases)": "fases", "Aleatório": "aleatorio"}[trainer_label]

    with sb.expander("🧠 Aprendizado do cachorro (avançado)"):
        exploration_label = st.selectbox(
            "Como ele equilibra testar × usar o que sabe", ["ε-greedy", "UCB1", "softmax"],
            help="ε-greedy (pitch): na maior parte do tempo usa o que sabe e às vezes testa algo ao acaso.")
        exploration = {"ε-greedy": "epsilon", "UCB1": "ucb1", "softmax": "softmax"}[exploration_label]
        alpha = st.slider("α: taxa de aprendizado", 0.01, 1.0, d.alpha, 0.01,
                          help="Quanto cada biscoito muda a opinião do cachorro. 0,3 (pitch) = muda 30% "
                               "em direção ao novo resultado.")
        gamma = st.slider("γ: importância do futuro", 0.0, 0.99, d.gamma, 0.01,
                          help="Faz o cachorro valorizar passos que ainda não dão biscoito, mas levam a ele "
                               "(ex.: deitar antes de rolar). 0 = só liga para o biscoito imediato.")
        q_init = st.slider("Valor inicial da tabela Q", 0.0, 1.0, d.q_init, 0.1,
                           help="0 = começa sem saber nada (padrão). 1 = otimista: acha que tudo dá biscoito "
                                "e por isso testa todas as ações antes de escolher um caminho.")
        epsilon, eps_decay, ucb_c, tau = d.epsilon, 1.0, d.ucb_c, d.softmax_tau
        if exploration == "epsilon":
            epsilon = st.slider("ε: chance de testar algo ao acaso", 0.0, 1.0, d.epsilon, 0.01,
                                help="0,10 (pitch) = em 10% das tentativas ele testa uma ação qualquer.")
            eps_decay = st.slider("Diminuir ε a cada episódio (1 = fixo)", 0.90, 1.0, 1.0, 0.005)
        elif exploration == "ucb1":
            ucb_c = st.slider("c (UCB1)", 0.0, 3.0, d.ucb_c, 0.1,
                              help="Quanto maior, mais ele testa ações pouco experimentadas.")
        else:
            tau = st.slider("τ: temperatura (softmax)", 0.01, 1.0, d.softmax_tau, 0.01,
                            help="Quanto maior, mais aleatórias as escolhas.")

    with sb.expander("🍪 Recompensa e ambiente (avançado)"):
        penalty = st.slider("Bronca por erro (recompensa negativa)", 0.0, 1.0, d.penalty_wrong, 0.05,
                            help="0 = como no pitch: errar não tira nada, só não ganha biscoito.")
        max_steps = st.slider("Tentativas por comando", 2, 10, d.max_steps,
                              help="Quantas ações o cachorro pode tentar antes de a sessão acabar sem biscoito.")
        distraction = st.slider("Chance de distração", 0.0, 0.5, d.distraction_prob, 0.05,
                                help="Chance de o cachorro fazer outra coisa sem querer (ambiente estocástico).")

    trainer_strategy, trainer_c, trainer_discount = d.trainer_strategy, d.trainer_c, d.trainer_discount
    with sb.expander("🎓 Adestrador IA (avançado)"):
        if trainer_mode != "ia":
            st.caption("Só vale quando o Adestrador IA está escolhido acima.")
        trainer_strategy = {"UCB1": "ucb1", "ε-greedy": "epsilon"}[
            st.selectbox("Como o adestrador escolhe", ["UCB1", "ε-greedy"],
                         help="UCB1 (padrão): soma o progresso do truque com um bônus de revisão. "
                              "ε-greedy: às vezes sorteia um truque.")]
        trainer_c = st.slider("Peso do bônus de revisão (c)", 0.0, 1.0, d.trainer_c, 0.05,
                              help="Quanto o adestrador valoriza revisar truques treinados pouco recentemente.")
        trainer_discount = st.slider("Quanto treinos antigos 'se apagam'", 0.90, 1.0, d.trainer_discount, 0.01,
                                     help="0,97 (padrão): a cada sessão, os treinos antigos passam a valer 3% "
                                          "menos, então um truque esquecido volta a ser revisado. "
                                          "1,0 = nunca se apagam (o adestrador revisa pouco).")

    with sb.expander("💭 Memória e fases (avançado)"):
        decay = st.slider("Esquecimento por episódio sem treino", 0.0, 0.10, d.decay_rate, 0.005,
                          help="Pitch: 'sem treino contínuo, os pesos decaem'. 0,02 = perde 2% da memória de um "
                               "truque a cada episódio em que ele não é treinado.")
        recall = st.slider("Limiar de lembrança", 0.0, 0.5, d.recall_threshold, 0.01,
                           help="Se a memória de um truque cair abaixo disso, o cachorro hesita e chuta.")
        curriculum = st.checkbox("Ensinar um truque de cada vez (fases)", d.use_curriculum,
                                 help="Pitch: 'progressão por fases'. Desligado = todos os truques desde o início.")

    seed = int(sb.number_input("Semente aleatória", 0, 10_000, d.seed,
                               help="Mesma semente = mesmo resultado. Útil para repetir uma demonstração."))

    cfg = Config(alpha=alpha, gamma=gamma, epsilon=epsilon, q_init=q_init, ucb_c=ucb_c, softmax_tau=tau,
                 penalty_wrong=penalty, max_steps=max_steps, distraction_prob=distraction,
                 decay_rate=decay, recall_threshold=recall, use_curriculum=curriculum, seed=seed,
                 trainer_mode=trainer_mode, trainer_strategy=trainer_strategy, trainer_c=trainer_c,
                 trainer_discount=trainer_discount)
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
if st.sidebar.button("🔄 Aplicar e reiniciar", type="primary",
                     help="Cria um cachorro novo (que não sabe nada) com as configurações acima."):
    new_trainer(*signature)
if st.session_state.signature != signature:
    st.sidebar.warning("Você mudou alguma configuração. Clique em **Aplicar e reiniciar** para usá-la.")

trainer = st.session_state.trainer
agent, env, ad = trainer.agent, trainer.env, trainer.adestrador

# ------------------------------------------------------------------ cabeçalho
st.title("🐶 Tamagotchi RL: um cachorro que aprende com biscoitos")
st.caption("Não programamos o cachorro para sentar. Programamos o cachorro para **aprender** a sentar. "
           f"Agora: cachorro com **{agent.algorithm}** ({agent.explorer.describe()}, α={agent.alpha}, γ={agent.gamma}) · "
           f"quem adestra: **{TRAINER_NAMES[trainer.trainer_mode]}**")

# O ciclo dos dois agentes, sempre visível: é a ideia central do projeto.
c1, c2, c3, c4 = st.columns(4)
c1.info("**1. 🎓 Adestrador IA**  \nescolhe qual truque treinar agora")
c2.info("**2. 🐶 Cachorro**  \nouve o comando e tenta uma ação")
c3.info("**3. 🍪 Biscoito?**  \nsó se fez a ação certa")
c4.info("**4. Os dois aprendem**  \no cachorro, o que fazer; o adestrador, o que treinar")

with st.expander("👋 Primeira vez aqui? Comece por este roteiro (2 minutos)", expanded=not trainer.history):
    st.markdown("""
1. **🍪 Treinar você mesmo**: dê o comando *"senta"*, clique em **Cachorro, tente!** e decida se ele ganha o
   biscoito. Repita algumas vezes e veja, à direita, o número da tabela Q subir quando você premia.
2. **⚡ Treino automático**: clique em **▶️ Treinar**. Agora quem adestra é o **Adestrador IA**, sozinho:
   ele escolhe o comando, dá o biscoito e decide quando ensinar um truque novo. A linha do gráfico mostra o
   cachorro saindo do "chute" para o acerto.
3. **🧠 Mente do cachorro**: a tabela Q (a memória dele) e o caminho que ele aprendeu, comparado com o melhor
   caminho possível (calculado por busca em largura, BFS).
4. **🎓 Mente do adestrador**: a nota que o adestrador dá a cada truque e por que ele escolheu treinar cada um.
5. **📊 Métricas**: a "prova" do cachorro, sem ajuda. Use **⏩ Passar um tempo sem treinar** para ver o esquecimento.

Termos novos? Veja a aba **📖 Glossário e PEAS**.
""")

h1, h2, h3, h4 = st.columns(4)
h1.metric("Episódios de treino", len(trainer.history),
          help="Um episódio = uma sessão: um comando, até 5 tentativas, termina com ou sem biscoito.")
recent = [r.success for r in trainer.history[-50:]]
h2.metric("Ganhou biscoito (últimos 50)", f"{np.mean(recent):.0%}" if recent else "–",
          help="Durante o treino, com exploração ligada. O desempenho 'de prova' fica na aba Métricas.")
active = trainer.available_commands()
who_unlocks = ("o Adestrador IA decide" if trainer.ia_in_charge
               else ("regra fixa" if trainer.curriculum is not None else "fases desligadas"))
h3.metric("Truques já ensinados", f"{len(active)}/{len(COMMANDS)}",
          help=f"Quem decide liberar truque novo: {who_unlocks}. Liberados: "
               + ", ".join(COMMAND_LABELS[c] for c in active))
h4.metric("Atualizações da tabela Q", agent.updates,
          help="Quantas vezes o cachorro mudou de opinião sobre alguma ação (uma por tentativa).")

tab_manual, tab_auto, tab_mind, tab_teacher, tab_metrics, tab_about = st.tabs(
    ["🍪 Treinar você mesmo", "⚡ Treino automático (Adestrador IA)", "🧠 Mente do cachorro",
     "🎓 Mente do adestrador", "📊 Métricas", "📖 Glossário e PEAS"]
)

# ======================================================= 1. MODO MANUAL
with tab_manual:
    st.subheader("Aqui o adestrador é VOCÊ")
    st.caption("Como no pitch: você dá o comando, o cachorro tenta uma ação e você decide se ela merece biscoito. "
               "O cachorro não sabe as regras. Ele só aprende com os seus biscoitos.")
    if ad is not None and sum(ad.N.values()) > 0:
        sug = ad.suggest(trainer.available_commands())
        st.caption(f"🎓 Dica do Adestrador IA: treine **{COMMAND_LABELS[sug.command]}**, porque "
                   f"{TRAINER_MODE_TEXT[sug.mode]}.")
    left, right = st.columns([1, 1.3])
    with left:
        command = st.selectbox("1️⃣ Escolha o comando", COMMANDS, format_func=lambda c: COMMAND_LABELS[c],
                               key="manual_cmd")
        posture = st.selectbox("Postura em que o cachorro começa", ["(sortear)"] + list(POSTURES),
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
            right_one = TARGET_ACTION[env.command]
            if not feasible:
                need = "deitado" if a == "rolar" else "sentado"
                st.caption(f"Para {ACTION_LABELS[a]}, ele precisa estar {need}.")
            st.markdown(f"3️⃣ Ele merece o biscoito? *(o certo para {COMMAND_LABELS[env.command]} é "
                        f"**{ACTION_LABELS[right_one]}**, mas quem decide é você)*")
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

        if trainer.manual_active and not (last and last.get("phase") == "tentou"):
            st.info(f"Comando ativo: **{COMMAND_LABELS[env.command]}** · tentativa {env.steps + 1} de {env.max_steps}.  \n"
                    "2️⃣ Clique em **🐾 Cachorro, tente!**")
        elif not trainer.manual_active and last and last.get("ended") is not None:
            ep = last["ended"]
            st.success(f"Sessão encerrada: {'ganhou o biscoito' if ep.success else 'acabaram as tentativas'} "
                       f"em {ep.steps} tentativa(s) (o mínimo possível era {ep.optimal_steps}). "
                       "Dê um novo comando para continuar.")
        elif not trainer.manual_active:
            st.caption("Clique em **📣 Dar o comando** para começar.")

    with right:
        st.markdown("#### Por que ele fez isso?")
        last = st.session_state.last
        if last and "state" in last:
            s = last["state"]
            c, p = state_from_index(s)
            st.caption(f"O que o cachorro percebe: comando **{COMMAND_LABELS[c]}**, ele está **{POSTURE_LABELS[p]}**. "
                       "As barras são os valores da tabela Q dessa situação: quanto maior, mais ele acha que "
                       "aquela ação dá biscoito.")
            qdf = pd.DataFrame({"valor Q (quanto ele acha que dá biscoito)": agent.Q[s]},
                               index=[ACTION_LABELS[x] for x in ACTIONS])
            st.bar_chart(qdf)
            if last.get("phase") == "tentou":
                st.markdown(MODE_TEXT.get(last["mode"], last["mode"]))
            if last.get("phase") == "feedback":
                r = env.reward_treat if last["treat"] else (-env.penalty_wrong or 0.0)
                change = last["new"] - last["old"]
                verb = "subiu" if change > 1e-9 else ("caiu" if change < -1e-9 else "ficou igual")
                st.markdown(f"**O que ele aprendeu:** o valor de *{ACTION_LABELS[last['action']]}* quando ouve "
                            f"{COMMAND_LABELS[c]} estando {POSTURE_LABELS[p]} **{verb}** "
                            f"({last['old']:.2f} → {last['new']:.2f}).")
                st.latex(update_formula(agent.algorithm))
                st.code(f"r = {r:+.1f} (biscoito: +1; sem biscoito: {-env.penalty_wrong or 0.0:+.1f})   "
                        f"α = {agent.alpha}   γ = {agent.gamma}")
        else:
            st.write("Dê um comando e peça para o cachorro tentar. Aqui aparece a opinião dele sobre cada ação "
                     "(tabela Q) e o motivo da escolha: explorar (testar algo) ou aproveitar (usar o que sabe).")
        with st.expander("Gabarito: a ação certa de cada comando (o cachorro não sabe disso)"):
            st.markdown("\n".join(f"- {COMMAND_LABELS[c]} → **{ACTION_LABELS[TARGET_ACTION[c]]}**" for c in COMMANDS)
                        + "\n\nRolar só funciona deitado; dar a pata só funciona sentado.")

# ================================================== 2. TREINO AUTOMÁTICO
with tab_auto:
    if trainer.ia_in_charge:
        st.subheader("Aqui quem adestra é o Adestrador IA, sozinho")
        st.caption("A cada episódio ele **escolhe o truque**, **dá o biscoito** quando o cachorro acerta e "
                   "**decide quando ensinar um truque novo**. Você só assiste. Embaixo do cachorro aparece o "
                   "motivo de cada escolha.")
    else:
        st.subheader(f"Aqui quem escolhe o comando é a {TRAINER_NAMES[trainer.trainer_mode]}")
        st.caption("Modo de comparação. Para ver o segundo agente em ação, escolha **Adestrador IA** na barra lateral.")
    a1, a2, a3 = st.columns(3)
    n_eps = a1.number_input("Quantos episódios treinar", 10, 5000, 300, 10)
    delay = a2.slider("Velocidade da animação (pausa em s)", 0.0, 0.5, 0.05, 0.01,
                      help="Aumente para acompanhar com calma numa apresentação.")
    every = a3.number_input("Mostrar na tela a cada N episódios", 1, 200, 5)
    go = st.button("▶️ Treinar", type="primary")

    col_dog, col_chart = st.columns([1, 2])
    dog_live, log_live = col_dog.empty(), col_dog.empty()
    chart_live = col_chart.empty()
    col_chart.caption("**Como ler:** a linha *teste* é a prova do cachorro, feita sem ajuda: todos os truques, "
                      "todas as posturas, sem testar nada ao acaso. Ela sobe até 100% quando ele aprende tudo. "
                      "Não começa em zero porque, com 5 tentativas, até chutando ele às vezes acerta.")

    def draw_curves():
        hist = trainer.history
        if not hist:
            chart_live.info("Nenhum episódio ainda. Clique em ▶️ Treinar.")
            return
        df = pd.DataFrame({"ganhou biscoito no treino (média de 20)": moving_average([r.success for r in hist], 20)},
                          index=range(1, len(hist) + 1))
        if st.session_state.test_curve:
            tc = pd.DataFrame(st.session_state.test_curve,
                              columns=["ep", "acerto no teste (prova sem ajuda)"]).set_index("ep")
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
                         f"episódio {r.episode}")
                who = (f"🎓 **Adestrador IA:** escolheu {COMMAND_LABELS[r.command]} porque "
                       f"{TRAINER_MODE_TEXT[r.trainer.mode]}." if r.trainer is not None
                       else f"📋 **{TRAINER_NAMES[trainer.trainer_mode].capitalize()}:** {COMMAND_LABELS[r.command]}.")
                log_live.markdown(
                    who + "  \n"
                    f"🐶 **Cachorro** (começou {POSTURE_LABELS[r.start_posture]}): "
                    f"{' → '.join(ACTION_LABELS[x] for x in r.actions)}  \n"
                    f"{'🍪 **Ganhou o biscoito**' if r.success else '✗ **Sem biscoito**'} "
                    f"em {r.steps} tentativa(s) (mínimo possível: {r.optimal_steps})"
                    + (f"  \n🎉 **Truque novo liberado: {COMMAND_LABELS[r.unlocked]}**"
                       + (" (decisão do Adestrador IA)" if trainer.ia_in_charge else "") if r.unlocked else "")
                )
                draw_curves()
                if delay:
                    time.sleep(delay)
        st.rerun()
    else:
        show_dog(dog_live, env.posture, None, "pronto para treinar")
        if trainer.history:
            r = trainer.history[-1]
            log_live.caption(f"Último episódio: {COMMAND_LABELS[r.command]} · "
                             f"{'ganhou o biscoito' if r.success else 'sem biscoito'}")
        draw_curves()

# ======================================================= 3. MENTE DO CACHORRO
with tab_mind:
    st.subheader("Tabela Q: a memória do cachorro")
    st.caption("Cada **linha** é uma situação (comando ouvido | postura atual). Cada **coluna** é uma ação. "
               "O número é quanto o cachorro acha que aquela ação leva ao biscoito: começa em 0 (não sabe nada) "
               "e chega perto de 1. Quanto mais verde, mais confiante.")
    qt = q_table_frame(agent)
    qt.index = [f"{COMMAND_LABELS[c]} | {POSTURE_LABELS[p]}" for c in COMMANDS for p in POSTURES]
    qt.columns = [ACTION_LABELS[a] for a in ACTIONS]
    # Exemplo em linguagem natural, tirado da tabela atual
    ex_s = state_index("rola", "em_pe")
    if agent.Q[ex_s].max() > 0:
        best = ACTIONS[int(np.argmax(agent.Q[ex_s]))]
        st.info(f"**Exemplo de leitura:** quando ouve \"rola\" estando em pé, a ação que ele acha melhor agora é "
                f"**{ACTION_LABELS[best]}** (valor {agent.Q[ex_s].max():.2f}). "
                + ("Certo! Ele aprendeu que precisa deitar antes de rolar." if best == "deitar" else
                   "Ainda não é o primeiro passo ideal (deitar)."))
    try:
        st.dataframe(qt.style.background_gradient(cmap="Greens", axis=None).format("{:.2f}"), height=560)
    except Exception:  # sem matplotlib, mostra sem cores
        st.dataframe(qt.round(2), height=560)

    st.subheader("Caminho que ele aprendeu × melhor caminho possível")
    st.caption("A busca em largura (BFS, Aula 04) conhece as regras e calcula o menor caminho até o biscoito. "
               "O cachorro não conhece as regras: o caminho dele veio só de tentativa, erro e biscoito. "
               "A BFS **não ajuda** o cachorro; ela só serve de gabarito para medir.")
    rows = []
    rng = np.random.default_rng(0)
    for c in COMMANDS:
        for p in POSTURES:
            path, ok = greedy_rollout(agent, c, p, env.max_steps, rng)
            best_path = optimal_plan(c, p)
            rows.append({
                "comando": COMMAND_LABELS[c], "começa": POSTURE_LABELS[p],
                "caminho do cachorro": " → ".join(ACTION_LABELS[x] for x in path),
                "melhor caminho (BFS)": " → ".join(ACTION_LABELS[x] for x in best_path),
                "situação": ("✅ ideal" if ok and len(path) == len(best_path)
                             else ("🟡 acerta, mas dá voltas" if ok else "❌ ainda não aprendeu")),
            })
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    with st.expander("Quantas vezes ele testou cada ação em cada situação"):
        st.dataframe(pd.DataFrame(agent.N, index=qt.index, columns=qt.columns))

# ===================================================== 3b. MENTE DO ADESTRADOR
with tab_teacher:
    st.subheader("O segundo agente: o adestrador que aprende a ensinar")
    st.markdown("""
O cachorro aprende **o que fazer**. O adestrador aprende **o que treinar**. Ele não lê a mente do cachorro
(não vê a tabela Q): só observa cada sessão, como um adestrador de verdade, e dá uma **nota**:

- **nota 1,0** = acertou pelo caminho mais curto · **0,5** = acertou, mas usou o dobro de tentativas · **0** = não acertou.

Com as notas ele decide **duas coisas**:
1. **Qual truque treinar agora**: o que tem mais **progresso** (nota subindo = está aprendendo; nota caindo =
   está esquecendo) somado a um **bônus de revisão**, que cresce quando um truque fica muito tempo sem treino.
2. **Quando ensinar um truque novo**: quando a nota do truque mais novo chega a 0,8.
""")
    if ad is None or sum(ad.N.values()) == 0:
        st.info("Ainda não houve sessões. Treine pelo modo automático ou manual.")
    else:
        available = trainer.available_commands()
        sc = ad.scores(available)
        bonus = {c: sc[c] - abs(ad.progresso[c]) for c in sc}
        sug = ad.suggest(available)
        st.success(f"**Se fosse escolher agora, treinaria {COMMAND_LABELS[sug.command]}**, porque "
                   f"{TRAINER_MODE_TEXT[sug.mode]}.")
        df_t = pd.DataFrame({
            "nota (0 a 1)": [ad.nota[c] for c in COMMANDS],
            "progresso": [ad.progresso[c] for c in COMMANDS],
            "bônus de revisão": [bonus.get(c, np.nan) for c in COMMANDS],
            "valor total": [sc.get(c, np.nan) for c in COMMANDS],
            "sessões": [ad.N[c] for c in COMMANDS],
            "ensinado?": ["sim" if c in available else "ainda não" for c in COMMANDS],
        }, index=[COMMAND_LABELS[c] for c in COMMANDS])
        st.dataframe(df_t.style.format({"nota (0 a 1)": "{:.2f}", "progresso": "{:+.3f}",
                                        "bônus de revisão": "{:.3f}", "valor total": "{:.3f}"}, na_rep="–"))
        st.caption("valor total = |progresso| + bônus de revisão. O truque de maior valor é o próximo a ser treinado.")

        if ad.history:
            st.markdown("#### A nota de cada truque ao longo do treino")
            st.caption("Cada linha é um truque. Ela sobe quando o cachorro aprende. Se cair muito, o adestrador "
                       "percebe o esquecimento e volta a treinar aquele truque. Quedinhas pequenas são normais: "
                       "em 10% das tentativas o cachorro testa algo ao acaso (exploração) e gasta tentativas a mais.")
            hdf = pd.DataFrame(ad.history).set_index("episodio")
            notas = hdf[[f"nota_{c}" for c in COMMANDS]]
            notas.columns = [COMMAND_LABELS[c] for c in COMMANDS]
            st.line_chart(notas)
            st.markdown("#### Quantas sessões de cada truque")
            st.bar_chart(pd.DataFrame({"sessões": [ad.N[c] for c in COMMANDS]},
                                      index=[COMMAND_LABELS[c] for c in COMMANDS]))
        if not trainer.ia_in_charge:
            st.warning("No momento, quem escolhe o comando no treino automático é a "
                       f"**{TRAINER_NAMES[trainer.trainer_mode]}**. O adestrador está só observando e dando notas.")

# ============================================================== 4. MÉTRICAS
with tab_metrics:
    st.subheader("A prova do cachorro")
    st.caption("Testamos todos os 5 comandos em todas as 3 posturas, 5 vezes cada, **sem exploração e sem "
               "aprender** durante a prova. É como uma prova sem consulta: mede o que ele realmente sabe.")
    rep = evaluate(agent, max_steps=env.max_steps, repeats=5)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Taxa de acerto", f"{rep.success_rate:.0%}",
              help="Em quantas situações ele ganha o biscoito.")
    m2.metric("Caminhos ideais", f"{rep.optimal_rate:.0%}",
              help="Em quantas situações ele acerta com o menor número de ações possível (igual à BFS).")
    m3.metric("Tentativas até o biscoito", "–" if np.isnan(rep.mean_steps) else f"{rep.mean_steps:.2f}",
              help="Média quando acerta. O melhor possível é 1,27 (alguns truques exigem 2 ações).")
    m4.metric("Tempo total de treino", f"{trainer.train_seconds*1000:.0f} ms",
              help="Tempo de processamento gasto treinando (sem contar a animação).")
    st.bar_chart(pd.DataFrame({"acerto na prova": rep.per_command}).rename(index=COMMAND_LABELS))

    if trainer.history:
        hist = trainer.history
        st.markdown("**No treino:** biscoitos por episódio "
                    f"{np.mean([r.total_reward for r in hist]):.2f} · tentativas por episódio "
                    f"{np.mean([r.steps for r in hist]):.2f} · testou algo ao acaso em "
                    f"{np.mean([m == 'explorou' for r in hist for m in r.modes]):.0%} das escolhas.")

    st.subheader("Memória que enfraquece")
    st.caption("Simula um período sem nenhum treino: a memória de todos os truques decai. Depois, volte ao "
               "treino automático e veja o adestrador recuperar os truques.")
    days = st.slider("Episódios sem treino a simular", 10, 300, 100, 10)
    if st.button("⏩ Passar um tempo sem treinar"):
        before = evaluate(agent, max_steps=env.max_steps, repeats=5).success_rate
        rate = trainer.decay_rate if trainer.decay_rate > 0 else Config().decay_rate
        for _ in range(int(days)):
            agent.decay(range(agent.n_states), rate)
        after = evaluate(agent, max_steps=env.max_steps, repeats=5).success_rate
        st.warning(f"Acerto na prova: {before:.0%} → {after:.0%} após {days} episódios sem treino "
                   f"(perde {rate:.1%} da memória por episódio; abaixo de {agent.recall_threshold} ele hesita).")

# ================================================================= 5. GLOSSÁRIO E PEAS
with tab_about:
    st.markdown("""
### Glossário rápido

| Termo | O que significa aqui |
|---|---|
| **Agente** | quem percebe o ambiente e age. Aqui são dois: o cachorro e o Adestrador IA. |
| **Aprendizado por reforço** | aprender por tentativa e erro, guiado por recompensas (o biscoito). |
| **Episódio** | uma sessão de treino: um comando, até 5 tentativas, termina com ou sem biscoito. |
| **Estado** | o que o cachorro percebe: o comando que ouviu e a postura em que está (15 combinações). |
| **Tabela Q** | a memória do cachorro: para cada estado e ação, quanto ele acha que aquilo dá biscoito. |
| **Q-learning** | a regra que atualiza a tabela Q depois de cada tentativa (algoritmo do pitch). |
| **α (alfa)** | o tamanho de cada mudança de opinião (0,3). |
| **γ (gama)** | quanto ele valoriza passos que só levam ao biscoito mais tarde (ex.: deitar antes de rolar). |
| **ε-greedy** | na maior parte do tempo usa o que sabe; em 10% das vezes testa algo ao acaso (**explorar** × **aproveitar**). |
| **BFS** | busca em largura (Aula 04). Calcula o melhor caminho possível; serve só de gabarito. |
| **Nota (adestrador)** | 1 = acertou pelo caminho mais curto; 0 = errou. Média das últimas sessões. |
| **Progresso** | quanto a nota está mudando: positivo = aprendendo, negativo = esquecendo. |
| **Bônus de revisão** | parte do UCB1 (Aula 09): cresce para truques que ficaram tempo sem treino. |
| **Esquecimento** | a cada episódio sem treino, a memória de um truque perde 2% (pitch: "os pesos decaem"). |

### PEAS dos dois agentes

| PEAS | 🐶 Cachorro (Q-learning) | 🎓 Adestrador IA (bandido com UCB1) |
|---|---|---|
| **P**erformance | ganhar biscoitos; acertar com poucas tentativas | o cachorro dominar e manter todos os truques |
| **E**nvironment | 5 comandos × 3 posturas; rolar exige estar deitado, dar a pata exige estar sentado | o cachorro (outro agente que aprende) e os truques já ensinados |
| **A**tuadores | ficar parado, sentar, deitar, rolar, dar a pata | escolher o comando da sessão; dar ou negar o biscoito; liberar truque novo |
| **S**ensores | comando ouvido, a própria postura, o biscoito | resultado de cada sessão: ganhou o biscoito? em quantas tentativas? |

O ambiente é **multiagente cooperativo** (Aula 02): os dois agentes ganham quando o cachorro aprende.

Documentação completa: `README.md` e `docs/modelagem.md`.
""")
