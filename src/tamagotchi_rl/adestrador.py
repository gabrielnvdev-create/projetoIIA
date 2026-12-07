"""
SEGUNDO AGENTE: O ADESTRADOR.

O cachorro (agents.py) aprende QUAL AÇÃO fazer para cada comando.
O adestrador aprende QUAL COMANDO TREINAR em cada momento e decide QUANDO
ENSINAR UM TRUQUE NOVO.

Analogia: o cachorro é o aluno, o adestrador é o professor. O professor não
responde as provas pelo aluno; ele olha as notas e decide qual matéria revisar.

Ele não vê a tabela Q do cachorro: só vê o resultado de cada sessão (ganhou o
biscoito? em quantas tentativas?), como um adestrador de verdade. A ideia vem
do Teacher-Student Curriculum Learning (Matiisen et al., 2020): treinar mais o
que está melhorando mais rápido e voltar ao que está piorando (esquecimento).
A "recompensa" do adestrador é o PROGRESSO DE APRENDIZADO do cachorro, não o
biscoito.

Para cada comando c, o adestrador guarda:
    nota[c]      média móvel do desempenho do cachorro em c
                 (1 = acerta pelo caminho mais curto; 0 = não acerta)
    progresso[c] média móvel da VARIAÇÃO da nota; positivo = melhorando,
                 negativo = piorando (esquecendo)
    N[c]         quantas sessões de c já fez

    recentes[c]  contagem de sessões "que se apaga": a cada sessão, todas as
                 contagens são multiplicadas por `count_discount` (0.97)

1) Qual comando treinar (problema de bandido multibraço):
    UCB1 (Aula 09):  argmax_c  |progresso[c]| + c_ucb · sqrt( ln Σrecentes / recentes[c] )
    ε-greedy:        com prob. ε um comando ao acaso, senão argmax |progresso[c]|
   * |progresso|: o valor absoluto faz o adestrador se interessar tanto por um
     truque que está sendo aprendido quanto por um que está sendo esquecido.
   * bônus de revisão (parte do UCB1): cresce para truques pouco treinados
     RECENTEMENTE. Como a contagem se apaga, um truque dominado que ficou muito
     tempo sem treino volta a ganhar bônus e é revisado, antes que o cachorro
     o esqueça. É o "UCB com desconto" (Garivier & Moulines, 2011), feito para
     bandidos em que as coisas mudam com o tempo, como a memória do cachorro.
     Sem o desconto (count_discount = 1), um truque já dominado tem progresso
     ≈ 0 e quase não é revisado; nas sementes de validação isso derrubou a
     retenção de 100% para 89% (ver docs/modelagem.md).

2) Quando ensinar um truque novo (progressão por fases do pitch):
   quando a nota do truque mais novo chega a `mastery_threshold`, depois de pelo
   menos `min_sessions` sessões dele. Quem decide é o próprio adestrador, com o
   que ele observou; não existe contador externo.

Desempenho de uma sessão (o que o adestrador observa):
    passos_mínimos / passos_usados se o cachorro ganhou o biscoito, 0 se não.
   Ex.: "rola" com o cachorro em pé exige 2 ações (deitar, rolar). Acertar em
   2 vale 1.0; acertar em 4 vale 0.5. O adestrador sabe quantos passos cada
   truque exige (como um adestrador humano sabe que rolar começa deitado), mas
   não sabe o que o cachorro aprendeu. Sem essa normalização, um cachorro
   perfeito tiraria notas diferentes só por causa da postura sorteada, e o
   adestrador confundiria esse sorteio com "progresso".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .environment import COMMANDS


@dataclass
class TrainerDecision:
    """Por que o adestrador escolheu esse comando (para a interface explicar)."""

    command: str
    mode: str        # "novo" (nunca treinado), "progresso", "explorou"
    scores: dict     # comando -> valor usado na escolha
    reason: str = "" # o motivo em português, para a interface ("a nota está caindo...")


class AdestradorAgent:
    name = "Adestrador IA"

    def __init__(self, strategy: str = "ucb1", c: float = 0.3, epsilon: float = 0.2,
                 alpha: float = 0.3, rng: np.random.Generator | None = None,
                 order: tuple[str, ...] = COMMANDS, gradual: bool = True,
                 mastery_threshold: float = 0.8, min_sessions: int = 5, count_discount: float = 0.97):
        self.strategy = strategy
        self.c = c
        self.epsilon = epsilon
        self.alpha = alpha  # taxa das médias móveis (pondera mais o recente: o cachorro muda)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.order = tuple(order)
        self.gradual = gradual                  # False = todos os truques liberados desde o início
        self.mastery_threshold = mastery_threshold
        self.min_sessions = min_sessions
        self.count_discount = count_discount    # 1.0 = UCB1 clássico; < 1 = treinos antigos valem menos
        self.reset()

    # ----------------------------------------------------------- truques liberados
    @property
    def active(self) -> tuple[str, ...]:
        """Truques que o adestrador já decidiu ensinar."""
        return self.order[: self.unlocked]

    @property
    def newest(self) -> str:
        return self.order[self.unlocked - 1]

    def ready_for_next(self) -> bool:
        """O truque mais novo já está bom o bastante para começar o próximo?"""
        cmd = self.newest
        return (self.unlocked < len(self.order) and self.N[cmd] >= self.min_sessions
                and self.nota[cmd] >= self.mastery_threshold)

    def maybe_unlock(self, episode: int) -> str | None:
        """Libera o próximo truque se o mais novo foi dominado. Devolve o truque liberado."""
        if not self.ready_for_next():
            return None
        self.unlocked += 1
        self.unlock_log.append((self.newest, episode))
        return self.newest

    # ------------------------------------------------------------- decisão
    def scores(self, available) -> dict:
        total = max(1.0 + 1e-9, sum(self.recent[c] for c in available))
        out = {}
        for cmd in available:
            value = abs(self.progresso[cmd])
            if self.strategy == "ucb1" and self.N[cmd] > 0:
                value += self.c * math.sqrt(math.log(total) / max(self.recent[cmd], 1e-9))
            out[cmd] = value
        return out

    def explain(self, command: str, mode: str, scores: dict) -> str:
        """Traduz a escolha em uma frase.

        Compara o truque escolhido com o segundo colocado e diz qual parte da conta
        fez a diferença: o progresso (nota mudando) ou o bônus de revisão.
        """
        if mode == "novo":
            return "é um truque novo, que ele ainda não tinha treinado"
        if mode == "explorou":
            return "sorteou um truque para conferir (exploração)"
        others = [c for c in scores if c != command]
        if not others:
            return "é o único truque que ele já decidiu ensinar"
        second = max(others, key=lambda c: scores[c])
        prog = self.progresso[command]
        d_prog = abs(prog) - abs(self.progresso[second])
        d_bonus = (scores[command] - abs(prog)) - (scores[second] - abs(self.progresso[second]))
        if d_prog > d_bonus:
            return ("a nota está subindo: o cachorro está aprendendo" if prog > 0
                    else "a nota está caindo: o cachorro está esquecendo")
        if self.nota[command] < self.mastery_threshold:
            limite = f"{self.mastery_threshold:g}".replace(".", ",")
            return f"a nota ainda está abaixo de {limite} e ele treinou pouco esse truque nas últimas sessões"
        return "foi o menos treinado nas últimas sessões (revisão)"

    def suggest(self, available) -> TrainerDecision:
        """Mesma regra de choose(), mas sem sortear nem mudar nada (usada só para mostrar na tela)."""
        available = list(available)
        sc = self.scores(available)
        untried = [c for c in available if self.N[c] == 0]
        if untried:
            cmd, mode = untried[0], "novo"
        else:
            cmd, mode = max(available, key=lambda c: sc[c]), "progresso"
        return TrainerDecision(cmd, mode, sc, self.explain(cmd, mode, sc))

    def choose(self, available) -> TrainerDecision:
        available = list(available)
        untried = [c for c in available if self.N[c] == 0]
        if untried:
            cmd = untried[self.rng.integers(len(untried))]
            sc = self.scores(available)
            self.last = TrainerDecision(cmd, "novo", sc, self.explain(cmd, "novo", sc))
            return self.last
        sc = self.scores(available)
        if self.strategy == "epsilon" and self.rng.random() < self.epsilon:
            cmd = available[self.rng.integers(len(available))]
            self.last = TrainerDecision(cmd, "explorou", sc, self.explain(cmd, "explorou", sc))
            return self.last
        best = max(sc.values())
        ties = [c for c in available if sc[c] == best]
        cmd = ties[self.rng.integers(len(ties))]
        self.last = TrainerDecision(cmd, "progresso", sc, self.explain(cmd, "progresso", sc))
        return self.last

    # ---------------------------------------------------------- aprendizado
    @staticmethod
    def session_score(success: bool, steps: int, optimal_steps: int = 1) -> float:
        """1.0 = acertou pelo caminho mais curto; menos que 1 = acertou dando voltas; 0 = errou."""
        if not success or steps <= 0:
            return 0.0
        return min(1.0, optimal_steps / steps)

    def observe(self, command: str, success: bool, steps: int, optimal_steps: int = 1,
                episode: int | None = None) -> float:
        """Atualiza a nota e o progresso do comando treinado; devolve a recompensa do adestrador."""
        score = self.session_score(success, steps, optimal_steps)
        old = self.nota[command]
        if self.N[command] == 0:
            new = score  # primeira observação: a nota começa no que foi visto
            delta = score
        else:
            new = old + self.alpha * (score - old)
            delta = new - old
        self.nota[command] = new
        self.progresso[command] += self.alpha * (delta - self.progresso[command])
        self.N[command] += 1
        for c in self.recent:
            self.recent[c] *= self.count_discount
        self.recent[command] += 1.0
        self.history.append({"episodio": episode if episode is not None else len(self.history) + 1,
                             "comando": command,
                             # truque nunca treinado fica vazio (o gráfico só o mostra depois que entra)
                             **{f"nota_{c}": (self.nota[c] if self.N[c] else None) for c in self.order}})
        return delta

    def reset(self) -> None:
        self.nota = {cmd: 0.0 for cmd in self.order}
        self.progresso = {cmd: 0.0 for cmd in self.order}
        self.N = {cmd: 0 for cmd in self.order}
        self.recent = {cmd: 0.0 for cmd in self.order}   # contagem que se apaga (bônus de revisão)
        self.unlocked = 1 if self.gradual else len(self.order)
        self.unlock_log: list[tuple[str, int]] = [(c, 0) for c in self.active]
        self.history: list[dict] = []   # nota de todos os truques depois de cada sessão (gráfico da interface)
        self.last: TrainerDecision | None = None
