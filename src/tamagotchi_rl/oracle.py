"""
ORÁCULO por Busca em Largura (BFS) — Aula 04.

O agente de RL NÃO usa este módulo para decidir. Ele serve apenas para
AVALIAR: como o modelo do ambiente é conhecido pelos desenvolvedores,
uma BFS encontra o menor número de ações até o biscoito a partir de cada
(comando, postura). Comparamos esse caminho ótimo com o caminho que o agente
aprendeu sozinho, o que dá uma métrica de "custo do caminho" (sugerida na
orientação) e de distância até a política ótima.

Como na aula: a borda é uma fila FIFO e mantemos o conjunto de visitados.
Todas as ações têm custo 1, então a BFS é ótima (Aula 04, "Otimização de custo?
Sim, se todas as ações tiverem o mesmo custo").
"""

from __future__ import annotations

from collections import deque
from functools import lru_cache

from .environment import ACTIONS, TARGET_ACTION, is_feasible, transition


@lru_cache(maxsize=None)
def optimal_plan(command: str, posture: str) -> tuple[str, ...]:
    """Sequência ótima de ações (menor número de passos) até executar o truque pedido."""
    target = TARGET_ACTION[command]
    if is_feasible(posture, target):
        return (target,)

    # Nó da busca = (postura, caminho até ela)
    frontier = deque([(posture, ())])
    visited = {posture}
    while frontier:
        current, path = frontier.popleft()
        for action in ACTIONS:
            if not is_feasible(current, action):
                continue
            nxt = transition(current, action)
            new_path = path + (action,)
            if is_feasible(nxt, target):          # teste de objetivo na geração (como na aula)
                return new_path + (target,)
            if nxt not in visited:
                visited.add(nxt)
                frontier.append((nxt, new_path))
    raise RuntimeError(f"Sem solução para {command} a partir de {posture}")


def optimal_steps(command: str, posture: str) -> int:
    return len(optimal_plan(command, posture))
