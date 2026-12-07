# 🐶 Tamagotchi RL: um cachorro virtual que aprende truques por reforço

> *"Programamos o cachorro para aprender a sentar. Não programamos o cachorro para sentar."*

**Disciplina:** Introdução à Inteligência Artificial (IMD3001)
**Professor:** André Fonseca

## Integrantes do grupo

* Gabriel do Nascimento Vieira (20230035434)
* João Victor Martins (20220004701)
* Thiago Benevides (20210063576)
* Paulo Carvalho (20250065870)

## Descrição do projeto

Algoritmos de aprendizado por reforço (RL) costumam parecer abstratos: equações de Bellman e tabelas de
probabilidade raramente são vistas *funcionando*. Este projeto é uma **ferramenta didática** em forma de
Tamagotchi. O usuário dá um comando ao cachorro ("senta", "rola"...), o cachorro tenta uma ação, ganha um
biscoito quando acerta e ajusta o comportamento. No início, as tentativas são caóticas; com o treino, ele
converge para as ações certas. Tudo isso acontece **na frente do usuário**, com a tabela Q visível.

O projeto tem **dois agentes de IA**:

* **🐶 O cachorro (aprendiz)** usa **Q-learning** (α = 0,3 e ε-greedy com 10% de exploração, como no pitch)
  para aprender qual ação cada comando pede. Alguns truques exigem uma **sequência de ações**: para rolar,
  ele precisa estar deitado; para dar a pata, precisa estar sentado.
* **🎓 O Adestrador IA** aprende **qual comando treinar, quando revisar e quando ensinar um truque
  novo**. Ele não vê a tabela Q do cachorro: só observa cada sessão e dá uma nota (1 = acertou pelo
  caminho mais curto; 0 = errou). Prefere o truque em que o cachorro mais está melhorando ou esquecendo,
  com um bônus de revisão para truques que ficaram tempo sem treino. A ideia vem do *Teacher-Student
  Curriculum Learning*, com escolha por UCB1 com desconto.

**Analogia:** o cachorro é o aluno, que aprende a responder; o Adestrador IA é o professor, que olha as
notas e decide qual matéria revisar e quando passar para a próxima. No treino automático, o Adestrador IA
faz tudo sozinho. No modo manual, o adestrador é você, e o Adestrador IA apenas sugere o próximo truque. O projeto também
implementa as outras ideias do pitch:

* **memória que enfraquece:** sem treino, os pesos decaem;
* **progressão por fases:** nome → "senta" → "deita" → "rola" → "dá a pata".

A interface permite comparar **SARSA** e um agente **aleatório** e trocar a política de exploração
(**ε-greedy, UCB1, softmax**). Uma **busca em largura (BFS)** serve de oráculo para medir se o caminho
aprendido é o mais curto possível.

**Tecnologias:** Python 3.10+, NumPy, pandas, Matplotlib, Streamlit (interface) e pytest (testes).

## Guia de instalação e execução

### 1. Instalação das dependências

Requer **Python 3.10 ou superior**.

```bash
git clone https://github.com/gabrielnvdev-create/projetoIIA.git
cd projetoIIA
pip install -r requirements.txt
```

### 2. Como executar

```bash
# Interface de demonstração (abre no navegador, em geral em http://localhost:8501)
streamlit run src/app.py

# Reproduzir todos os experimentos e gráficos (≈ 30 s; gera results/*.csv e assets/*.png)
python src/run_experiments.py

# Testes automatizados (31 testes)
python -m pytest
```

**A tela:** uma página só, com os dois agentes lado a lado. À esquerda, o **🎓 Adestrador IA** (o que ensina):
qual truque escolheu, por quê e a nota que dá a cada truque. À direita, o **🐶 Cachorro** (o que aprende):
o que fez, por quê e o que está na memória dele (tabela Q). Embaixo, os botões, três números (acerto na
prova, truques ensinados, episódios) e um log com o que cada um fez. Configurações, gráficos, tabela Q
completa, métricas e glossário ficam em **Detalhes técnicos**, no fim da página.

**Roteiro sugerido para a demonstração ao vivo:**
1. Com **🎓 Adestrador IA treina** selecionado, clique em **▶️ Treinar** (100 episódios por clique). O adestrador faz
   tudo sozinho: escolhe o truque, dá o biscoito e libera truques novos. Acompanhe os dois cartões e o log.
2. Clique em **⏳ Passar um tempo** (simula 150 episódios sem treino): o acerto na prova cai. Treine de
   novo e veja o adestrador dar o motivo "a nota está caindo" e revisar até o cachorro voltar a 100%.
3. Troque para **🙋 Você treina**: escolha um comando, veja o cachorro tentar e decida se ele ganha o
   biscoito. O cartão do cachorro mostra o valor da tabela Q subindo a cada biscoito.
4. Em **Detalhes técnicos**: a tabela Q colorida, o caminho aprendido comparado com o da BFS, os gráficos e,
   em Configurações, a troca do algoritmo, de α, γ, ε ou do adestrador (IA, regra fixa ou sorteio).

## Estrutura de arquivos

```
tamagotchi-rl/
├── src/
│   ├── app.py                  # interface Streamlit (só apresentação, sem lógica de IA)
│   ├── run_experiments.py      # experimentos E1–E7 (validação e teste)
│   └── tamagotchi_rl/          # pacote com a lógica, separado por responsabilidade
│       ├── environment.py      # AMBIENTE: comandos, posturas, transições, recompensa
│       ├── agents.py           # AGENTE 1, o cachorro: Q-learning, SARSA, aleatório; memória que enfraquece
│       ├── adestrador.py       # AGENTE 2, o adestrador: escolhe o comando e libera truques novos
│       ├── exploration.py      # políticas de exploração: ε-greedy, UCB1, softmax
│       ├── trainer.py          # laço de interação dos agentes com o ambiente (automático e manual)
│       ├── curriculum.py       # regra fixa das fases (usada só no modo de comparação)
│       ├── oracle.py           # BFS: caminho ótimo, usado só para avaliar
│       ├── metrics.py          # métricas de desempenho e avaliação de teste
│       ├── render.py           # pixel art do cachorro (SVG)
│       ├── factory.py          # monta ambiente + agente + treinador a partir da Config
│       └── config.py           # parâmetros padrão, com a origem de cada um (pitch × suposição)
├── tests/test_core.py          # testes automatizados
├── docs/modelagem.md           # PEAS, arquitetura, decisões, experimentos, limitações
├── results/                    # CSVs gerados pelos experimentos
├── assets/                     # gráficos dos resultados
└── requirements.txt
```

**Sobre `data/`:** o projeto **não usa um dataset externo**. Em aprendizado por reforço, os dados (as
experiências estado → ação → recompensa) são gerados pela própria interação do agente com o ambiente.
Os resultados dessas interações ficam em `results/`.

## Resultados e demonstração

Protocolo: os parâmetros foram analisados em **10 sementes de validação**; os resultados finais são
reportados em **30 sementes de teste diferentes**. O "teste" mede a política sem exploração e sem
aprendizado nos **15 pares (comando, postura)**, 5 vezes cada. Detalhes em [`docs/modelagem.md`](docs/modelagem.md).

E1 a E6 estudam o **cachorro**, com o adestrador de regra fixa (fases), para isolar o efeito do algoritmo dele:

| Métrica (400 episódios, 30 sementes de teste) | Q-learning | SARSA | Aleatório |
|---|---|---|---|
| Episódios até 100% no teste (mediana [P25–P75]) | 130 [120–130] | 130 [120–130] | nunca |
| Acerto final no teste | 98,2% | 97,9% | 52,0% (sorte) |
| Caminhos ótimos (iguais aos da BFS) | 84,3% | 84,7% | 21,3% |
| Passos médios até o biscoito (ótimo = 1,27) | 1,44 | 1,43 | 2,64 |
| Tempo de treino (400 episódios) | ≈ 10–15 ms | ≈ 13–16 ms | ≈ 8–10 ms |

![Curvas de aprendizado](assets/e1_curvas_algoritmos.png)

O E7 compara **quem escolhe o comando** (600 episódios, fases e esquecimento ligados, 30 sementes de teste):

| Adestrador | Episódios até 100% (mediana) | Último truque liberado (mediana) | Avaliações em 100% entre os episódios 200 e 600 | Sementes em que algum truque foi esquecido |
|---|---|---|---|---|
| **Adestrador IA** | **85** | **53,5** | **100%** | **0 de 30** |
| Regra fixa (fases) | 130 | 110 | 39,8% | 30 de 30 |
| Comando aleatório | 260 | 198,5 | 87,6% | 27 de 30 |
| *Ablação: Adestrador IA sem revisão* | 80 | 50,5 | 99,8% | 2 de 30 |

A ablação usa o mesmo adestrador sem a "contagem que se apaga" (UCB1 clássico). Na média ela parece igual,
mas em 2 das 30 sementes de teste (e em 3 das 10 de validação) o cachorro esqueceu algum truque, porque o
adestrador parou de revisar o que já estava dominado. Com a revisão: nenhuma de 40.

![Adestrador IA × regra fixa × aleatório](assets/e7_adestrador.png)

**Principais achados**
* **O Adestrador IA ensina mais rápido e combate o esquecimento:** com a regra fixa, algum truque antigo
  vive sendo esquecido (só 40% das avaliações ficam em 100%); com o Adestrador IA, nunca, em nenhuma das
  30 sementes de teste (E7). Ele também libera o último truque bem antes (episódio 53,5 × 110).
* **"Convergência em poucas rodadas" (pitch):** cada truque novo foi dominado em cerca de 20 a 30
  episódios (medianas de liberação das fases: 20, 49, 81 e 110). Os 5 truques ficaram corretos em todos
  os 15 casos de teste por volta do episódio 130.
* **O γ importa por causa das sequências:** com γ = 0, nenhuma semente chegou a 100% (E2).
* **Caminhos mais longos que o ótimo:** o agente às vezes "fixa" o primeiro caminho que deu biscoito.
  A **inicialização otimista** (Q₀ = 1) elevou os caminhos ótimos de 86% para 95% (E6).
* **Memória que enfraquece:** só multiplicar os pesos não muda o comportamento. O efeito aparece com o
  limiar de lembrança, mas de forma abrupta, não gradual (E3). O Adestrador IA é quem melhor lida com
  isso, porque volta ao truque que está piorando (E7).
* **Fases:** o currículo deixa o aprendizado total mais lento (130 × 80 episódios). O ganho é didático,
  não de eficiência (E5).

Os demais gráficos estão em `assets/`: `e2_sensibilidade.png`, `e3_memoria.png`, `e4_exploracao.png`,
`e5_curriculo.png`, `e6_otimista.png` e `e7_adestrador.png`.

## Referências

1. RUSSELL, S.; NORVIG, P. *Artificial Intelligence: A Modern Approach*. 4. ed. Pearson, 2021. Caps. 2
   (agentes), 3 (busca) e 22 (aprendizado por reforço). <https://aima.cs.berkeley.edu/>
2. UNIVERSITY OF CALIFORNIA, Berkeley. *CS188: Introduction to Artificial Intelligence*.
   <https://inst.eecs.berkeley.edu/~cs188/>
3. WATKINS, C. J. C. H.; DAYAN, P. Q-learning. *Machine Learning*, v. 8, p. 279–292, 1992.
   <https://doi.org/10.1007/BF00992698>
4. SUTTON, R. S.; BARTO, A. G. *Reinforcement Learning: An Introduction*. 2. ed. MIT Press, 2018.
   <http://incompleteideas.net/book/the-book-2nd.html>. Cap. 2 (ε-greedy, UCB, valores iniciais
   otimistas) e cap. 6 (Q-learning e SARSA).
5. AUER, P.; CESA-BIANCHI, N.; FISCHER, P. Finite-time Analysis of the Multiarmed Bandit Problem.
   *Machine Learning*, v. 47, p. 235–256, 2002. <https://doi.org/10.1023/A:1013689704352> (UCB1)
6. Material das aulas da disciplina IMD3001 (Aulas 01, 02 e 04 a 13) e "Orientação dos Projetos".
7. MATIISEN, T.; OLIVER, A.; COHEN, T.; SCHULMAN, J. Teacher–Student Curriculum Learning. *IEEE
   Transactions on Neural Networks and Learning Systems*, 2020. <https://doi.org/10.1109/TNNLS.2019.2934906>
   (base do Adestrador IA)
8. GARIVIER, A.; MOULINES, E. On Upper-Confidence Bound Policies for Switching Bandit Problems. In:
   *Algorithmic Learning Theory (ALT 2011)*. LNCS 6925, p. 174–188. Springer, 2011.
   <https://doi.org/10.1007/978-3-642-24412-4_16> (UCB com desconto: o bônus de revisão do adestrador)
9. Documentação do Streamlit: <https://docs.streamlit.io/>
