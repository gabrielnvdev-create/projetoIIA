# Modelagem, arquitetura e avaliação do Tamagotchi RL

Este documento sustenta a apresentação final. Ele cobre o problema, o PEAS, a arquitetura do agente, as
decisões de modelagem (separando o que veio do pitch do que é suposição nossa), os experimentos, as
limitações e as melhorias.

---

## 1. Problema e objetivos

**Problema (pitch):** ensinar IA ainda parece abstrato. Algoritmos de aprendizado por reforço são difíceis
de visualizar, e a maioria das pessoas nunca viu uma máquina aprender diante dos próprios olhos.

**Objetivo geral:** construir uma ferramenta didática interativa em que um agente aprende por tentativa,
erro e recompensa, com o aprendizado visível em tempo real.

**Objetivos específicos**
1. Implementar dois agentes em Python, separados do ambiente e da interface: o cachorro (Q-learning
   tabular), que aprende os truques, e o Adestrador IA, que aprende qual truque treinar.
2. Tornar a "mente" do agente inspecionável: tabela Q, motivo de cada escolha (explorar × aproveitar) e
   atualização numérica da equação.
3. Permitir alterar parâmetros (α, γ, ε, recompensa, esquecimento) e algoritmos (Q-learning, SARSA,
   aleatório; ε-greedy, UCB1, softmax).
4. Medir o desempenho com protocolo de validação e teste e verificar as afirmações do pitch.

## 2. Modelagem PEAS

| | Descrição |
|---|---|
| **P** – Medida de desempenho | Biscoitos recebidos; acertar o truque pedido com o menor número de ações. Na avaliação: taxa de acerto no teste, fração de caminhos ótimos e passos até o biscoito. |
| **E** – Ambiente | Mundo do cachorro: 5 comandos (nome, senta, deita, rola, pata) × 3 posturas (em pé, sentado, deitado). Regras físicas: rolar só deitado; dar a pata só sentado. Quem decide o biscoito é o adestrador: o humano no modo manual, o Adestrador IA no automático. |
| **A** – Atuadores | Ficar parado, sentar, deitar, rolar, dar a pata (as ações citadas no pitch). |
| **S** – Sensores | O comando ouvido, a própria postura e o sinal de recompensa (biscoito ou não). |

### PEAS do segundo agente: o Adestrador IA

| | Descrição |
|---|---|
| **P** – Medida de desempenho | O cachorro dominar e manter todos os truques liberados: acerto no teste, episódios até 100% e retenção ao longo do tempo. |
| **E** – Ambiente | O cachorro (outro agente, que muda enquanto aprende e esquece) e a lista de truques a ensinar, em ordem. |
| **A** – Atuadores | Escolher o comando de cada sessão; dar ou negar o biscoito conforme o comando; decidir quando ensinar um truque novo. |
| **S** – Sensores | O resultado de cada sessão: ganhou o biscoito? em quantas tentativas? Ele não vê a tabela Q do cachorro. |

### Propriedades do ambiente de tarefa (Aula 02)

| Propriedade | Classificação | Justificativa |
|---|---|---|
| Observável | Completamente | O agente percebe o comando e a própria postura, que formam o estado completo. |
| Agentes | Multiagente cooperativo | Dois agentes aprendem ao mesmo tempo e colaboram (Aula 02: interação cooperativa): o cachorro aprende os truques, o Adestrador IA aprende a ensiná-los. No modo manual, o humano faz o papel de adestrador. |
| Determinístico/Estocástico | Determinístico (padrão) / estocástico (opcional) | Com "chance de distração" > 0, a ação executada pode não ser a escolhida. No modo manual, a recompensa depende de uma pessoa e pode ser inconsistente. |
| Episódico/Sequencial | Sequencial dentro do episódio | Rolar e dar a pata exigem duas ações em sequência. Episódios diferentes interagem apenas pela memória (esquecimento) e pelas fases. |
| Estático/Dinâmico | Estático | Nada muda enquanto o agente decide. |
| Discreto/Contínuo | Discreto | 15 estados e 5 ações. |
| Conhecido/Desconhecido | **Desconhecido para o agente** | O agente não conhece as regras nem a ação pedida por cada comando: precisa aprender. Esse é o motivo de usar RL e não busca. |

### Formulação como processo de decisão de Markov

* **Estados:** s = (comando, postura), 15 estados. Cumpre a hipótese de Markov (Aula 13): conhecido o
  estado atual, o histórico não acrescenta informação para decidir.
* **Ações:** as 5 ações acima. Uma ação impossível (ex.: rolar em pé) não muda a postura.
* **Transição:** determinística (tabela em `environment.py`), com ruído opcional de distração.
* **Recompensa:** +1 quando a ação pedida é executada (o episódio termina); 0 nas demais (o pitch indica
  "0.0 (Neutro)" para erros). Penalidade opcional configurável.
* **Fim do episódio:** biscoito (terminal) ou 5 tentativas sem sucesso (truncamento: o agente continua
  usando o valor de s′, porque não houve fim "de verdade").

## 3. Arquitetura do agente

### 3.1 Tipo de agente

É um **agente que aprende** (Aula 02). Nos termos dos componentes de agente com aprendizado do livro de
referência da disciplina (Russell & Norvig, cap. 2):

| Componente | No projeto |
|---|---|
| Elemento de desempenho | Política derivada da tabela Q: escolhe a ação de maior Q(s, a) |
| Crítico | O biscoito: sinal de recompensa vindo do treinador |
| Elemento de aprendizado | Regra de atualização do Q-learning (ou SARSA) |
| Gerador de problemas | A exploração: ε-greedy, UCB1 ou softmax |

**Q-learning** (Watkins & Dayan, 1992), a regra do pitch:

$$Q(s,a) \leftarrow Q(s,a) + \alpha\,[\,r + \gamma \max_{a'} Q(s',a') - Q(s,a)\,]$$

A tabela Q é uma forma de **utilidade esperada** (Aulas 11–12, princípio MEU): o agente escolhe a ação
cujo valor estimado (biscoitos futuros, descontados por γ) é máximo.

### 3.2 Arquitetura de software (separação exigida na orientação)

```mermaid
flowchart LR
    UI["app.py<br/>Interface Streamlit"] --> F[factory.py]
    F --> T[trainer.py<br/>laço percepção→ação→recompensa]
    T --> E[environment.py<br/>AMBIENTE]
    T --> A[agents.py<br/>AGENTE 1: cachorro Q-learning / SARSA / aleatório]
    A --> X[exploration.py<br/>ε-greedy / UCB1 / softmax]
    T --> D[adestrador.py<br/>AGENTE 2: escolhe o comando e libera truques]
    T --> C[curriculum.py<br/>regra fixa: só para comparação]
    M[metrics.py] --> O[oracle.py<br/>BFS: caminho ótimo]
    UI --> M
    UI --> R[render.py<br/>pixel art]
```

* O **agente não importa o ambiente**: só recebe índices de estado e recompensas.
* O **ambiente não sabe nada de aprendizado**.
* A **interface não contém lógica de IA**: só chama o pacote.
* O **oráculo BFS nunca é usado para decidir**: serve apenas para avaliar.
* O **adestrador não lê a tabela Q do cachorro**: os dois agentes só se comunicam pelo ambiente
  (o comando dado e o resultado da sessão).

### 3.3 O Adestrador IA (segundo agente)

Analogia: o cachorro é o aluno, que aprende a responder; o adestrador é o professor, que olha as notas e
decide qual matéria revisar e quando passar para a próxima.

O cachorro aprende *qual ação* fazer; o adestrador aprende *qual comando treinar*. Escolher entre 5
comandos sem saber de antemão qual rende mais é um **problema de bandido multibraço**, o mesmo dilema
explorar × aproveitar da seleção do MCTS (Aula 09). A recompensa do adestrador não é o biscoito, e sim o
**progresso de aprendizado** do cachorro, como no Teacher-Student Curriculum Learning (Matiisen et al., 2020).

Para cada comando c, o adestrador mantém:
* **nota[c]:** média móvel (taxa 0,3) do desempenho observado em cada sessão:
  passos mínimos ÷ passos usados se ganhou o biscoito, 0 se não ganhou. Ex.: "rola" começando em pé
  exige 2 ações; acertar em 2 vale 1,0, em 4 vale 0,5. O adestrador conhece o número mínimo de passos de
  cada truque (como um adestrador humano sabe que rolar começa deitado), mas não o que o cachorro sabe;
* **progresso[c]:** média móvel da variação da nota (positivo = melhorando; negativo = esquecendo);
* **recentes[c]:** contagem de sessões "que se apaga": a cada sessão, todas são multiplicadas por 0,97.

**Qual truque treinar** (UCB com desconto): valor(c) = |progresso[c]| + c·√(ln Σrecentes / recentes[c]),
com c = 0,3. O valor absoluto faz o adestrador voltar tanto a um truque em aprendizado quanto a um que está
sendo esquecido. O segundo termo é o **bônus de revisão**: como a contagem se apaga, um truque que ficou
muito tempo sem treino volta a parecer "pouco treinado" e é revisado antes de ser esquecido. Essa é a ideia
do *discounted UCB* (Garivier & Moulines, 2011), feito para bandidos cujas recompensas mudam com o tempo,
como a memória do cachorro. A opção ε-greedy também existe.

**Quando ensinar um truque novo** (progressão por fases do pitch): o adestrador libera o próximo truque
quando a nota do mais novo chega a 0,8, depois de pelo menos 5 sessões dele. Quem decide é o próprio
adestrador, a partir do que observou. A regra fixa (`curriculum.py`: 80% de acerto em 20 tentativas)
fica só como modo de comparação.

**Duas correções feitas na revisão final** (e por quê):
1. *Nota justa.* A primeira versão usava 1/tentativas. Um cachorro perfeito tirava 1,0 em "rola" se
   começasse deitado e 0,5 se começasse em pé: o adestrador confundia o sorteio da postura com
   "progresso". Normalizar pelos passos mínimos tirou esse ruído.
2. *Revisão.* Com a nota justa, um truque dominado tem progresso ≈ 0 e quase nunca era revisado
   (UCB1 clássico). Nas 10 sementes de validação, o cachorro esqueceu algum truque em 3 delas.
   A contagem que se apaga resolveu: 0 de 10. Valores de 0,95 a 0,99 deram o mesmo resultado
   (0,97 foi o mais rápido para ensinar), então a escolha não é frágil.

## 4. Conexão com o conteúdo da disciplina

| Aula | Conteúdo | Uso concreto no projeto |
|---|---|---|
| 02 | Racionalidade, PEAS, propriedades do ambiente, tipos de agente | Modelagem PEAS e tabela de propriedades acima; agente que aprende. A aula alerta que o desempenho deve refletir o resultado desejado (o aspirador que suja para aspirar de novo); por isso a recompensa só premia a ação pedida. |
| 04 | Formulação de problema de busca, BFS (fila FIFO, visitados), custo do caminho | `oracle.py`: a BFS calcula o caminho mínimo até o biscoito, que é a métrica "custo do caminho" da orientação. |
| 05 | Heurística e A* | Não usados (não há heurística no problema). Citados como contraste: a busca exige conhecer o modelo; o RL não. |
| 06–07 | Busca local; exploração × convergência; busca online em ambientes desconhecidos | Mesma tensão do ε-greedy: explorar para não ficar preso (como o reinício aleatório) × convergir. O agente age e aprende ao mesmo tempo, como na busca online. |
| 09 | MCTS, exploration × exploitation, UCB1 | `adestrador.py`: o Adestrador IA usa UCB1 para escolher o comando. `exploration.py`: UCB1 também como política alternativa do cachorro, comparada no E4. |
| 10 | Agentes baseados em conhecimento, lógica proposicional | Contraste: um agente lógico precisaria das regras ("rolar ⇒ deitado") escritas numa base de conhecimento; aqui elas são aprendidas. |
| 11–12 | Incerteza, utilidade esperada (MEU), regra MAP | A tabela Q estima a utilidade esperada de cada ação; a política gulosa é o "argmax" da utilidade. |
| 13 | Hipótese de Markov, tabela de transição | O estado (comando, postura) é markoviano; `environment.py` é a tabela de transição do mundo. |

> **Lacuna declarada:** aprendizado por reforço, Q-learning e equação de Bellman **não aparecem nos slides
> recebidos** (Aulas 01, 02 e 04–13). O tema consta na ementa (item 6, "Aprendizado de máquina ou por
> reforço") e no cronograma da Aula 01 (Aulas 30–31, cap. 22). A base teórica de RL vem, portanto, do
> livro de referência da disciplina e das fontes listadas no README.

## 5. Decisões de modelagem: pitch × suposições

| Item | Origem | Valor ou decisão | Justificativa |
|---|---|---|---|
| Algoritmo | Pitch | Q-learning tabular | "Por trás da brincadeira está o Q-learning" |
| α | Pitch | 0,3 | "Taxa de aprendizado α = 0.3" |
| ε | Pitch | 0,1, fixo | "Exploração 10% // aproveitamento 90%" |
| Ações | Pitch | rolar, deitar, dar a pata, ficar parado, sentar | Slides 4 e 5 do pitch |
| Recompensa | Pitch | +1 acerto; 0 erro | "+1.0 (Biscoito)"; erros "0.0 (Neutro)" |
| γ | **Suposição** | 0,9 | O pitch usa γ na fórmula sem dar o valor. O E2 mostra que valores de 0,5 a 0,99 funcionam. |
| Estado = (comando, postura) | **Suposição** | 15 estados | No pitch o estado é só o comando ("senta"). Com um passo por episódio, o termo γ·max Q não teria efeito. A postura cria os "comandos em cadeia" e o "caminho até a recompensa" que o pitch descreve. |
| Ação pedida por "nome" | **Suposição** | ficar parado (atenção) | O pitch cita "reconhecer o nome" sem dizer a ação. |
| Esquecimento | **Suposição** | ×(1 − 0,02) por episódio nos comandos não treinados + limiar de lembrança 0,05 | O pitch diz "os pesos decaem" sem fórmula. Multiplicar não altera a ação de maior valor, por isso há o limiar (ver E3). |
| Fases | Pitch (ideia) / suposição (regra) | Libera o próximo truque com ≥ 80% de acerto em 20 tentativas; 30% de revisão | O pitch diz "progressão por fases" e cita a ordem nome → senta → rola → novos truques. |
| Máx. de tentativas | **Suposição** | 5 por comando | Mantém os episódios curtos para a demonstração. |
| Q₀ | **Suposição** | 0 (padrão); 1 opcional | 0 reproduz o "caos inicial" do pitch; 1 é a melhoria avaliada no E6. |
| Segundo agente (adestrador) | **Decisão do grupo, após o pitch** | Adestrador IA por progresso de aprendizado, com UCB com desconto (c = 0,3; desconto 0,97); médias móveis com taxa 0,3; libera truque novo com nota ≥ 0,8 após 5 sessões | O grupo pediu que o adestrador também fosse um agente de IA. O cachorro continua o aprendiz, como no pitch. O desconto foi escolhido nas sementes de validação; os demais valores são suposição. |

## 6. Experimentos: métricas, teste e validação

### 6.1 Protocolo

* **Validação:** sementes 0–9, usadas só para a sensibilidade de α, ε e γ (E2).
* **Teste:** sementes 100–129, usadas para todos os resultados reportados. O teste é independente da
  escolha de parâmetros.
* **Avaliação de teste:** política gulosa, sem exploração e sem atualizar a tabela, nos 15 pares
  (comando, postura), 5 repetições cada, a cada 10 episódios de treino.
* **Métricas:**
  * taxa de acerto;
  * caminhos ótimos: o caminho do agente tem o mesmo tamanho do caminho da BFS;
  * passos médios até o biscoito (o ótimo médio é 19/15 = 1,27);
  * episódios até 100% no teste;
  * tempo de treino.
* **Reprodutível:** `python src/run_experiments.py` gera `results/*.csv` e `assets/*.png`.

### 6.2 Resultados

**E1: algoritmos** (configuração padrão: currículo e esquecimento ligados)

| | Q-learning | SARSA | Aleatório |
|---|---|---|---|
| Episódios até 100% (mediana [P25–P75]) | 130 [120–130] | 130 [120–130] | nunca (0/30) |
| Acerto final | 98,2% ± 2,1 | 97,9% ± 2,3 | 52,0% |
| Caminhos ótimos | 84,3% | 84,7% | 21,3% |
| Passos médios (ótimo 1,27) | 1,44 | 1,43 | 2,64 |
| Tempo de treino (400 ep.) | ≈ 10–15 ms | ≈ 13–16 ms | ≈ 8–10 ms |

* Os 52% do agente aleatório e o patamar inicial de ≈ 64% das curvas vêm de **acertos por sorte**: com
  5 tentativas, um truque de um passo sai por acaso com frequência. Por isso a taxa de acerto sozinha
  engana, e reportamos também os caminhos ótimos.
* A leve queda depois do episódio 250 é a **memória que enfraquece** agindo durante o treino: truques
  antigos, revisados raramente, cruzam o limiar de lembrança.
* Q-learning e SARSA empatam: no ambiente determinístico, a diferença entre aprender sobre a política
  gulosa (Q-learning) e sobre a política executada (SARSA) praticamente não aparece.

**Verificação da afirmação do pitch "tempo de convergência: poucas rodadas":** cada truque novo foi
dominado em cerca de 20 a 30 episódios. As medianas de liberação das fases foram os episódios 20, 49, 81
e 110 (o mínimo é 20, por causa da janela de medida). Os 5 truques ficaram corretos nos 15 casos por volta
do episódio 130. A afirmação se sustenta **por truque**. A tela "CONVERGIDO [100%]" do pitch, porém, não
se mantém indefinidamente com o esquecimento ligado.

**E2: sensibilidade** (sementes de validação; acerto final e episódios até 100%)
* **γ = 0:** nenhuma das 10 sementes chegou a 100% (acerto final de 85,7%). Sem valorizar o futuro, os
  passos intermediários (deitar antes de rolar) valem zero e não são aprendidos. Isso **confirma a
  decisão de incluir a postura no estado.**
* **α = 0,05:** 9 de 10 sementes não chegaram a 100% em 400 episódios (aprende devagar demais). De 0,3 a
  0,9 o desempenho é parecido; o α = 0,3 do pitch está numa faixa boa.
* **ε:** de 0 a 0,5, o acerto final varia pouco (96–98%). O ε = 0,5 gerou mais caminhos ótimos (88,5%)
  porque explora mais.

**E3: memória que enfraquece**
* Sem limiar, decair os pesos **não muda nada** no comportamento: multiplicar todos os valores de um
  estado pelo mesmo fator mantém a mesma ação como a maior.
* Com o limiar de 0,05, o acerto se mantém em 100% até cerca de 125 episódios sem treino e então cai de
  uma vez para 52% (nível de sorte).
* Re-treinar após 200 episódios parado levou mediana de 60 episódios, contra 75 aprendendo do zero:
  economia modesta.

**E4: exploração.** ε-greedy e softmax empatam (98% de acerto, 84–86% de caminhos ótimos). O **UCB1 foi
pior** (91% de acerto, 64% de caminhos ótimos e mais variável): o bônus de exploração continua puxando o
agente para ações ruins num problema tão pequeno.

**E5: fases.** Com currículo, o aprendizado total é **mais lento** (130 × 80 episódios até 100%), porque
os truques entram um por vez. O ganho das fases é didático (o público vê um truque de cada vez), não de
eficiência.

**E6: melhoria proposta (inicialização otimista).** Com Q₀ = 1, toda ação "parece boa" até ser testada.
Os caminhos ótimos subiram de **86,4% para 94,7%** e os episódios até 100% caíram de 80 para 60 (sem
currículo). Isso está de acordo com Watkins & Dayan (1992): a convergência do Q-learning exige que todas
as ações sejam testadas repetidamente em todos os estados, e com ε = 0,1 algumas quase não são.

**E7: o segundo agente.** Quem escolhe o comando: o Adestrador IA, a regra fixa das fases ou o acaso
(600 episódios, fases e esquecimento ligados, 30 sementes de teste). Os experimentos E1 a E6 usam a regra
fixa, para isolar o efeito do algoritmo do cachorro.

| Adestrador | Episódios até 100% (mediana) | Último truque liberado (mediana) | Avaliações em 100% (episódios 200–600) | Sementes em que algum truque foi esquecido |
|---|---|---|---|---|
| **Adestrador IA** | **85** | **53,5** | **100%** | **0 de 30** |
| Regra fixa (fases) | 130 | 110 | 39,8% | 30 de 30 |
| Comando aleatório | 260 | 198,5 | 87,6% | 27 de 30 |
| *Ablação: Adestrador IA sem revisão (UCB1 clássico)* | 80 | 50,5 | 99,8% | 2 de 30 |

* O Adestrador IA libera os truques mais cedo porque insiste no truque novo enquanto o cachorro progride
  nele, e libera o próximo assim que a nota passa de 0,8 (a regra fixa espera 20 tentativas).
* Ele elimina o esquecimento nas 30 sementes de teste: revisa os truques que ficaram tempo sem treino
  (bônus de revisão) e volta aos que pioram (progresso negativo). A regra fixa revisa às cegas (30% das
  vezes, sorteando o truque antigo) e vive deixando algum truque cair abaixo do limiar de lembrança.
* A ablação mostra o papel da revisão: sem ela, a média quase não muda, mas em 2 das 30 sementes de teste
  o cachorro esqueceu um truque (pior caso: só 95% das avaliações em 100%).
* O acaso retém bem os truques (revisa todos por igual), mas é o mais lento para ensinar truques novos.

## 7. Limitações e dificuldades

### Dificuldades no processo de construção
> O grupo deve completar esta seção com as dificuldades que viveu no processo.

Dificuldades técnicas encontradas na implementação:

1. **γ "morto" na formulação original:** com o estado sendo só o comando, cada episódio teria um passo e
   o γ da fórmula do pitch não faria diferença. Foi preciso redesenhar o estado.
2. **"Memória que enfraquece" sem efeito:** o decaimento multiplicativo não muda a ação escolhida. Foi
   preciso criar o limiar de lembrança, e o esquecimento resultante é abrupto (E3).
3. **Taxa de acerto enganosa:** acertos por sorte inflam a métrica (o agente aleatório tem 52%). Isso
   exigiu métricas mais rigorosas (caminhos ótimos via BFS).
4. **Fixação do primeiro caminho:** o agente às vezes prefere uma sequência mais longa que deu biscoito
   antes (ex.: "deitar → ficar parado" para o comando "nome"). Esse é um efeito real do Q-learning com
   pouca exploração.

### Limitações da arquitetura escolhida
* **O adestrador não molda a recompensa:** a regra do biscoito é fixa (premia a ação pedida), e ele não
  escolhe a postura inicial. Só o desconto da contagem foi ajustado em sementes de validação; c = 0,3, a
  taxa 0,3, o limiar 0,8 e as 5 sessões mínimas são suposições.
* **O adestrador conhece o número mínimo de passos de cada truque** (para dar a nota justa). É
  conhecimento do ambiente, não do cachorro, mas é uma informação a mais que um adestrador ingênuo
  não teria.
* **Q-learning tabular não generaliza:** cada (comando, postura) é aprendido separadamente. Com muitos
  comandos ou estados contínuos, a tabela explode. Seriam necessários aproximadores (ex.: redes neurais,
  DQN).
* **Mundo pequeno e simbólico:** 15 estados e regras simples. O cachorro não interpreta voz nem imagem:
  o comando é um rótulo escolhido num menu.
* **Recompensa humana inconsistente no modo manual:** se o usuário premiar a ação errada, o agente
  aprende o "truque errado". Isso é fiel ao RL, mas confunde quem não sabe o que está acontecendo.
* **Esquecimento é um modelo nosso** (decaimento + limiar), não um fenômeno do Q-learning, e produz
  queda abrupta.
* **Interface Streamlit:** o modelo de reexecução do script a cada clique limita a animação "em tempo
  real" a quadros com pausa. Não é uma animação contínua como num jogo.

## 8. Sugestões de melhoria
1. **Inicialização otimista** como padrão (já implementada como opção; E6 mostra o ganho).
2. **Esquecimento gradual:** decair em direção a valores aleatórios ou usar softmax com temperatura
   ligada à "confiança", para que o esquecimento seja progressivo.
3. **Comandos por voz ou texto livre** (ex.: reconhecimento de fala), aproximando o projeto do
   Tamagotchi real.
4. **Mais truques e posturas**, com aproximação de função para mostrar os limites da tabela.
5. **Modo comparação lado a lado:** dois cachorros (ex.: Q-learning × SARSA ou ε alto × baixo) treinando
   ao mesmo tempo na tela.
6. **Adestrador mais completo:** escolher também a postura inicial (para treinar as sequências mais
   difíceis) e ajustar os demais parâmetros em sementes de validação.
7. **Recompensa moldada** (ex.: meio biscoito por passos intermediários), para discutir *reward shaping*
   e os riscos de recompensas mal definidas (Aula 02).
