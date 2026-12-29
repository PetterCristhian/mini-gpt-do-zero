# Mini GPT do zero em TypeScript

Micro-Capstone M5D2. Um GPT pequeno, treinável e auditável, escrito à mão em TypeScript/Node: tokenizador, embeddings, atenção, loss, backward, otimizador e geração. Não usa PyTorch, TensorFlow nem biblioteca de álgebra, e não tem nenhuma dependência de execução.

**Resultado:** 139 mil parâmetros, 24 minutos de treino em CPU (i7-13700, com outro treino rodando ao mesmo tempo) e loss de 0,39 no teste, contra 6,24 de um chute e 1,65 de um modelo que só olha o token anterior. O texto sai gramatical e mantém o assunto em 99,6% dos casos, mas **o modelo não aprendeu a repetir nomes de pessoas**: nisso ele acerta tanto quanto o acaso.

```
$ npm run generate -- "O notebook" --seed 2
O notebook da engenharia esquentava demais, e Olívia abriu um chamado. Na terça-feira, Marina
foi até o local e limpou a ventoinha. Depois disso, o notebook voltou a funcionar.
```

## Como rodar

Requer Node 22.18 ou mais novo, que executa TypeScript direto, sem build. O modelo treinado já está no repositório, então a geração funciona logo após o clone:

```bash
npm run generate -- "O notebook do marketing"          # continua o texto
npm run generate                                       # modo interativo
npm run inspect -- "O notebook do marketing"           # mostra tokens, atenção e probabilidades
```

Para refazer tudo do início:

```bash
npm install          # só TypeScript e tipos, para o typecheck
npm run dataset      # recria dataset/ (mesma semente, mesmos arquivos)
npm test             # confere o backward contra o gradiente numérico
npm run train        # treina, avalia no teste e salva models/mini-gpt.json
npm run evaluate     # mede coerência, repetição de nomes e novidade
```

| Comando | Opções |
|---|---|
| `generate` | `--temperature` (0 = sempre o mais provável), `--top-k`, `--tokens`, `--samples`, `--seed`, `--model` |
| `train` | `--steps`, `--batch`, `--lr`, `--context`, `--dim`, `--heads`, `--layers`, `--vocab`, `--limit`, `--align`, `--embedding-std`, `--seed`, `--workers`, `--name`, `--data` |

**Usar outro corpus:** crie uma pasta com `train.txt`, `validation.txt` e `test.txt`, um documento por linha, e rode `npm run train -- --data minha-pasta --name meu-modelo`. Depois, `npm run generate -- "texto" --model models/meu-modelo.json`.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/corpus.ts` | Gerador do corpus |
| `src/tokenizer.ts` | Tokenizador BPE: treino, encode e decode |
| `src/layers.ts` | Densa, LayerNorm, atenção causal e feed-forward, com forward e backward |
| `src/loss.ts` | Entropia cruzada com N classes |
| `src/model.ts` | Montagem do GPT, salvar e carregar |
| `src/train.ts`, `src/worker.ts`, `src/adam.ts` | Loop de treino, gradientes em paralelo e otimizador |
| `src/sampling.ts`, `src/generate.ts` | Decode e CLI de geração |
| `src/inspect.ts`, `src/evaluate.ts` | Visão interna de uma previsão e avaliação dos textos |
| `dataset/`, `models/`, `logs/` | Corpus, pesos treinados e métricas |

## Dataset

São registros internos de uma empresa fictícia (chamados de TI, compras, reuniões e chegada de novos colegas), **gerados por código** a partir de modelos de frase. Nenhum dado é real. Um exemplo:

> A rede sem fio da auditoria caía toda hora, e Vítor abriu um chamado. Na terça-feira, Nelson foi até o local e mudou o canal. Depois disso, a rede sem fio voltou a funcionar.

| Arquivo | Documentos | Uso |
|---|---|---|
| `train.txt` | 6.000 | Treina o tokenizador e os pesos |
| `validation.txt` | 600 | Escolhe o melhor momento do treino |
| `test.txt` | 600 | Só mede o resultado final |

Não há documento repetido entre os arquivos, embora os três saiam dos mesmos modelos de frase.

O corpus é sintético por dois motivos. Um modelo deste tamanho consegue aprender um domínio estreito, mas não o português em geral. E todo documento cita um assunto no começo (`rede sem fio`) e volta a ele no fim, o que permite medir se o modelo mantém o assunto.

## Do texto ao próximo token

```
"O notebook"  → tokens → ids → embedding + posição
              → [atenção → feed-forward] × 2
              → uma nota para cada token do vocabulário → probabilidades → sorteio
              → acrescenta o token ao texto e repete
```

### 1. Token

O modelo só trabalha com números, então o texto é cortado em pedaços de uma lista fixa, o vocabulário. O tokenizador BPE monta essa lista começando pelas letras e juntando, repetidas vezes, o par vizinho mais frequente. Palavras comuns no corpus viram um token só; palavras raras ficam em pedaços. O token `<fim>` separa um documento do outro.

### 2. Embedding

O id de um token é só um número de ordem: o token 200 não é "o dobro" do 100. Por isso cada id aponta para uma linha de uma tabela com 64 números, e essa linha é o embedding. Os números começam aleatórios e o treino os ajusta. Tokens usados em situações parecidas tendem a receber ajustes parecidos.

Uma segunda tabela tem uma linha por posição. As duas linhas são somadas, porque sem isso a atenção não saberia a ordem das palavras.

### 3. Atenção

O embedding de `o` é o mesmo em qualquer frase, mas o que vem depois dele depende do texto. A atenção permite que cada token busque informação nos anteriores. Cada token produz três vetores, com pesos aprendidos:

- **query:** o que estou procurando;
- **key:** o que eu ofereço para quem procura;
- **value:** a informação que entrego se for escolhido.

O cálculo para um token tem três passos:

1. comparar sua query com a key de cada token anterior e com a sua própria (produto escalar: quanto mais alinhadas, maior a nota);
2. passar as notas por um softmax, que as transforma em pesos que somam 100%;
3. somar os values usando esses pesos.

O token nunca olha para a frente, senão o treino permitiria copiar a resposta (**máscara causal**). Há 4 **cabeças** por bloco: quatro buscas independentes, cada uma com 16 dos 64 números.

**Exemplo real**, obtido com `npm run inspect`. O texto é "O notebook do marketing não ligava, e Ana abriu um chamado. Bruno analisou o caso e trocou a fonte. Depois disso, o", e o modelo precisa prever o que vem depois do último `o`:

```
bloco 1, cabeça 1: [ disso] 86.7%  [cou] 5.4%   [ caso] 4.2%  [ analisou] 2.6%
bloco 2, cabeça 3: [o] 61.5%       [o] 37.9%    [b] 0.2%      [e] 0.1%
bloco 2, cabeça 4: [ fo] 91.6%     [nt] 3.3%    [a] 1.4%      [ um] 0.8%

Próximo token:  99.0% [ no]   (início de "notebook")
```

A primeira cabeça localiza o trecho atual ("Depois disso"). A segunda volta quase 40 tokens e olha para os dois `o` de `n-o-t-e-b-o-o-k`, que o tokenizador deixou em pedaços. A terceira olha para "fonte", uma pista do tipo de defeito. Como "trocou a fonte" também aparece com projetor e leitor de crachá, só a volta ao começo do texto resolve a dúvida.

### 4. Feed-forward, soma e normalização

Depois da atenção, uma rede de duas camadas processa cada token isoladamente. O resultado das duas etapas é *somado* ao vetor do token, que assim acumula informação sem perder a que já tinha. A normalização mantém os números em uma faixa estável.

### 5. Decode

O vetor final do último token é comparado com o embedding de cada token do vocabulário, o que dá uma nota (logit) por token. A mesma tabela serve na entrada e na saída, o que economiza 32 mil pesos. O softmax transforma as notas em probabilidades e um token é sorteado:

- **temperatura** baixa concentra o sorteio nos favoritos; alta deixa o texto mais variado e mais sujeito a erro;
- **top-k** descarta tudo que não está entre os k mais prováveis.

O token sorteado entra no texto e o processo recomeça, até sair `<fim>`.

## Treino

**A loss.** Prever o próximo token é uma classificação com N classes, em que N é o tamanho do vocabulário (512). A loss é a entropia cruzada: `L = -log(probabilidade dada ao token correto)`. Se o modelo deu 50% ao token certo, `L = 0,69`; se deu 1%, `L = 4,6`. Um modelo que chuta tem loss `ln(512) = 6,24`, e é daí que o treino parte.

**O gradiente.** Em cada logit, a derivada é `probabilidade prevista - 1` no token certo e `probabilidade prevista` nos outros. O backward leva esse erro até cada peso pela regra da cadeia.

**Um passo:**

1. sorteia 11 janelas de 96 tokens; o alvo é a mesma janela deslocada em um token, então cada janela traz 96 previsões;
2. divide as janelas entre os workers, que calculam loss e gradientes;
3. tira a média dos gradientes e limita seu tamanho;
4. o Adam atualiza os pesos.

`npm test` compara o gradiente de todos os pesos de uma rede pequena com `(L(w+ε) - L(w-ε)) / 2ε`, e a diferença precisa ficar abaixo de 1e-6. Também confere a máscara causal, o valor `ln(N)` da loss e a ida e volta do tokenizador.

## Resultados

O modelo publicado é a execução `longo-96` ([log](logs/longo-96.log)), feita com os valores padrão do `npm run train`: contexto 96, embedding de 64 números, 4 cabeças, 2 blocos, vocabulário de 512, Adam com lr 0,003 e 5.000 passos.

| Passo | Loss treino | Loss validação |
|---|---|---|
| 1 | 6,2719 | 6,2685 |
| 333 | 2,1828 | 0,5867 |
| 666 | 0,4992 | 0,4631 |
| 999 | 0,4466 | 0,4442 |
| 1665 | 0,4204 | 0,4237 |
| 2664 | 0,3981 | 0,4057 |
| 3663 | 0,3853 | 0,3970 |
| 4662 | 0,3797 | 0,3938 |
| 5000 | 0,3653 | 0,3940 |

Foram mantidos os pesos do passo 4662, o de menor loss de validação.

| Modelo | Loss no teste | Perplexidade |
|---|---|---|
| Chute uniforme | 6,24 | 512 |
| Bigrama (só o token anterior) | 1,65 | 5,2 |
| **Mini GPT** | **0,39** | **1,47** |

Perplexidade é `e^loss`: em média, a dúvida do modelo equivale a escolher entre 1,5 opções. O valor é baixo porque o corpus é repetitivo, e não porque o modelo seja bom em português.

### Qualidade do texto

A loss não diz se o texto faz sentido. `npm run evaluate` gera 500 textos sem prompt para medir assunto e novidade, e usa os textos de teste para medir a repetição de nomes:

| Medida | Contexto 8, 1.500 passos | Contexto 64, 1.500 passos | **Publicado:** contexto 96, 5.000 passos |
|---|---|---|---|
| Loss no teste | 0,65 | 0,41 | **0,39** |
| Mantém o assunto do começo ao fim | 22,4% | 92,8% | **99,6%** |
| Acerta um nome que precisa se repetir (acaso: 5%) | 5,3% | 5,8% | **5,4%** |
| Frases que não existem no treino | 40,6% | 28,0% | **26,2%** |

- **O contexto importa.** Com 8 tokens, o modelo escreve frases corretas, mas pede lousas e recebe teclados: o começo já saiu da janela.
- **Treinar mais ajudou no assunto.** Com contexto 64, passar de 1.500 para 5.000 passos levou esse índice de 92,8% para 99,2%.
- **Novidade é recombinação.** Nenhum dos 500 textos existe inteiro no treino, mas 74% das frases existem. As novas são combinações das mesmas peças.

### Por que ele não repete nomes

Se Ana abre o chamado, é Ana quem deve encerrá-lo. O nome é sorteado no corpus, então a única forma de acertar é copiá-lo do começo do texto. O modelo dá em média 5,0% ao nome certo, o mesmo que sortear entre os 20 nomes.

Estas tentativas foram feitas, e em todas a probabilidade média ficou em 5% ([logs](logs/nomes)). As quatro últimas usaram contexto 64 e 2.000 passos, e foram medidas na validação:

| Tentativa | Ideia |
|---|---|
| 5.000 passos em vez de 1.500 | Faltava treino |
| Contexto de 96 em vez de 64 | O nome original ficava fora da janela |
| `--align` | Treinar com janelas que começam no início do documento, como na geração |
| `--align --heads 2` | Cabeças maiores |
| `--layers 3` | Mais capacidade |
| `--embedding-std 0.1` e `0.3` | Os embeddings dos nomes ficam quase iguais (similaridade de 0,97) |

O que a medição mostra: no momento de repetir o nome, cada cabeça dá aos nomes do texto entre 0% e 1,8% da atenção, menos que os 4,1% de uma divisão por igual. As cabeças se especializaram em gramática e assunto, e quase não olham para o que precisariam copiar. A hipótese é que, sem essa atenção, quase não chega gradiente para aprender a cópia. Ela não foi comprovada, e o problema continua em aberto.

### Overfitting

A mesma rede, com contexto 64, treinada com apenas 60 documentos ([log](logs/overfitting.log)):

| Passo | Loss treino | Loss validação |
|---|---|---|
| 120 | 1,74 | 2,24 |
| **200** | **0,65** | **1,85** |
| 400 | 0,16 | 2,08 |
| 600 | 0,10 | 2,17 |

Depois do passo 200, o treino continua melhorando e a validação piora: o modelo passou a decorar. Por isso o treino guarda os pesos de menor loss de validação, e não os últimos. Com os 6.000 documentos isso quase não ocorreu: a validação para de cair no fim, em 0,39, com o treino em 0,37.

Para repetir os experimentos:

```bash
npm run train -- --name contexto-8 --context 8 --batch 128 --steps 1500
npm run train -- --name contexto-64 --context 64 --batch 16 --steps 1500
npm run evaluate -- --name contexto-8
npm run train -- --name overfitting --limit 60 --context 64 --batch 16 --steps 600
```

## Limitações

- **Não repete nomes de pessoas.** É comum surgir uma terceira pessoa que não deveria estar no texto. Veja [o diagnóstico](#por-que-ele-não-repete-nomes).
- **Tamanho.** São 139 mil parâmetros; modelos comerciais têm bilhões. Este não responde perguntas, não segue instruções e não sabe fatos: só continua textos parecidos com os do corpus.
- **Contexto de 96 tokens**, menos de dois documentos. O que passa disso é esquecido.
- **Só conhece o corpus.** "A receita de bolo leva farinha e" continua com "errado, errado. Karen abriu um chamado". Palavras novas são quebradas em pedaços, e caracteres inéditos viram `<unk>`.
- **Corpus sintético e teste do mesmo gerador.** A loss de 0,39 vale para este domínio e não indica desempenho em texto real. Em um corpus natural do mesmo tamanho, espere loss bem maior e texto menos coerente.
- **Temperatura alta quebra o texto.** Com `--temperature 2 --top-k 512`, saem palavras sem sentido.
- **Um prompt cortado no meio de uma palavra** pode gerar tokens que o modelo nunca viu juntos e piorar a continuação.
- **Lento por escolha.** É JavaScript puro em CPU, sem SIMD, e a geração recalcula todo o contexto a cada token.
- **Uma única semente.** Os números podem variar um pouco em outro treino.

Para uso real, o caminho é um framework com GPU e o ajuste de um modelo já treinado. Este projeto serve para entender e auditar cada etapa.
