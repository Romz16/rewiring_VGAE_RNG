# Rewiring VGAE + RNG

Método de reconstrução e refinamento de grafos para classificação de nós. O projeto combina representações aprendidas por um **Variational Graph Autoencoder (VGAE)**, a construção de um **Relative Neighborhood Graph (RNG)** e o refinamento das conexões por similaridade entre os nós.

O objetivo é avaliar como essa estrutura de conectividade influencia o desempenho de GCN, GraphSAGE e GAT em diferentes datasets.

## Metodologia

```text
Grafo original + atributos dos nós
                ↓
               VGAE
                ↓
         Embeddings completos Z
                ↓
      Relative Neighborhood Graph
                ↓
 Refinamento por cosseno no mesmo Z
                ↓
   Seleção do grafo por validação
                ↓
       GCN / GraphSAGE / GAT
                ↓
         Avaliação no teste
```

### Representação dos nós

O VGAE aprende um vetor para cada nó a partir dos atributos e das conexões do grafo original. A matriz resultante, **Z**, é compartilhada pela construção geométrica e pelo refinamento das arestas. O benchmark utiliza uma representação fixa por dataset, compartilhada entre as seeds de avaliação.

### Construção do RNG

O RNG conecta dois nós quando não existe um terceiro nó mais próximo de ambos do que eles estão entre si. As distâncias utilizam todas as coordenadas dos embeddings.

A conexão entre `u` e `v` existe se não houver um nó `w` que satisfaça simultaneamente:

```text
distância(u, w) < distância(u, v)
distância(v, w) < distância(u, v)
```

A implementação calcula o RNG exato com distância euclidiana ao quadrado e desigualdades estritas.

### Refinamento das conexões

O refinamento usa a similaridade cosseno entre os embeddings para ordenar as conexões existentes e as candidatas. Remove conexões de menor similaridade e adiciona candidatas de maior similaridade, preservando a quantidade de arestas do RNG.

As taxas nominais avaliadas são **0%, 10%, 25%, 40% e 55%**. A taxa zero corresponde ao RNG puro. Uma conexão removida pode ser reinserida durante a seleção das candidatas; por isso, o código registra também as mudanças efetivas.

### Seleção e classificação

Cada grafo candidato é avaliado com a GNN. A validação interna escolhe o checkpoint do modelo, e a validação de topologia escolhe o grafo pelo macro-F1. A decisão é salva antes do cálculo das métricas de teste.

| Cenário | Grafos disponíveis para seleção |
|---|---|
| `with_fallback` | Grafo original, RNG puro e RNG refinado |
| `forced_positive` | RNG refinado com taxa nominal maior que zero |

## Protocolo experimental

| Parâmetro | Configuração |
|---|---|
| Classificadores | GCN, GraphSAGE e GAT |
| Seeds | 12345 a 12374 |
| Treinamento dos classificadores | 220 épocas |
| Separação dos nós | 60% treino, 10% validação interna, 10% validação de topologia e 20% teste |
| Seleção do grafo | Macro-F1 na validação de topologia |
| Métricas reportadas | Macro-F1, acurácia e ganho em relação ao grafo original |

Datasets: Actor, Airports-Brazil, Airports-Europe, Airports-USA, Amazon-Photo, Cora, Citeseer, Coauthor-CS, Cornell, Minesweeper, Pubmed, Roman-Empire, Texas e Wisconsin.

## Instalação

Use Linux ou WSL, Python 3.10 e um ambiente virtual:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Preparação dos embeddings

Os parâmetros dos modelos estão em `artifacts/<dataset>/`. Cada dataset deve ter seu arquivo `shared_vgae_embeddings.npy` nessa pasta, com as linhas na mesma ordem dos nós do carregador.

Para gerar embeddings, execute, por exemplo:

```bash
python train_vgae.py --dataset Cora --epochs 200 --seed 12345
```

O número de épocas desse comando é configurável. Para reproduzir os resultados do benchmark, utilize os mesmos embeddings congelados empregados na avaliação; um novo treinamento produz uma nova representação. Os arquivos de embeddings e datasets são fornecidos separadamente do código.

## Execução

Edite `config.json` para selecionar datasets, seeds, classificadores, épocas e quantidade de workers. A configuração incluída utiliza dois workers CPU.

```bash
python run.py
```

Para executar em segundo plano:

```bash
nohup python run.py > execution.log 2>&1 < /dev/null &
```

Configurações e diretórios de saída alternativos podem ser informados por variáveis de ambiente:

```bash
RNG_CONFIG=/caminho/config.json RNG_OUTPUT=/caminho/saida python run.py
```

As saídas permitem retomar uma execução interrompida. Ao alterar configuração ou entradas, utilize um novo diretório de saída. O cálculo exato do RNG armazena distâncias entre todos os pares de nós e exige memória quadrática; dimensione os workers conforme a RAM disponível.

## Resultados gerados

| Arquivo em `outputs/` | Conteúdo |
|---|---|
| `selected_runs.csv` | Resultados por dataset, seed, classificador e cenário |
| `summary.csv` | Médias e desvios de macro-F1 por dataset, classificador e cenário |
| `dataset_summary.csv` | Resultados agregados por dataset e cenário |
| `checkpoints/` | Escolhas de grafos e métricas por caso |
| `representations/` | Grafos candidatos e auditorias da construção |
| `status.json` | Progresso da execução |

Os escores F1 são armazenados na escala de 0 a 1; os ganhos são expressos em pontos percentuais.

## Organização do código

| Caminho | Função |
|---|---|
| `run.py` | Coordenação do benchmark e dos workers |
| `geometry.py` | Construção exata do RNG |
| `core.py` | Candidatas, refinamento, treinamento e métricas |
| `train_vgae.py` | Treinamento do VGAE e extração de embeddings |
| `splits.py` | Separação dos nós para treino, validação e teste |
| `src/` | Modelos, carregadores e utilitários |
| `artifacts/` | Hiperparâmetros por dataset |
| `tests/` | Verificações da geometria e do fluxo de execução |
| `lab_snapshot/` | Executores de referência do experimento |
| `SOURCE_MANIFEST.json` | Identificação das fontes e do protocolo |

## Testes

```bash
python -m unittest discover -s tests -v
```

Os testes verificam o RNG contra sua definição, o uso de todas as dimensões, a preservação do número de arestas e um fluxo sintético com VGAE, RNG, refinamento e os três classificadores.
