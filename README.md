# Rewiring VGAE + RNG

Código extraído da versão `rng_vgae_full_benchmark_20261128` do laboratório.
RNG significa **Relative Neighborhood Graph** (grafo de vizinhança relativa).

```text
Grafo original + features → VGAE → embeddings completos Z
                                      ↓
                                 RNG exato
                                      ↓
                  refinamento por similaridade cosseno no mesmo Z
                                      ↓
                              GCN / GraphSAGE / GAT
```

Não há UMAP, Auxiliary GCN, PCA ou truncamento das colunas de Z.
Uma aresta RNG `(u,v)` existe quando não há outro nó `w` mais próximo de ambos
do que `u` e `v` estão entre si. O código usa distância euclidiana ao quadrado
e desigualdades estritas, incluindo no tratamento de empates.

## Conteúdo

- `geometry.py`, `core.py`, `src/`, `artifacts/`: fontes e parâmetros copiados do laboratório.
- `lab_snapshot/`: os dois executores históricos, preservados sem alterações;
  dependem dos caminhos e caches do laboratório e não são a entrada portátil.
- `run.py`: adaptação do executor completo para os caminhos deste repositório,
  sem importar resultados anteriores. Mantém geometria, refinamento e avaliação.
- `splits.py`: funções originais de separação, extraídas do executor de referência.
- `SOURCE_MANIFEST.json`: hashes SHA-256 das fontes importadas e protocolo histórico.
- `train_vgae.py`: utilitário para gerar **novos** embeddings com os parâmetros salvos.

## Executar

Use Linux (ou WSL), Python 3.10 e um ambiente virtual:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Os embeddings históricos congelados são entradas externas. Coloque cada arquivo
`shared_vgae_embeddings.npy` em `artifacts/<dataset>/`, junto aos JSONs existentes,
respeitando a ordem dos nós do carregador. Exemplo: `artifacts/cora/`.
Datasets, embeddings, checkpoints, logs e credenciais não são versionados.

Para uma nova representação, por exemplo:

```bash
python train_vgae.py --dataset Cora --epochs 200 --seed 12345
```

Esse comando treina novamente: 200 é uma escolha explícita do exemplo,
não uma afirmação sobre o treinamento histórico. Novos Z não garantem a
reprodução dos números históricos, mesmo com os parâmetros JSON salvos.

Edite `config.json` para selecionar datasets, seeds, backbones e quantidade de
workers. A configuração incluída tem 14 datasets, 30 seeds, três backbones,
220 épocas por treino final e dois workers CPU. Depois execute:

```bash
python run.py
# Para manter em segundo plano:
nohup python run.py > execution.log 2>&1 < /dev/null &
```

Para uma verificação curta, use uma cópia da configuração com apenas um dataset
e seus embeddings, uma seed, um backbone e poucas épocas. Informe essa cópia
com `RNG_CONFIG=/caminho/smoke.json RNG_OUTPUT=/caminho/saida python run.py`.
Não compare esse teste curto como se fosse o benchmark completo.
Use uma saída nova quando mudar configuração, fontes, dados ou embeddings.
Os arquivos existentes permitem retomar uma execução interrompida.

## Protocolo

Separação train/validação interna/validação de topologia/teste de 60/10/10/20,
com seeds 12345–12374. A validação interna escolhe o checkpoint da GNN;
a validação de topologia escolhe o grafo por macro-F1. A escolha é gravada
antes do cálculo das métricas de teste.

O refinamento testa taxas nominais `0, 0.10, 0.25, 0.40, 0.55`: remove arestas
RNG de menor cosseno e adiciona candidatas de maior cosseno, mantendo o número
de arestas. Registra mudanças efetivas, que podem diferir da taxa nominal.

- `with_fallback`: escolha entre grafo original, RNG puro e RNG refinado.
- `forced_positive`: escolha apenas entre taxas nominais maiores que zero.

Portanto, esta versão **ainda seleciona percentual por validação**. Não é o
experimento posterior de aprendizado automático das arestas.

As saídas ficam em `outputs/`: `selected_runs.csv`, `summary.csv`,
`dataset_summary.csv`, status, escolhas e auditorias por caso.
Os escores F1 são armazenados na escala 0–1; ganhos em pontos percentuais.
O RNG exato materializa distâncias entre todos os pares: memória quadrática
e tempo potencialmente alto. Vários workers aumentam o consumo total de RAM.

As versões principais do ambiente histórico constam no manifesto e no arquivo
de dependências. A publicação do código não constitui uma nova medição de
desempenho nem uma afirmação de originalidade científica.
