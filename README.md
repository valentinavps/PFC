# Classificação de defeitos em trilhos ferroviários

Projeto de Fim de Curso (UFMG): classificação multiclasse de defeitos na superfície de trilhos a partir de imagens, comparando uma CNN (ResNet18 pré-treinada no ImageNet) com baselines clássicos (classe majoritária e SVM sobre HOG + LBP + GLCM).

## Dados

*Railway Track Surface Faults Dataset* (Arain et al.), Mendeley Data, DOI [10.17632/8hxtgyyxrw.2](https://doi.org/10.17632/8hxtgyyxrw.2), licença CC BY 4.0.
As imagens não ficam no repositório: descompacte a base em `data/raw/`, com uma pasta por classe.

- **Cenário A** (principal): 5 classes: `cracks`, `flakings`, `shellings`, `spallings`, `squats`.
- **Cenário B**: as 5 classes acima mais `joints` e `grooves`, sem teste isolado.

O cenário, as classes, a semente e os hiperparâmetros ficam em `configs/config.yaml`.

## Estrutura

```
configs/config.yaml      configuração única (caminhos, divisão, treino, baselines, Grad-CAM)
data/raw/                imagens originais (uma pasta por classe; fora do git)
data/processed/          índice index_A_s42.csv e cache de características features_A_s42.npz
src/utils.py             config, sementes e caminhos
src/data/preprocess.py   índice, dHash/grupos, teste isolado e dobras
src/data/dataset.py      Dataset, transformações e DataLoaders
src/models/model.py      ResNet do torchvision
src/train.py             treino por dobra (early stopping pelo F1 macro de validação)
src/evaluate.py          métricas por dobra (val) e no teste isolado
src/classical.py         características HOG + LBP + GLCM (com cache)
src/baselines.py         classe majoritária e SVM com o mesmo protocolo
src/explain.py           Grad-CAM na layer4 da ResNet
tests/                   testes rápidos (CPU, sem dados)
notebooks/colab.ipynb    execução completa no Google Colab
outputs/                 checkpoints/, results/, baselines/, figures/ (fora do git)
```

## Instalação

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

No Colab, torch, scikit-learn e matplotlib já vêm instalados; basta `pip install -q pyyaml scikit-image tqdm`.

## Como rodar (da raiz do projeto, nesta ordem)

```bash
python -m src.data.preprocess                    # índice, grupos e divisão -> data/processed/index_A_s42.csv
python -m src.train --all-folds                  # ResNet18 nas 5 dobras -> outputs/checkpoints/ (use GPU)
python -m src.evaluate                           # métricas val e teste -> outputs/results/
python -m src.baselines                          # majoritária e SVM -> outputs/baselines/
python -m src.explain --fold 0 --split test --per-class 4   # Grad-CAM -> outputs/figures/gradcam/
```

Opções úteis: `--seed N` em todos os scripts; `python -m src.train --fold k` treina uma dobra só;
`python -m src.baselines --limit 200` roda numa amostra (só para testar, salva em `outputs/baselines/limit200/`).
Testes: `python -m tests.test_explain`.

A tabela `outputs/baselines/summary_A_s42.csv` reúne majoritária, SVM e (se `src.evaluate` já tiver rodado) ResNet18:
média ± desvio nas 5 dobras de validação e o valor no teste. No teste, os baselines são treinados uma vez em todo o
desenvolvimento; a ResNet é a média dos 5 checkpoints das dobras (coluna `test_protocol`).

## Decisões de projeto

1. **dHash** agrupa quadros quase idênticos (distância de Hamming ≤ `dedup_threshold`), e cada grupo fica inteiro de um só lado da divisão.
2. **StratifiedGroupKFold** divide por grupo mantendo a proporção das classes.
3. **Teste isolado de 20%** (cenário A), separado antes de tudo e nunca usado para escolher hiperparâmetros; os 80% restantes formam 5 dobras.
4. **Perda ponderada** pelo inverso da frequência das classes (calculada só no treino de cada dobra); no SVM, `class_weight="balanced"`.
5. **Métricas principais: F1 macro e acurácia balanceada**, que não são dominadas pelas classes majoritárias.

## Onde treinar

O treino da CNN é feito no **Google Colab (GPU T4)** com `notebooks/colab.ipynb`; o computador local serve só para escrever código e fazer testes pequenos em CPU. Copie `outputs/` para o Drive ao fim de cada sessão, pois `/content` é apagado quando a sessão reinicia.
