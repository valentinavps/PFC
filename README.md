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

```


