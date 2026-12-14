"""Baselines clássicos (classe majoritária e SVM sobre HOG+LBP+GLCM) com o mesmo
protocolo da ResNet: validação cruzada nas dobras do desenvolvimento e teste isolado.

Uso (a partir da raiz do projeto):
    python -m src.baselines [--seed 42] [--models majority svm] [--limit 200]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.classical import build_xy
from src.utils import get_classes, load_config, resolve

# Métricas que vão para a tabela-resumo (mesmos nomes de src.evaluate)
SUMMARY_METRICS = ["macro_f1", "balanced_accuracy", "accuracy", "pr_auc_macro"]


def svm_params(cfg: dict) -> dict:
    """C e gamma do SVM (cfg['classical']['svm']), com padrões C=10 e gamma="scale"."""
    s = cfg.get("classical", {}).get("svm", {}) or {}
    gamma = s.get("gamma", "scale")
    return {"C": float(s.get("C", 10.0)),
            "gamma": gamma if isinstance(gamma, str) else float(gamma)}


def make_model(name: str, cfg: dict):
    """Modelo não treinado. O StandardScaler fica dentro do pipeline, então só é
    ajustado nos dados passados ao fit (o treino da dobra)."""
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "svm":
        return make_pipeline(StandardScaler(),
                             SVC(kernel="rbf", class_weight="balanced", **svm_params(cfg)))
    raise ValueError(f"baseline não suportado: {name}. Opções: majority, svm")


def scores(model, X: np.ndarray, n_classes: int) -> np.ndarray:
    """Pontuação por classe (n, K) para a PR-AUC. Usa decision_function (SVM) ou
    predict_proba (majoritária). Classes ausentes no treino ficam com -inf."""
    if hasattr(model, "decision_function"):
        s = model.decision_function(X)
        if s.ndim == 1:  # só duas classes no treino
            s = np.stack([-s, s], axis=1)
    else:
        s = model.predict_proba(X)
    out = np.full((len(X), n_classes), -np.inf)
    out[:, model.classes_] = s
    return out


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray, classes: list[str]) -> dict:
    """Mesmas chaves de src.evaluate.compute_metrics, para comparar com a ResNet.

    A PR-AUC usa pontuações (não precisa de probabilidades calibradas)."""
    labels = list(range(len(classes)))
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    m = {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    pr_aucs = []
    for k, c in enumerate(classes):
        pos = (y_true == k).astype(int)
        s = np.nan_to_num(y_score[:, k], neginf=np.finfo(float).min)
        ap = float(average_precision_score(pos, s)) if pos.any() else float("nan")
        pr_aucs.append(ap)
        m[f"precision_{c}"] = float(prec[k])
        m[f"recall_{c}"] = float(rec[k])
        m[f"f1_{c}"] = float(f1[k])
        m[f"pr_auc_{c}"] = ap
        m[f"support_{c}"] = int(support[k])
    m["pr_auc_macro"] = float(np.nanmean(pr_aucs)) if not np.all(np.isnan(pr_aucs)) else float("nan")
    return m


def _nan_to_none(d: dict) -> dict:
    """JSON padrão não aceita NaN; troca por null."""
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in d.items()}


def run_baseline(name: str, cfg: dict, X: np.ndarray, y: np.ndarray, split: np.ndarray,
                 fold: np.ndarray, classes: list[str]) -> dict:
    """Validação cruzada nas dobras do desenvolvimento e, se houver, avaliação no teste.

    Dobra k: treina em dev com fold != k e avalia em dev com fold == k.
    Teste: treina em todo o dev e avalia uma única vez no teste isolado.
    Nenhum hiperparâmetro é escolhido com base no teste."""
    K = len(classes)
    dev = split != "test"
    rows = []
    for k in range(cfg["split"]["n_folds"]):
        tr, va = dev & (fold != k), dev & (fold == k)
        if not va.any():
            print(f"[aviso] dobra {k} vazia, pulando")
            continue
        model = make_model(name, cfg).fit(X[tr], y[tr])
        y_pred = model.predict(X[va])
        rows.append({"fold": k, **compute_metrics(y[va], y_pred, scores(model, X[va], K), classes)})
        print(f"[{name}] dobra {k} | treino {tr.sum()} | val {va.sum()} "
              f"| macro_f1 {rows[-1]['macro_f1']:.4f} | bal_acc {rows[-1]['balanced_accuracy']:.4f}")

    num = pd.DataFrame(rows).drop(columns=["fold"]).select_dtypes("number")
    out = {
        "model": name,
        "scenario": cfg["scenario"],
        "classes": classes,
        "params": svm_params(cfg) if name == "svm" else {},
        "n_features": int(X.shape[1]),
        "folds": [_nan_to_none(r) for r in rows],
        "summary": {"mean": _nan_to_none(num.mean().to_dict()),
                    "std": _nan_to_none(num.std().to_dict())},
        "test": None,
    }

    te = split == "test"
    if te.any():
        model = make_model(name, cfg).fit(X[dev], y[dev])
        y_pred = model.predict(X[te])
        labels = list(range(K))
        out["test"] = {
            "n_train": int(dev.sum()),
            "metrics": _nan_to_none(compute_metrics(y[te], y_pred, scores(model, X[te], K), classes)),
            "confusion_matrix": confusion_matrix(y[te], y_pred, labels=labels).tolist(),
            "classification_report": classification_report(
                y[te], y_pred, labels=labels, target_names=classes, output_dict=True, zero_division=0),
        }
        t = out["test"]["metrics"]
        print(f"[{name}] teste | treino {dev.sum()} | teste {te.sum()} "
              f"| macro_f1 {t['macro_f1']:.4f} | bal_acc {t['balanced_accuracy']:.4f}")
    return out


def summary_table(cfg: dict, seed: int, out_dir: Path, models: list[str]) -> pd.DataFrame:
    """Uma linha por modelo: média e desvio nas dobras (val) e valor no teste.

    Inclui a ResNet se src.evaluate já tiver gerado outputs/results/summary_*_{val,test}.csv.
    Atenção: o teste da ResNet é a média ± desvio dos 5 checkpoints das dobras; o dos
    baselines é um único modelo treinado em todo o desenvolvimento (coluna test_protocol)."""
    sc = cfg["scenario"]
    rows = []
    for name in models:
        p = out_dir / f"{sc}_{name}_s{seed}.json"
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        row = {"model": name, "n_folds": len(r["folds"]), "test_protocol": "dev completo"}
        for m in SUMMARY_METRICS:
            row[f"{m}_val_mean"] = r["summary"]["mean"].get(m)
            row[f"{m}_val_std"] = r["summary"]["std"].get(m)
            row[f"{m}_test"] = r["test"]["metrics"].get(m) if r["test"] else None
            row[f"{m}_test_std"] = None
        rows.append(row)

    cnn = cfg["training"]["model"]
    res_dir = resolve(cfg, "results_dir")
    val_p = res_dir / f"summary_{sc}_{cnn}_s{seed}_val.csv"
    test_p = res_dir / f"summary_{sc}_{cnn}_s{seed}_test.csv"
    if val_p.exists():
        val = pd.read_csv(val_p, index_col="metric")
        test = pd.read_csv(test_p, index_col="metric") if test_p.exists() else None
        n_folds = len(pd.read_csv(res_dir / f"metrics_{sc}_{cnn}_s{seed}_val.csv"))
        row = {"model": cnn, "n_folds": n_folds, "test_protocol": "média dos checkpoints das dobras"}
        for m in SUMMARY_METRICS:
            row[f"{m}_val_mean"] = val.loc[m, "mean"]
            row[f"{m}_val_std"] = val.loc[m, "std"]
            row[f"{m}_test"] = test.loc[m, "mean"] if test is not None else None
            row[f"{m}_test_std"] = test.loc[m, "std"] if test is not None else None
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Baselines clássicos com o protocolo da ResNet")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--models", nargs="+", default=None, help="padrão: classical.models do config")
    ap.add_argument("--limit", type=int, default=None,
                    help="usa só uma amostra de N imagens (teste rápido; não use nos resultados)")
    ap.add_argument("--recompute", action="store_true", help="ignora o cache de características")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = cfg["seed"] if args.seed is None else args.seed
    classes = get_classes(cfg)
    models = args.models or list(cfg.get("classical", {}).get("models", ["majority", "svm"]))

    X, y, split, fold = build_xy(cfg, seed, args.limit, args.recompute)
    print(f"X {X.shape} | dev {(split != 'test').sum()} | test {(split == 'test').sum()}")

    out_dir = resolve(cfg, "baselines_dir") if "baselines_dir" in cfg["paths"] else \
        resolve(cfg, "results_dir").parent / "baselines"
    if args.limit:  # não sobrescreve os resultados oficiais com uma amostra
        out_dir = out_dir / f"limit{args.limit}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in models:
        res = run_baseline(name, cfg, X, y, split, fold, classes)
        res.update({"seed": seed, "limit": args.limit})
        path = out_dir / f"{cfg['scenario']}_{name}_s{seed}.json"
        with open(path, "w", encoding="utf-8") as f:
            # default: converte escalares do numpy (ex.: suporte no classification_report)
            json.dump(res, f, indent=2, ensure_ascii=False, default=lambda o: o.item())
        print(f"-> {path}")

    all_models = list(dict.fromkeys(models + list(cfg.get("classical", {}).get("models", []))))
    table = summary_table(cfg, seed, out_dir, all_models)
    sum_path = out_dir / f"summary_{cfg['scenario']}_s{seed}.csv"
    table.to_csv(sum_path, index=False)
    print(f"\n--- resumo ({sum_path}) ---")
    cols = ["model"] + [f"{m}_{s}" for m in ("macro_f1", "balanced_accuracy")
                        for s in ("val_mean", "val_std", "test")]
    print(table[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
