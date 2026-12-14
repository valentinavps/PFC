"""Características clássicas (HOG, LBP e GLCM) por imagem, com cache em disco.

Uso (a partir da raiz do projeto), só extrai e salva o cache:
    python -m src.classical [--seed 42] [--limit 200]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from tqdm import tqdm

from src.data.preprocess import index_path
from src.utils import get_classes, load_config, resolve

GLCM_PROPS = ("contrast", "homogeneity", "energy", "correlation")


def feature_params(cfg: dict) -> dict:
    """Parâmetros da extração lidos de cfg['classical'], com valores padrão."""
    c = cfg.get("classical", {})
    return {
        "feature_size": int(c.get("feature_size", 128)),
        "hog_orientations": int(c.get("hog_orientations", 9)),
        "hog_cell": int(c.get("hog_cell", 16)),
        "hog_block": int(c.get("hog_block", 2)),
        "lbp_points": int(c.get("lbp_points", 8)),
        "lbp_radius": float(c.get("lbp_radius", 1)),
        "glcm_distances": [int(d) for d in c.get("glcm_distances", [1, 2])],
        "glcm_angles": [int(a) for a in c.get("glcm_angles", [0, 45, 90, 135])],
        "glcm_levels": int(c.get("glcm_levels", 64)),
    }


def load_gray(path: Path, size: int) -> np.ndarray:
    """Imagem em escala de cinza (uint8), redimensionada para size x size."""
    with Image.open(path) as im:
        g = im.convert("L").resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(g, dtype=np.uint8)


def extract_features(img: np.ndarray, p: dict) -> np.ndarray:
    """Vetor [HOG | histograma LBP uniforme | GLCM] de uma imagem em cinza (uint8)."""
    f_hog = hog(img, orientations=p["hog_orientations"],
                pixels_per_cell=(p["hog_cell"], p["hog_cell"]),
                cells_per_block=(p["hog_block"], p["hog_block"]),
                block_norm="L2-Hys", feature_vector=True)

    # LBP "uniform" tem P + 2 códigos possíveis (0..P+1); histograma normalizado (soma 1)
    P = p["lbp_points"]
    lbp = local_binary_pattern(img, P, p["lbp_radius"], method="uniform")
    f_lbp, _ = np.histogram(lbp, bins=np.arange(P + 3), density=True)

    # GLCM com níveis de cinza reduzidos (matriz menos esparsa); simétrica e normalizada
    levels = p["glcm_levels"]
    q = (img.astype(np.uint16) * levels // 256).astype(np.uint8)
    glcm = graycomatrix(q, distances=p["glcm_distances"], angles=np.deg2rad(p["glcm_angles"]),
                        levels=levels, symmetric=True, normed=True)
    f_glcm = np.concatenate([graycoprops(glcm, prop).ravel() for prop in GLCM_PROPS])

    return np.concatenate([f_hog, f_lbp, f_glcm]).astype(np.float32)


def features_path(cfg: dict, seed: int, limit: int | None = None) -> Path:
    """Arquivo de cache, ex.: data/processed/features_A_s42.npz (amostra: ..._n200.npz)."""
    suffix = f"_n{limit}" if limit else ""
    return resolve(cfg, "processed_dir") / f"features_{cfg['scenario']}_s{seed}{suffix}.npz"


def _norm_paths(paths) -> list[str]:
    # O índice pode ter sido gerado no Windows (barras invertidas); normaliza para "/"
    return [str(p).replace("\\", "/") for p in paths]


def compute_or_load(cfg: dict, paths: list[str], cache: Path, recompute: bool = False) -> np.ndarray:
    """Matriz de características (uma linha por path, na mesma ordem).

    Reutiliza o cache se ele tiver exatamente os mesmos paths, na mesma ordem,
    e os mesmos parâmetros; caso contrário, extrai de novo e sobrescreve."""
    p = feature_params(cfg)
    paths = _norm_paths(paths)
    if cache.exists() and not recompute:
        with np.load(cache, allow_pickle=False) as z:
            same_paths = z["paths"].tolist() == paths
            same_params = str(z["params"]) == repr(p)
            if same_paths and same_params:
                print(f"características do cache: {cache}")
                return z["X"]
        print(f"[aviso] cache desalinhado com o índice ou com o config, extraindo de novo: {cache}")

    raw_dir = resolve(cfg, "raw_dir")
    X = np.stack([extract_features(load_gray(raw_dir / rel, p["feature_size"]), p)
                  for rel in tqdm(paths, desc="características")])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, paths=np.array(paths), params=np.array(repr(p)))
    print(f"características salvas em {cache} | forma {X.shape}")
    return X


def load_index(cfg: dict, seed: int, limit: int | None = None) -> pd.DataFrame:
    """Índice do cenário (só as classes do config). Com `limit`, uma amostra
    aleatória de `limit` imagens (para testes rápidos), mantendo split e fold."""
    df = pd.read_csv(index_path(cfg, seed))
    df = df[df["label"].isin(get_classes(cfg))]
    if limit:
        df = df.sample(n=min(limit, len(df)), random_state=seed).sort_index()
    return df.reset_index(drop=True)


def build_xy(cfg: dict, seed: int, limit: int | None = None, recompute: bool = False
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """X (características), y (índice da classe), split ("dev"/"test") e fold, a partir do índice."""
    df = load_index(cfg, seed, limit)
    X = compute_or_load(cfg, df["path"].tolist(), features_path(cfg, seed, limit), recompute)
    class_to_idx = {c: i for i, c in enumerate(get_classes(cfg))}
    y = df["label"].map(class_to_idx).to_numpy()
    return X, y, df["split"].to_numpy(), df["fold"].to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description="Extração de características clássicas (HOG, LBP, GLCM)")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="usa só uma amostra de N imagens")
    ap.add_argument("--recompute", action="store_true", help="ignora o cache")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = cfg["seed"] if args.seed is None else args.seed
    X, _, split, _ = build_xy(cfg, seed, args.limit, args.recompute)
    print(f"X {X.shape} | dev {(split == 'dev').sum()} | test {(split == 'test').sum()}")


if __name__ == "__main__":
    main()
