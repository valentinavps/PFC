"""Grad-CAM na última camada convolucional (layer4[-1]) da ResNet de uma dobra.

Uso (a partir da raiz do projeto):
    python -m src.explain --fold 0 --split test --per-class 4 [--seed 42]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sem janela (Colab / servidor)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src.data.dataset import RailDataset, _loader, get_transforms
from src.data.preprocess import index_path
from src.evaluate import predict
from src.models.model import build_model
from src.train import get_device, run_name
from src.utils import get_classes, load_config, resolve


class GradCAM:
    """Grad-CAM (Selvaraju et al., 2017) implementado com hooks.

    O forward hook guarda as ativações A da camada alvo e registra um hook no tensor
    de saída para guardar o gradiente dL/dA. Pesos por canal = média espacial do
    gradiente; mapa = ReLU(soma ponderada dos canais), reamostrado para a entrada."""

    def __init__(self, model: nn.Module, layer: nn.Module):
        self.model = model
        self.acts: torch.Tensor | None = None
        self.grads: torch.Tensor | None = None
        self._handle = layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output: torch.Tensor) -> None:
        self.acts = output.detach()
        if output.requires_grad:
            output.register_hook(self._save_grad)

    def _save_grad(self, grad: torch.Tensor) -> None:
        self.grads = grad.detach()

    def remove(self) -> None:
        self._handle.remove()

    def __call__(self, x: torch.Tensor, target: torch.Tensor | None = None
                 ) -> tuple[torch.Tensor, torch.Tensor]:
        """Mapas em [0, 1] com forma (B, H, W) da entrada e os logits (B, K).

        `target`: classe explicada por amostra; padrão = classe predita."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)
            if target is None:
                target = logits.argmax(1)
            logits.gather(1, target.view(-1, 1)).sum().backward()

        w = self.grads.mean(dim=(2, 3), keepdim=True)            # (B, C, 1, 1)
        cam = F.relu((w * self.acts).sum(dim=1, keepdim=True))   # (B, 1, h, w)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        flat = cam.flatten(1)
        lo, hi = flat.min(1)[0].view(-1, 1, 1), flat.max(1)[0].view(-1, 1, 1)
        cam = (cam - lo) / (hi - lo).clamp_min(1e-8)
        return cam.cpu(), logits.detach().cpu()


def target_layer(model: nn.Module) -> nn.Module:
    """Último bloco convolucional da ResNet (layer4[-1])."""
    return model.layer4[-1]


def pick_examples(y_true: np.ndarray, y_pred: np.ndarray, cls: int, n: int,
                  rng: np.random.Generator) -> np.ndarray:
    """Até n índices da classe `cls`: metade erros e o resto acertos (completa com
    o que houver se faltar um dos dois). Acertos primeiro."""
    right = np.where((y_true == cls) & (y_pred == cls))[0]
    wrong = np.where((y_true == cls) & (y_pred != cls))[0]
    n_wrong = min(len(wrong), n // 2)
    n_right = min(len(right), n - n_wrong)
    n_wrong = min(len(wrong), n - n_right)
    return np.concatenate([rng.choice(right, n_right, replace=False),
                           rng.choice(wrong, n_wrong, replace=False)]).astype(int)


def save_class_figure(rows: list[dict], classes: list[str], path: Path) -> None:
    """Uma linha por imagem: original | mapa de calor | sobreposição."""
    fig, axes = plt.subplots(len(rows), 3, figsize=(10, 3.4 * len(rows)), squeeze=False)
    for ax_row, r in zip(axes, rows):
        ok = r["true"] == r["pred"]
        ax_row[0].imshow(r["image"])
        ax_row[1].imshow(r["cam"], cmap="jet", vmin=0, vmax=1)
        ax_row[2].imshow(r["image"])
        ax_row[2].imshow(r["cam"], cmap="jet", alpha=0.45, vmin=0, vmax=1)
        for ax, sub in zip(ax_row, ["original", "Grad-CAM", "sobreposição"]):
            ax.set_title(sub, fontsize=9)
            ax.axis("off")
        ax_row[1].text(0.5, 1.18, f"real: {classes[r['true']]} | previsto: {classes[r['pred']]}",
                       transform=ax_row[1].transAxes, ha="center", fontsize=11,
                       color="darkgreen" if ok else "darkred", fontweight="bold")
        ax_row[0].text(0.0, -0.08, r["path"], transform=ax_row[0].transAxes, fontsize=6, va="top")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Grad-CAM por classe para uma dobra")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--fold", type=int, default=None, help="padrão: explain.fold do config (0)")
    ap.add_argument("--split", choices=["val", "test"], default=None, help="padrão: explain.split (test)")
    ap.add_argument("--per-class", type=int, default=None, help="padrão: explain.per_class (4)")
    ap.add_argument("--checkpoint", default=None, help="caminho alternativo do .pt")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ex = cfg.get("explain", {}) or {}
    seed = cfg["seed"] if args.seed is None else args.seed
    fold = int(ex.get("fold", 0)) if args.fold is None else args.fold
    split = ex.get("split", "test") if args.split is None else args.split
    per_class = int(ex.get("per_class", 4)) if args.per_class is None else args.per_class
    classes = get_classes(cfg)
    device = get_device()

    name = run_name(cfg, seed, fold)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else resolve(cfg, "checkpoints_dir") / f"{name}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint não encontrado: {ckpt_path} (rode src.train antes)")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    if ckpt["classes"] != classes:
        raise ValueError(f"classes do checkpoint {ckpt['classes']} diferem do config {classes}")
    model = build_model(ckpt["model"], len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    df = pd.read_csv(index_path(cfg, seed))
    if split == "val":
        sub = df[(df["split"] == "dev") & (df["fold"] == fold)]
    else:
        sub = df[df["split"] == "test"]
        if sub.empty:
            raise ValueError(f"o cenário {cfg['scenario']} não tem teste isolado")
    sub = sub.reset_index(drop=True)

    # Mesmo pré-processamento de validação/teste do dataset.py (sem aumento de dados)
    tf = get_transforms(cfg, train=False)
    raw_dir = resolve(cfg, "raw_dir")
    ds = RailDataset(sub, raw_dir, classes, tf)
    y_true, y_pred, _ = predict(model, _loader(cfg, ds), device)
    print(f"{name} | {split}: {len(ds)} imagens | acurácia {np.mean(y_true == y_pred):.4f}")

    fig_dir = (resolve(cfg, "figures_dir") if "figures_dir" in cfg["paths"]
               else resolve(cfg, "results_dir").parent / "figures") / "gradcam"
    size = cfg["image_size"]
    cam_fn = GradCAM(model, target_layer(model))
    rng = np.random.default_rng(seed)
    for c, cname in enumerate(classes):
        idx = pick_examples(y_true, y_pred, c, per_class, rng)
        if len(idx) == 0:
            print(f"[aviso] nenhuma imagem de {cname} em {split}")
            continue
        x = torch.stack([ds[i][0] for i in idx]).to(device)
        cams, logits = cam_fn(x)  # explica a classe predita
        rows = []
        for j, i in enumerate(idx):
            with Image.open(raw_dir / ds.paths[i]) as im:
                img = np.asarray(im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR))
            rows.append({"image": img, "cam": cams[j].numpy(), "true": int(y_true[i]),
                         "pred": int(logits[j].argmax()), "path": ds.paths[i]})
        out = fig_dir / f"gradcam_{name}_{split}_{cname}.png"
        save_class_figure(rows, classes, out)
        n_ok = sum(r["true"] == r["pred"] for r in rows)
        print(f"{cname}: {n_ok} acertos, {len(rows) - n_ok} erros -> {out}")
    cam_fn.remove()


if __name__ == "__main__":
    main()
