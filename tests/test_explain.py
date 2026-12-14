"""Teste rápido do Grad-CAM com uma ResNet18 de pesos aleatórios (CPU, sem dados).

Rodar: python -m pytest tests  (ou)  python -m tests.test_explain
"""
from __future__ import annotations

import numpy as np
import torch

from src.explain import GradCAM, pick_examples, target_layer
from src.models.model import build_model


def test_gradcam_shapes_and_range():
    torch.manual_seed(0)
    model = build_model("resnet18", n_classes=5, pretrained=False).eval()
    cam_fn = GradCAM(model, target_layer(model))
    x = torch.randn(2, 3, 224, 224)
    cams, logits = cam_fn(x)
    cam_fn.remove()

    assert cams.shape == (2, 224, 224)
    assert logits.shape == (2, 5)
    assert torch.isfinite(cams).all()
    assert cams.min() >= 0 and cams.max() <= 1 + 1e-6
    assert not model.layer4[-1]._forward_hooks


def test_gradcam_explicit_target():
    torch.manual_seed(0)
    model = build_model("resnet18", n_classes=5, pretrained=False).eval()
    cam_fn = GradCAM(model, target_layer(model))
    cams, _ = cam_fn(torch.randn(1, 3, 64, 64), target=torch.tensor([3]))
    cam_fn.remove()
    assert cams.shape == (1, 64, 64)


def test_pick_examples_mix():
    rng = np.random.default_rng(0)
    y_true = np.array([0, 0, 0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 2, 1, 0])
    idx = pick_examples(y_true, y_pred, cls=0, n=4, rng=rng)
    assert len(idx) == 4
    assert (y_true[idx] == 0).all()
    assert (y_pred[idx] != 0).sum() == 2  # metade erros
    # Menos imagens do que o pedido: devolve o que houver
    assert len(pick_examples(y_true, y_pred, cls=1, n=4, rng=rng)) == 2


if __name__ == "__main__":
    test_gradcam_shapes_and_range()
    test_gradcam_explicit_target()
    test_pick_examples_mix()
    print("ok")
