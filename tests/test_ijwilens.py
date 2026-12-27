import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ijwilens.data import SR, add_noise, log_mel
from ijwilens.metrics import retrieval
from ijwilens.models import AudioEncoder, ImageEncoder, SharedSpace, cross_modal_loss


def test_log_mel_shape_and_padding():
    assert log_mel(np.random.randn(SR).astype(np.float32)).shape[:2] == (1, 64)
    assert log_mel(np.random.randn(SR * 9).astype(np.float32)).shape == log_mel(np.zeros(10, np.float32)).shape


def test_noise_has_requested_level():
    w = np.sin(np.arange(SR * 5) / 10).astype(np.float32)
    n = add_noise(w, 10, np.random.default_rng(0)) - w
    assert 10 * np.log10(np.mean(w**2) / np.mean(n**2)) == pytest.approx(10, abs=0.2)


def test_embeddings_have_length_one():
    a, i = AudioEncoder(5), ImageEncoder(5)
    s = SharedSpace(a.dim, i.dim)
    za = s.embed_audio(a.features(torch.randn(2, 1, 64, 216)))
    zi = s.embed_image(i.features(torch.randn(2, 3, 32, 32)))
    assert za.shape == zi.shape == (2, 128)
    assert torch.allclose(za.norm(dim=1), torch.ones(2), atol=1e-5)


def test_loss_is_lower_when_classes_match():
    e, y = F.one_hot(torch.arange(4)).float(), torch.arange(4)
    assert cross_modal_loss(e, e, y, y) < cross_modal_loss(e, e.roll(1, 0), y, y)


def test_loss_rejects_missing_partner():
    e = F.one_hot(torch.arange(2)).float()
    with pytest.raises(ValueError):
        cross_modal_loss(e, e, torch.tensor([0, 1]), torch.tensor([0, 0]))


def test_retrieval_known_answer():
    q, g = torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0], [0.9, 0], [0.8, 0], [0.1, 0]])
    p, ap = retrieval(q, g, torch.tensor([1]), torch.tensor([1, 0, 1, 0]), k=2)
    assert p.item() == 0.5
    assert ap.item() == pytest.approx((1 + 2 / 3) / 2)
