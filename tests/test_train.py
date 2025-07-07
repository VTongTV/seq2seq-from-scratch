import torch

from model.encoder import EncoderLSTM
from model.loss import cross_entropy_with_padding
from model.seq2seq import Seq2SeqModel
from train.grad_clip import clip_gradient_norm, normalize_gradients


def _model_with_grads(scale=1.0):
    torch.manual_seed(0)
    model = Seq2SeqModel(100, 50, 16, 32, 4)
    src = torch.randint(0, 100, (2, 6))
    decoder_input = torch.randint(0, 50, (2, 5))
    target = torch.randint(1, 50, (2, 5))
    loss = cross_entropy_with_padding(model(src, decoder_input), target)
    loss.backward()
    if scale != 1.0:
        for param in model.parameters():
            if param.grad is not None:
                param.grad.data.mul_(scale)
    return model


def _grad_flat(model):
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


def test_gradient_clipping_scales_large_gradients():
    model = _model_with_grads(scale=100.0)
    clip_gradient_norm(model, max_norm=5.0)
    total_norm = _grad_flat(model).norm()
    assert total_norm <= 5.0001


def test_gradient_clipping_keeps_small_gradients():
    model = _model_with_grads(scale=1.0)
    before = _grad_flat(model).clone()
    clip_gradient_norm(model, max_norm=5.0)
    after = _grad_flat(model)
    assert torch.allclose(before, after)


def test_normalize_gradients_divides_by_batch_size():
    model = _model_with_grads(scale=1.0)
    before = _grad_flat(model).clone()
    normalize_gradients(model, batch_size=2)
    after = _grad_flat(model)
    assert torch.allclose(after, before / 2)