import torch

from model.embedding import Embedding
from model.lstm_cell import LSTMCell


def _ltsm_cell_from_pytorch(reference_lstm, input_size, hidden_size):
    cell = LSTMCell(input_size, hidden_size)
    weight_ih = reference_lstm.weight_ih_l0
    weight_hh = reference_lstm.weight_hh_l0
    bias_ih = reference_lstm.bias_ih_l0
    bias_hh = reference_lstm.bias_hh_l0
    cell.i2h.weight.data.copy_(weight_ih)
    cell.i2h.bias.data.copy_(bias_ih)
    cell.h2h.weight.data.copy_(weight_hh)
    cell.h2h.bias.data.copy_(bias_hh)
    return cell


def test_lstm_cell_matches_pytorch():
    torch.manual_seed(0)
    input_size, hidden_size = 8, 16
    batch, seq_len = 3, 5
    reference = torch.nn.LSTM(input_size, hidden_size, batch_first=True)
    cell = _ltsm_cell_from_pytorch(reference, input_size, hidden_size)
    x = torch.randn(batch, seq_len, input_size)
    out_ref, (h_ref, _) = reference(x)
    h = torch.zeros(batch, hidden_size)
    c = torch.zeros(batch, hidden_size)
    outputs = []
    for t in range(seq_len):
        h, c = cell(x[:, t, :], (h, c))
        outputs.append(h)
    out_ours = torch.stack(outputs, dim=1)
    assert torch.allclose(out_ours, out_ref, atol=1e-5)
    assert torch.allclose(h, h_ref.squeeze(0), atol=1e-5)


def test_lstm_cell_state_shapes():
    torch.manual_seed(0)
    cell = LSTMCell(10, 20)
    x = torch.randn(4, 10)
    h = torch.zeros(4, 20)
    c = torch.zeros(4, 20)
    h, c = cell(x, (h, c))
    assert h.shape == (4, 20)
    assert c.shape == (4, 20)