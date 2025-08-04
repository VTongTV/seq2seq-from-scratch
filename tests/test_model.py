import torch

from model.decoder import DecoderLSTM
from model.embedding import Embedding
from model.encoder import EncoderLSTM
from model.ensemble import EnsembleModel
from model.count import count_parameters
from model.init import uniform_init
from model.loss import cross_entropy_with_padding
from model.lstm_cell import LSTMCell
from model.lstm_stack import LSTMStack
from model.reverse_seq2seq import ReverseSeq2Seq
from model.seq2seq import Seq2SeqModel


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


def _copy_stack_from_pytorch(stack, reference, num_layers):
    for layer in range(num_layers):
        cell = stack.layers[layer]
        cell.i2h.weight.data.copy_(getattr(reference, f"weight_ih_l{layer}"))
        cell.i2h.bias.data.copy_(getattr(reference, f"bias_ih_l{layer}"))
        cell.h2h.weight.data.copy_(getattr(reference, f"weight_hh_l{layer}"))
        cell.h2h.bias.data.copy_(getattr(reference, f"bias_hh_l{layer}"))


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


def test_embedding_init_range():
    torch.manual_seed(0)
    embed = Embedding(100, 32)
    assert embed.embedding.weight.min().item() >= -0.08
    assert embed.embedding.weight.max().item() <= 0.08


def test_embedding_forward_shape():
    torch.manual_seed(0)
    embed = Embedding(100, 32)
    ids = torch.randint(0, 100, (4, 10))
    output = embed(ids)
    assert output.shape == (4, 10, 32)


def test_embedding_gradient_flows():
    torch.manual_seed(0)
    embed = Embedding(100, 32)
    ids = torch.tensor([[1, 2, 3]])
    output = embed(ids).sum()
    output.backward()
    assert embed.embedding.weight.grad is not None
    assert embed.embedding.weight.grad.sum().item() != 0


def test_lstm_stack_matches_pytorch():
    torch.manual_seed(0)
    input_size, hidden_size, num_layers = 8, 16, 4
    batch, seq_len = 3, 5
    reference = torch.nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
    stack = LSTMStack(input_size, hidden_size, num_layers)
    _copy_stack_from_pytorch(stack, reference, num_layers)
    x = torch.randn(batch, seq_len, input_size)
    out_ref, (h_ref, _) = reference(x)
    out_ours, (h_ours, _) = stack(x.transpose(0, 1))
    assert torch.allclose(out_ours.transpose(0, 1), out_ref, atol=1e-5)
    assert torch.allclose(h_ours, h_ref, atol=1e-5)


def test_encoder_output_shape():
    torch.manual_seed(0)
    encoder = EncoderLSTM(vocab_size=100, embedding_size=16, hidden_size=32, num_layers=4)
    ids = torch.randint(0, 100, (3, 8))
    output, (h, c) = encoder(ids)
    assert output.shape == (8, 3, 32)
    assert h.shape == (4, 3, 32)
    assert c.shape == (4, 3, 32)


def test_encoder_context_is_final_hidden():
    torch.manual_seed(0)
    encoder = EncoderLSTM(vocab_size=100, embedding_size=16, hidden_size=32, num_layers=4)
    ids = torch.randint(0, 100, (3, 8))
    output, (h, c) = encoder(ids)
    assert torch.equal(output[-1], h[-1])


def _decoder_state(batch, hidden_size, num_layers):
    h = torch.zeros(num_layers, batch, hidden_size)
    c = torch.zeros(num_layers, batch, hidden_size)
    return h, c


def test_decoder_teacher_forcing_shape():
    torch.manual_seed(0)
    decoder = DecoderLSTM(vocab_size=50, embedding_size=16, hidden_size=32, num_layers=4)
    state = _decoder_state(3, 32, 4)
    decoder_input = torch.randint(0, 50, (3, 6))
    logits, new_state = decoder(decoder_input, state)
    assert logits.shape == (3, 6, 50)
    h, c = new_state
    assert h.shape == (4, 3, 32)


def test_decoder_free_run_stops_on_eos():
    torch.manual_seed(0)
    decoder = DecoderLSTM(vocab_size=50, embedding_size=16, hidden_size=32, num_layers=4)
    with torch.no_grad():
        decoder.out_proj.weight.data.zero_()
        decoder.out_proj.bias.data.zero_()
        decoder.out_proj.bias.data[2] = 10.0
        state = _decoder_state(1, 32, 4)
        output = decoder.decode(1, state, max_len=50)
    assert output.shape[1] <= 50
    assert torch.all(output == 2)


def test_seq2seq_forward_shape():
    torch.manual_seed(0)
    model = Seq2SeqModel(100, 50, 16, 32, 4)
    src = torch.randint(0, 100, (3, 8))
    decoder_input = torch.randint(0, 50, (3, 6))
    logits = model(src, decoder_input)
    assert logits.shape == (3, 6, 50)


def test_seq2seq_encoder_decoder_use_separate_parameters():
    torch.manual_seed(0)
    model = Seq2SeqModel(100, 120, 16, 32, 4)
    encoder_params = set(model.encoder.parameters())
    decoder_params = set(model.decoder.parameters())
    assert encoder_params.isdisjoint(decoder_params)


def _log_loss(logits, targets):
    log_probs = torch.log_softmax(logits, dim=-1)
    return -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def test_loss_ignores_padding_positions():
    logits = torch.randn(1, 3, 4)
    targets = torch.tensor([[1, 2, 0]])
    loss = cross_entropy_with_padding(logits, targets)
    manual = _log_loss(logits, targets)
    expected = manual[0, :2].mean()
    assert torch.allclose(loss, expected)


def test_loss_non_pad_tokens_have_positive_loss():
    logits = torch.randn(1, 3, 4)
    targets = torch.tensor([[3, 1, 2]])
    loss = cross_entropy_with_padding(logits, targets)
    assert loss.item() > 0


def test_loss_perfect_prediction_is_near_zero():
    logits = torch.randn(1, 3, 4)
    logits = logits * 100
    targets = logits.argmax(dim=-1)
    loss = cross_entropy_with_padding(logits, targets)
    assert loss.item() < 1e-6


def test_uniform_init_stays_in_range():
    torch.manual_seed(0)
    model = Seq2SeqModel(100, 50, 16, 32, 4)
    uniform_init(model)
    for param in model.parameters():
        assert param.data.min() >= -0.08
        assert param.data.max() <= 0.08


def test_fresh_model_initialized_in_paper_range():
    torch.manual_seed(0)
    model = Seq2SeqModel(100, 50, 16, 32, 4)
    for name, param in model.named_parameters():
        assert param.data.min() >= -0.08, name
        assert param.data.max() <= 0.08, name


def test_reverse_seq2seq_flips_source():
    torch.manual_seed(0)
    reverse = ReverseSeq2Seq(100, 50, 16, 32, 4)
    plain = Seq2SeqModel(100, 50, 16, 32, 4)
    reverse.load_state_dict(plain.state_dict())
    src = torch.randint(0, 100, (2, 8))
    decoder_input = torch.randint(0, 50, (2, 6))
    with torch.no_grad():
        reversed_logits = reverse(src, decoder_input)
        plain_logits = plain(src.flip(1), decoder_input)
    assert torch.allclose(reversed_logits, plain_logits)


def test_integration_full_forward_pass():
    torch.manual_seed(0)
    model = Seq2SeqModel(100, 50, 16, 32, 4)
    src = torch.randint(0, 100, (2, 8))
    decoder_input = torch.randint(0, 50, (2, 6))
    logits = model(src, decoder_input)
    assert logits.shape == (2, 6, 50)
    assert torch.isfinite(logits).all()


def test_integration_loss_end_to_end():
    torch.manual_seed(0)
    model = Seq2SeqModel(100, 50, 16, 32, 4)
    src = torch.randint(0, 100, (2, 8))
    decoder_input = torch.randint(0, 50, (2, 6))
    target = torch.randint(1, 50, (2, 6))
    logits = model(src, decoder_input)
    loss = cross_entropy_with_padding(logits, target)
    assert loss.dim() == 0
    assert torch.isfinite(loss)
    assert loss.item() > 0


def test_ensemble_averages_log_probs():
    torch.manual_seed(0)
    models = [Seq2SeqModel(100, 50, 16, 32, 4) for _ in range(2)]
    ensemble = EnsembleModel(models)
    src = torch.randint(0, 100, (2, 8))
    decoder_input = torch.randint(0, 50, (2, 6))
    with torch.no_grad():
        ens_out = ensemble(src, decoder_input)
        single_log_probs = [
            torch.log_softmax(model(src, decoder_input), dim=-1) for model in models
        ]
        expected = torch.stack(single_log_probs, dim=0).mean(dim=0)
    assert torch.allclose(ens_out, expected, atol=1e-6)


def test_count_parameters_small_model():
    torch.manual_seed(0)
    model = Seq2SeqModel(100, 50, 16, 32, 4)
    total = count_parameters(model)
    assert total > 0
    assert model.encoder.embedding.embedding.weight.numel() > 0
    assert model.decoder.embedding.embedding.weight.numel() > 0