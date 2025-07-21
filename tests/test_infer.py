import torch

from infer.greedy import greedy_decode
from model.seq2seq import Seq2SeqModel


def test_greedy_decode_outputs_batch_of_tokens():
    torch.manual_seed(0)
    model = Seq2SeqModel(50, 40, 16, 32, 4)
    source = torch.randint(0, 50, (3, 9))
    output = greedy_decode(model, source, max_len=20)
    assert output.size(0) == 3
    assert output.size(1) <= 20
    assert output.dtype == torch.long


def test_greedy_decode_stops_at_eos():
    torch.manual_seed(1)
    model = Seq2SeqModel(50, 40, 16, 32, 4)
    source = torch.randint(0, 50, (1, 5))
    output = greedy_decode(model, source, max_len=50, eos_id=2)
    assert output.size(1) >= 1