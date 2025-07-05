import torch


def export_model(model, path, src_seq_len=10, tgt_seq_len=8, src_vocab=100, tgt_vocab=50):
    model.eval()
    src = torch.randint(0, src_vocab, (1, src_seq_len), dtype=torch.long)
    decoder_input = torch.randint(0, tgt_vocab, (1, tgt_seq_len), dtype=torch.long)
    torch.jit.save(torch.jit.trace(model, (src, decoder_input)), path)