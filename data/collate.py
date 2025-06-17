import torch

from data.tokens import PAD, SOS


def collate_fn(batch):
    src = [item["src"] for item in batch]
    tgt = [item["tgt"] for item in batch]
    src_lens = torch.tensor([len(s) for s in src])
    tgt_lens = torch.tensor([len(t) for t in tgt])
    src_padded = torch.nn.utils.rnn.pad_sequence(src, batch_first=True, padding_value=PAD)
    tgt_padded = torch.nn.utils.rnn.pad_sequence(tgt, batch_first=True, padding_value=PAD)
    source = torch.full((len(batch), 1), SOS, dtype=torch.long)
    decoder_input = torch.cat([source, tgt_padded], dim=1)
    return {
        "src": src_padded,
        "tgt": tgt_padded,
        "decoder_input": decoder_input,
        "src_len": src_lens,
        "tgt_len": tgt_lens,
    }