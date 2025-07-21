import torch

from data.tokens import EOS, SOS


@torch.no_grad()
def greedy_decode(model, source, max_len=100, eos_id=EOS):
    context = model.encoder(source)[1]
    token = torch.full((source.size(0), 1), SOS, dtype=torch.long, device=source.device)
    outputs = []
    for _ in range(max_len):
        logits, _ = model.decoder(token, context)
        next_token = logits.argmax(dim=-1)
        outputs.append(next_token)
        token = next_token
        if (next_token == eos_id).all():
            break
    return torch.cat(outputs, dim=1)