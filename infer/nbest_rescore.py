import torch
import torch.nn.functional as F

from data.tokens import SOS


@torch.no_grad()
def nbest_rescore(model, source, nbest, baseline_scores=None):
    log_probs = []
    for tokens in nbest:
        context = model.encoder(source)[1]
        decoder_input = torch.cat([
            torch.full((1, 1), SOS, dtype=torch.long),
            torch.tensor(tokens, dtype=torch.long).unsqueeze(0),
        ], dim=1)
        logits, _ = model.decoder(decoder_input, context)
        log_probs_step = F.log_softmax(logits, dim=-1)
        token_log_probs = log_probs_step[0, :-1].gather(
            1, torch.tensor(tokens, dtype=torch.long).unsqueeze(0).T
        ).squeeze(1)
        log_probs.append(token_log_probs.sum().item())
    if baseline_scores is not None:
        combined = [(lstm + baseline) / 2 for lstm, baseline in zip(log_probs, baseline_scores)]
        return combined
    return log_probs