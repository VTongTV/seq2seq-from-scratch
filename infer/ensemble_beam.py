import torch
import torch.nn.functional as F

from data.tokens import EOS, SOS
from model.hypothesis import Hypothesis


@torch.no_grad()
def ensemble_beam_search(models, source, beam_size=12, max_len=100, eos_id=EOS, sos_id=SOS):
    states = [(h, c) for h, c in [model.encoder(source)[1] for model in models]]
    device = states[0][0].device
    beam = [Hypothesis(tokens=[sos_id], states=states)]
    finished = []
    for _ in range(max_len):
        if not beam:
            break
        candidates = []
        for hyp in beam:
            token = torch.full((1, 1), hyp.tokens[-1], dtype=torch.long, device=device)
            log_probs = []
            next_states = []
            for model, (h, c) in zip(models, hyp.states):
                logits, (h2, c2) = model.decoder(token, (h, c))
                log_probs.append(F.log_softmax(logits[:, -1, :], dim=-1))
                next_states.append((h2, c2))
            mean_log_probs = torch.stack(log_probs, dim=0).mean(dim=0)[0]
            for token_id in range(mean_log_probs.size(0)):
                extend = hyp.extend(
                    token_id, mean_log_probs[token_id].item(), next_states[0], states=next_states
                )
                candidates.append(extend)
        candidates.sort(key=lambda c: c.log_prob, reverse=True)
        beam = []
        for cand in candidates:
            if cand.tokens[-1] == eos_id:
                finished.append(cand)
            else:
                beam.append(cand)
            if len(finished) >= beam_size and len(beam) >= beam_size:
                break
        beam = beam[:beam_size]
        if len(finished) >= beam_size:
            break
    finished += beam
    finished.sort(key=lambda c: c.log_prob, reverse=True)
    return finished[:beam_size]