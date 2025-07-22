import torch
import torch.nn.functional as F

from data.tokens import EOS, SOS
from model.hypothesis import Hypothesis


@torch.no_grad()
def ensemble_beam_search(models, source, beam_size=12, max_len=100, eos_id=EOS, sos_id=SOS):
    h, c = models[0].encoder(source)[1]
    beam = [Hypothesis(tokens=[sos_id], state=(h, c))]
    finished = []
    for _ in range(max_len):
        if not beam:
            break
        candidates = []
        for hyp in beam:
            token = torch.full((1, 1), hyp.tokens[-1], dtype=torch.long, device=h.device)
            log_probs = []
            for model in models:
                logits, (h2, c2) = model.decoder(token, hyp.state)
                log_probs.append(F.log_softmax(logits[:, -1, :], dim=-1))
            mean_log_probs = torch.stack(log_probs, dim=0).mean(dim=0)[0]
            for token_id in range(mean_log_probs.size(0)):
                extend = hyp.extend(token_id, mean_log_probs[token_id].item(), (h2, c2))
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