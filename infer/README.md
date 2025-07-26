# inference

decode translations with greedy or beam search.

## run inference

```powershell
& "..\.venv\Scripts\python.exe" -m infer.main --checkpoint outputs/run_0.pt --reverse --beam-size 12
```

## decoding methods

| method | file | note |
|--------|------|------|
| greedy | `infer/greedy.py` | one best token per step |
| beam search | `infer/beam_search.py` | keeps top k hypotheses |
| length norm | `infer/beam_length_norm.py` | divides score by length alpha |
| ensemble beam | `infer/ensemble_beam.py` | averages model log probs |
| n-best rescore | `infer/nbest_rescore.py` | reranks baseline 1000-best list |

## paper mapping

| paper method | our code |
|--------------|----------|
| beam size 1 | `beam_search(beam_size=1)` |
| beam size 2 | `beam_search(beam_size=2)` |
| beam size 12 | `beam_search(beam_size=12)` |
| ensemble of 5 | `ensemble_beam_search(models, ...)` |
| rescoring | `nbest_rescore(model, source, nbest, baselines)` |

## usage in code

```python
from infer.beam_search import beam_search

hyps = beam_search(model, source, beam_size=12, max_len=100)
best = hyps[0]
print(best.tokens, best.log_prob)
```

## notes

- the top hypothesis is `hyps[0]` after sorting.
- tokens include `<SOS>` at the start. strip it before writing output.
- stop the sentence at the `<EOS>` token when mapping to words.

Link to the training pipeline: [train README](../train/README.md).