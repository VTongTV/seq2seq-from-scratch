# implementation summary and lessons learned

## what was built

a from-scratch pytorch implementation of sutskever, vinyals & le 2014.
4-layer lstm encoder-decoder with reversed sources, sgd with
learning rate decay, gradient clipping, beam search, ensembles
and n-best rescoring. about 60 modules across 6 packages.

## what maps to the paper

| paper idea | code |
|------------|------|
| deep lstm 4 layers | `model/lstm_stack.py` |
| last state as context | `model/encoder.py` |
| reverse source | `data/reverse_source.py` |
| sgd lr 0.7 halving | `train/scheduler.py` |
| grad clip norm 5 | `train/grad_clip.py` |
| bucket by length | `data/bucket_sampler.py` |
| beam search | `infer/beam_search.py` |
| ensemble 5 | `infer/ensemble_beam.py` |
| rescoring | `infer/nbest_rescore.py` |

## lessons

1. test shapes before weights. shape bugs cost the most time.
2. clip the normalized gradient, not the raw one. the paper
   divides the gradient by the batch size first.
3. reverse at the token level before padding. reversing a
   padded batch moves padding to the wrong end.
4. the decoder input carries the sos prefix, so logits run
   one step past the target. trim before the loss.
5. brevity penalty is one when the candidate is longer.
   short candidates get the penalty, not long ones.
6. beam hypotheses start with sos. strip it when writing text.

## result

the pipeline trains, decodes and scores end to end on the
tatoeba small set. full wmt14 numbers need the real corpus
and gpu days. the code path is verified by 61 tests.