# seq2seq with lstm

pytorch implementation of "sequence to sequence learning with neural networks" (sutskever, vinyals & le 2014).

## what this is

a 4-layer deep lstm that maps source sentences to target sentences. the encoder reads the reversed source and its final hidden state becomes the context vector v. the decoder starts from v and generates the target word by word. no attention. separate encoder and decoder lstms.

## model

| component | detail |
|-----------|--------|
| encoder | 4-layer lstm over the reversed source |
| decoder | 4-layer lstm seeded with the encoder state |
| context | 8000 real numbers (4 x 1000 x 2 for h and c) |
| softmax | full softmax over 80000 target words |
| parameters | about 384m at full scale |

## results from the paper

| method | bleu (ntst14) |
|--------|---------------|
| forward lstm, beam 12 | 26.17 |
| reversed lstm, beam 12 | 30.59 |
| ensemble of 5, beam 12 | 34.81 |
| rescoring ensemble of 5 | 36.50 |

reversing the source drops test perplexity from 5.8 to 4.7.

## folders

| folder | purpose |
|--------|---------|
| `data/` | tokenization, vocab, batching |
| `model/` | encoder, decoder, lstm, ensemble |
| `train/` | sgd, lr schedule, checkpointing |
| `infer/` | greedy, beam search, rescoring |
| `eval/` | bleu, perplexity, paper tables |
| `viz/` | pca, plots |
| `experiment/` | forward vs reverse, beam sweep |

## quick start

```powershell
& "..\.venv\Scripts\python.exe" -m pytest tests/ -q
& "..\.venv\Scripts\python.exe" -m train.smoke_test
& "..\.venv\Scripts\python.exe" -m train.dry_run
& "..\.venv\Scripts\python.exe" -m infer.end_to_end
```

## links

- [data pipeline](data/README.md)
- [training](train/README.md)
- [inference](infer/README.md)