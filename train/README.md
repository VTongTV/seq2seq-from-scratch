# training

train the seq2seq model following sutskever, vinyals & le 2014.

## run training

```powershell
& "..\.venv\Scripts\python.exe" -m train.main --config small --reverse
```

## configs

| config | note |
|--------|------|
| small | small quick test model |
| medium | middle sized model |
| full | paper scale 384m params |

## hyperparameters

| name | value | note |
|------|-------|------|
| optimizer | sgd | no momentum |
| learning rate | 0.7 | fixed till epoch 5 |
| lr decay | halve | every half epoch after epoch 5 |
| grad clip | 5 | clip on normalized gradient |
| batch size | 128 | gradient divided by 128 |

## pipeline

1. `train.main` parses args and builds model.
2. `train.train_epoch` iterates loader batches.
3. `train.train_step` does forward, loss, backward, clip, step.
4. `train.scheduler` halves lr after epoch 5.
5. `train.checkpoint` saves state for resume.
6. `train.multi_run` trains ensemble models.

## checks

```powershell
& "..\.venv\Scripts\python.exe" -m train.smoke_test
& "..\.venv\Scripts\python.exe" -m pytest tests/test_train.py -q
```

## notes

- reverse the source sentence (paper shows 5.8 to 4.7 ppl gain).
- gradient clip threshold 5 on the normalized gradient.
- ensemble runs differ by seed. this gives diversity.

Link to the data pipeline: [data README](../data/README.md).