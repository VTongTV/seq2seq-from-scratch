# seq2seq with lstm

pytorch implementation of "sequence to sequence learning with neural networks" (sutskever, vinyals & le 2014). paper: arxiv 1409.3215.

## what this does

a deep lstm reads a source sentence, compresses it into a fixed-length vector, and a second deep lstm generates the target sentence from that vector. no attention mechanism. no transformer. the only link between encoder and decoder is the final hidden state — 8000 real numbers.

the key trick: the encoder reads the source sentence in reverse order. this puts the first source word near the first target word, which makes it easier for sgd to learn the mapping. test perplexity drops from 5.8 to 4.7. test bleu rises from 26.17 to 30.59.

## architecture

![architecture](assets/architecture.svg)

the model has two separate 4-layer lstms. the encoder reads the reversed source token by token. after the last token, the encoder's hidden state (h and c for all 4 layers) becomes the decoder's initial hidden state. the decoder then generates the target sequence one token at a time. the decoder stops when it produces the end-of-sentence token.

the total model has about 384 million parameters. of these, 64 million are recurrent connections (32m encoder + 32m decoder). the remaining 320m come from embeddings and the output projection layer.

| component | detail |
|-----------|--------|
| encoder | 4-layer lstm, reads reversed source |
| decoder | 4-layer lstm, seeded with encoder state |
| context vector | 8000 real numbers (4 layers x 1000 units x 2 for h and c) |
| output projection | linear layer maps hidden state to 80000 target words |
| softmax | full softmax over all 80000 words at each step |
| embeddings | separate embeddings for encoder and decoder, no weight sharing |
| parameters | about 384m at full scale |

### lstm cell

![lstm cell](assets/lstm-cell.svg)

each lstm layer uses the graves 2013 formulation: input gate, forget gate, output gate, and cell state. pytorch's `nn.LSTM` implements this formulation. the hand-rolled `LSTMCell` in `model/lstm_cell.py` matches pytorch output to within floating-point tolerance.

## source reversal

![source reversal](assets/source-reversal.svg)

instead of mapping a, b, c to alpha, beta, gamma, the model maps c, b, a to alpha, beta, gamma. the first source word "a" ends up next to the first target word "alpha" in the computation graph. this short path makes optimization easier.

the effect is large. on wmt14 english-to-french:

| direction | test perplexity | test bleu |
|-----------|----------------|-----------|
| forward (a,b,c → alpha,beta,gamma) | 5.8 | 26.17 |
| reversed (c,b,a → alpha,beta,gamma) | 4.7 | 30.59 |

the `ReverseSeq2Seq` model in `model/reverse_seq2seq.py` applies this reversal automatically.

## context transfer

![context transfer](assets/context-transfer.svg)

the encoder's final hidden state transfers to the decoder as its initial hidden state. this is the entire mechanism that connects source and target. the transfer moves all 8 state tensors (4 layers x 2 for h and c):

```
encoder final state → decoder initial state
  (h_1, c_1)          (h_1, c_1)
  (h_2, c_2)          (h_2, c_2)
  (h_3, c_3)          (h_3, c_3)
  (h_4, c_4)          (h_4, c_4)
```

the function `transfer_encoder_state()` in `model/state_transfer.py` does this.

## training

![training](assets/training.svg)

### optimizer

sgd with no momentum. initial learning rate is 0.7. after epoch 5, the learning rate halves every half-epoch. total training runs for 7.5 epochs.

```
epoch 0.0 – 5.0:  lr = 0.7
epoch 5.0 – 5.5:  lr = 0.35
epoch 5.5 – 6.0:  lr = 0.175
epoch 6.0 – 6.5:  lr = 0.0875
epoch 6.5 – 7.0:  lr = 0.04375
epoch 7.0 – 7.5:  lr = 0.021875
```

the `HalvingScheduler` in `train/scheduler.py` implements this schedule.

### gradient clipping

for each batch, the code divides the gradient by 128 (the batch size). then it computes the l2 norm. if the norm exceeds 5, the code scales the gradient down so the norm equals 5. this prevents exploding gradients in the deep recurrent network.

```python
# pseudo-code
g = g / 128          # divide by batch size
s = ||g||_2          # compute l2 norm
if s > 5:
    g = (5 * g) / s  # scale down
```

see `train/grad_clip.py` for the implementation.

### initialization

all lstm parameters start with a uniform distribution between -0.08 and 0.08. this applies to all weight matrices and bias vectors. see `model/init.py`.

### bucketing by length

sentences have different lengths. most are 20-30 tokens but some exceed 100. the `BucketBatchSampler` groups sentences of similar length into the same minibatch. this reduces wasted padding and gives a 2x speedup.

### training commands

```powershell
# smoke test: tiny model, 2 steps
& "..\.venv\Scripts\python.exe" -m train.smoke_test

# dry run: small model, 2 epochs on toy data
& "..\.venv\Scripts\python.exe" -m train.dry_run

# full training: single model
& "..\.venv\Scripts\python.exe" -m train.main --epochs 7.5 --lr 0.7 --reverse

# ensemble: 5 models with different seeds
& "..\.venv\Scripts\python.exe" -m train.multi_run --num-runs 5

# resume from checkpoint
& "..\.venv\Scripts\python.exe" -m train.main --resume
```

### additional training features

| feature | file | purpose |
|---------|------|---------|
| mixed precision (amp) | `train/amp.py` | faster training on gpu with tensor cores |
| gradient accumulation | `train/grad_accum.py` | simulate larger batch sizes |
| learning rate finder | `train/lr_finder.py` | sweep lr to find a good starting value |
| early stopping | `train/early_stop.py` | stop when val loss stops decreasing |
| tensorboard logging | `train/tensorboard.py` | track loss, lr, grad norms |
| gradient monitoring | `train/grad_monitor.py` | detect vanishing or exploding gradients |
| loss smoothing | `train/loss_smooth.py` | exponential moving average of training loss |
| overfit test | `train/overfit_test.py` | overfit one batch to verify the model can learn |
| data parallel | `train/parallel.py` | wrap model in nn.DataParallel |
| sample output | `train/sample_output.py` | decode and print one translation during training |
| resume | `train/resume.py` | find and load the latest checkpoint |

## inference

### greedy decoding

the decoder picks the highest-probability token at each step. it stops when it produces eos. beam size 1. see `infer/greedy.py`.

### beam search

![beam search](assets/beam-search.svg)

maintain b partial hypotheses. at each step, extend each hypothesis with every word in the vocabulary. keep only the b most likely by log probability. remove a hypothesis from the beam when it produces eos.

| beam size | effect |
|-----------|--------|
| 1 | greedy. still performs well. |
| 2 | gives most of the benefit over greedy. |
| 12 | gives the best results in the paper. |

the implementation in `infer/beam_search.py` uses left-to-right beam search. `infer/beam_length_norm.py` adds length normalization.

### ensemble decoding

![ensemble](assets/ensemble.svg)

train 5 lstms that differ in their random initializations and in the random order of minibatches. at each decoding step, average the log probabilities from all 5 models. this is the method that achieves 34.81 bleu.

see `model/ensemble.py` and `infer/ensemble_beam.py`.

### n-best rescoring

compute the log probability of every hypothesis in a baseline system's 1000-best list with the lstm. take an even average of the lstm score and the baseline score. an ensemble of 5 reversed lstms achieves 36.5 bleu this way.

see `infer/nbest_rescore.py`.

### inference commands

```powershell
# greedy decode
& "..\.venv\Scripts\python.exe" -m infer.main --checkpoint outputs/model.pt --beam-size 1

# beam search (beam 12)
& "..\.venv\Scripts\python.exe" -m infer.main --checkpoint outputs/model.pt --beam-size 12

# ensemble beam search
& "..\.venv\Scripts\python.exe" -m infer.main --checkpoint outputs/model1.pt outputs/model2.pt outputs/model3.pt outputs/model4.pt outputs/model5.pt

# interactive translate
& "..\.venv\Scripts\python.exe" -m infer.interactive

# compare beam sizes
& "..\.venv\Scripts\python.exe" -m infer.beam_compare

# benchmark decode speed
& "..\.venv\Scripts\python.exe" -m infer.benchmark
```

## evaluation

### results from the paper

decoded results (table 1 — wmt14 english to french):

| method | test bleu (ntst14) |
|--------|-------------------|
| single forward lstm, beam 12 | 26.17 |
| single reversed lstm, beam 12 | 30.59 |
| ensemble of 5 reversed lstms, beam 1 | 33.00 |
| ensemble of 2 reversed lstms, beam 12 | 33.27 |
| ensemble of 5 reversed lstms, beam 2 | 34.50 |
| ensemble of 5 reversed lstms, beam 12 | **34.81** |

rescoring results (table 2 — wmt14 english to french):

| method | test bleu (ntst14) |
|--------|-------------------|
| baseline system (wmt14) | 33.30 |
| cho et al. | 34.54 |
| best wmt14 result | 37.0 |
| rescoring with single forward lstm | 35.61 |
| rescoring with single reversed lstm | 35.85 |
| rescoring with ensemble of 5 reversed lstms | **36.5** |

### evaluation commands

```powershell
# compute bleu
& "..\.venv\Scripts\python.exe" -m eval.main --translations outputs/hypotheses.txt --references data/wmt14/test.fr

# compute perplexity
& "..\.venv\Scripts\python.exe" -m eval.perplexity --checkpoint outputs/model.pt

# print paper table 1
& "..\.venv\Scripts\python.exe" -m eval.table1

# print paper table 2
& "..\.venv\Scripts\python.exe" -m eval.table2
```

## data pipeline

![data pipeline](assets/data-pipeline.svg)

raw text passes through these stages:

1. **tokenize** — split on whitespace. lowercase. english and french use separate tokenizers. the french tokenizer splits on apostrophes (l'arbre → l' arbre).
2. **build vocabulary** — count words in the training set. keep the top 160000 for english and the top 80000 for french. map each word to an integer id.
3. **add special tokens** — pad (0), sos (1), eos (2), unk (3). every sentence ends with eos. the decoder input starts with sos.
4. **reverse source** — flip the token order in the source sentence. target stays in normal order.
5. **filter by length** — drop pairs that exceed the maximum length.
6. **bucket by length** — group sentences of similar length into the same minibatch. reduces wasted padding. gives a 2x speedup.
7. **pad and batch** — pad all sequences in a batch to the length of the longest sequence. batch size is 128.

### data commands

```powershell
# build vocabularies from training data
& "..\.venv\Scripts\python.exe" -m data.build_vocab --src data/train.en --tgt data/train.fr --src-vocab 160000 --tgt-vocab 80000

# preprocess a parallel corpus
& "..\.venv\Scripts\python.exe" -m data.preprocess --src data/train.en --tgt data/train.fr

# print data statistics
& "..\.venv\Scripts\python.exe" -m data.statistics --src data/train.en --tgt data/train.fr
```

### special tokens

| id | symbol | purpose |
|----|--------|---------|
| 0 | pad | padding. the loss function ignores pad positions. |
| 1 | sos | start of sentence. the decoder input begins with this. |
| 2 | eos | end of sentence. the decoder stops when it produces this. |
| 3 | unk | unknown word. replaces any word not in the vocabulary. |

## diagrams

| diagram | what it shows |
|---------|---------------|
| ![architecture](assets/architecture.svg) | encoder-decoder bottleneck. source words flow in, target words flow out |
| ![lstm cell](assets/lstm-cell.svg) | lstm gate mechanics. conveyor belt with gates as valves |
| ![source reversal](assets/source-reversal.svg) | why reversing the source helps. short paths from input to output |
| ![training](assets/training.svg) | lr metronome and gradient clip pressure valve |
| ![beam search](assets/beam-search.svg) | tree growth with pruning and eos blooms |
| ![ensemble](assets/ensemble.svg) | 5 wave generators mixing into one output |
| ![context transfer](assets/context-transfer.svg) | 8 state bars sliding from encoder to decoder |
| ![data pipeline](assets/data-pipeline.svg) | factory assembly line from raw text to gpu tensors |

## configuration

all constants live in `config.py`. do not hardcode them elsewhere.

| constant | value | meaning |
|----------|-------|---------|
| `NUM_LAYERS` | 4 | number of lstm layers |
| `HIDDEN_SIZE` | 1000 | hidden units per lstm layer |
| `EMBEDDING_SIZE` | 1000 | word embedding dimension |
| `INPUT_VOCAB_SIZE` | 160000 | source language vocabulary (english) |
| `OUTPUT_VOCAB_SIZE` | 80000 | target language vocabulary (french) |
| `BATCH_SIZE` | 128 | sequences per gradient batch |
| `GRAD_CLIP_NORM` | 5 | gradient norm clipping threshold |
| `LEARNING_RATE` | 0.7 | initial sgd learning rate |
| `LR_DECAY_START_EPOCH` | 5 | epoch after which lr halves |
| `LR_HALFLIFE_EPOCHS` | 0.5 | halve lr every half-epoch |
| `TOTAL_EPOCHS` | 7.5 | total training epochs |
| `INIT_RANGE` | 0.08 | uniform init between -0.08 and 0.08 |
| `BEAM_SIZE` | 12 | beam search width |
| `ENSEMBLE_SIZE` | 5 | number of models in ensemble |

the `ModelConfig` dataclass in `model/config.py` wraps these into a validated object. presets `small_config()`, `medium_config()`, and `full_config()` give scaled-down versions for testing.

## project structure

```
seq2seq/
├── config.py              # all architecture and training constants
├── requirements.txt       # python dependencies
├── assets/                # svg diagrams
├── data/                  # tokenization, vocab, batching, bucketing
│   ├── tokens.py          # special token ids (pad=0, sos=1, eos=2, unk=3)
│   ├── vocabulary.py      # word ↔ index bidirectional mapping
│   ├── build_vocab.py     # build vocab from training data
│   ├── dataset.py         # TranslationDataset (pytorch Dataset)
│   ├── collate.py         # pad and batch collation function
│   ├── bucket_sampler.py  # group similar-length sentences
│   ├── reverse_source.py  # flip source token order
│   ├── preprocess.py      # tokenize, load pairs
│   ├── split.py           # train/val/test split
│   ├── filter_length.py   # drop long sentences
│   ├── statistics.py      # dataset statistics
│   ├── dataloader.py      # get_dataloader() convenience function
│   ├── serialize_vocab.py # save/load vocab as json
│   └── smoke_test_batch.py# synthetic 200-pair toy dataset
├── model/                 # encoder, decoder, lstm, ensemble
│   ├── embedding.py       # Embedding with uniform init
│   ├── lstm_cell.py       # hand-rolled LSTMCell (graves 2013)
│   ├── lstm_stack.py      # multi-layer LSTM
│   ├── encoder.py         # EncoderLSTM
│   ├── decoder.py         # DecoderLSTM with output projection
│   ├── seq2seq.py         # Seq2SeqModel (encoder → decoder)
│   ├── reverse_seq2seq.py # ReverseSeq2Seq (flips source)
│   ├── loss.py            # cross-entropy ignoring pad
│   ├── init.py            # uniform init in [-0.08, 0.08]
│   ├── beam_node.py       # beam search tree node
│   ├── hypothesis.py      # decode hypothesis
│   ├── ensemble.py        # EnsembleModel (average log-probs)
│   ├── config.py          # ModelConfig dataclass
│   ├── configs.py         # small/medium/full presets
│   ├── factory.py         # create_model()
│   ├── count.py           # parameter count
│   ├── summary.py         # parameter table
│   ├── persist.py         # save/load state dict
│   ├── output_projection.py # linear hidden → vocab
│   ├── state_transfer.py  # encoder state → decoder
│   ├── context.py         # extract encoder context
│   ├── config_validation.py # assert paper constants
│   ├── checkpointing.py   # gradient checkpointing
│   ├── benchmark.py       # forward pass timing
│   ├── grad_flow.py       # gradient flow diagnostics
│   └── export_model.py    # torch.jit.trace export
├── train/                 # training loop, optimizer, scheduler
│   ├── grad_clip.py       # normalize + clip gradients
│   ├── optimizer.py       # sgd, no momentum
│   ├── scheduler.py       # lr halving schedule
│   ├── train_step.py      # single training step
│   ├── train_epoch.py     # one epoch loop
│   ├── loop.py            # full training loop
│   ├── checkpoint.py      # save/load checkpoints
│   ├── args.py            # training argparse
│   ├── main.py            # training cli entry point
│   ├── multi_run.py       # train ensemble members
│   ├── amp.py             # mixed precision
│   ├── grad_accum.py      # gradient accumulation
│   ├── lr_finder.py       # learning rate sweep
│   ├── early_stop.py      # patience-based stopping
│   ├── tensorboard.py     # tensorboard logging
│   ├── grad_monitor.py    # gradient norm tracking
│   ├── loss_smooth.py     # exponential moving average
│   ├── overfit_test.py    # overfit one batch
│   ├── smoke_test.py      # 2-step sanity check
│   ├── dry_run.py         # 2-epoch end-to-end test
│   ├── parallel.py        # data parallel wrapper
│   ├── progress.py        # terminal progress bar
│   ├── sample_output.py   # decode during training
│   ├── resume.py          # resume from checkpoint
│   ├── time_estimate.py   # eta tracking
│   ├── reverse_mode.py    # training with source reversal
│   ├── forward_mode.py    # training without reversal
│   ├── comparison_table.py # paper-style bleu table
│   ├── batch_sampler.py   # length-sorted batch sampler
│   ├── curve_plot.py      # matplotlib loss curves
│   ├── seed.py            # reproducibility seeding
│   ├── verify.py          # checkpoint integrity check
│   └── integration.py     # training pipeline smoke test
├── infer/                 # decoding, beam search, rescoring
│   ├── greedy.py          # argmax decode
│   ├── beam_search.py     # left-to-right beam search
│   ├── beam_length_norm.py # length-penalized beam search
│   ├── ensemble_beam.py   # ensemble beam search
│   ├── nbest_rescore.py   # n-best list rescoring
│   ├── main.py            # inference cli entry point
│   ├── args.py            # inference argparse
│   ├── batch_translate.py # batch decoding
│   ├── output_writer.py   # tokens → words file
│   ├── interactive.py     # translate from terminal
│   ├── benchmark.py       # decode speed timing
│   ├── beam_compare.py    # compare beam sizes
│   ├── model_compare.py   # single vs ensemble
│   ├── end_to_end.py      # decode pipeline smoke test
│   └── integration.py     # train-then-decode smoke test
├── eval/                  # bleu, perplexity, paper tables
│   ├── bleu.py            # corpus bleu wrapper
│   ├── corpus_bleu.py     # corpus-level bleu with brevity penalty
│   ├── sentence_bleu.py   # sentence-level bleu
│   ├── perplexity.py      # exp of val loss
│   ├── table1.py          # paper table 1 (decoded bleu)
│   ├── table2.py          # paper table 2 (rescoring bleu)
│   ├── main.py            # eval cli entry point
│   └── args.py            # eval argparse
├── viz/                   # visualizations
│   ├── pca_hidden.py      # pca of encoder hidden states
│   ├── sentence_embedding.py # top-layer hidden vector
│   ├── voice_compare.py   # active vs passive scatter
│   ├── length_plot.py     # bleu vs sentence length
│   ├── rarity_plot.py     # bleu vs word rarity
│   └── training_curve.py  # loss curve from csv
├── experiment/            # controlled experiments
│   ├── runner.py          # experiment drivers
│   ├── forward_vs_reverse.py # forward vs reversed comparison
│   └── beam_sweep.py      # beam size sweep (1, 2, 5, 12)
├── utils/                 # shared utilities
│   ├── paths.py           # project root, data dir, outputs dir
│   ├── logging.py         # stream + file logging
│   └── seed.py            # random/numpy/torch seeding
└── tests/                 # pytest suite (61 tests)
    ├── test_data.py       # tokenization, vocab, reversal, collation, bucketing
    ├── test_model.py       # shapes, init, loss, ensemble, integration
    ├── test_train.py       # gradient clipping, lr schedule, checkpoints
    ├── test_infer.py       # greedy, beam, ensemble beam, rescoring
    └── test_eval.py       # bleu, corpus bleu
```

## quick start

```powershell
# run all tests
& "..\.venv\Scripts\python.exe" -m pytest tests/ -v

# smoke test (tiny model, 2 steps)
& "..\.venv\Scripts\python.exe" -m train.smoke_test

# dry run (small model, 2 epochs)
& "..\.venv\Scripts\python.exe" -m train.dry_run

# end-to-end decode test
& "..\.venv\Scripts\python.exe" -m infer.end_to_end
```

## dependencies

```
torch>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
tensorboard>=2.13.0
pytest>=7.4.0
```

install with: `pip install -r requirements.txt`

use the python interpreter at `..\.venv\Scripts\python.exe` for all commands.

## design decisions

### what matches the paper

- 4-layer deep lstm with 1000 hidden units per layer
- separate encoder and decoder lstms with no shared weights
- source sentence reversal (c,b,a → alpha,beta,gamma)
- full softmax over 80000 target words (no sampled or hierarchical softmax)
- sgd with no momentum, learning rate 0.7
- learning rate halves every half-epoch after epoch 5
- gradient clipping at norm 5 after dividing by batch size 128
- uniform initialization between -0.08 and 0.08
- beam search with widths 1, 2, and 12
- ensemble of 5 models with averaged log probabilities
- n-best rescoring with even average of lstm and baseline scores
- end-of-sentence token to define distributions over all sequence lengths
- bucketing by sentence length for 2x speedup

### what differs from the paper

- single gpu instead of 8-gpu parallelism (the paper ran each lstm layer on a separate gpu)
- gradient checkpointing as an option to trade compute for memory
- mixed precision (amp) for faster training on modern gpus
- gradient accumulation to simulate larger batch sizes
- lr finder as a diagnostic tool (the paper uses a fixed schedule)

## prohibitions

these rules come from the paper. do not violate them.

- no attention mechanism — the model uses a fixed context vector
- no shared weights between encoder and decoder — separate lstms with separate parameters
- no optimizer other than sgd — the paper uses sgd without momentum
- no sampled or hierarchical softmax — the paper uses naive softmax over the full vocabulary
- no skipping source reversal — reversal improves perplexity from 5.8 to 4.7
- no omitting the eos token — eos defines distributions over all sequence lengths
- no initialization outside [-0.08, 0.08] — the paper specifies uniform init in this range
- no fewer than 4 lstm layers — the paper uses deep 4-layer lstms
- no hardcoding dimensions outside config.py — all constants are centralized
- no data loading from urls at runtime — data must exist locally
- no transformer-based models — this is a pure lstm seq2seq implementation
- no pre-built seq2seq from any library — implement from scratch with nn.module primitives