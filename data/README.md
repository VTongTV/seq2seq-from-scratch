# data pipeline

the data pipeline turns raw sentence pairs into model-ready batches.

## steps

1. acquire the raw corpus.
   ```powershell
   & "..\.venv\Scripts\python.exe" -m data.download
   ```
   this puts `tatoeba_en_fr.txt` in `data/tatoeba/`.

2. tokenize and split.
   ```powershell
   & "..\.venv\Scripts\python.exe" -m data.preprocess
   ```
   this writes tokenized pairs to `data/processed/train.txt`.

3. build the vocabularies.
   ```powershell
   & "..\.venv\Scripts\python.exe" -m data.build_vocab --input data/processed/train.txt --output data/processed/src_vocab.json --max-size 160000
   & "..\.venv\Scripts\python.exe" -m data.build_vocab --input data/processed/train.txt --output data/processed/tgt_vocab.json --max-size 80000
   ```

4. split into train, val, test.
   ```powershell
   & "..\.venv\Scripts\python.exe" -c "from data.split import split_pairs; from data.preprocess import load_pairs, write_tokenized; pairs = load_pairs('data/processed/train.txt'); train, val, test = split_pairs(pairs); write_tokenized(train, 'data/processed/train_split.txt'); write_tokenized(val, 'data/processed/val.txt'); write_tokenized(test, 'data/processed/test.txt')"
   ```

## usage in code

```python
from data.vocabulary import Vocabulary
from data.dataset import TranslationDataset
from data.dataloader import get_dataloader
from data.serialize_vocab import load_vocab

src_vocab = load_vocab("data/processed/src_vocab.json")
tgt_vocab = load_vocab("data/processed/tgt_vocab.json")
dataset = TranslationDataset(src_vocab, tgt_vocab, pairs, reverse=True)
loader = get_dataloader(dataset, batch_size=128, shuffle=True)
```

## notes

- the tokenizers lowercase text and append `<EOS>`.
- the collate fn pads to batch max length and prepends `<SOS>` for the decoder.
- the bucket sampler groups similar lengths to cut padding waste.
