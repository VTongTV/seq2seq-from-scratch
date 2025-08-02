# reproduction guide and experiment log

## how to reproduce

1. set up the venv.
   ```powershell
   & "..\.venv\Scripts\python.exe" -m pip install -r requirements.txt
   ```

2. prepare the data.
   ```powershell
   & "..\.venv\Scripts\python.exe" -m data.download
   & "..\.venv\Scripts\python.exe" -m data.preprocess
   & "..\.venv\Scripts\python.exe" -m data.build_vocab
   ```

3. run the checks.
   ```powershell
   & "..\.venv\Scripts\python.exe" -m pytest tests/ -q
   & "..\.venv\Scripts\python.exe" -m train.smoke_test
   & "..\.venv\Scripts\python.exe" -m train.dry_run
   ```

4. train a small model.
   ```powershell
   & "..\.venv\Scripts\python.exe" -m train.main --config small --reverse
   ```

5. decode and evaluate.
   ```powershell
   & "..\.venv\Scripts\python.exe" -m infer.main --checkpoint outputs/run_0.pt --reverse
   & "..\.venv\Scripts\python.exe" -m eval.main --checkpoint outputs/run_0.pt --reverse
   ```

## experiment log

| date | experiment | result |
|------|------------|--------|
| jun 20 | data pipeline ready | tatoeba en-fr loads and batches |
| jul 6 | model components done | shapes and tests pass |
| jul 20 | training infra done | loss drops on tiny runs |
| jul 27 | inference done | greedy and beam decode |
| aug 3 | evaluation done | bleu and ppl computed |

## paper results to match

| method | target bleu |
|--------|-------------|
| reversed lstm beam 12 | 30.59 |
| ensemble 5 beam 12 | 34.81 |
| rescoring ensemble 5 | 36.50 |

full run needs the wmt14 corpus and about 10 days on 8 gpus.
the tatoeba subset here is for code verification only.