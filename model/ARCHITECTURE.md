# model architecture

this implementation follows sutskever, vinyals and le
(2014). the model maps a source sentence to a target
sentence with two deep lstms.

## components

- encoder. a 4-layer lstm reads the source sequence.
  it returns the final hidden state as context vector v.
- decoder. a 4-layer lstm generates the target sequence.
  it starts from the encoder context vector.
- context vector. 8000 real numbers. 4 layers, 1000
  units, both h and c.
- output projection. a linear layer over 80k words.
- source reversal. source tokens feed in reverse order.
  this is the key trick that drops test perplexity
  from 5.8 to 4.7.

## flow

1. reverse source tokens.
2. encoder reads reversed source left to right.
3. encoder final (h, c) becomes decoder initial state.
4. decoder emits eos token to mark end.
5. softmax over the full output vocabulary each step.

## rules

- encoder and decoder never share weights.
- no attention. the context vector is fixed length.
- sgd only, no momentum.
- gradient norm clipped at 5.
- lr 0.7, halves every half epoch after epoch 5.