from model.seq2seq import Seq2SeqModel


class TiedEmbeddingSeq2Seq(Seq2SeqModel):
    def __init__(self, vocab_size, embedding_size, hidden_size, num_layers):
        super().__init__(vocab_size, vocab_size, embedding_size, hidden_size, num_layers)
        self.decoder.out_proj.weight = self.decoder.embedding.embedding.weight