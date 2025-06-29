from model.seq2seq import Seq2SeqModel


class ReverseSeq2Seq(Seq2SeqModel):
    def forward(self, src, decoder_input):
        return super().forward(src.flip(1), decoder_input)

    def translate(self, src, max_len=100):
        return super().translate(src.flip(1), max_len)