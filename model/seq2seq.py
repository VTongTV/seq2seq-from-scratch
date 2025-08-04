import torch.nn as nn

from data.tokens import SOS
from model.decoder import DecoderLSTM
from model.encoder import EncoderLSTM
from model.init import uniform_init


class Seq2SeqModel(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, embedding_size, hidden_size, num_layers):
        super().__init__()
        self.encoder = EncoderLSTM(src_vocab_size, embedding_size, hidden_size, num_layers)
        self.decoder = DecoderLSTM(tgt_vocab_size, embedding_size, hidden_size, num_layers)
        uniform_init(self)

    def forward(self, src, decoder_input):
        _, context = self.encoder(src)
        logits, _ = self.decoder(decoder_input, context)
        return logits

    def translate(self, src, max_len=100):
        _, context = self.encoder(src)
        return self.decoder.decode(SOS, context, max_len)