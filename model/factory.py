from model.config import ModelConfig
from model.reverse_seq2seq import ReverseSeq2Seq
from model.seq2seq import Seq2SeqModel


def create_model(config, reverse=False):
    model_cls = ReverseSeq2Seq if reverse else Seq2SeqModel
    return model_cls(
        src_vocab_size=config.src_vocab_size,
        tgt_vocab_size=config.tgt_vocab_size,
        embedding_size=config.embedding_size,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
    )


def default_config():
    return ModelConfig()