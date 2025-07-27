import torch

from data.smoke_test_batch import build_small_dataset
from infer.beam_search import beam_search
from infer.batch_translate import translate_batch
from infer.output_writer import write_translations
from model.factory import ModelConfig, create_model


def end_to_end_smoke_test():
    dataset, en_vocab, fr_vocab = build_small_dataset()
    config = ModelConfig(
        src_vocab_size=len(en_vocab),
        tgt_vocab_size=len(fr_vocab),
        embedding_size=16,
        hidden_size=32,
        num_layers=4,
    )
    model = create_model(config, reverse=False)
    model.eval()
    source = dataset[0]["src"].unsqueeze(0)
    hyps = beam_search(model, source, beam_size=2, max_len=15)
    assert len(hyps) == 2
    translations = translate_batch(model, source, beam_size=2, max_len=15)
    assert len(translations) == 1
    write_translations("outputs/smoke_translations.txt", translations, fr_vocab)
    print("end to end smoke test passed")


if __name__ == "__main__":
    end_to_end_smoke_test()