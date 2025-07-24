def write_translations(path, translations, vocab, eos_id=2):
    lines = []
    for tokens in translations:
        words = []
        for token in tokens:
            if token == eos_id:
                break
            words.append(vocab.idx2word.get(token, "<unk>"))
        lines.append(" ".join(words))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")