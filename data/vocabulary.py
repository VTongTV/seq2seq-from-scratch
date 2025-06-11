from data.tokens import EOS, PAD, SOS, UNK, EOS_TOKEN, PAD_TOKEN, SOS_TOKEN, UNK_TOKEN


class Vocabulary:
    def __init__(self):
        self.word2idx = {}
        self.idx2word = {}
        self._add_special(PAD, PAD_TOKEN)
        self._add_special(SOS, SOS_TOKEN)
        self._add_special(EOS, EOS_TOKEN)
        self._add_special(UNK, UNK_TOKEN)

    def _add_special(self, idx, token):
        self.word2idx[token] = idx
        self.idx2word[idx] = token

    def add_word(self, word):
        if word not in self.word2idx:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word
        return self.word2idx[word]

    def lookup(self, word):
        return self.word2idx.get(word, UNK)

    def __len__(self):
        return len(self.word2idx)