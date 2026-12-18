from pathlib import Path

class CharTokenizer:
    def __init__(self, text) -> None:
        vocab = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(vocab)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        
    def encode(self, s) -> list:
        return [self.stoi[ch] for ch in s]

    def decode(self, l) -> str:
        list_of_chars = [self.itos[i] for i in l]
        return ''.join(list_of_chars)
