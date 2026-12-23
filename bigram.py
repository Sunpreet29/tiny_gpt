from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizer import CharTokenizer

input_file_path = Path(__file__).parent / "data" / "input.txt"

batch_size = 4   # B: windows per batch
block_size = 8   # T: characters per window

# A. text -> tokenizer -> data tensor (1D, dtype long)
text = input_file_path.read_text(encoding='UTF-8')
tok = CharTokenizer(text)
data = torch.tensor(tok.encode(text), dtype=torch.long)
V = len(tok.stoi)

# B. split 90/10 by slicing
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# C. random windows
def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(0, len(d) - block_size, (batch_size,))      # B random start positions
    x = torch.stack([d[i:i+block_size] for i in ix])          # each (T,) -> stacked (B, T)
    y = torch.stack([d[i+1:i+block_size+1] for i in ix])          # same windows, shifted by 1
    return x, y

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)

        if targets is None:
            loss = None

        else:
            B, T, C = logits.shape
            x = logits.view(B*T, C)
            y = targets.view(B*T)
            loss = F.cross_entropy(x, y)
        return logits, loss

if __name__ == "__main__":
    model = BigramLanguageModel(V)
    x, y = get_batch("train")
    logits, loss = model(x, y)
    lr = 1e-2
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_training_steps = 3000
    for i in range(n_training_steps):
        x, y = get_batch("train")
        logits, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        if i%100 == 0:
            print(f"The loss at {i}th iteration is: {loss.item()}.")
        optimizer.step()
