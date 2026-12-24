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

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        # idx: (B, T) ids of the text so far
        for _ in range(max_new_tokens):
            logits, _ = self(idx)                # (B, T, V)
            logits = logits[:, -1, :]           # last position only -> (B, V)
            probs = F.softmax(logits, dim=-1)       # (B, V)
            idx_next = torch.multinomial(probs, num_samples=1)   # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)   # (B, T+1)
        return idx


@torch.no_grad()
def estimate_loss(model, eval_iters=200):
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    model = BigramLanguageModel(V)
    lr = 1e-2
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    n_training_steps = 3000
    eval_interval = 100
    
    for i in range(n_training_steps):
        x, y = get_batch("train")
        logits, loss = model(x, y)
        loss.backward()
        optimizer.step()
        
        if i % eval_interval == 0 or i == n_training_steps - 1:
            losses = estimate_loss(model)
            print(f"Step {i:4d} | Train loss: {losses['train']:.4f} | Val loss: {losses['val']:.4f}")        
        optimizer.zero_grad()

    model.eval()
    context = torch.zeros((1, 1), dtype=torch.long)    # start from id 0
    out = model.generate(context, max_new_tokens=300)
    print(tok.decode(out[0].tolist()))
