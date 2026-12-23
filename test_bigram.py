from pathlib import Path
import pytest
import torch

if not (Path(__file__).parent / "data" / "input.txt").exists():
    pytest.skip("data/input.txt missing", allow_module_level=True)

from bigram import data, train_data, val_data, get_batch, batch_size, block_size, BigramLanguageModel, V

def test_data_tensor():
    # dtype is torch.long, data is 1D
    assert data.dtype == torch.long and data.ndim == 1

def test_split_lengths():
    # len(train_data) + len(val_data) == len(data)
    assert len(train_data) + len(val_data) == len(data)

def test_batch_shapes():
    x, y = get_batch(split="train")
    assert x.shape == y.shape == (batch_size, block_size)

def test_val_batch():
    x, y = get_batch(split="val")
    assert x.shape == y.shape == (batch_size, block_size)

def test_y_is_x_shifted():
    x, y = get_batch(split="train")
    assert torch.equal(x[:,1:], y[:,:-1])

def test_BigramLanguageModel_output_without_targets():
    torch.manual_seed(0)
    model = BigramLanguageModel(V)
    x, y = get_batch("train")
    logits, loss = model(x)
    assert logits.shape == (batch_size, block_size, V) and loss.item() is None

def test_BigramLanguageModel_output_with_targets():
    torch.manual_seed(0)
    model = BigramLanguageModel(V)
    x, y = get_batch("train")
    logits, loss = model(x)
    logits, loss = model(x, y)
    assert loss.ndim == 0 and (4.0 <= loss.item() <= 6.0)