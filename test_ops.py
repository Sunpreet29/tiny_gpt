import torch
import math
import ops

torch.manual_seed(0)

def test_matmul_loops():
    A = torch.randn(4, 3)
    B = torch.randn(3, 5)
    assert torch.allclose((A @ B), torch.Tensor(ops.matmul_loops(A.tolist(), B.tolist())))

def test_matmul_t():
    A = torch.randn(4, 3)
    B = torch.randn(3, 5)
    assert torch.allclose((A @ B), ops.matmul_t(A, B))

def test_softmax_loops():
    x = torch.randn(4, 6)
    rows = [ops.softmax_loops(row.tolist()) for row in x]
    rows_sum = [sum(row) for row in rows]

    assert all(math.isclose(s, 1.0, rel_tol=1e-5) for s in rows_sum)
    assert torch.allclose(torch.softmax(x, dim=-1), torch.Tensor(rows))

def test_softmax_t():
    x = torch.randn(4, 6)
    assert torch.allclose(torch.softmax(x, dim=-1), ops.softmax_t(x))


if __name__ == "__main__":
    test_matmul_loops()
    test_matmul_t()
    test_softmax_loops()
    test_softmax_t()
    print("All tests pass.")