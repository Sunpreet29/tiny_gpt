import torch
import math

def matmul_loops(A: list, B: list)-> list:
    """Using loops and without any tensors"""
    rows_A, columns_A = len(A), len(A[0])
    rows_B, columns_B = len(B), len(B[0])

    if columns_A != rows_B:
        raise ValueError("The number of columns in A is not equal to the number of rows in B")

    matrix_product = [[0 for _ in range(columns_B)] for _ in range(rows_A)]
    for i in range(rows_A):
        for j in range(columns_B):
            for k in range(columns_A):
                matrix_product[i][j] += A[i][k] * B[k][j]

    return matrix_product

def matmul_t(A: torch.Tensor, B: torch.Tensor)-> torch.Tensor:
    """With tensor operations"""
    if (A.ndim != 2) or (B.ndim != 2) or (A.shape[-1] != B.shape[0]):
        raise ValueError("Either A or B or both aren't 2D matrices or the number of columns in A is not equal to the number of rows in B")

    matrix_product = A.unsqueeze(-1) * B.unsqueeze(0)
    matrix_product = torch.sum(matrix_product, dim=1)   
    return matrix_product

def softmax_loops(xs: list)-> list:
    """Softmax function without any tensor operation"""
    max_xs = max(xs)
    xs = [i - max_xs for i in xs]
    denominator = sum([math.exp(i) for i in xs])
    softmax_list = [math.exp(i) / denominator for i in xs]
    return softmax_list

def softmax_t(x: torch.Tensor, dim=-1)-> torch.Tensor:
    """Softmax function with tensor operations"""
    x = x - x.max(dim=dim, keepdim=True).values
    denominator = torch.sum(torch.exp(x), dim=dim, keepdim=True)
    x = torch.exp(x) / denominator
    return x