import torch

block_size = 16
key_pool = torch.randn(10, block_size, 4)    # 10 physical blocks of K
value_pool = torch.randn(10, block_size, 4)  # 10 physical blocks of V
block_table = torch.tensor([7, 2, 9, 0, 5])  # logical block -> physical block
q = torch.randn(4)                           # the one new token's query

# normal way: gather blocks in order, then plain softmax
keys = key_pool[block_table].reshape(-1, 4)
values = value_pool[block_table].reshape(-1, 4)
ref = torch.softmax(keys @ q, 0) @ values

# paged + online way: one block at a time, via the table
m = float("-inf")
l = 0.0
acc = torch.zeros(4)
for logical in range(len(block_table)):
    physical = block_table[logical]
    k = key_pool[physical]
    v = value_pool[physical]
    s = k @ q                                  # this block's 16 scores
    m_new = max(m, s.max().item())
    scale = torch.exp(torch.tensor(m - m_new))
    p = torch.exp(s - m_new)
    l = l * scale + p.sum()
    acc = acc * scale + p @ v
    m = m_new

print(torch.allclose(acc / l, ref, atol=1e-5))