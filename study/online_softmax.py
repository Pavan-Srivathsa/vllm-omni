import torch

scores = torch.randn(80)
values = torch.randn(80, 4)

# normal softmax, all at once
ref = torch.softmax(scores, 0) @ values

# online softmax, 16 at a time
m = float("-inf")
l = 0.0
acc = torch.zeros(4)
for start in range(0, 80, 16):
    s = scores[start:start + 16]
    v = values[start:start + 16]
    m_new = max(m, s.max().item())
    scale = torch.exp(torch.tensor(m - m_new))
    p = torch.exp(s - m_new)
    l = l * scale + p.sum()
    acc = acc * scale + p @ v
    m = m_new

print(torch.allclose(acc / l, ref, atol=1e-5))