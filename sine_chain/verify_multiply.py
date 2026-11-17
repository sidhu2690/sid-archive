import torch
import numpy as np

torch.set_default_dtype(torch.float64)

print("CASE 1: y = f(x) * a * b")
print("-" * 65)

# fixed f(x) = sin(x), some upstream gradient g = dL/dy is enough,
# so use a random linear probe for L to read out any gradient we want

D_a, D_b = 3, 5
torch.manual_seed(0)

for trial in range(3):
  x = torch.rand(64, dtype=torch.float64) * 2 - 1
  f = torch.sin(x)
  a = torch.tensor(0.7 + 0.1 * trial, requires_grad=True)
  b = torch.tensor(1.3 - 0.2 * trial, requires_grad=True)
  g = torch.randn(64, dtype=torch.float64)          # any upstream gradient

  y = f * a * b
  g_a, g_b = torch.autograd.grad(y, [a, b], grad_outputs=g)

  lhs = a * g_a
  rhs = b * g_b
  print(f"trial={trial} | a*G_a={lhs.item(): .6e} | b*G_b={rhs.item(): .6e} | diff={abs(lhs - rhs).item():.3e}")

print()
print("CASE 2: product chain, a_i * dL/d a_i is the same for every i")
print("-" * 65)

D = 8
init = np.random.default_rng(123).uniform(0.8, 1.2, D)   # unequal on purpose
for trial in range(3):
  x, y_target = torch.rand(256, dtype=torch.float64) * 2 - 1, None
  a = torch.tensor(init * (1.0 + 0.1 * trial), requires_grad=True)
  w = torch.tensor(1.5, requires_grad=True)
  t = 0.3 * torch.sin(x)                                # the target, noiseless

  y_pred = torch.prod(a) * torch.sin(w * x)
  loss = torch.mean((y_pred - t)**2)
  g_a, = torch.autograd.grad(loss, a)

  scaled = a * g_a
  print(f"trial={trial} | max(a_i*G_i) - min(a_i*G_i) = {(scaled.max() - scaled.min()).abs().item():.3e}")
