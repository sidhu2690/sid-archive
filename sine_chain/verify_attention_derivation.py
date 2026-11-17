import torch

torch.set_default_dtype(torch.float64)
torch.manual_seed(7)

n, d, k = 8, 6, 4          # tokens, model dim, head dim (non-square on purpose)
c = 1.0 / k ** 0.5

X = torch.randn(n, d, dtype=torch.float64)
W_Q = torch.randn(d, k, dtype=torch.float64, requires_grad=True)
W_K = torch.randn(d, k, dtype=torch.float64, requires_grad=True)
G_S = torch.randn(n, n, dtype=torch.float64)

Q = X @ W_Q
K = X @ W_K
S = c * Q @ K.T
loss = (S * G_S).sum()
G_Q, G_K, G_WQ, G_WK = torch.autograd.grad(loss, [Q, K, W_Q, W_K])

print("attention, S = c Q K^T, any upstream G_S")
print("-" * 65)

#step 2a: G_Q = c G_S K,  G_K = c G_S^T Q
G_Q_cf = c * G_S @ K.detach()
G_K_cf = c * G_S.T @ Q.detach()
print(f"G_Q = c G_S K            max diff = {(G_Q_cf - G_Q).abs().max().item():.3e}")
print(f"G_K = c G_S^T Q          max diff = {(G_K_cf - G_K).abs().max().item():.3e}")

#step 2b: G_WQ = X^T G_Q,  G_WK = X^T G_K
G_WQ_1 = X.T @ G_Q_cf
G_WK_1 = X.T @ G_K_cf
print(f"G_WQ = X^T G_Q           max diff = {(G_WQ_1 - G_WQ).abs().max().item():.3e}")
print(f"G_WK = X^T G_K           max diff = {(G_WK_1 - G_WK).abs().max().item():.3e}")

#step 3: U = W_Q W_K^T,  S = c X U X^T,  G_U = c X^T G_S X
G_U = c * X.T @ G_S @ X
G_WQ_2 = G_U @ W_K.detach()
G_WK_2 = G_U.T @ W_Q.detach()
print(f"G_WQ = G_U W_K           max diff = {(G_WQ_2 - G_WQ).abs().max().item():.3e}")
print(f"G_WK = G_U^T W_Q         max diff = {(G_WK_2 - G_WK).abs().max().item():.3e}")

#step 4: the final identity, W_Q^T G_WQ = G_WK^T W_K
left = W_Q.detach().T @ G_WQ
right = G_WK.T @ W_K.detach()
print(f"W_Q^T G_WQ = G_WK^T W_K  max diff = {(left - right).abs().max().item():.3e}")

#and once more with a real nonlinear loss, cross-entropy
torch.manual_seed(11)
W_Q2 = W_Q.detach().clone().requires_grad_(True)
W_K2 = W_K.detach().clone().requires_grad_(True)
Q2 = X @ W_Q2
K2 = X @ W_K2
S2 = c * Q2 @ K2.T                     # n x n, treated as class scores
target = torch.randint(0, n, (n,))
ce = torch.nn.functional.cross_entropy(S2, target)
ce.backward()
left2 = W_Q2.detach().T @ W_Q2.grad
right2 = W_K2.grad.T @ W_K2.detach()
print(f"same identity under CE    max diff = {(left2 - right2).abs().max().item():.3e}")
