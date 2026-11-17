import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import numpy as np

torch.set_default_dtype(torch.float64)

def make_data(seed=0, amp=0.3, noise=0.0, n_tr=2000):
  rng = np.random.default_rng(seed)
  x = rng.uniform(-np.pi, np.pi, n_tr)
  y = amp * np.sin(x) + noise * rng.standard_normal(n_tr)
  return torch.tensor(x), torch.tensor(y)

def train_with_history(amp, D, opt, steps=8000, noise=0.0):
  x, y = make_data(0, amp, noise)
  w = torch.nn.Parameter(torch.tensor(1.5))
  a = torch.nn.Parameter(torch.full((D,), 0.9, dtype=torch.float64))

  if opt == "sgd":
      optimizer = torch.optim.SGD([w, a], lr=0.25)
  else:
      optimizer = torch.optim.Adam([w, a], lr=3e-3)

  losses, a_hist = [], []
  for t in range(steps + 1):
    optimizer.zero_grad()
    loss = torch.mean((torch.prod(a) * torch.sin(w * x) - y)**2)
    loss.backward()
    losses.append(loss.item())
    a_hist.append(a.detach().clone())
    if t == steps:
        break
    optimizer.step()

  return losses, torch.stack(a_hist)

def save(name):
  plt.tight_layout()
  plt.savefig(f"figures/{name}.pdf")
  plt.savefig(f"figures/{name}.png", dpi=160)
  plt.close()
  print("saved", name)

#figure 1: loss curves, SGD (a) and Adam (b), amp = 0.3
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), sharey=True)
for D, color in [(1, "#1f77b4"), (8, "#ff7f0e"), (64, "#2ca02c")]:
  losses, _ = train_with_history(0.3, D, "sgd", 8000)
  ax1.semilogy(losses, label=f"D = {D}", color=color)
  losses, _ = train_with_history(0.3, D, "adam", 8000)
  ax2.semilogy(losses, label=f"D = {D}", color=color)

for ax, name in [(ax1, "SGD (lr = 0.25)"), (ax2, "Adam (lr = 3e-3)")]:
  ax.set_xlabel("step")
  ax.set_title(name)
  ax.grid(True, which="both", alpha=0.3)
  ax.legend()
ax1.set_ylabel("loss (mean squared error)")
fig.suptitle("Every depth solves the task (amp = 0.3)")
save("fig1_loss_curves")

#figure 2: the scales stay identical, D = 8 (Adam, amp = 0.3)
_, a_hist = train_with_history(0.3, 8, "adam", 8000)
plt.figure(figsize=(7.0, 4.2))
for i in range(8):
  plt.plot(a_hist[:, i], label=f"a{i + 1}")
plt.xlabel("step")
plt.ylabel("scale value")
plt.ylim(0.814, 0.866)
plt.title("All eight scales overlap at every step")
plt.grid(True, alpha=0.3)
plt.legend(ncol=4, fontsize=8, loc="lower right")
save("fig2_identical_scales")

#figure 3: unequal init, G_i differs but a_i * G_i does not 
D = 8
x, y = make_data(0, 0.3)
init = np.random.default_rng(123).uniform(0.8, 1.2, D)   # the control init
w = torch.tensor(1.5, requires_grad=True)
a = torch.tensor(init, requires_grad=True)
loss = torch.mean((torch.prod(a) * torch.sin(w * x) - y)**2)
(G,) = torch.autograd.grad(loss, a)
scaled = a * G

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))
ax1.bar(range(1, D + 1), G.detach().numpy())
ax1.set_xlabel("parameter index")
ax1.set_ylabel("gradient G_i")
ax1.set_title("gradients are different")
ax1.grid(True, alpha=0.3, axis="y")

ax2.bar(range(1, D + 1), scaled.detach().numpy())
ax2.axhline(scaled.mean().item(), linestyle="--", linewidth=1)
ax2.set_xlabel("parameter index")
ax2.set_ylabel("a_i x G_i")
ax2.set_title("a_i x G_i is the same for all i")
ax2.grid(True, alpha=0.3, axis="y")
save("fig3_unequal_init_gradients")

#figure 4: noisy data control, D = 64 (Adam, noise = 0.02)
losses, _ = train_with_history(0.3, 64, "adam", 1000, noise=0.02)
plt.figure(figsize=(7.0, 4.2))
plt.semilogy(losses)
plt.xlabel("step")
plt.ylabel("loss (mean squared error)")
plt.title("Noisy data control (D = 64, noise = 0.02)")
plt.grid(True, which="both", alpha=0.3)
save("fig4_noisy_control")
