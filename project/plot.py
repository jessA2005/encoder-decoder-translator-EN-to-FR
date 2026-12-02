"""Draws the train-vs-validation line graphs from outputs/history.json.
Run:  python plot.py"""
import json
import config
import matplotlib.pyplot as plt

with open(config.HISTORY_PATH) as f:
    h = json.load(f)

epochs = [r["epoch"] for r in h]
best = min(h, key=lambda r: r["val_loss"])["epoch"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

ax1.plot(epochs, [r["train_acc"] for r in h], "o-", label="Train")
ax1.plot(epochs, [r["val_acc"] for r in h], "o-", label="Validation")
ax1.set_title("Token accuracy (%)"); ax1.set_ylabel("%")

ax2.plot(epochs, [r["train_loss"] for r in h], "o-", label="Train")
ax2.plot(epochs, [r["val_loss"] for r in h], "o-", label="Validation")
ax2.set_title("Loss")

for ax in (ax1, ax2):
    ax.axvline(best, color="gray", linestyle="--", alpha=0.6, label=f"Best epoch ({best})")
    ax.set_xlabel("Epoch"); ax.grid(alpha=0.3); ax.legend()

plt.tight_layout()
plt.savefig(config.path("curves.png"), dpi=150)
print("Saved", config.path("curves.png"))
plt.show()
