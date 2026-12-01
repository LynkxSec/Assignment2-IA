"""Usage: python plot_task1.py task1.log
Parses 'ServerApp-side Evaluate Metrics' from a `flwr run --stream` log and plots global test accuracy per round.
Also writes task1_accuracy.csv. If parsing fails, create task1_accuracy.csv by hand (columns: round,accuracy)."""
import re, sys, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

text = open(sys.argv[1], encoding="utf-8", errors="ignore").read()
idx = text.rfind("ServerApp-side Evaluate Metrics")
if idx < 0:
    sys.exit("Marker 'ServerApp-side Evaluate Metrics' not found in log. Check the log format.")
block = text[idx:]
pairs = re.findall(r"(\d+)\s*:\s*\{[^{}]*?['\"]accuracy['\"]\s*:\s*['\"]?([0-9.eE+-]+)", block)
if not pairs:
    sys.exit("No per-round accuracy found after the marker. Paste a few log lines to adapt the regex.\n" + block[:600])

rows = sorted({int(r): float(a) for r, a in pairs}.items())
with open("task1_accuracy.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["round", "accuracy"]); w.writerows(rows)

rounds, acc = zip(*rows)
plt.figure(figsize=(6, 4))
plt.plot(rounds, acc, marker="o")
plt.axhline(0.5, color="r", ls="--", label="50% target")
plt.xlabel("Round"); plt.ylabel("Global test accuracy (CIFAR-10)")
plt.title("Task 1: FedAvg baseline (10 clients, IID)")
plt.grid(alpha=.3); plt.legend(); plt.tight_layout()
plt.savefig("task1_accuracy.png", dpi=150)
print(f"Rounds: {len(rows)}  final acc: {acc[-1]:.4f}  best acc: {max(acc):.4f}")