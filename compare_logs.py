"""Usage: python compare_logs.py OUT_PREFIX label1=file1.log label2=file2.log ...
Parses a `flwr run --stream` log (ServerApp-side accuracy per round + 'Strategy execution finished in X s').
Writes OUT_PREFIX_acc.png, OUT_PREFIX_time.png and prints a summary table (also saved to OUT_PREFIX_table.csv)."""
import re, sys, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def parse(path):
    t = open(path, encoding="utf-8", errors="ignore").read()
    idx = t.rfind("ServerApp-side Evaluate Metrics")
    if idx < 0:
        sys.exit(f"{path}: no 'ServerApp-side Evaluate Metrics' block (run not finished?)")
    pairs = re.findall(r"(\d+)\s*:\s*\{[^{}]*?['\"]accuracy['\"]\s*:\s*['\"]?([0-9.eE+-]+)", t[idx:])
    acc = dict((int(r), float(a)) for r, a in pairs)
    m = re.findall(r"Strategy execution finished in ([0-9.]+)s", t)
    return acc, (float(m[-1]) if m else None)

out = sys.argv[1]
runs = []
for arg in sys.argv[2:]:
    label, path = arg.split("=", 1)
    acc, secs = parse(path)
    runs.append((label, acc, secs))

plt.figure(figsize=(7, 4.5))
for label, acc, _ in runs:
    r = sorted(acc)
    plt.plot(r, [acc[i] for i in r], label=label)
plt.axhline(0.5, color="grey", ls="--", lw=0.8)
plt.xlabel("Round"); plt.ylabel("Global test accuracy (CIFAR-10)")
plt.grid(alpha=.3); plt.legend(); plt.tight_layout(); plt.savefig(f"{out}_acc.png", dpi=150); plt.close()

if all(s is not None for _, _, s in runs):
    plt.figure(figsize=(6, 4))
    plt.bar([l for l, _, _ in runs], [s for _, _, s in runs])
    plt.ylabel("Training time (s)"); plt.xticks(rotation=20); plt.tight_layout()
    plt.savefig(f"{out}_time.png", dpi=150); plt.close()

rows = [["run", "final_acc", "best_acc", "first_round>=50%", "time_s"]]
for label, acc, secs in runs:
    r = sorted(k for k in acc if k > 0)
    first = next((k for k in r if acc[k] >= 0.5), "-")
    rows.append([label, f"{acc[r[-1]]:.4f}", f"{max(acc[k] for k in r):.4f}", first, secs if secs else "-"])
with open(f"{out}_table.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
for row in rows:
    print("{:<18}{:>10}{:>10}{:>18}{:>10}".format(*[str(x) for x in row]))