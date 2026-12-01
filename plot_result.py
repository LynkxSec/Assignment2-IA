import json, glob, os
import matplotlib.pyplot as plt

R = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob("results/*.json")}

def plot(names, title, fn):
    plt.figure(figsize=(6, 4))
    for n in names:
        if n in R:
            h = R[n]["history"]
            plt.plot([x["round"] for x in h], [x["acc"] for x in h], label=n)
    plt.xlabel("Round"); plt.ylabel("Global test accuracy"); plt.title(title); plt.grid(alpha=.3); plt.legend()
    plt.tight_layout(); plt.savefig(fn, dpi=150); plt.close()

plot(["base_c10_iid"], "Task 1: FedAvg baseline", "task1.png")
plot(["c2_iid", "c5_iid", "base_c10_iid", "c20_iid"], "Task 2: number of clients", "task2_acc.png")
plot(["base_c10_iid", "c10_dir10", "c10_dir05", "c10_dir01"], "Task 3: IID vs Dirichlet", "task3.png")
plot(["base_c10_iid", "fedprox_iid", "c10_dir05", "fedprox_dir05"], "Task 4: FedProx vs FedAvg", "task4.png")

names = [n for n in ["c2_iid", "c5_iid", "base_c10_iid", "c20_iid"] if n in R]
plt.figure(figsize=(5, 4))
plt.bar(names, [R[n]["total_time_s"] for n in names]); plt.ylabel("Total training time (s)")
plt.title("Task 2: wall-clock time"); plt.xticks(rotation=20); plt.tight_layout(); plt.savefig("task2_time.png", dpi=150)

print(f"{'run':16s} {'final':>7s} {'best':>7s} {'time(s)':>8s}")
for n, r in sorted(R.items()):
    h = r["history"]
    print(f"{n:16s} {h[-1]['acc']:7.4f} {max(x['acc'] for x in h):7.4f} {r['total_time_s']:8.0f}")