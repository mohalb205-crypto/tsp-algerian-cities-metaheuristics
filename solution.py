
import math, random, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
CSV = "algeria_20_cities_xy.csv"
OUT = "./"

# ------------------------------------------------------------------ données
df = pd.read_csv(CSV)
names = df["city"].tolist()
XY = df[["x_km", "y_km"]].to_numpy()
N = len(names)
D = np.sqrt(((XY[:, None, :] - XY[None, :, :]) ** 2).sum(-1))   # matrice distances
START = names.index("Algiers")                                   # ville 0 = Alger
OTHERS = [i for i in range(N) if i != START]

def cost(perm):
    """perm = permutation des villes SANS Alger ; tour = Alger -> perm -> Alger"""
    d = D[START, perm[0]] + D[perm[-1], START]
    for a, b in zip(perm, perm[1:]):
        d += D[a, b]
    return d

def tour(perm):
    return [START] + list(perm) + [START]

# --------------------------------------------------------------- voisinages
def two_opt(perm, i, j):               # inverse le segment [i..j]
    return perm[:i] + perm[i:j + 1][::-1] + perm[j + 1:]

def swap(perm, i, j):
    p = perm[:]; p[i], p[j] = p[j], p[i]; return p

def random_neighbor(perm):
    i, j = sorted(random.sample(range(len(perm)), 2))
    return two_opt(perm, i, j) if random.random() < 0.5 else swap(perm, i, j)

def random_perm():
    p = OTHERS[:]; random.shuffle(p); return p

# ----------------------------------------------------------------- 1) aléatoire
def random_search(iters=200_000):
    best = random_perm(); bc = cost(best); hist = [bc]
    for _ in range(iters):
        p = random_perm(); c = cost(p)
        if c < bc: best, bc = p, c
        hist.append(bc)
    return best, bc, hist

# ----------------------------------------------------------------- 2) recherche locale
# Steepest descent : on examine TOUT le voisinage 2-opt et on prend le meilleur
# voisin ; arrêt à l'optimum local. Redémarrages aléatoires.
def local_search(restarts=50):
    gbest, gc, hist = None, float("inf"), []
    n = len(OTHERS)
    for _ in range(restarts):
        cur = random_perm(); cc = cost(cur)
        while True:
            bn, bnc = None, cc
            for i in range(n - 1):
                for j in range(i + 1, n):
                    nb = two_opt(cur, i, j); c = cost(nb)
                    if c < bnc - 1e-9: bn, bnc = nb, c
            if bn is None: break
            cur, cc = bn, bnc
        if cc < gc: gbest, gc = cur, cc
        hist.append(gc)
    return gbest, gc, hist

# ----------------------------------------------------------------- 3) hill climbing
# Hill climbing stochastique (first-improvement) : un voisin aléatoire est accepté
# seulement s'il améliore ; redémarrages aléatoires.
def hill_climbing(restarts=30, iters=20_000):
    gbest, gc, hist = None, float("inf"), []
    for _ in range(restarts):
        cur = random_perm(); cc = cost(cur)
        for _ in range(iters):
            nb = random_neighbor(cur); c = cost(nb)
            if c < cc: cur, cc = nb, c
            if cc < gc: gbest, gc = cur, cc
            hist.append(gc)
    return gbest, gc, hist

# ----------------------------------------------------------------- 4) recuit simulé
def simulated_annealing(T0=500.0, Tmin=1e-3, alpha=0.9995, per_temp=10):
    cur = random_perm(); cc = cost(cur)
    best, bc = cur[:], cc; T = T0; hist = []
    while T > Tmin:
        for _ in range(per_temp):
            nb = random_neighbor(cur); c = cost(nb); delta = c - cc
            if delta < 0 or random.random() < math.exp(-delta / T):
                cur, cc = nb, c
                if cc < bc: best, bc = cur[:], cc
        hist.append(bc); T *= alpha
    return best, bc, hist

# ----------------------------------------------------------------- 5) tabu search
def tabu_search(iters=3000, tenure=15):
    n = len(OTHERS)
    cur = random_perm(); cc = cost(cur)
    best, bc = cur[:], cc; tabu = {}; hist = []
    for it in range(iters):
        cand, cand_c, cand_move = None, float("inf"), None
        for i in range(n - 1):
            for j in range(i + 1, n):
                nb = two_opt(cur, i, j); c = cost(nb)
                is_tabu = tabu.get((i, j), -1) > it
                if is_tabu and c >= bc:            # critère d'aspiration
                    continue
                if c < cand_c: cand, cand_c, cand_move = nb, c, (i, j)
        if cand is None: continue
        cur, cc = cand, cand_c
        tabu[cand_move] = it + tenure + random.randint(0, 5)
        if cc < bc: best, bc = cur[:], cc
        hist.append(bc)
    return best, bc, hist

# ----------------------------------------------------------------- 6) algorithme génétique
def order_crossover(p1, p2):
    n = len(p1); a, b = sorted(random.sample(range(n), 2))
    child = [None] * n; child[a:b + 1] = p1[a:b + 1]
    seg = set(child[a:b + 1]); fill = [g for g in p2 if g not in seg]
    k = 0
    for i in range(n):
        if child[i] is None: child[i] = fill[k]; k += 1
    return child

def genetic_algorithm(pop_size=300, gens=800, pc=0.9, pm=0.25, elite=5, k=5):
    pop = [random_perm() for _ in range(pop_size)]
    best, bc, hist = None, float("inf"), []
    def select(scored):
        return min(random.sample(scored, k), key=lambda t: t[0])[1]
    for _ in range(gens):
        scored = sorted(((cost(p), p) for p in pop), key=lambda t: t[0])
        if scored[0][0] < bc: bc, best = scored[0][0], scored[0][1][:]
        hist.append(bc)
        new = [p[:] for _, p in scored[:elite]]
        while len(new) < pop_size:
            p1, p2 = select(scored), select(scored)
            child = order_crossover(p1, p2) if random.random() < pc else p1[:]
            if random.random() < pm:
                i, j = sorted(random.sample(range(len(child)), 2))
                child = two_opt(child, i, j)
            new.append(child)
        pop = new
    # petite amélioration finale par 2-opt (mémétique légère) non utilisée pour rester pur
    return best, bc, hist

# ----------------------------------------------------------------- exécution
def run(name, fn, **kw):
    random.seed(SEED); np.random.seed(SEED)
    t = time.time(); p, c, h = fn(**kw); dt = time.time() - t
    return dict(name=name, perm=p, cost=c, hist=h, time=dt)

def plot_tour(ax, perm, title):
    t = tour(perm); pts = XY[t]
    ax.plot(pts[:, 0], pts[:, 1], "-o", color="tab:blue", ms=5, lw=1.4)
    ax.plot(*XY[START], "s", color="red", ms=9)
    for i, nm in enumerate(names): ax.annotate(nm, XY[i], fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_title(title, fontsize=9); ax.set_xlabel("x (km)"); ax.set_ylabel("y (km)"); ax.grid(alpha=.3)

if __name__ == "__main__":
    runs = [
        run("Recherche aléatoire", random_search, iters=200_000),
        run("Recherche locale (2-opt steepest + restarts)", local_search, restarts=50),
        run("Hill climbing (+ restarts)", hill_climbing, restarts=30, iters=20_000),
        run("Recuit simulé", simulated_annealing),
        run("Tabu search", tabu_search, iters=1500),
        run("Algorithme génétique", genetic_algorithm),
    ]
    best_cost = min(r["cost"] for r in runs)      # meilleur résultat trouvé

    rows = []
    for r in runs:
        seq = " → ".join(names[i] for i in tour(r["perm"]))
        r["seq"] = seq
        rows.append((r["name"], round(r["cost"], 2), round(r["time"], 2),
                     round(100 * (r["cost"] - best_cost) / best_cost, 2)))
        print(f"\n=== {r['name']} ===\nDistance : {r['cost']:.2f} km  | temps : {r['time']:.2f}s\n{seq}")

    res = pd.DataFrame(rows, columns=["Méthode", "Distance (km)", "Temps (s)", "Écart au meilleur (%)"])
    print("\n", res.to_string(index=False))
    res.to_csv(OUT + "resultats_tsp.csv", index=False)

    # figures
    fig, axs = plt.subplots(2, 3, figsize=(18, 10))
    for ax, r in zip(axs.ravel(), runs):
        plot_tour(ax, r["perm"], f"{r['name']}\n{r['cost']:.1f} km")
    plt.tight_layout(); plt.savefig(OUT + "tournees.png", dpi=130); plt.close()

    plt.figure(figsize=(10, 6))
    for r in runs:
        h = np.array(r["hist"]); x = np.linspace(0, 1, len(h))
        plt.plot(x, h, label=r["name"])
    plt.axhline(best_cost, color="k", ls="--", label="Meilleur résultat")
    plt.ylim(best_cost * 0.95, best_cost * 2.2); plt.xlabel("Progression (normalisée)")
    plt.ylabel("Meilleure distance (km)"); plt.legend(fontsize=7); plt.grid(alpha=.3)
    plt.title("Convergence"); plt.tight_layout(); plt.savefig(OUT + "convergence.png", dpi=130)