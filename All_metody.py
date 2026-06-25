# Importy wbudowane
import time
import os
import json
import statistics
import math
from collections import defaultdict
#Importy zewnętrzne
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
#Importy lokalne
import Cplex as cplex_module
import Tabusearch as tabu_module
import Symulowane_wyzarzanie as sa_module
from Parametry_ogl import GRID_SIZE, START, GOAL, NUM_WALLS

# Parametry i ustawienia eksperymentu
CPLEX_RUNS = 1
hueristic_runs = 10
TABU_RUNS = hueristic_runs
SA_RUNS = hueristic_runs
SHOW_BEST_PLOTS = True

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

#Szybkie wyświetlenie i zamknięcie aby nie czekać
def show_and_close_current_figure():
    if SHOW_BEST_PLOTS:
        plt.show(block=False)
        plt.pause(0.1)
    plt.close()

#Funkcja przeprowadzająca przebieg programu cplex pod kątem porównania metod
def run_cplex(n_runs=CPLEX_RUNS):
    results = []
    for i in range(1, n_runs + 1):
        print(f"CPLEX run {i}/{n_runs}")
        t0 = time.time()
        # blocked_walls, path, path_length = cplex_module.solve_max_path_ilp(time_limit=None, mip_gap=0.001, log_output=True)
        blocked_walls, path, path_length = cplex_module.solve_max_path_ilp(time_limit=7200, mip_gap=0.000, log_output=True)
        elapsed = time.time() - t0

        score = None if path_length is None else path_length

        results.append({
            "method": "CPLEX",
            "run": i,
            "score": score,
            "time": elapsed,
            "solution": blocked_walls,
            "path": path,
        })
    return results

#Uruchomienie metahuerystyki Tabu Search
def run_tabu(n_runs=TABU_RUNS):
    results = []
    for i in range(1, n_runs + 1):
        print(f"Tabu run {i}/{n_runs}")
        t0 = time.time()
        best_solution, best_score, history = tabu_module.tabu_search()
        elapsed = time.time() - t0

        results.append({
            "method": "Tabu",
            "run": i,
            "score": best_score,
            "time": elapsed,
            "solution": best_solution,
            "path": tabu_module.shortest_path(best_solution)[1],
            "history": history,
        })
    return results

#Uruchomienie metahuerystyki symulowanego wyżarzania
def run_sa(n_runs=SA_RUNS):
    results = []
    for i in range(1, n_runs + 1):
        print(f"SA run {i}/{n_runs}")
        t0 = time.time()
        best_solution, best_score, history = sa_module.simulated_annealing()
        elapsed = time.time() - t0

        results.append({
            "method": "SA",
            "run": i,
            "score": best_score,
            "time": elapsed,
            "solution": best_solution,
            "path": sa_module.shortest_path(best_solution)[1],
            "history": history,
        })
    return results


def save_results(results, filename=os.path.join(OUT_DIR, "results.csv")):
    rows = []
    for r in results:
        row = {k: v for k, v in r.items() if k not in ("solution", "path", "history")}
        # proste serializowane kolumny
        row["score"] = None if r.get("score") is None else float(r.get("score"))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(filename, index=False)
    print(f"Zapisano CSV do {filename}")

def plot_score_distributions(results):
    df = pd.DataFrame([{"method": r["method"], "score": (r["score"] if r["score"] is not None else np.nan)} for r in results])
    plt.figure(figsize=(8, 6))
    df.boxplot(by="method", column=["score"])
    plt.suptitle("")
    plt.title("Wyniki metod (długość najkrótszej ścieżki)")
    plt.ylabel("Długość ścieżki")
    plt.savefig(os.path.join(OUT_DIR, "score_boxplot.png"))
    plt.close()

    plt.figure(figsize=(8, 6))
    for method, group in df.groupby("method"):
        plt.hist(group["score"].dropna(), alpha=0.4, bins=10, label=method)
    plt.legend()
    plt.title("Histogramy wyników")
    plt.xlabel("Długość ścieżki")
    plt.savefig(os.path.join(OUT_DIR, "score_histograms.png"))
    plt.close()


def plot_mean_std(results):
    df = pd.DataFrame([{"method": r["method"], "score": (r["score"] if r["score"] is not None else np.nan)} for r in results])
    stats_df = df.groupby("method").agg(["mean", "std", "count"])['score']
    stats_df.to_csv(os.path.join(OUT_DIR, "score_stats_by_method.csv"))

    plt.figure(figsize=(6, 5))
    methods = stats_df.index.tolist()
    means = stats_df["mean"].values
    errs = stats_df["std"].values
    plt.bar(methods, means, yerr=errs, capsize=5)
    plt.title("Średnia i odchylenie wyników")
    plt.ylabel("Długość ścieżki")
    plt.savefig(os.path.join(OUT_DIR, "mean_std_scores.png"))
    plt.close()

def plot_all_methods_runs_and_means(results):
    method_order = ["CPLEX", "SA", "Tabu"]
    rows = [
        {
            "method": r["method"],
            "run": r["run"],
            "score": np.nan if r.get("score") is None else float(r["score"]),
        }
        for r in results
        if r["method"] in method_order
    ]
    df = pd.DataFrame(rows).dropna(subset=["score"])

    if df.empty:
        print("Brak danych do wykresu porownania 3 metod.")
        return

    means = df.groupby("method")["score"].mean().reindex(method_order).dropna()
    means.to_csv(os.path.join(OUT_DIR, "three_methods_mean_scores.csv"))

    plt.figure(figsize=(10, 6))
    for method in method_order:
        method_df = df[df["method"] == method].sort_values("run")
        if method_df.empty:
            continue

        mean_score = method_df["score"].mean()
        plt.plot(
            method_df["run"],
            method_df["score"],
            marker="o",
            linewidth=1.5,
            label=f"{method} - przejscia",
        )
        plt.axhline(
            mean_score,
            linestyle="--",
            linewidth=1.2,
            alpha=0.8,
            label=f"{method} srednia = {mean_score:.2f}",
        )

    plt.title("Porównanie metod - wszystkich wyniki i ich średnie")
    plt.xlabel("Numer uruchomienia")
    plt.ylabel("Długość najkrótszej ścieżki")
    plt.legend()
    plt.grid(True, alpha=0.3)   
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "three_methods_all_runs_and_means.png"))
    plt.close()

    plt.figure(figsize=(8, 5))
    bars = plt.bar(means.index, means.values)
    plt.title("Średnia długość ścieżki dla 3 metod")
    plt.xlabel("Metoda")
    plt.ylabel("Średnia długość najkrótszej ścieżki")
    plt.grid(True, axis="y", alpha=0.3)

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{height:.2f}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "three_methods_mean_scores.png"))
    plt.close()


def plot_convergence(results):
    # dla metod metahuerystycznych
    for method in ["Tabu", "SA"]:
        histories = [r.get("history", []) for r in results if r["method"] == method and r.get("history")]
        if not histories:
            continue

        max_len = max(len(h) for h in histories)
        arr = np.full((len(histories), max_len), np.nan)
        for i, h in enumerate(histories):
            arr[i, :len(h)] = h

        mean = np.nanmean(arr, axis=0)
        std = np.nanstd(arr, axis=0)

        plt.figure(figsize=(8, 5))
        x = np.arange(len(mean))
        plt.plot(x, mean, label=f"{method} średnia konwergencja", linewidth=2)
        plt.fill_between(x, mean - std, mean + std, alpha=0.2)
        plt.title(f"Wzrost wyniku dla - {method}")
        plt.xlabel("Iteracja")
        plt.ylabel("Wynik osiągnięty")
        plt.legend()
        plt.savefig(os.path.join(OUT_DIR, f"konwergencja_{method}.png"))
        plt.close()


def get_best_run_by_method(results):
    best_by_method = {}
    for r in results:
        if r.get("score") is None:
            continue

        method = r["method"]
        if method not in best_by_method or r["score"] > best_by_method[method]["score"]:
            best_by_method[method] = r

    return best_by_method


def draw_solution_path_figure(blocked_walls, path, score, method, run):
    fig, ax = plt.subplots(figsize=(8, 8))

    for x in range(GRID_SIZE):
        for y in range(GRID_SIZE):
            ax.plot(x, y, "ko", markersize=6)

    for x in range(GRID_SIZE):
        for y in range(GRID_SIZE):
            for nx, ny in ((x + 1, y), (x, y + 1)):
                if 0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE:
                    edge = tuple(sorted(((x, y), (nx, ny))))
                    if edge not in blocked_walls:
                        ax.plot([x, nx], [y, ny], color="lightgray", linewidth=1)

    for wall in blocked_walls:
        (x1, y1), (x2, y2) = wall
        mx = (x1 + x2) / 2
        my = (y1 + y2) / 2
        dx = x2 - x1
        dy = y2 - y1
        px = -dy * 0.25
        py = dx * 0.25
        ax.plot([mx - px, mx + px], [my - py, my + py], linewidth=6, color="red")

    if path:
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        ax.plot(xs, ys, linewidth=3, color="green")

    ax.plot(START[0], START[1], "go", markersize=12)
    ax.plot(GOAL[0], GOAL[1], "bo", markersize=14)
    ax.set_title(f"{method} - najlepsza sciezka\nuruchomienie={run}, wynik={score}")
    ax.set_xticks(range(GRID_SIZE))
    ax.set_yticks(range(GRID_SIZE))
    ax.grid(True, alpha=0.3)
    plt.tight_layout()


def plot_best_paths(results):
    best_by_method = get_best_run_by_method(results)

    for method, r in best_by_method.items():
        fname = os.path.join(OUT_DIR, f"best_path_{method}.png")
        print(f"Zapis najlepszej ścieżki dla {method} przejścia {r['run']} to {fname}")
        draw_solution_path_figure(
            r.get("solution", set()),
            r.get("path"),
            r.get("score"),
            method,
            r.get("run"),
        )
        plt.savefig(fname)
        show_and_close_current_figure()


def plot_best_convergence_by_method(results):
    best_by_method = get_best_run_by_method(results)

    for method, r in best_by_method.items():
        history = r.get("history")
        fname = os.path.join(OUT_DIR, f"best_convergence_{method}.png")

        plt.figure(figsize=(9, 5))
        if history:
            x = np.arange(1, len(history) + 1)
            plt.plot(x, history, linewidth=1.5, label=f"{method} best run")
            plt.scatter(x[-1], history[-1], s=70, marker="D", label=f"final = {history[-1]}")
            plt.xlabel("Iteracja")
            plt.ylabel("Najlepszy wynik do tej pory")
        else:
            plt.scatter([1], [r["score"]], s=100, marker="D", label=f"wynik = {r['score']}")
            plt.xlim(0.5, 1.5)
            plt.xlabel("Rozwiązanie")
            plt.ylabel("Wynik")

        plt.title(f"{method} - konwergencja najlepszego przebiegu")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(fname)
        show_and_close_current_figure()


def statistical_tests(results):
    df = pd.DataFrame([{"method": r["method"], "score": (r["score"] if r["score"] is not None else np.nan)} for r in results])
    methods = df["method"].unique()
    report = []
    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            a = df[df["method"] == methods[i]]["score"].dropna()
            b = df[df["method"] == methods[j]]["score"].dropna()
            if len(a) < 2 or len(b) < 2:
                continue
            tstat, tp = stats.ttest_ind(a, b, equal_var=False)
            ustat, up = stats.mannwhitneyu(a, b, alternative="two-sided")
            report.append({
                "method_a": methods[i],
                "method_b": methods[j],
                "t_stat": float(tstat),
                "t_p": float(tp),
                "u_stat": float(ustat),
                "u_p": float(up),
                "n_a": len(a),
                "n_b": len(b),
            })

    report_path = os.path.join(OUT_DIR, "stat_tests.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Saved statistical tests to {report_path}")
    return report


def main():
    all_results = []

    # all_results.extend(run_cplex()) #uruchomienie CPLEX jest bardzo czasochłonne, domyślnie pomijamy
    # time.sleep(10)
    all_results.extend(run_sa())
    all_results.extend(run_tabu())
    
    save_results(all_results)

    plot_score_distributions(all_results)
    plot_mean_std(all_results)
    plot_all_methods_runs_and_means(all_results)
    plot_convergence(all_results)
    plot_best_paths(all_results)
    plot_best_convergence_by_method(all_results)

    report = statistical_tests(all_results)
    print("Statistical comparison report:")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
