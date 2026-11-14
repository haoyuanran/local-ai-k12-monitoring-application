"""Combine the evaluation tables of several executed notebooks (same data settings,
so the same test set) into one CSV and one accuracy/precision graph per dataset.

Usage: python results/scripts/combine_results.py OUT_PREFIX RUN1.ipynb RUN2.ipynb ...
"""
import io
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import pandas as pd

MODEL_ORDER = ['Logistic Regression', 'MultinomialNB', 'GaussianNB', 'Decision Tree', 'SVM',
               'Random Forest', 'Gradient Boosting', 'XGBoost', 'DeBERTa-v3', 'DeBERTa-v3 + LR',
               'DeBERTa-v3-large', 'ModernBERT', 'Qwen 2.5 7B']


def evaluation_table(path):
    """The printed evaluation_df (Model / Dataset / Accuracy / Precision / Recall) of one run."""
    nb = nbformat.read(path, as_version=4)
    for cell in nb.cells:
        if cell.cell_type != "code" or "evaluation_df = pd.DataFrame" not in cell.source:
            continue
        for out in cell.get("outputs", []):
            text = out.get("text", "") if out.get("output_type") == "stream" else ""
            if text.lstrip().startswith("Model"):
                lines = text.strip().splitlines()
                rows = []
                for line in lines[1:]:
                    parts = line.split()
                    # model names contain spaces; the last four fields are dataset + 3 scores
                    rows.append([" ".join(parts[:-4])] + parts[-4:])
                table = pd.DataFrame(rows, columns=["Model", "Dataset", "Accuracy", "Precision", "Recall"])
                table[["Accuracy", "Precision", "Recall"]] = table[["Accuracy", "Precision", "Recall"]].astype(float)
                table["Run"] = path
                return table
    raise SystemExit(f"{path}: no evaluation table found (has the notebook finished running?)")


def main():
    prefix, paths = sys.argv[1], sys.argv[2:]
    results = pd.concat([evaluation_table(p) for p in paths], ignore_index=True)
    results["order"] = results["Model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    results = results.sort_values(["Dataset", "order"]).drop(columns="order")
    results.to_csv(f"{prefix}_results.csv", index=False)
    print(results.pivot_table(index="Model", columns="Dataset", values="Accuracy")
          .reindex([m for m in MODEL_ORDER if m in set(results["Model"])]).round(4).to_string())

    for kind in ("domain", "text"):
        part = results[results["Dataset"] == kind]
        plt.figure(figsize=(10, 6))
        plt.plot(part["Model"], part["Accuracy"], marker="o", linestyle="-", color="b", label="Accuracy")
        plt.plot(part["Model"], part["Precision"], marker="x", linestyle="--", color="r", label="Precision")
        plt.xlabel("Model")
        plt.ylabel("Score")
        plt.title(f"Accuracy and Precision Scores of Different Models ({kind} filtering)")
        plt.xticks(rotation=45)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"{prefix}_{kind}.png", dpi=120)
        plt.close()
    print(f"wrote {prefix}_results.csv, {prefix}_domain.png, {prefix}_text.png")


if __name__ == "__main__":
    main()
