"""Train and evaluate KNN and Random Forest classifiers on extracted motion features."""
from collections import Counter
from typing import Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split


def split_data(X, y, test_size=0.3, val_size=0.5, random_state=42):
    """Stratified train/test/validation split.

    Falls back to a plain (non-stratified) split when a class has fewer than
    2 samples, since scikit-learn can't stratify on a class that small -- this
    is the common case for a quick, hand-collected demo dataset.
    """
    counts = Counter(y)
    stratify = y if min(counts.values()) >= 2 else None
    if stratify is None:
        print("Warning: at least one class has < 2 samples; splitting without stratification.")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_size, stratify=stratify, random_state=random_state
    )
    if len(X_temp) < 2:
        return X_train, X_temp, np.array([]), y_train, y_temp, np.array([])

    temp_stratify = y_temp if stratify is not None and min(Counter(y_temp).values()) >= 2 else None
    X_test, X_val, y_test, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size, stratify=temp_stratify, random_state=random_state
    )
    return X_train, X_test, X_val, y_train, y_test, y_val


def train_and_evaluate(X, y, k: int = 5, output_dir: str = ".") -> Dict:
    """Train KNN (the project's namesake model) and a Random Forest baseline,
    report accuracy, and save a confusion matrix, a model-comparison chart, and
    a per-class sample-count summary CSV.
    """
    X_train, X_test, X_val, y_train, y_test, y_val = split_data(X, y)

    models = {
        "KNN": KNeighborsClassifier(n_neighbors=max(1, min(k, len(X_train)))),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        train_acc = model.score(X_train, y_train)
        test_acc = model.score(X_test, y_test) if len(X_test) else float("nan")
        val_acc = model.score(X_val, y_val) if len(X_val) else float("nan")
        results[name] = {"model": model, "train": train_acc, "test": test_acc, "val": val_acc}
        print(f"{name:<14} train: {train_acc:.2%}   test: {test_acc:.2%}   val: {val_acc:.2%}")

    if len(X_test):
        knn_model = results["KNN"]["model"]
        y_pred = knn_model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred, labels=knn_model.classes_)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=knn_model.classes_)
        disp.plot(cmap=plt.cm.Blues)
        plt.title("KNN Confusion Matrix")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/confusion_matrix.png")
        plt.close()
    else:
        print("Skipping confusion matrix: no test samples (dataset too small).")

    _save_summary(y, y_train, y_test, y_val, output_dir)
    _plot_model_comparison(results, output_dir)
    return results


def _save_summary(y, y_train, y_test, y_val, output_dir: str) -> None:
    labels = sorted(set(y))
    rows = []
    for label in labels:
        rows.append({
            "Motion Pattern": label,
            "Sample Set": int(np.sum(y == label)),
            "Train Set": int(np.sum(y_train == label)),
            "Test Set": int(np.sum(y_test == label)) if len(y_test) else 0,
            "Validation Set": int(np.sum(y_val == label)) if len(y_val) else 0,
        })
    df = pd.DataFrame(rows)
    totals = df.drop(columns="Motion Pattern").sum()
    df.loc[len(df)] = ["Total", *totals.values]
    df.to_csv(f"{output_dir}/motion_detection_summary.csv", index=False)
    print(df.to_string(index=False))


def _plot_model_comparison(results: Dict, output_dir: str) -> None:
    names = list(results.keys())
    test_accs = [results[n]["test"] for n in names]
    plt.figure(figsize=(6, 4))
    plt.bar(names, test_accs, color=["skyblue", "salmon"])
    plt.ylabel("Test Accuracy")
    plt.title("KNN vs Random Forest")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/model_comparison.png")
    plt.close()
