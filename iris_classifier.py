"""
Task 4: Iris Flower Classification
Arch Technologies - Machine Learning Internship (Month 2)

Dataset: Kaggle "Iris Species" (Iris.csv)
         Columns: Id, SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm, Species
Usage:   python iris_classifier.py --data Iris.csv
"""

import argparse

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


# ---------------------------------------------------------------- 1. LOAD
def load_data(path):
    df = pd.read_csv(path)
    # Handle both common Kaggle layouts
    df.columns = [c.strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}
    species_col = next(lower[c] for c in ("species", "variety", "class") if c in lower)
    if "id" in lower:                                  # the Id column is just a row number
        df = df.drop(columns=[lower["id"]])
    df = df.rename(columns={species_col: "Species"})
    df["Species"] = df["Species"].astype(str).str.replace("Iris-", "", regex=False)

    print("Dataset shape:", df.shape)
    print("\nFirst 5 rows:\n", df.head().to_string(index=False))
    print("\nFlowers per species:\n", df["Species"].value_counts().to_string())
    print("\nMissing values:", int(df.isnull().sum().sum()))
    print("\nSummary statistics:\n", df.describe().round(2).to_string(), "\n")
    return df


# ------------------------------------------------------------------- 2. EDA
def plot_pairs(df):
    g = sns.pairplot(df, hue="Species", palette="Set2", height=2.0)
    g.figure.suptitle("Iris Measurements by Species", y=1.02)
    g.savefig("01_pair_plot.png", dpi=130)
    plt.close("all")


def plot_correlation(df):
    plt.figure(figsize=(6, 5))
    sns.heatmap(df.drop(columns=["Species"]).corr(), annot=True, fmt=".2f", cmap="Blues")
    plt.title("Correlation Between Measurements")
    plt.tight_layout()
    plt.savefig("02_correlation_heatmap.png", dpi=150)
    plt.close()


def plot_comparison(res_df):
    x = range(len(res_df))
    plt.figure(figsize=(7, 4.5))
    plt.bar([i - 0.2 for i in x], res_df["Test Accuracy"] * 100, width=0.4,
            label="Test accuracy", color="gray")
    plt.bar([i + 0.2 for i in x], res_df["CV Accuracy"] * 100, width=0.4,
            label="Cross-validation accuracy", color="black")
    plt.xticks(list(x), res_df["Model"], rotation=15)
    plt.ylim(80, 101)
    plt.ylabel("Accuracy (%)")
    plt.title("Model Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("03_model_comparison.png", dpi=150)
    plt.close()


def plot_confusion(cm, labels, name):
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    plt.savefig("04_confusion_matrix.png", dpi=150)
    plt.close()


# -------------------------------------------------------------------- MAIN
def main(path):
    df = load_data(path)
    plot_pairs(df)
    plot_correlation(df)

    # 3. Pre-processing: separate features and target, turn species names into 0/1/2
    X = df.drop(columns=["Species"])
    encoder = LabelEncoder()
    y = encoder.fit_transform(df["Species"])
    labels = list(encoder.classes_)
    print("Species encoded as:", dict(zip(labels, range(len(labels)))), "\n")

    # 4. Train / test split (80 / 20, stratified keeps 50/50/50 balance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print("Training flowers:", len(X_train), "| Test flowers:", len(X_test), "\n")

    # 5. Models (each one scales the measurements first)
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=200)),
        "K-Nearest Neighbours": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Decision Tree": DecisionTreeClassifier(max_depth=3, random_state=42),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0)),
    }

    # 6. Train, test, and cross-validate (150 flowers is a small dataset, so the
    #    cross-validation score is a more trustworthy measure than one split)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results, fitted, preds = [], {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        fitted[name], preds[name] = model, pred
        cv_scores = cross_val_score(model, X, y, cv=cv)
        results.append({
            "Model": name,
            "Test Accuracy": accuracy_score(y_test, pred),
            "CV Accuracy": cv_scores.mean(),
            "CV Std": cv_scores.std(),
        })

    res_df = pd.DataFrame(results).sort_values(
        ["CV Accuracy", "Test Accuracy"], ascending=False).reset_index(drop=True)
    print("Model comparison:\n", res_df.round(4).to_string(index=False))
    res_df.to_csv("model_comparison.csv", index=False)
    plot_comparison(res_df)

    # 7. Best model: full report, confusion matrix, save
    best = res_df.iloc[0]["Model"]
    print(f"\n===== Best model: {best} =====")
    print(classification_report(y_test, preds[best], target_names=labels))
    plot_confusion(confusion_matrix(y_test, preds[best]), labels, best)
    joblib.dump({"model": fitted[best], "classes": labels}, "iris_model.pkl")
    print(f"Saved to iris_model.pkl")
    print(f"Test accuracy: {accuracy_score(y_test, preds[best]) * 100:.2f}% | "
          f"Cross-validation accuracy: {res_df.iloc[0]['CV Accuracy'] * 100:.2f}%")

    # 8. Demo: predict three new flowers
    new = pd.DataFrame(
        [[5.1, 3.5, 1.4, 0.2], [6.0, 2.9, 4.5, 1.5], [6.9, 3.1, 5.4, 2.1]],
        columns=X.columns)
    print("\nPredictions for new flowers:")
    for row, p in zip(new.values, fitted[best].predict(new)):
        print(f"  {[float(v) for v in row]}  ->  {labels[p]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Iris.csv", help="path to Kaggle Iris CSV")
    main(ap.parse_args().data)
