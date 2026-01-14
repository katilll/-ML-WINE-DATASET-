"""
Assignment 4 - ML Model for Wine Dataset - Algorithm Comparison

Task:
1) Wine dataset load karo
2) Minimum 5 algorithms compare karo
3) Cross Validation accuracy nikaalo
4) Boxplot banao
5) Best model select karo (highest mean accuracy)
6) Best model ko Train/Test split pe evaluate karo

Submit: This python program file
"""

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ML Models
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def main():
    print("==============================================")
    print("✅ Assignment 4 - Wine Dataset Model Comparison")
    print("==============================================\n")

    # ------------------------------------------------
    # 1) Load Wine Dataset
    # ------------------------------------------------
    wine = load_wine()
    X = wine.data
    y = wine.target

    print("✅ Wine Dataset Loaded Successfully!")
    print(f"➡️ Total Samples: {X.shape[0]}")
    print(f"➡️ Total Features: {X.shape[1]}")
    print(f"➡️ Classes: {np.unique(y)}")
    print(f"➡️ Class Names: {wine.target_names}\n")

    # ------------------------------------------------
    # 2) Split Dataset (Train-Test)
    # ------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("✅ Dataset Split Completed!")
    print(f"➡️ Training Samples: {X_train.shape[0]}")
    print(f"➡️ Testing Samples : {X_test.shape[0]}\n")

    # ------------------------------------------------
    # 3) Define Algorithms (Minimum 5)
    # ------------------------------------------------
    # NOTE: Scaling is required for LR, KNN, SVM (best practice)
    models = [
        ("Logistic Regression", Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=5000))
        ])),

        ("KNN", Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ])),

        ("Decision Tree", DecisionTreeClassifier(random_state=42)),

        ("SVM (RBF Kernel)", Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", gamma="scale"))
        ])),

        ("Naive Bayes", GaussianNB()),

        ("Random Forest", RandomForestClassifier(
            n_estimators=200,
            random_state=42
        ))
    ]

    print("✅ Models Selected for Comparison:")
    for name, _ in models:
        print("➡️", name)

    # ------------------------------------------------
    # 4) Cross Validation + Collect Accuracy
    # ------------------------------------------------
    print("\n==============================================")
    print("📌 Cross Validation (10-Fold) Accuracy Results")
    print("==============================================")

    kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    results = []
    names = []

    for name, model in models:
        cv_scores = cross_val_score(model, X_train, y_train, cv=kfold, scoring="accuracy")

        results.append(cv_scores)
        names.append(name)

        print(f"\n{name}")
        print(f"Scores: {np.round(cv_scores, 4)}")
        print(f"Mean Accuracy: {cv_scores.mean():.4f}")
        print(f"Std Dev      : {cv_scores.std():.4f}")

    # ------------------------------------------------
    # 5) Boxplot for Comparison
    # ------------------------------------------------
    print("\n✅ Showing Boxplot (Accuracy Comparison)...")

    plt.figure(figsize=(12, 6))
    plt.boxplot(results, labels=names)
    plt.title("Wine Dataset - Algorithm Comparison (Accuracy Boxplot)")
    plt.xlabel("Algorithms")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=25)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ------------------------------------------------
    # 6) Best Model Selection (Highest Mean CV Accuracy)
    # ------------------------------------------------
    mean_scores = [score.mean() for score in results]
    best_index = int(np.argmax(mean_scores))

    best_model_name = names[best_index]
    best_model = models[best_index][1]

    print("\n==============================================")
    print("✅ Best Model Selected (Based on CV Mean Accuracy)")
    print("==============================================")
    print(f"🏆 Best Model Name: {best_model_name}")
    print(f"🏆 Best CV Mean Accuracy: {mean_scores[best_index]:.4f}")

    # ------------------------------------------------
    # 7) Train Best Model and Evaluate on Test Set
    # ------------------------------------------------
    print("\n==============================================")
    print("📌 Final Evaluation of Best Model on Test Set")
    print("==============================================")

    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)

    test_accuracy = accuracy_score(y_test, y_pred)

    print(f"✅ Test Accuracy: {test_accuracy:.4f}")

    print("\n📌 Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\n📌 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=wine.target_names))

    print("\n✅ Program Completed Successfully! ✅")


# Run program
if __name__ == "__main__":
    main()
