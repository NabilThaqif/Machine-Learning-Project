"""Train the four MLP configurations and save the final model for the app.

Run once:  python train_model.py
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).parent
FEATURES = ["variance", "skewness", "curtosis", "entropy"]
SEED = 42

CONFIGS = {
    "Config 1": dict(hidden_layer_sizes=(4,), activation="relu",
                     solver="adam", learning_rate_init=0.001, max_iter=200),
    "Config 2": dict(hidden_layer_sizes=(8, 4), activation="relu",
                     solver="adam", learning_rate_init=0.01, max_iter=500),
    "Config 3": dict(hidden_layer_sizes=(16, 8), activation="tanh",
                     solver="adam", learning_rate_init=0.01, max_iter=500),
    "Config 4": dict(hidden_layer_sizes=(8, 4), activation="relu",
                     solver="sgd", batch_size=32, learning_rate_init=0.01,
                     max_iter=500),
}
# Selected in Chapter 4 by cross-validation accuracy, then fewest parameters.
# Configs 2 and 4 tie on both, and Adam was preferred to plain SGD.
FINAL = "Config 2"


def main():
    df = pd.read_csv(BASE / "data" / "data_banknote_authentication.txt",
                     header=None, names=FEATURES + ["class"])
    n_raw = len(df)
    # Identical rows could land in both the training and the testing set.
    df = df.drop_duplicates().reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES].to_numpy(), df["class"].to_numpy(),
        test_size=0.2, stratify=df["class"], random_state=SEED)

    # The scaler learns its mean and standard deviation from training data only.
    scaler = StandardScaler().fit(X_train)

    rows, models = [], {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for name, cfg in CONFIGS.items():
        scores = cross_val_score(
            make_pipeline(StandardScaler(),
                          MLPClassifier(random_state=SEED, **cfg)),
            X_train, y_train, cv=cv, scoring="accuracy")
        mlp = MLPClassifier(random_state=SEED, **cfg)
        mlp.fit(scaler.transform(X_train), y_train)
        pred = mlp.predict(scaler.transform(X_test))
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        models[name] = mlp
        rows.append(dict(
            configuration=name, hidden_layers=str(cfg["hidden_layer_sizes"]),
            activation=cfg["activation"], solver=cfg["solver"],
            parameters=sum(w.size for w in mlp.coefs_ + mlp.intercepts_),
            iterations=mlp.n_iter_, cv_accuracy=scores.mean(),
            cv_std=scores.std(), accuracy=accuracy_score(y_test, pred),
            precision=precision_score(y_test, pred),
            recall=recall_score(y_test, pred), f1=f1_score(y_test, pred),
            loss=mlp.loss_, tn=tn, fp=fp, fn=fn, tp=tp))
    results = pd.DataFrame(rows)

    out = BASE / "artifacts"
    out.mkdir(exist_ok=True)
    results.round(4).to_csv(out / "results_comparison.csv", index=False)
    final = results.set_index("configuration").loc[FINAL]
    joblib.dump(dict(
        model=models[FINAL], scaler=scaler, features=FEATURES,
        ranges={f: (float(df[f].min()), float(df[f].max()))
                for f in FEATURES},
        config_name=FINAL, test_accuracy=float(final["accuracy"]),
        n_test=len(X_test)), out / "banknote_mlp.joblib")
    pd.DataFrame(X_test, columns=FEATURES).assign(**{"class": y_test}).to_csv(
        BASE / "data" / "test_set.csv", index=False)

    print(f"{n_raw} records loaded, {len(df)} after removing duplicates")
    print(f"{len(X_train)} training and {len(X_test)} testing records\n")
    print(results.round(4).to_string(index=False))
    print(f"\nSaved {FINAL} to artifacts/banknote_mlp.joblib")


if __name__ == "__main__":
    main()
