"""Cross-validated Bayesian model search and holdout evaluation."""

import math
from contextlib import nullcontext
from time import perf_counter

import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error, r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from threadpoolctl import threadpool_limits

from app.datasets import infer_task
from app.features import column_kinds, model_pipeline
from app.monitoring import build_baseline


SEED = 42
FAMILIES = {
    "boosting": "Gradient Boosting", "forest": "Random Forest",
    "linear": "Linear Model", "neural": "Neural Network",
}
DEFAULTS = {
    "boosting": {"learning_rate": .08, "max_leaf_nodes": 23, "min_samples_leaf": 12, "max_iter": 100},
    "forest": {"n_estimators": 100, "max_depth": 14, "min_samples_leaf": 2, "max_features": .8},
    "linear": {"strength": 1.0},
    "neural": {"layers": 1, "width": 32, "shape": "flat", "activation": "relu",
               "alpha": .0005, "learning_rate": .003},
}
OPTIMIZATION = {"classification": ("f1_macro", "Macro F1"), "regression": ("r2", "R²")}
optuna.logging.set_verbosity(optuna.logging.WARNING)


def model_for(family, trial, classification):
    if family == "linear":
        strength = trial.suggest_float("strength", .001, 100, log=True)
        return (LogisticRegression(C=strength, max_iter=600, class_weight="balanced")
                if classification else Ridge(alpha=strength))
    if family == "forest":
        model = RandomForestClassifier if classification else RandomForestRegressor
        return model(
            n_estimators=trial.suggest_int("n_estimators", 70, 170),
            max_depth=trial.suggest_int("max_depth", 4, 24),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 9),
            max_features=trial.suggest_float("max_features", .4, 1.0),
            random_state=SEED, n_jobs=1, **({"class_weight": "balanced"} if classification else {}),
        )
    if family == "boosting":
        model = HistGradientBoostingClassifier if classification else HistGradientBoostingRegressor
        return model(
            learning_rate=trial.suggest_float("learning_rate", .025, .24, log=True),
            max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 8, 40),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 4, 28),
            max_iter=trial.suggest_int("max_iter", 65, 180),
            random_state=SEED, **({"class_weight": "balanced"} if classification else {}),
        )
    model = MLPClassifier if classification else MLPRegressor
    depth = trial.suggest_int("layers", 1, 3)
    width = trial.suggest_categorical("width", [16, 32, 64, 96])
    shape = trial.suggest_categorical("shape", ["flat", "tapered"])
    architecture = tuple(width if shape == "flat" else max(8, width // (2 ** index))
                         for index in range(depth))
    return model(
        hidden_layer_sizes=architecture,
        activation=trial.suggest_categorical("activation", ["relu", "tanh"]),
        alpha=trial.suggest_float("alpha", .00001, .1, log=True),
        learning_rate_init=trial.suggest_float("learning_rate", .0005, .015, log=True),
        max_iter=160, n_iter_no_change=12, random_state=SEED,
    )


def make_pipeline(family, params, classification):
    model = model_for(family, optuna.trial.FixedTrial(params), classification)
    if not classification and family == "neural":
        from sklearn.compose import TransformedTargetRegressor
        from sklearn.preprocessing import StandardScaler
        model = TransformedTargetRegressor(regressor=model, transformer=StandardScaler())
    return model_pipeline(model)


def prepare(frame, target, task):
    initial_rows = len(frame)
    frame = frame.dropna(subset=[target]).drop_duplicates().reset_index(drop=True)
    task = infer_task(frame[target]) if task == "auto" else task
    x = frame.drop(columns=[target])
    unused = [column for column in x if x[column].nunique(dropna=False) <= 1]
    x = x.drop(columns=unused)
    if len(frame) < 20 or x.empty:
        raise ValueError("Training needs at least 20 usable unique rows and one varying feature.")
    if task == "classification":
        y = frame[target].astype(str)
        counts = y.value_counts()
        if not 2 <= len(counts) <= 30 or counts.min() < 3:
            raise ValueError("Classification requires 2–30 classes and at least 3 rows per class after cleaning.")
        holdout_size = max(len(counts), math.ceil(len(y) * .2))
        if len(y) - holdout_size < len(counts) * 2:
            raise ValueError("There are too few rows to reserve a holdout and cross-validate every class.")
        # Keep every class in the holdout and reserve at least two training examples per class.
        mandatory = y.groupby(y, sort=False).sample(n=1, random_state=SEED).index
        remaining = y.drop(mandatory)
        rng = np.random.default_rng(SEED)
        extras = []
        for _, group in remaining.groupby(remaining, sort=False):
            eligible = rng.permutation(group.index)[:max(0, len(group) - 2)]
            extras.extend(eligible.tolist())
        rng.shuffle(extras)
        test_indices = list(mandatory) + extras[:holdout_size - len(mandatory)]
        train_indices = x.index.difference(test_indices)
        x_train, x_test = x.loc[train_indices], x.loc[test_indices]
        y_train, y_test = y.loc[train_indices], y.loc[test_indices]
        folds = min(3, int(y_train.value_counts().min()))
        cv = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    else:
        y = pd.to_numeric(frame[target], errors="coerce").astype(float)
        if not np.isfinite(y).all() or y.nunique() < 2:
            raise ValueError("Regression requires a finite numeric target with more than one distinct value.")
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=.2, random_state=SEED)
        cv = KFold(3, shuffle=True, random_state=SEED)
    return task, x_train, x_test, y_train, y_test, cv, {
        "training_rows": len(x_train), "holdout_rows": len(x_test), "removed_rows": initial_rows - len(x),
        "dropped_features": unused, "folds": cv.n_splits,
    }


def recommend(profile, task, history):
    prior = ["boosting", "forest", "linear", "neural"] if profile["columns"] < 40 else [
        "linear", "forest", "boosting", "neural"
    ]
    ranked = []
    for result in history:
        if result["task"] != task:
            continue
        other = result["profile"]
        distance = abs(math.log(profile["rows"] / other["rows"]))
        distance += abs(math.log(profile["columns"] / other["columns"]))
        distance += 2 * abs(profile["category_ratio"] - other["category_ratio"])
        ranked.append((distance, result))
    neighbors = [entry for entry in sorted(ranked, key=lambda entry: entry[0])[:5] if entry[0] <= 2.5]
    if not neighbors:
        return prior, {}, 0
    rankings = {family: 0.0 for family in FAMILIES}
    warm = {}
    for distance, result in neighbors:
        for rank, candidate in enumerate(result["leaderboard"]):
            family = candidate["family"]
            rankings[family] += (len(FAMILIES) - rank) / (1 + distance)
            warm.setdefault(family, candidate["params"])
    return sorted(prior, key=lambda family: rankings[family], reverse=True), warm, len(neighbors)


def run_search(x, y, cv, task, priority, warm, budget, progress):
    studies = {}
    for index, family in enumerate(priority):
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(
            seed=SEED + index, n_startup_trials=2
        ))
        study.enqueue_trial(warm.get(family, DEFAULTS[family]))
        studies[family] = study

    def best(family):
        complete = [trial.value for trial in studies[family].trials
                    if trial.state == optuna.trial.TrialState.COMPLETE]
        return max(complete, default=float("-inf"))

    trials = []
    errors = []
    for index in range(budget):
        if index < len(priority):
            family = priority[index]
        elif index < 6:
            family = "neural"
        elif index < 8:
            family = next((item for item in priority if item != "neural"
                           and len(studies[item].trials) < 2), priority[0])
        else:
            candidates = sorted(priority, key=best, reverse=True)
            family = candidates[0] if index % 4 != 0 else min(
                candidates[:3], key=lambda item: len(studies[item].trials)
            )
        study = studies[family]
        trial = study.ask()
        progress(20 + int(60 * index / budget), f"Trial {index + 1}/{budget} · {FAMILIES[family]}",
                 trials=trials)
        started = perf_counter()
        try:
            model_for(family, trial, task == "classification")
            pipeline = make_pipeline(family, trial.params, task == "classification")
            scores = cross_val_score(pipeline, x, y, cv=cv, scoring=OPTIMIZATION[task][0],
                                     n_jobs=1, error_score="raise")
            score = float(scores.mean())
            if not np.isfinite(score):
                raise ValueError("Cross-validation returned a nonfinite score.")
        except (ValueError, FloatingPointError) as exc:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            errors.append(f"{FAMILIES[family]}: {exc}")
            trials.append({"number": index + 1, "model": FAMILIES[family], "status": "failed"})
            continue
        study.tell(trial, score)
        trials.append({"number": index + 1, "model": FAMILIES[family], "family": family,
                       "score": score, "std": float(scores.std()), "params": trial.params,
                       "seconds": round(perf_counter() - started, 2), "status": "complete"})
    leaderboard = [max((trial for trial in trials if trial.get("family") == family),
                       key=lambda trial: trial["score"]) for family in priority if np.isfinite(best(family))]
    if not leaderboard:
        raise ValueError(f"All model trials failed. {errors[0] if errors else ''}")
    return sorted(leaderboard, key=lambda trial: trial["score"], reverse=True), trials


def train(frame, config, history, progress, limit_threads=True):
    progress(8, "Cleaning data and preparing validation splits")
    task, x_train, x_test, y_train, y_test, cv, details = prepare(frame, config["target"], config["task"])
    kinds = column_kinds(x_train)
    profile = {"rows": len(x_train), "columns": len(kinds),
               "category_ratio": sum(kind != "number" for kind in kinds.values()) / len(kinds)}
    if "search_plan" in config:
        plan = config["search_plan"]
        priority, warm, matches = plan["priority"], plan["warm"], plan["matched_runs"]
    else:
        priority, warm, matches = recommend(profile, task, history)
    search_plan = {"priority": priority, "warm": warm, "matched_runs": matches}
    progress(17, "Ranking model families", resolved_task=task)
    thread_context = threadpool_limits(limits=2) if limit_threads else nullcontext()
    with thread_context:
        leaderboard, trials = run_search(x_train, y_train, cv, task, priority, warm, config["budget"], progress)
        selected_family = config.get("model_family", "auto")
        winner = leaderboard[0] if selected_family == "auto" else next(
            (trial for trial in leaderboard if trial["family"] == selected_family), None)
        if winner is None:
            raise ValueError("The selected model family did not finish a successful trial.")
        progress(83, "Fitting the winning pipeline", trials=trials, leaderboard=leaderboard)
        pipeline = make_pipeline(winner["family"], winner["params"], task == "classification")
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        metrics = (
            {"macro_f1": f1_score(y_test, predictions, average="macro", zero_division=0),
             "accuracy": accuracy_score(y_test, predictions)} if task == "classification" else
            {"r2": r2_score(y_test, predictions), "mae": mean_absolute_error(y_test, predictions),
             "rmse": root_mean_squared_error(y_test, predictions)}
        )
        progress(91, "Measuring feature importance and creating a drift baseline")
        sample = x_test.sample(n=min(len(x_test), 450), random_state=SEED)
        importance = permutation_importance(pipeline, sample, y_test.loc[sample.index], n_repeats=3,
                                            scoring=OPTIMIZATION[task][0], random_state=SEED, n_jobs=1)
    explanations = sorted(
        [{"feature": key, "importance": float(mean), "std": float(std)}
         for key, mean, std in zip(kinds, importance.importances_mean, importance.importances_std)],
        key=lambda item: item["importance"], reverse=True,
    )
    schema = [{"name": key, "kind": kind} for key, kind in kinds.items()]
    representative = {}
    for key, kind in kinds.items():
        present = x_train[key].dropna()
        if present.empty:
            representative[key] = None
        elif kind == "number":
            representative[key] = present.median()
        elif kind == "date":
            dates = pd.to_datetime(present, errors="coerce", format="mixed", utc=True).dropna()
            representative[key] = dates.sort_values().iloc[len(dates) // 2].isoformat()
        else:
            representative[key] = present.mode().iloc[0]
    sample_payload = pd.DataFrame([representative]).to_json(orient="records")
    result = {"task": task, "target": config["target"], "metric": OPTIMIZATION[task][1],
              "winner": winner, "metrics": metrics, "profile": profile, "leaderboard": leaderboard,
              "trials": trials, "importance": explanations, "details": details, "schema": schema,
              "sample": sample_payload, "meta_learning": {"matched_runs": matches, "priority": priority},
              "search_plan": search_plan, "seed": SEED, "selection": selected_family}
    if task == "classification":
        labels = list(pipeline.classes_)
        result["confusion"] = {"labels": labels,
                               "matrix": confusion_matrix(y_test, predictions, labels=labels).tolist()}
    artifact = {"pipeline": pipeline, "schema": schema, "baseline": build_baseline(x_train, kinds),
                "task": task, "target": config["target"], "importance": explanations,
                "sample": sample_payload, "confusion": result.get("confusion")}
    return result, artifact
