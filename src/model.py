"""Walk-forward LightGBM training for separate UP and DOWN probability models."""

from dataclasses import dataclass
import lightgbm as lgb
import pandas as pd


@dataclass
class WalkForwardResult:
    """Out-of-sample P(UP) / P(DOWN) predictions and final trained models."""

    oos_p_up: pd.Series
    oos_p_down: pd.Series
    final_up_model: lgb.LGBMClassifier
    final_down_model: lgb.LGBMClassifier
    top_features: list[tuple[str, float]]


def build_lgbm_classifier(random_state: int = 42) -> lgb.LGBMClassifier:
    """Create a regularized LightGBM classifier suited for noisy financial bars."""
    return lgb.LGBMClassifier(
        n_estimators=180,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=1.0,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )


def _walk_forward_single(
    X: pd.DataFrame,
    y: pd.Series,
    effective_train: int,
    effective_step: int,
    horizon_bars: int,
    random_state: int,
) -> tuple[pd.Series, lgb.LGBMClassifier]:
    """Run purged walk-forward CV for a single binary target."""
    n = len(X)
    preds: list[pd.Series] = []
    for split_idx in range(effective_train, n, effective_step):
        train_end = max(1, split_idx - horizon_bars)
        test_end = min(split_idx + effective_step, n)

        X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
        X_test = X.iloc[split_idx:test_end]
        if X_test.empty:
            continue

        model = build_lgbm_classifier(random_state=random_state)
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:, 1]
        preds.append(pd.Series(prob, index=X_test.index))

    oos_probs = pd.concat(preds).sort_index()
    final_model = build_lgbm_classifier(random_state=random_state)
    final_model.fit(X, y)
    return oos_probs, final_model


def walk_forward_predict(
    labeled_df: pd.DataFrame,
    feature_cols: list[str],
    train_bars: int = 1500,
    step_bars: int = 250,
    horizon_bars: int = 1,
    random_state: int = 42,
) -> WalkForwardResult:
    """Train separate purged walk-forward UP and DOWN classifiers."""
    n = len(labeled_df)
    if n < 200:
        raise ValueError(f"Not enough bars ({n}) for walk-forward training. Need at least 200.")

    effective_train = min(train_bars, int(n * 0.6))
    # Cap walk-forward folds (6 for large 3min/5min datasets, 12 otherwise) to keep runtime snappy
    max_folds = 6 if n > 30_000 else 12
    effective_step = max(step_bars, (n - effective_train) // max_folds)
    effective_step = min(effective_step, max(50, (n - effective_train) // 4))
    X = labeled_df[feature_cols]

    oos_p_up, final_up = _walk_forward_single(
        X, labeled_df["target_up"], effective_train, effective_step, horizon_bars, random_state
    )
    oos_p_down, final_down = _walk_forward_single(
        X, labeled_df["target_down"], effective_train, effective_step, horizon_bars, random_state
    )

    combined_imp = final_up.feature_importances_ + final_down.feature_importances_
    importances = sorted(
        zip(feature_cols, combined_imp.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )

    return WalkForwardResult(
        oos_p_up=oos_p_up,
        oos_p_down=oos_p_down,
        final_up_model=final_up,
        final_down_model=final_down,
        top_features=importances[:5],
    )
