import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, classification_report,
    mean_squared_error, r2_score
)
from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from interpret import show  # best used inside Jupyter for interactive display
import shap
import matplotlib.pyplot as plt
import joblib
import warnings
from backend.model.preprocess import *
from backend.model.ebm_visualizations import *

warnings.filterwarnings("ignore")
"""
def plot_ebm_global(ebm_global, save_path="ebm_global_importance.png"):
    import matplotlib.pyplot as plt

    names = ebm_global.data()["names"]
    scores = ebm_global.data()["scores"]

    # importance = mean absolute contribution
    importances = [np.mean(np.abs(s)) for s in scores]

    order = np.argsort(importances)[::-1]

    plt.figure(figsize=(8, 6))
    plt.barh(
        [names[i] for i in order[:20]][::-1],
        [importances[i] for i in order[:20]][::-1]
    )
    plt.xlabel("Mean |Contribution|")
    plt.title("EBM Global Feature Importance")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()"""

def plot_ebm_shape(ebm_global, feature_name, save_path):
    import matplotlib.pyplot as plt
    import numpy as np

    data = ebm_global.data()
    idx = data["names"].index(feature_name)

    feat_data = ebm_global.data(idx)

    xs = feat_data["names"]
    ys = feat_data["scores"]

    n = min(len(xs), len(ys))
    xs = xs[:n]
    ys = ys[:n]

    plt.figure(figsize=(6, 4))
    plt.plot(xs, ys, marker="o")
    plt.xlabel(feature_name)
    plt.ylabel("Contribution")
    plt.title(f"EBM Shape: {feature_name}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()



def get_top_k_ebm_features(ebm_global, k=5):
    data = ebm_global.data()
    names = np.array(data["names"])
    scores = data["scores"]

    # keep only numeric features (prefixed with "num_")
    mask = np.array([n.startswith("num_") for n in names])

    names_f = names[mask]
    scores_f = [s for s, m in zip(scores, mask) if m]

    importances = np.array([np.mean(np.abs(s)) for s in scores_f])
    top_idx = np.argsort(importances)[::-1][:k]

    return list(names_f[top_idx])



def train_ebm_with_shap(
    features_df: pd.DataFrame,
    target_col: str,
    participant_col: str=None,   # optional column to preserve (not used as feature)
    categorical_cols: list=None, # optional list of categorical column names in features_df
    test_size: float=0.2,
    random_state: int=42,
    ebm_params: dict=None,
    shap_background_size: int=100
):
    """
    Train an EBM (classification or regression depending on y dtype) and compute SHAP explainability.
    Returns a dict with model, pipeline, X_train, X_test, y_train, y_test, explanations (shap), metrics.
    """

    # 1) Prepare X,y
    df = features_df.copy()
    if participant_col is not None and participant_col in df.columns:
        df = df.drop(columns=[participant_col])

    if target_col not in df.columns:
        raise ValueError(f"target_col '{target_col}' not found in dataframe")

    # Drop rows with no target
    df = df[~df[target_col].isna()].reset_index(drop=True)
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # auto-detect categorical columns if not provided
    if categorical_cols is None:
        # consider object, category, or small-unique-count numeric columns as categorical
        cat = list(X.select_dtypes(include=['object', 'category']).columns)
        # include numeric cols with very few uniques (<= 10) as categorical candidates
        for c in X.select_dtypes(include=[np.number]).columns:
            if X[c].nunique(dropna=True) <= 10:
                cat.append(c)
        categorical_cols = sorted(list(set(cat)))

    numeric_cols = [c for c in X.columns if c not in categorical_cols]

    # 2) Train/test split (stratify if classification and y is discrete)
    is_classification = False
    if pd.api.types.is_numeric_dtype(y):
        # numeric -> regression unless values are integers with few unique values
        if pd.api.types.is_integer_dtype(y) and y.nunique() <= 10:
            is_classification = True
        else:
            is_classification = False
    else:
        is_classification = True

    if is_classification:
        # attempt stratify; fallback to None if stratify fails
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=y
            )
        except Exception:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

    # 3) Preprocessing pipeline
    # Numeric pipeline: impute -> scale (scaling not strictly required for EBM but fine)
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical pipeline: impute -> ordinal encode
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    ])

    preproc = ColumnTransformer([
        ("num", num_pipeline, numeric_cols),
        ("cat", cat_pipeline, categorical_cols)
    ], remainder='drop', sparse_threshold=0)

    # Fit preprocessor on training set
    preproc.fit(X_train)

    # Transform
    X_train_proc = pd.DataFrame(preproc.transform(X_train),
                                columns = preproc.get_feature_names_out(),
                                index = X_train.index)
    X_test_proc = pd.DataFrame(preproc.transform(X_test),
                                columns = preproc.get_feature_names_out(),
                                index = X_test.index)

    # 4) Instantiate EBM
    if ebm_params is None:
        ebm_params = {}

    if is_classification:
        model = ExplainableBoostingClassifier(random_state=random_state, feature_names=list(X_train_proc.columns), **ebm_params)
    else:
        model = ExplainableBoostingRegressor(random_state=random_state, feature_names=list(X_train_proc.columns), **ebm_params)

    # 5) Fit EBM
    print("Fitting EBM... (this can take some time depending on features)")
    model.fit(X_train_proc.values, y_train.values)  # interpret's EBM accepts numpy arrays

    # 6) Predictions and metrics
    if is_classification:
        y_pred = model.predict(X_test_proc.values)
        try:
            y_proba = model.predict_proba(X_test_proc.values)[:, 1]  # probability for positive class (if binary)
        except Exception:
            y_proba = None
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted') if len(np.unique(y_test))>1 else np.nan
        roc = roc_auc_score(y_test, y_proba) if (y_proba is not None and len(np.unique(y_test))==2) else None
        print("Classification results:")
        print(f"  Accuracy: {acc:.4f}")
        print(f"  F1 (weighted): {f1:.4f}")
        if roc is not None:
            print(f"  ROC-AUC: {roc:.4f}")
        print("Classification report:")
        print(classification_report(y_test, y_pred))
        metrics = {'accuracy': acc, 'f1_weighted': f1, 'roc_auc': roc}
    else:
        y_pred = model.predict(X_test_proc.values)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        print("Regression results:")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  R^2: {r2:.4f}")
        metrics = {'rmse': rmse, 'r2': r2}

    # 7) EBM built-in explainability
    # Global explanation:
    print("Generating EBM global explanation object...")
    ebm_global = model.explain_global()  # interpret.explain object
    # Local explanation example: explain one sample (use explain_local on test set)
    try:
        ebm_local = model.explain_local(X_test_proc.values, y_test.values)
    except Exception:
        # fallback: explain local without labels
        ebm_local = model.explain_local(X_test_proc.values)

    

    # If running inside Jupyter, you can display interactive explanation:
    # from interpret import show
    # show(ebm_global)   # interactive global view
    # show(ebm_local)    # interactive local view (per sample)

    # 8) SHAP explainability (approximate using small background)
    # We'll create a small background from X_train_proc (shap is expensive).
    bg = X_train_proc.sample(n=min(shap_background_size, len(X_train_proc)), random_state=random_state).to_numpy()

    # Build a prediction function for shap. If classifier, use probability for positive class if binary else class probabilities
    if is_classification:
        # If binary, we'll explain the positive-class probability
        def predict_fn(x):
            proba = model.predict_proba(x)
            # if binary -> return positive probability
            if proba.shape[1] == 2:
                return proba[:, 1]
            # if multiclass -> return full matrix (shap handles multiclass)
            return proba
    else:
        def predict_fn(x):
            return model.predict(x)
    ''' SHAP
    print("Building SHAP Explainer (may take a bit)...")
    shap_explainer = shap.Explainer(predict_fn, bg)   # shap will choose a suitable explainer
    # compute shap values for test subset (to keep compute reasonable)
    X_test_for_shap = X_test_proc.sample(n=min(200, len(X_test_proc)), random_state=random_state).to_numpy()
    shap_values = shap_explainer(X_test_for_shap)

    # 9) Plots: EBM global and local (Interpret) and SHAP beeswarm + waterfall
    # NOTE: `show(ebm_global)` works in notebooks. For reproducible static plots we'll:
    # - plot SHAP beeswarm for most important features
    fig_beeswarm = None
    try:
        plt.figure(figsize=(8,6))
        shap.plots.beeswarm(shap_values, max_display=20)
        fig_beeswarm = plt.gcf()
        fig_beeswarm.savefig("shap_beeswarm.png", dpi=150)
        plt.close(fig_beeswarm)
        print("Saved shap_beeswarm.png")
    except Exception as e:
        print("Could not create SHAP beeswarm:", e)

    # Save a waterfall plot for the first sample (if regression or binary classification)
    fig_waterfall = None
    try:
        # shap values object for a single row:
        single = shap_values[0]
        plt.figure(figsize=(6,5))
        shap.plots.waterfall(single)
        fig_waterfall = plt.gcf()
        fig_waterfall.savefig("shap_waterfall_sample0.png", dpi=150)
        plt.close(fig_waterfall)
        print("Saved shap_waterfall_sample0.png")
    except Exception as e:
        print("Could not create SHAP waterfall:", e)'''

    # Optionally show EBM's interactive explanation in Jupyter:
    # show(ebm_global)
    # show(ebm_local)
    """
    plot_ebm_global(ebm_global)
    top_features = get_top_k_ebm_features(ebm_global, k=5)
    for feat in top_features:
        plot_ebm_shape(ebm_global, feat, f"ebm_shape_{feat}.png")"""

    # 10) Package outputs
    out = {
        'model': model,
        'preprocessor': preproc,
        'X_train': X_train_proc,
        'X_test': X_test_proc,
        'y_train': y_train,
        'y_test': y_test,
        'ebm_global': ebm_global,
        'ebm_local': ebm_local,
        #'shap_explainer': shap_explainer,
        #'shap_values_sample': shap_values,
        'metrics': metrics
    }

    return out
"""
root = r"datasets\WEEE\dataset"
weee = load_weee_root(root)
features_df = df_from_data(weee)
results = train_ebm_with_shap(features_df, target_col='Readiness',
                              participant_col='Participant')


ebm_global = results['ebm_global']
X_train_proc = results['X_train']   # DataFrame used as reference


# Plot global importance (top 20)
plot_ebm_global(ebm_global, top_n=20, save_path="ebm_global_top20.png")

# Plot shape + individual's contribution for a single feature
top_features = get_top_k_ebm_features(ebm_global, k=5)
for feature in top_features:
    plot_ebm_shape_with_local(ebm_global, feature_name=feature,
                            X_reference_df=X_train_proc, sample_row=row,
                            save_path=feature + "_local.png")

# Plot actionability (recommendation) plot for that individual
plot_actionability(ebm_global, X_reference_df=X_train_proc, sample_row=row,
                   save_path="actionability_row7.png")


joblib.dump({
    "model": results["model"],
    "preprocessor": results["preprocessor"],
    "feature_names": list(results["X_train"].columns),
    "metrics": results["metrics"],
    "ebm_global": results["ebm_global"],
    "ebm_local": results["ebm_local"],
    "X_train": results["X_train"]
}, "ebm_2.joblib")

"""


bundle = joblib.load("ebm_2.joblib")
model = bundle["model"]
X = bundle["X_train"]
ebm_global = bundle["ebm_global"]

idx, row = sample_one_record_from_processed(X, random_state=7)
features = [
    "num__ACC_acc_activity_frac",
    "num__EDA_eda_shannon_entropy",
    "num__EDA_eda_median",
    "num__BVP_hr_median_bpm",
    "num__BVP_hr_std_bpm",
    "num__ACC_acc_mean_x"
]

result = predict(
    model=model,
    row=row,
    feature_names=features
)

global_contributions = get_global_feature_contributions(ebm_global, features)
print(result, global_contributions)


