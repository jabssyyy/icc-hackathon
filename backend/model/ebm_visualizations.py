# ebm_explain_viz.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
import textwrap

# ---------- Helper utilities ----------
def _try_parse_numeric_bin_labels(bin_labels):
    """
    Convert EBM bin_labels to numeric x-centers.
    bin_labels may be:
      - a list/array of numeric values (floats/ints)
      - a list of strings like "(0.0, 1.5]" or "(-inf, 0]" or "0-1"
      - categories
    Returns numeric centers array and a boolean flag if conversion was exact.
    """
    xs = []
    exact = True
    for lab in bin_labels:
        # numeric already
        try:
            val = float(lab)
            xs.append(val)
            continue
        except Exception:
            pass
        # try to extract numbers from range-like strings
        if isinstance(lab, str):
            nums = []
            for token in ["(", ")", "[", "]", "<=", ">=", "<", ">", ",", "-", " "]:
                lab = lab.replace(token, " ")
            # keep digits, decimals, negative signs and 'inf'
            tokens = lab.split()
            for t in tokens:
                if t.lower() in ("inf", "-inf"):
                    continue
                try:
                    nums.append(float(t))
                except Exception:
                    pass
            if len(nums) == 1:
                xs.append(nums[0])
            elif len(nums) >= 2:
                # take midpoint
                xs.append(float(np.mean(nums[:2])))
            else:
                # fallback to index-based
                xs.append(np.nan)
                exact = False
        else:
            xs.append(np.nan)
            exact = False
    xs = np.array(xs, dtype=float)
    # if many NaNs, replace with evenly spaced indices
    if np.isnan(xs).sum() > 0:
        n = len(bin_labels)
        fallback = np.arange(n).astype(float)
        # fill NaNs with fallback while preserving parsed values
        xs = np.where(np.isnan(xs), fallback, xs)
        exact = False
    return xs, exact

def _interp_value_from_shape(xs, ys, x_val):
    """
    Given numeric xs (monotonic not required) and ys (shape contributions),
    return interpolated f(x_val) using numpy.interp after sorting xs.
    """
    if xs is None or len(xs) == 0 or ys is None or len(ys) == 0:
        return np.nan
    # sort by xs for interpolation
    order = np.argsort(xs)
    xs_s = np.asarray(xs)[order]
    ys_s = np.asarray(ys)[order]
    # if x_val outside range, use extrapolation by nearest
    try:
        return float(np.interp(x_val, xs_s, ys_s, left=ys_s[0], right=ys_s[-1]))
    except Exception:
        # fallback: nearest neighbor
        idx = np.argmin(np.abs(xs_s - x_val))
        return float(ys_s[idx])

# ---------- Plot theme setup ----------
def _apply_modern_style():
    """
    Small central function to apply consistent modern/vibrant style to matplotlib.
    You can edit rcParams here to change fonts, grid style, etc.
    """
    plt.rcParams.update({
        "figure.dpi": 150,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.25,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })

# ---------- Main plotting functions ----------
def plot_ebm_global(ebm_global, top_n=20, save_path="ebm_global_importance.png",
                    figsize=(9,6), cmap_name="plasma", title="EBM Global Feature Importance"):
    """
    Horizontal bar chart of global importance (mean |contribution|) using ebm_global.data().
    - ebm_global: model.explain_global() object (interpret)
    - top_n: how many features to show
    - cmap_name: matplotlib colormap name for bars (customizable)
    - saves PNG to save_path
    """
    _apply_modern_style()
    data = ebm_global.data()
    names = list(data["names"])
    scores = data["scores"]  # list of arrays for each feature (contribution values per bin)
    # compute mean absolute contribution per feature
    importances = np.array([np.nanmean(np.abs(s)) for s in scores])
    order = np.argsort(importances)[::-1][:top_n]
    labels = [names[i] for i in order][::-1]
    vals = [float(importances[i]) for i in order][::-1]

    cmap = cm.get_cmap(cmap_name)
    colors = [cmap(i / max(1, len(vals)-1)) for i in range(len(vals))]

    fig, ax = plt.subplots(figsize=figsize)
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, vals, color=colors, edgecolor='none', height=0.65)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Mean |Contribution|")
    ax.set_title(title)
    # add subtle value labels
    for i, v in enumerate(vals):
        ax.text(v + max(vals)*0.005, i, f"{v:.3f}", va='center', fontsize=8, alpha=0.9)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)


def plot_ebm_shape_with_local(ebm_global, feature_name, X_reference_df=None, sample_row=None,
                             save_path="ebm_shape_local.png", figsize=(7,4),
                             cmap_name="viridis", point_color=None, mean_line_color=None,
                             show_hist=True, hist_alpha=0.15):
    """
    Plot global shape function for `feature_name` and overlay:
      - individual's feature value (sample_row[feature_name]) as a marker,
      - the average global contribution computed across X_reference_df (if provided),
      - optionally a translucent histogram of the reference distribution (on a twin axis).
    Parameters:
      - ebm_global: explain_global() object
      - feature_name: string (must be in ebm_global.data()["names"])
      - X_reference_df: DataFrame of processed features (same columns used to train EBM).
                        If provided, used to compute real population mean contribution.
      - sample_row: either a Series (single-row) or dict with feature values. If None, no individual marker.
      - show_hist: if True and X_reference_df provided, plot a small histogram of feature distribution (on x-axis).
    """
    _apply_modern_style()
    data = ebm_global.data()
    names = list(data["names"])
    if feature_name not in names:
        raise ValueError(f"Feature '{feature_name}' not found in ebm_global.names.")
    idx = names.index(feature_name)

    # EBM stores bin labels and scores per bin
    bin_labels = data.get("bin_labels", [None]*len(names))[idx]
    shape_scores = np.atleast_1d(np.asarray(data["scores"][idx], dtype=float))
    # get numeric x positions for plotting
    xs, exact = _try_parse_numeric_bin_labels(bin_labels if bin_labels is not None else list(range(len(shape_scores))))
    # If xs length mismatches shape_scores length, fallback to indices
    if len(xs) != len(shape_scores):
        xs = np.arange(len(shape_scores), dtype=float)
    # For smoothness, sort and optionally interpolate a fine grid
    order = np.argsort(xs)
    xs_s = xs[order]
    ys_s = shape_scores[order]

    # create interpolation grid
    x_fine = np.linspace(xs_s.min(), xs_s.max(), max(200, len(xs_s)*10))
    y_fine = np.interp(x_fine, xs_s, ys_s)

    # compute population mean contribution for feature:
    if X_reference_df is not None and feature_name in X_reference_df.columns:
        # map every sample to a contribution via interpolation
        vals = X_reference_df[feature_name].astype(float).to_numpy()
        contribs = np.array([_interp_value_from_shape(xs_s, ys_s, float(v)) for v in vals])
        pop_mean_contrib = float(np.nanmean(contribs))
    else:
        # fallback: mean of the shape function (unweighted)
        pop_mean_contrib = float(np.nanmean(shape_scores))

    # compute individual's contribution
    individual_contrib = None
    individual_x = None
    if sample_row is not None:
        if isinstance(sample_row, (pd.Series, dict)):
            if feature_name in sample_row:
                individual_x = float(sample_row[feature_name])
                individual_contrib = _interp_value_from_shape(xs_s, ys_s, individual_x)
        else:
            # sample_row could be a scalar value for the feature
            try:
                individual_x = float(sample_row)
                individual_contrib = _interp_value_from_shape(xs_s, ys_s, individual_x)
            except Exception:
                individual_contrib = None

    # Colors
    cmap = cm.get_cmap(cmap_name)
    shape_color = cmap(0.25)
    mean_line_color = mean_line_color or cmap(0.9)
    point_color = point_color or "crimson"

    # Begin plotting
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(x_fine, y_fine, linewidth=2.2, label="Global shape", color=shape_color)
    ax.scatter(xs_s, ys_s, s=36, alpha=0.9, color=shape_color)  # show bin centers
    # horizontal line = population mean contribution
    ax.axhline(pop_mean_contrib, linestyle="--", linewidth=1.6, color=mean_line_color,
               label=f"Population mean contribution ({pop_mean_contrib:.3f})")

    # individual
    if individual_contrib is not None:
        ax.scatter([individual_x], [individual_contrib], s=110, color=point_color, edgecolor='white', linewidth=0.9,
                   zorder=10, label=f"Individual (x={individual_x:.3f}, contrib={individual_contrib:.3f})")
        # draw vertical guide
        ax.vlines(individual_x, ymin=min(y_fine.min(), individual_contrib), ymax=max(y_fine.max(), individual_contrib),
                  linestyles=":", linewidth=1, alpha=0.6, color=point_color)

    ax.set_xlabel(feature_name)
    ax.set_ylabel("Contribution to prediction")
    ax.set_title(f"EBM shape & individual contribution — {feature_name}")
    ax.legend(loc="upper right", fontsize=9)

    # optional histogram on twin axis to give distribution context
    if show_hist and X_reference_df is not None and feature_name in X_reference_df.columns:
        ax2 = ax.twinx()
        vals = X_reference_df[feature_name].astype(float).to_numpy()
        # small histogram (density) with low alpha
        ax2.hist(vals, bins=30, density=True, alpha=hist_alpha, color='grey')
        ax2.set_ylabel("Reference density (visual only)", fontsize=8, color='grey')
        ax2.set_yticks([])
        ax2.set_ylim(0, None)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_actionability(ebm_global, X_reference_df, sample_row, save_path="ebm_actionability.png",
                      figsize=(9,6), cmap_name="magma", top_k_labels=10):
    """
    Actionability scatter:
       x-axis = global importance (mean |contribution|)
       y-axis = local deviation = |local_contrib - population_mean_contrib|
    Points in top-right are high-priority action items.
    - ebm_global: explain_global() object
    - X_reference_df: processed dataframe used to compute population contributions
    - sample_row: a Series or dict representing the individual
    """
    _apply_modern_style()
    data = ebm_global.data()
    names = list(data["names"])
    scores = data["scores"]
    bin_labels_all = data.get("bin_labels", [None]*len(names))

    global_importances = []
    pop_means = []
    local_contribs = []
    xs_for_plot = []

    for i, name in enumerate(names):
        shape_scores = np.atleast_1d(np.asarray(data["scores"][i], dtype=float))
        labels = bin_labels_all[i]
        xs, _ = _try_parse_numeric_bin_labels(labels if labels is not None else list(range(len(shape_scores))))
        # if lengths mismatch, fallback
        if len(xs) != len(shape_scores):
            xs = np.arange(len(shape_scores), dtype=float)
        # population mean (using X_reference_df when available)
        if X_reference_df is not None and name in X_reference_df.columns:
            vals = X_reference_df[name].astype(float).to_numpy()
            contribs = np.array([_interp_value_from_shape(xs, shape_scores, float(v)) for v in vals])
            pop_mean = float(np.nanmean(contribs))
        else:
            pop_mean = float(np.nanmean(shape_scores))
        # local contrib
        local_c = np.nan
        if sample_row is not None and name in sample_row:
            try:
                x_val = float(sample_row[name])
                local_c = _interp_value_from_shape(xs, shape_scores, x_val)
            except Exception:
                local_c = np.nan
        # global importance as mean absolute
        gimp = float(np.nanmean(np.abs(shape_scores)))
        global_importances.append(gimp)
        pop_means.append(pop_mean)
        local_contribs.append(local_c)
        xs_for_plot.append(xs)

    # prepare arrays
    G = np.array(global_importances)
    pop_means = np.array(pop_means)
    L = np.array([np.nan_to_num(v, nan=0.0) for v in local_contribs])
    local_deviation = np.abs(L - pop_means)

    # color mapping by importance
    cmap = cm.get_cmap(cmap_name)
    normed = (G - G.min()) / max(1e-9, (G.max()-G.min()))
    colors = [cmap(x) for x in normed]

    fig, ax = plt.subplots(figsize=figsize)
    sc = ax.scatter(G, local_deviation, s=70, c=colors, edgecolor='k', linewidth=0.3)

    ax.set_xlabel("Global importance (mean |contribution|)")
    ax.set_ylabel("|Local contribution - Population mean|")
    ax.set_title("Actionability: prioritize features in top-right (high importance, high deviation)")

    # annotate top_k by product of importance * deviation
    scores_for_rank = G * local_deviation
    top_idx = np.argsort(scores_for_rank)[::-1][:top_k_labels]
    for idx in top_idx:
        ax.text(G[idx] * 1.02, local_deviation[idx] * 1.02, names[idx], fontsize=8)

    # add simple quadrant guide lines at median
    ax.axvline(np.median(G), linestyle="--", color="grey", alpha=0.6)
    ax.axhline(np.median(local_deviation), linestyle="--", color="grey", alpha=0.6)

    # add colorbar legend for importance
    # create a proxy mappable
    sm = cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=G.min(), vmax=G.max()))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation="vertical", pad=0.02)
    cbar.set_label("Global importance")

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)


# ---------- Sampling helper ----------
def sample_one_record_from_processed(X_proc_df, by_index=None, by_participant_col=None,
                                     by_participant=None, random_state=42):
    """
    Quick helper to pick one record to test plots on.
    - X_proc_df: DataFrame of processed features (the same used to fit EBM; must contain feature columns)
    - by_index: if provided, pick that integer index
    - by_participant_col + by_participant: if provided, sample from that participant
    Returns: (index, row_series)
    """
    if by_index is not None:
        if by_index not in X_proc_df.index:
            raise IndexError(f"Index {by_index} not in X_proc_df")
        return by_index, X_proc_df.loc[by_index]
    if by_participant_col and by_participant is not None:
        subset = X_proc_df[X_proc_df[by_participant_col] == by_participant]
        if len(subset) == 0:
            raise ValueError("No records found for participant")
        row = subset.sample(n=1, random_state=random_state).iloc[0]
        return row.name, row
    # default: random sample
    row = X_proc_df.sample(n=1, random_state=random_state).iloc[0]
    return row.name, row

# ---------- Example usage (commented) ----------
"""
# Example usage after training:
# results = train_ebm_with_shap(...)  # or your training flow
# ebm_global = results['ebm_global']
# X_train_proc = results['X_train']   # DataFrame used as reference
# idx, row = sample_one_record_from_processed(X_train_proc, random_state=7)

# Plot global importance (top 20)
plot_ebm_global(ebm_global, top_n=20, save_path="out/ebm_global_top20.png")

# Plot shape + individual's contribution for a single feature
plot_ebm_shape_with_local(ebm_global, feature_name="hrv_RMSSD",
                          X_reference_df=X_train_proc, sample_row=row,
                          save_path="out/hrv_shape_local.png")

# Plot actionability (recommendation) plot for that individual
plot_actionability(ebm_global, X_reference_df=X_train_proc, sample_row=row,
                   save_path="out/actionability_row7.png")
"""

import numpy as np
import pandas as pd

def predict(
    model,
    row,
    feature_names=None,
    return_intercept=False
):
    """
    Run EBM on a single sample and return:
      a) regression output (readiness)
      b) contributions for specified features

    Parameters
    ----------
    model : ExplainableBoostingRegressor
        Trained EBM model
    row : pd.Series or dict
        One processed sample (same features & order as training)
    feature_names : list[str] or None
        Features to return contributions for.
        If None, returns all feature contributions.
    return_intercept : bool
        Whether to include intercept term

    Returns
    -------
    result : dict
        {
          "prediction": float,
          "intercept": float (optional),
          "contributions": dict {feature_name: contribution}
        }
    """

    # ---- ensure correct input shape ----
    if isinstance(row, dict):
        X_row = pd.DataFrame([row])
    elif isinstance(row, pd.Series):
        X_row = row.to_frame().T
    else:
        raise TypeError("row must be a pandas Series or dict")

    # ---- model prediction ----
    prediction = float(model.predict(X_row)[0])

    # ---- local explanation ----
    local_exp = model.explain_local(X_row)
    local_data = local_exp.data(0)

    all_features = local_data["names"]
    all_scores = local_data["scores"]  # per-feature contributions
    intercept = float(local_data.get("intercept", 0.0))

    # ---- build contribution dict ----
    contrib_dict = {}

    for name, score in zip(all_features, all_scores):
        if feature_names is None or name in feature_names:
            contrib_dict[name] = float(score)

    result = {
        "prediction": prediction,
        "contributions": contrib_dict
    }

    if return_intercept:
        result["intercept"] = intercept

    return result

import numpy as np

def get_global_feature_contributions(
    ebm_global,
    feature_names,
    agg="mean"
):
    """
    Extract global (population-level) contributions for selected features
    using ebm_global.

    Parameters
    ----------
    ebm_global : interpret.glassbox.ExplainableBoostingRegressor.explain_global()
        Global explanation object from a trained EBM.
    feature_names : list[str]
        List of feature names to extract contributions for.
    agg : str
        Aggregation method over the shape function:
        - "mean"      -> mean contribution (signed)
        - "mean_abs"  -> mean absolute contribution (importance-style)

    Returns
    -------
    contributions : dict
        { feature_name : contribution_value }
    """

    data = ebm_global.data()
    names = list(data["names"])
    scores = data["scores"]  # list of arrays, one per feature

    contributions = {}

    for feat in feature_names:
        if feat not in names:
            raise ValueError(f"Feature '{feat}' not found in ebm_global")

        idx = names.index(feat)
        shape_scores = np.asarray(scores[idx], dtype=float)

        if agg == "mean":
            contrib = float(np.nanmean(shape_scores))
        elif agg == "mean_abs":
            contrib = float(np.nanmean(np.abs(shape_scores)))
        else:
            raise ValueError("agg must be 'mean' or 'mean_abs'")

        contributions[feat] = contrib

    return contributions


