"""Exploration and machine-learning tools for the cleaned OBF-Psychiatric tables.

Built on the outputs of ``src/clean_data.py``. Use it from a notebook::

    import sys; sys.path.insert(0, "src")
    import ml_tools as mt

    df = mt.load_features()
    d = mt.select(df, cohort=2003)
    mt.compare_groups(d, "RA")
    res = mt.classify(d, ["control", "depression"], mt.FEATURES)
    res.summary

or through the interactive app: ``streamlit run app/explore_app.py``.

Ground rules baked in:

- One cohort at a time. Mixing 2003 and 2009 groups raises an error (different devices
  and recording lengths, see the README).
- Every score is cross-validated per person: a person is never in the training and test
  set at the same time. Scaling and imputation are fitted inside each training fold.
- Results come with a chance level and an age + gender baseline, because with 50 to 80
  people a "good" accuracy can be luck or a demographic imbalance (schizophrenia is 86%
  gender 2 and older than control).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, balanced_accuracy_score, confusion_matrix,
                             roc_auc_score, silhouette_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     permutation_test_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

FEATURES = ["mean_act", "pct_zero", "M10", "L5", "RA", "IS", "IV", "M10_start_h", "L5_start_h"]
DEMOGRAPHICS = ["age_mid", "gender"]
HOURS = [f"h{h:02d}" for h in range(24)]
COHORT_GROUPS = {
    2003: ["control", "depression", "schizophrenia"],
    2009: ["adhd", "clinical"],
}
# The comparison group each cohort's patients are measured against.
REFERENCE = {2003: "control", 2009: "clinical"}
SEVERITY = {
    "depression": ["madrs1", "madrs2", "madrs_change"],
    "schizophrenia": ["bprs"],
    "adhd": ["asrs", "wurs", "madrs", "hads_a", "hads_d"],
    "clinical": ["asrs", "wurs", "madrs", "hads_a", "hads_d"],
}
FEATURE_LABELS = {
    "mean_act": "Mean activity per minute",
    "pct_zero": "% minutes with no movement",
    "M10": "Most active 10 h (M10)",
    "L5": "Least active 5 h (L5)",
    "RA": "Day/night contrast (RA)",
    "IS": "Day-to-day regularity (IS)",
    "IV": "Within-day fragmentation (IV)",
    "M10_start_h": "Start of active 10 h (hour)",
    "L5_start_h": "Start of quiet 5 h (hour)",
}
# Flags that can be used to leave people out; True in the column means "problem".
EXCLUDABLE = {
    "possible_nonwear": "Possible non-wear (zero run > 12 h)",
    "too_few_days": "Fewer than 3 complete days",
    "device_floor": "Sensor never reads 0",
}


# --------------------------------------------------------------------------- loading


def load_features(path: Path | str = OUT / "features_all.csv") -> pd.DataFrame:
    """The per-person table written by clean_data.py, with a ``too_few_days`` helper flag."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python src/clean_data.py` first.")
    df = pd.read_csv(path)
    for c in ("possible_nonwear", "enough_days", "device_floor"):
        df[c] = df[c].astype(str).str.lower().eq("true")
    df["too_few_days"] = ~df["enough_days"]
    return df


def load_minutes(path: Path | str = OUT / "activity_clean.csv.gz") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df


def hourly_profiles(minutes: pd.DataFrame) -> pd.DataFrame:
    """Mean activity for each clock hour (h00..h23), averaged over a person's kept days."""
    hour = minutes["timestamp"].dt.hour
    prof = minutes.groupby([minutes["number"], hour])["activity"].mean().unstack()
    prof.columns = HOURS
    return prof


def daily_matrix(minutes: pd.DataFrame, number: str, resolution_min: int = 10) -> pd.DataFrame:
    """One person's kept days as a date x time-of-day matrix (for an actogram)."""
    m = minutes[minutes["number"] == number]
    if m.empty:
        raise KeyError(number)
    slot = (m["timestamp"].dt.hour * 60 + m["timestamp"].dt.minute) // resolution_min
    mat = m.groupby([m["date"], slot])["activity"].mean().unstack()
    mat.columns = [f"{(c * resolution_min) // 60:02d}:{(c * resolution_min) % 60:02d}"
                   for c in mat.columns]
    return mat


def add_profiles(df: pd.DataFrame, profiles: pd.DataFrame, log: bool = True) -> pd.DataFrame:
    """Join the 24 hourly means to the person table. log1p tames the long right tail."""
    p = np.log1p(profiles) if log else profiles
    return df.join(p, on="number")


# --------------------------------------------------------------------------- selection


def cohort_of(groups: list[str]) -> int:
    cohorts = {c for c, gs in COHORT_GROUPS.items() for g in groups if g in gs}
    unknown = [g for g in groups if not any(g in gs for gs in COHORT_GROUPS.values())]
    if unknown:
        raise ValueError(f"Unknown group(s): {unknown}")
    if len(cohorts) != 1:
        raise ValueError("Groups from the two studies (cohort 2003: recorded 2002-06; cohort 2009: "
                         "recorded 2009-11) cannot be compared (separate studies, years apart, "
                         "different recording lengths and questionnaires).")
    return cohorts.pop()


def select(df: pd.DataFrame, cohort: int | None = None, groups: list[str] | None = None,
           exclude: tuple[str, ...] = ("possible_nonwear", "too_few_days")) -> pd.DataFrame:
    """Rows of one cohort (and optionally some groups), leaving out flagged people."""
    if groups:
        c = cohort_of(groups)
        if cohort is not None and cohort != c:
            raise ValueError(f"Groups {groups} are not in cohort {cohort}.")
        cohort = c
    if cohort is None:
        raise ValueError("Pick a cohort (2003 or 2009) or a list of groups.")
    out = df[df["cohort"] == cohort]
    if groups:
        out = out[out["group"].isin(groups)]
    for flag in exclude:
        out = out[~out[flag]]
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- statistics


def compare_groups(df: pd.DataFrame, feature: str, groups: list[str] | None = None) -> pd.DataFrame:
    """Pairwise Mann-Whitney U tests with Holm correction and Cliff's delta.

    Cliff's delta runs from -1 to 1: the probability that a random person of group A has a
    higher value than one of group B, minus the reverse. |d| ~ 0.15 small, 0.33 medium,
    0.47 large (Romano et al. 2006).
    """
    groups = groups or [g for g in COHORT_GROUPS[cohort_of(list(df["group"].unique()))]
                        if g in set(df["group"])]
    vals = {g: df.loc[df["group"] == g, feature].dropna() for g in groups}
    rows = []
    for a, b in combinations(groups, 2):
        x, y = vals[a], vals[b]
        if len(x) < 2 or len(y) < 2:
            continue
        u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
        rows.append({
            "group_a": a, "group_b": b, "n_a": len(x), "n_b": len(y),
            "median_a": x.median(), "median_b": y.median(),
            "cliffs_delta": 2 * u / (len(x) * len(y)) - 1, "p": p,
        })
    res = pd.DataFrame(rows)
    if not res.empty:
        res["p_holm"] = multipletests(res["p"], method="holm")[1]
        res["effect"] = pd.cut(res["cliffs_delta"].abs(), [-1, 0.147, 0.33, 0.474, 1.01],
                               labels=["negligible", "small", "medium", "large"]).astype(str)
    return res


def feature_overview(df: pd.DataFrame, features: list[str] = FEATURES) -> pd.DataFrame:
    """Kruskal-Wallis across the groups present, for every feature (Holm across features)."""
    groups = list(df["group"].unique())
    rows = []
    for f in features:
        samples = [df.loc[df["group"] == g, f].dropna() for g in groups]
        if len(groups) < 2 or any(len(s) < 2 for s in samples):
            continue
        h, p = stats.kruskal(*samples)
        rows.append({"feature": f, "H": h, "p": p,
                     **{f"median_{g}": s.median() for g, s in zip(groups, samples)}})
    res = pd.DataFrame(rows)
    if not res.empty:
        res["p_holm"] = multipletests(res["p"], method="holm")[1]
        res = res.sort_values("p").reset_index(drop=True)
    return res


def adjusted_differences(df: pd.DataFrame, reference: str,
                         features: list[str] = FEATURES) -> pd.DataFrame:
    """Each group vs ``reference`` before and after adjusting for age and gender (Q4).

    Fits ``feature ~ group`` and ``feature ~ group + age + gender`` (OLS) on the feature
    standardised to SD units, so ``diff_sd`` reads as "how many standard deviations the
    group differs from the reference". Holm across every feature x group test.
    """
    import statsmodels.formula.api as smf

    groups = [g for g in df["group"].unique() if g != reference]
    if reference not in set(df["group"]) or not groups:
        raise ValueError("Need the reference group and at least one other group.")
    term = 'C(group, Treatment("{ref}"))[T.{g}]'
    rows = []
    for f in features:
        sub = df.dropna(subset=[f, "age_mid", "gender"])
        sub = sub.assign(z=(sub[f] - sub[f].mean()) / sub[f].std())
        grp = f'C(group, Treatment("{reference}"))'
        raw = smf.ols(f"z ~ {grp}", data=sub).fit()
        adj = smf.ols(f"z ~ {grp} + age_mid + C(gender)", data=sub).fit()
        for g in groups:
            k = term.format(ref=reference, g=g)
            rows.append({"feature": f, "group": g, "diff_sd": raw.params[k],
                         "diff_sd_adjusted": adj.params[k], "p_adjusted": adj.pvalues[k]})
    res = pd.DataFrame(rows)
    res["p_holm"] = multipletests(res["p_adjusted"], method="holm")[1]
    return res


def hourly_differences(df: pd.DataFrame, group: str, reference: str,
                       logged: bool = True) -> pd.DataFrame:
    """Hour-by-hour Mann-Whitney test of ``group`` vs ``reference`` (Holm over 24 hours).

    ``df`` must carry the h00..h23 columns (see ``add_profiles``). The test uses ranks, so
    the log does not change it; ``logged`` only turns the medians back into counts.
    """
    back = np.expm1 if logged else (lambda x: x)
    a_all, b_all = df[df["group"] == group], df[df["group"] == reference]
    rows = []
    for h in HOURS:
        a, b = a_all[h].dropna(), b_all[h].dropna()
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append({"hour": int(h[1:]), "median_group": back(a.median()),
                     "median_reference": back(b.median()),
                     "cliffs_delta": 2 * u / (len(a) * len(b)) - 1, "p": p})
    res = pd.DataFrame(rows)
    res["p_holm"] = multipletests(res["p"], method="holm")[1]
    return res


def medication_columns(df: pd.DataFrame, group: str) -> list[str]:
    """Yes/no medication columns that vary inside ``group`` (at least 3 people each way)."""
    cands = ["med", "med_antidepr", "med_moodstab", "med_antipsych", "med_anxiety_benzo",
             "med_sleep", "med_stimulants", "clozapine", "traditional_neuroleptic",
             "mood_stabilizer"]
    d = df[df["group"] == group]
    out = []
    for c in cands:
        if c in d:
            v = d[c].astype(str).str.lower()
            if (v == "true").sum() >= 3 and (v == "false").sum() >= 3:
                out.append(c)
    return out


def medication_differences(df: pd.DataFrame, group: str, med: str,
                           features: list[str] = FEATURES) -> pd.DataFrame:
    """Medicated vs not, inside one group (Mann-Whitney, Holm over features). Q2."""
    d = df[df["group"] == group]
    on = d[med].astype(str).str.lower() == "true"
    off = d[med].astype(str).str.lower() == "false"
    rows = []
    for f in features:
        a, b = d.loc[on, f].dropna(), d.loc[off, f].dropna()
        if len(a) < 3 or len(b) < 3:
            continue
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append({"feature": f, "n_on": len(a), "n_off": len(b), "median_on": a.median(),
                     "median_off": b.median(), "cliffs_delta": 2 * u / (len(a) * len(b)) - 1,
                     "p": p})
    res = pd.DataFrame(rows)
    if not res.empty:
        res["p_holm"] = multipletests(res["p"], method="holm")[1]
    return res


def severity_correlations(df: pd.DataFrame, group: str, score: str,
                          features: list[str] = FEATURES) -> pd.DataFrame:
    """Spearman correlation of each feature with a symptom score, inside one group."""
    d = df[df["group"] == group]
    rows = []
    for f in features:
        sub = d[[f, score]].dropna()
        if len(sub) < 5:
            continue
        rho, p = stats.spearmanr(sub[f], sub[score])
        rows.append({"feature": f, "n": len(sub), "rho": rho, "p": p})
    res = pd.DataFrame(rows)
    if not res.empty:
        res["p_holm"] = multipletests(res["p"], method="holm")[1]
        res = res.sort_values("p").reset_index(drop=True)
    return res


# --------------------------------------------------------------------------- classification


def make_model(kind: str = "logreg", seed: int = 0):
    """Imputation and scaling live inside the pipeline, so they are fitted per fold."""
    if kind == "logreg":
        clf = LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)
    elif kind == "forest":
        # Single core: with ~50 people, process start-up costs more than the trees.
        clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                     class_weight="balanced", random_state=seed, n_jobs=1)
    else:
        raise ValueError(f"Unknown model: {kind}")
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)


@dataclass
class ClassificationResult:
    groups: list[str]
    features: list[str]
    model: str
    n: dict[str, int]
    balanced_accuracy: float          # mean over repeats
    balanced_accuracy_sd: float
    auc: float                        # binary AUC, or macro one-vs-rest
    chance: float                     # 1 / number of groups
    confusion: pd.DataFrame           # rows true, columns predicted (out-of-fold, averaged)
    predictions: pd.DataFrame         # one row per person, out-of-fold
    importance: pd.DataFrame          # cross-validated permutation importance
    baseline: dict | None = None      # same model on age + gender only
    permutation_p: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def summary(self) -> pd.DataFrame:
        rows = [{"model": f"{self.model} on movement features",
                 "balanced_accuracy": self.balanced_accuracy,
                 "sd": self.balanced_accuracy_sd, "auc": self.auc}]
        if self.baseline:
            rows.append({"model": f"{self.model} on age + gender only",
                         "balanced_accuracy": self.baseline["balanced_accuracy"],
                         "sd": self.baseline["balanced_accuracy_sd"],
                         "auc": self.baseline["auc"]})
        rows.append({"model": "chance", "balanced_accuracy": self.chance, "sd": 0.0,
                     "auc": 0.5})
        return pd.DataFrame(rows)


def _xy(df: pd.DataFrame, groups: list[str], features: list[str]):
    d = df[df["group"].isin(groups)].reset_index(drop=True)
    X = d[features].to_numpy(dtype=float)
    y = pd.Categorical(d["group"], categories=groups).codes
    return d, X, y


def _auc(y, proba, k):
    if k == 2:
        return roc_auc_score(y, proba[:, 1])
    return roc_auc_score(y, proba, multi_class="ovr", average="macro")


def _cv_scores(model, X, y, k, n_splits, n_repeats, seed):
    """Out-of-fold probabilities averaged over repeats, and balanced accuracy per repeat."""
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    proba_sum = np.zeros((len(y), k))
    per_repeat = np.zeros((n_repeats, len(y)), dtype=int)
    for i, (tr, te) in enumerate(cv.split(X, y)):
        m = clone(model).fit(X[tr], y[tr])
        p = m.predict_proba(X[te])
        proba_sum[te] += p
        per_repeat[i // n_splits, te] = p.argmax(axis=1)
    bacc = [balanced_accuracy_score(y, pred) for pred in per_repeat]
    proba = proba_sum / n_repeats
    return proba, float(np.mean(bacc)), float(np.std(bacc)), _auc(y, proba, k)


def _cv_importance(model, X, y, features, n_splits, seed):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    imps = []
    for tr, te in cv.split(X, y):
        m = clone(model).fit(X[tr], y[tr])
        r = permutation_importance(m, X[te], y[te], scoring="balanced_accuracy",
                                   n_repeats=10, random_state=seed)
        imps.append(r.importances_mean)
    imps = np.array(imps)
    return (pd.DataFrame({"feature": features, "importance": imps.mean(axis=0),
                          "sd": imps.std(axis=0)})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def classify(df: pd.DataFrame, groups: list[str], features: list[str], model: str = "logreg",
             n_splits: int = 5, n_repeats: int = 10, seed: int = 0,
             with_baseline: bool = True, n_permutations: int = 0) -> ClassificationResult:
    """Can movement features tell these groups apart? Cross-validated per person.

    ``n_permutations`` > 0 adds a permutation test: the labels are shuffled that many times
    to see how often chance alone reaches the observed balanced accuracy.
    """
    cohort_of(groups)
    if len(groups) < 2:
        raise ValueError("Pick at least two groups.")
    if not features:
        raise ValueError("Pick at least one feature.")
    d, X, y = _xy(df, groups, features)
    counts = d["group"].value_counts().reindex(groups).fillna(0).astype(int)
    if counts.min() < n_splits:
        raise ValueError(f"Each group needs at least {n_splits} people; got {counts.to_dict()}.")
    k = len(groups)
    est = make_model(model, seed)

    proba, bacc, bacc_sd, auc = _cv_scores(est, X, y, k, n_splits, n_repeats, seed)
    pred = proba.argmax(axis=1)
    conf = pd.DataFrame(confusion_matrix(y, pred, labels=range(k)), index=groups, columns=groups)
    predictions = pd.DataFrame({
        "number": d["number"], "group": d["group"],
        "predicted": [groups[i] for i in pred],
        **{f"p_{g}": proba[:, i] for i, g in enumerate(groups)},
    })
    predictions["correct"] = predictions["group"] == predictions["predicted"]
    importance = _cv_importance(est, X, y, features, n_splits, seed)

    baseline = None
    if with_baseline:
        _, Xb, _ = _xy(df, groups, DEMOGRAPHICS)
        _, b, b_sd, b_auc = _cv_scores(make_model(model, seed), Xb, y, k, n_splits,
                                       n_repeats, seed)
        baseline = {"balanced_accuracy": b, "balanced_accuracy_sd": b_sd, "auc": b_auc}

    perm_p = None
    if n_permutations:
        _, _, perm_p = permutation_test_score(
            est, X, y, scoring="balanced_accuracy", n_permutations=n_permutations,
            cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed),
            random_state=seed, n_jobs=-1)

    notes = []
    if baseline and baseline["balanced_accuracy"] >= bacc - 0.02:
        notes.append("Age and gender alone do about as well as movement: the separation "
                     "may come from demographic differences between the groups.")
    if counts.max() / counts.min() > 1.5:
        notes.append("Groups are unbalanced; balanced accuracy and class weights account for it.")

    return ClassificationResult(
        groups=groups, features=features, model=model, n=counts.to_dict(),
        balanced_accuracy=bacc, balanced_accuracy_sd=bacc_sd, auc=auc, chance=1 / k,
        confusion=conf, predictions=predictions, importance=importance,
        baseline=baseline, permutation_p=perm_p, notes=notes)


# --------------------------------------------------------------------------- unsupervised


@dataclass
class EmbeddingResult:
    coords: pd.DataFrame        # number, group, PC1, PC2 (+ cluster)
    explained: list[float]      # variance explained by PC1, PC2
    loadings: pd.DataFrame      # feature x PC
    silhouette: float | None = None
    ari: float | None = None    # agreement between clusters and diagnosis, 0 = none, 1 = same
    crosstab: pd.DataFrame | None = None


def embed_and_cluster(df: pd.DataFrame, features: list[str], k: int | None = None,
                      seed: int = 0) -> EmbeddingResult:
    """PCA to 2-D for plotting, and optionally k-means on the standardised features.

    The clustering never sees the diagnosis; comparing clusters to groups afterwards shows
    whether natural movement types line up with diagnoses.
    """
    if len(features) < 2:
        raise ValueError("Pick at least two features.")
    X = df[features].to_numpy(dtype=float)
    Z = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit_transform(X)
    pca = PCA(n_components=2, random_state=seed).fit(Z)
    pcs = pca.transform(Z)
    coords = pd.DataFrame({"number": df["number"].to_numpy(), "group": df["group"].to_numpy(),
                           "PC1": pcs[:, 0], "PC2": pcs[:, 1]})
    loadings = pd.DataFrame(pca.components_.T, index=features, columns=["PC1", "PC2"])
    res = EmbeddingResult(coords, list(pca.explained_variance_ratio_), loadings)
    if k:
        labels = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(Z)
        coords["cluster"] = [f"cluster {i + 1}" for i in labels]
        res.silhouette = float(silhouette_score(Z, labels))
        res.ari = float(adjusted_rand_score(df["group"], labels))
        res.crosstab = pd.crosstab(coords["cluster"], coords["group"])
    return res


def cluster_profiles(df: pd.DataFrame, clusters: pd.Series,
                     features: list[str] = FEATURES) -> pd.DataFrame:
    """Median of each feature per cluster: what each movement type looks like."""
    return df.assign(cluster=clusters.to_numpy()).groupby("cluster")[features].median()
