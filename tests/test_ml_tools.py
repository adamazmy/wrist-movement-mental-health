"""Tests for src/ml_tools.py. Run with: python -m pytest tests"""

import numpy as np
import pandas as pd
import pytest

import ml_tools as mt


def synthetic(n_per_group=20, shift=3.0, seed=0, groups=("control", "depression")):
    """A fake person table: `signal` separates the groups by `shift` SDs, the rest is noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, g in enumerate(groups):
        for j in range(n_per_group):
            rows.append({
                "number": f"{g}_{j + 1}", "group": g, "cohort": mt.cohort_of([g]),
                "signal": rng.normal(i * shift, 1), "noise": rng.normal(0, 1),
                "age_mid": rng.choice([30, 40, 50]), "gender": rng.choice([1, 2]),
                "possible_nonwear": False, "too_few_days": False, "device_floor": False,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- selection


def test_mixing_cohorts_is_refused():
    with pytest.raises(ValueError, match="cannot be compared"):
        mt.cohort_of(["control", "adhd"])
    with pytest.raises(ValueError, match="Unknown"):
        mt.cohort_of(["bipolar"])


def test_select_drops_flagged_people_and_other_cohort():
    df = pd.concat([synthetic(), synthetic(groups=("adhd", "clinical"))], ignore_index=True)
    df.loc[0, "possible_nonwear"] = True
    df.loc[1, "device_floor"] = True
    out = mt.select(df, cohort=2003)
    assert set(out["group"]) == {"control", "depression"}
    assert df.loc[0, "number"] not in set(out["number"])
    assert df.loc[1, "number"] in set(out["number"])          # device_floor kept by default
    out = mt.select(df, groups=["control"], exclude=("device_floor",))
    assert df.loc[1, "number"] not in set(out["number"])
    with pytest.raises(ValueError):
        mt.select(df, cohort=2009, groups=["control"])


# --------------------------------------------------------------------------- statistics


def test_compare_groups_detects_a_real_difference_and_corrects():
    df = synthetic(shift=3)
    res = mt.compare_groups(df, "signal", ["control", "depression"])
    assert len(res) == 1
    assert res.loc[0, "p_holm"] < 0.001
    assert res.loc[0, "cliffs_delta"] < -0.8            # control lower than depression
    assert res.loc[0, "effect"] == "large"
    three = synthetic(groups=("control", "depression", "schizophrenia"))
    res = mt.compare_groups(three, "noise")
    assert len(res) == 3 and (res["p_holm"] >= res["p"]).all()


def test_severity_correlation_finds_a_monotonic_link():
    df = synthetic(groups=("depression",), n_per_group=30)
    df["madrs1"] = df["signal"] * 5 + np.random.default_rng(1).normal(0, 0.5, len(df))
    res = mt.severity_correlations(df, "depression", "madrs1", ["signal", "noise"])
    top = res.iloc[0]
    assert top["feature"] == "signal" and top["rho"] > 0.9 and top["p_holm"] < 0.001


# --------------------------------------------------------------------------- classification


@pytest.mark.parametrize("model", ["logreg", "forest"])
def test_classifier_learns_signal_and_not_noise(model):
    df = synthetic(shift=3)
    good = mt.classify(df, ["control", "depression"], ["signal", "noise"], model=model,
                       n_repeats=2, with_baseline=False)
    assert good.balanced_accuracy > 0.9
    assert good.importance.iloc[0]["feature"] == "signal"
    assert good.predictions["number"].is_unique and len(good.predictions) == 40
    assert good.confusion.to_numpy().sum() == 40

    null = mt.classify(df, ["control", "depression"], ["noise"], model=model, n_repeats=3,
                       with_baseline=False)
    assert null.balanced_accuracy < 0.75                 # no leakage: noise stays near chance


def test_classifier_reports_baseline_chance_and_permutation():
    df = synthetic(groups=("control", "depression", "schizophrenia"), shift=3)
    res = mt.classify(df, ["control", "depression", "schizophrenia"], ["signal"],
                      n_repeats=2, n_permutations=20)
    assert res.chance == pytest.approx(1 / 3)
    assert res.baseline is not None and 0 <= res.baseline["balanced_accuracy"] <= 1
    assert res.permutation_p is not None and res.permutation_p < 0.1
    assert list(res.summary["model"])[-1] == "chance"


def test_missing_values_are_imputed_inside_the_model():
    df = synthetic(shift=3)
    df.loc[:4, "signal"] = np.nan                       # like pct_zero for device_floor people
    res = mt.classify(df, ["control", "depression"], ["signal"], n_repeats=1,
                      with_baseline=False)
    assert res.balanced_accuracy > 0.8


def test_classifier_rejects_bad_input():
    df = synthetic(n_per_group=3)
    with pytest.raises(ValueError, match="at least 5"):
        mt.classify(df, ["control", "depression"], ["signal"])
    with pytest.raises(ValueError, match="two groups"):
        mt.classify(synthetic(), ["control"], ["signal"])
    with pytest.raises(ValueError, match="cannot be compared"):
        mt.classify(synthetic(), ["control", "adhd"], ["signal"])


# --------------------------------------------------------------------------- unsupervised


def test_clusters_recover_well_separated_groups():
    df = synthetic(shift=6)
    df["signal2"] = df["signal"] + np.random.default_rng(2).normal(0, 0.5, len(df))
    res = mt.embed_and_cluster(df, ["signal", "signal2", "noise"], k=2)
    assert res.ari > 0.9 and res.silhouette > 0.4
    assert res.crosstab.to_numpy().sum() == 40
    assert len(res.explained) == 2 and res.loadings.shape == (3, 2)
    prof = mt.cluster_profiles(df, res.coords["cluster"], ["signal"])
    assert len(prof) == 2


def test_hourly_profiles_and_actogram():
    ts = pd.date_range("2003-05-01", periods=2 * 1440, freq="1min")
    minutes = pd.DataFrame({"number": "control_1", "timestamp": ts,
                            "date": ts.strftime("%Y-%m-%d"), "activity": ts.hour * 10})
    prof = mt.hourly_profiles(minutes)
    assert list(prof.columns) == mt.HOURS
    assert prof.loc["control_1", "h05"] == 50
    mat = mt.daily_matrix(minutes, "control_1", resolution_min=60)
    assert mat.shape == (2, 24) and mat.iloc[0, 23] == 230


# --------------------------------------------------------------------------- real data


@pytest.fixture(scope="module")
def real():
    try:
        return mt.load_features()
    except FileNotFoundError:
        pytest.skip("outputs/features_all.csv not built")


def test_real_table_has_flags_and_cohorts(real):
    assert len(real) == 162
    assert set(real.loc[real["device_floor"], "number"]) == {
        "control_22", "depression_2", "depression_3"}
    assert set(real.loc[real["too_few_days"], "number"]) == {"adhd_26", "adhd_57", "adhd_59"}
    d = mt.select(real, cohort=2003)
    assert set(d["group"]) == set(mt.COHORT_GROUPS[2003]) and len(d) == 77


def test_real_2003_classification_runs(real):
    d = mt.select(real, cohort=2003)
    res = mt.classify(d, ["control", "schizophrenia"], mt.FEATURES, n_repeats=2)
    assert res.balanced_accuracy > res.chance
    assert set(res.importance["feature"]) == set(mt.FEATURES)


# --------------------------------------------------------------------------- Q2 / Q4 helpers


def test_adjusted_differences_removes_a_pure_age_effect():
    rng = np.random.default_rng(3)
    df = synthetic(n_per_group=40, shift=0)
    df["age_mid"] = np.where(df["group"] == "depression", 60, 30) + rng.normal(0, 3, len(df))
    df["by_age"] = df["age_mid"] * 0.1 + rng.normal(0, 0.5, len(df))   # depends on age only
    res = mt.adjusted_differences(df, "control", ["by_age", "signal"]).set_index("feature")
    assert abs(res.loc["by_age", "diff_sd"]) > 1                 # looks like a group effect...
    assert abs(res.loc["by_age", "diff_sd_adjusted"]) < 0.5      # ...until age is accounted for
    assert (res["p_holm"] >= res["p_adjusted"]).all()


def test_hourly_differences_finds_the_shifted_hours():
    rng = np.random.default_rng(4)
    df = synthetic(n_per_group=20, shift=0)
    for h in mt.HOURS:
        df[h] = rng.normal(5, 0.3, len(df))
    df.loc[df["group"] == "depression", ["h07", "h08"]] -= 2     # slow mornings
    res = mt.hourly_differences(df, "depression", "control").set_index("hour")
    assert {7, 8} <= set(res[res["p_holm"] < 0.05].index)
    assert set(res["p"].nsmallest(2).index) == {7, 8}           # the real shift ranks first
    assert res.loc[7, "cliffs_delta"] < -0.9


def test_medication_helpers():
    df = synthetic(groups=("schizophrenia",), n_per_group=20)
    df["clozapine"] = [True] * 8 + [False] * 12
    df["mood_stabilizer"] = [True] * 2 + [False] * 18             # too few on it
    assert mt.medication_columns(df, "schizophrenia") == ["clozapine"]
    res = mt.medication_differences(df, "schizophrenia", "clozapine", ["signal"])
    assert res.loc[0, "n_on"] == 8 and res.loc[0, "n_off"] == 12


def test_real_findings_hold(real):
    """The headline conclusions, as regression checks on the cleaned data."""
    d = mt.select(real, cohort=2003)
    adj = mt.adjusted_differences(d, "control", ["mean_act", "pct_zero"])
    assert (adj["p_holm"] < 0.01).all()                          # survives age + gender
    assert set(mt.medication_columns(d, "depression")) == set()   # no depression med data
