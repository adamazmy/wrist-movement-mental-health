"""Clean the OBF-Psychiatric dataset and build analysis-ready tables.

Run from the repo root (after unzipping the dataset):

    python src/clean_data.py

Outputs (in ``outputs/``):

- ``features_all.csv``   one row per person, all 162 people: cleaned info columns,
                         day-selection summary, QC columns and the movement features.
- ``features_2003.csv``  control / depression / schizophrenia only.
- ``features_2009.csv``  adhd / clinical only.
- ``features_<group>.csv``  one file per condition (control, depression, schizophrenia,
                         adhd, clinical) with only that group's columns. Convenience
                         copies of ``features_all.csv``.
- ``activity_clean.csv.gz``  the cleaned minute-level data (kept days only), long format:
                         number, group, cohort, timestamp, date, activity.
- ``day_selection.csv``  which days were kept per person and why.
- ``day_qc.csv``         one row per kept day with simple checks (report only, nothing
                         is dropped): few zero minutes, flat signal, long zero run.

Cleaning rules
--------------
2003 cohort (control, depression, schizophrenia), the authors' rule, verified against
``features.csv``:

1. Autumn clock change (2003-10-26): 02:00-02:59 is recorded twice. Keep the first one.
2. Drop the first (partial) day, keep the next ``days - 1`` dates.
3. Drop any kept date shorter than 1,440 minutes. In practice this removes only
   2003-03-30, the 23-hour spring clock-change day (control 1, 6, 7, 31, 32 when it falls
   inside their window). The authors drop it too.

2009 cohort (adhd, clinical): not in ``features.csv``, and ``days`` is the fractional
recording length. Keep every complete (1,440-minute) calendar day, which drops the partial
first and last dates. The files have no clock-change artefacts.

Every kept day is checked to be 1,440 continuous minutes.

Device floor: a few recordings almost never read 0 (the sensor bottoms out at about 3
counts), so their % zero minutes says nothing about behaviour. They get
``device_floor = True`` and ``pct_zero`` is set to missing. Their other features are kept.

No outlier removal on % zero minutes: very inactive days are the signal we study, and
removing them with a pooled box-plot rule mostly removes depression days.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "OBF-Psychiatric Dataset" / "OBF-Psychiatric Dataset"
OUT = ROOT / "outputs"

MIN_PER_DAY = 1440
COHORTS = {
    "control": 2003,
    "depression": 2003,
    "schizophrenia": 2003,
    "adhd": 2009,
    "clinical": 2009,
}
# A run of zeros longer than this inside the kept days probably means the device was off.
NONWEAR_HOURS = 12
# With fewer complete days than this, IS / IV / M10 / L5 are unreliable.
MIN_DAYS = 3
# Under this % of zero minutes over the kept days, the sensor has a non-zero floor.
DEVICE_FLOOR_PCT_ZERO = 1.0
# Day-level QC thresholds (report only).
QC_FEW_ZEROS_PCT = 5.0      # a normal day includes sleep, so some zero minutes
QC_FLAT_SD = 10.0           # almost no variation across the day
# Regression check: the people the device-floor rule flags in this dataset.
EXPECTED_DEVICE_FLOOR = {"control_22", "depression_2", "depression_3"}


# --------------------------------------------------------------------------- loading


def load_info(group: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{group}-info.csv", na_values=["NA"], keep_default_na=False)


def load_activity(group: str, number: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / group / f"{number}.csv", parse_dates=["timestamp"])
    df["date"] = df["timestamp"].dt.strftime("%Y-%m-%d")
    return df


# --------------------------------------------------------------------------- day selection


def drop_duplicate_hour(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Autumn clock change: keep the first occurrence of each repeated timestamp."""
    dup = df["timestamp"].duplicated(keep="first")
    return df.loc[~dup].reset_index(drop=True), int(dup.sum())


def select_days(df: pd.DataFrame, cohort: int, days: float) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Return (kept rows, kept dates, dates dropped for not being 1,440 minutes)."""
    per_day = df.groupby("date").size()
    dates = sorted(per_day.index)
    if cohort == 2003:
        window = dates[1 : int(days)]          # skip partial day 1, keep days 2..days
    else:
        window = dates                          # whole recording; partial ends drop below
    keep = [d for d in window if per_day[d] >= MIN_PER_DAY]   # authors: drop short days
    short = [d for d in window if per_day[d] < MIN_PER_DAY]
    if cohort == 2009:
        short = [d for d in short if d not in (dates[0], dates[-1])]  # only report the unexpected ones
    out = df[df["date"].isin(keep)].reset_index(drop=True)
    return out, keep, short


def check_clean(number: str, df: pd.DataFrame) -> None:
    per_day = df.groupby("date").size()
    assert (per_day == MIN_PER_DAY).all(), f"{number}: incomplete day after selection"
    step = df.groupby("date")["timestamp"].diff().dropna()
    assert (step == pd.Timedelta("1min")).all(), f"{number}: gap inside a kept day"


# --------------------------------------------------------------------------- features


def circular_window(profile: np.ndarray, width: int) -> np.ndarray:
    """Mean of every circular window of ``width`` minutes over a 1,440-minute profile."""
    ext = np.concatenate([profile, profile[: width - 1]])
    c = np.cumsum(np.insert(ext, 0, 0.0))
    return (c[width:] - c[:-width])[:MIN_PER_DAY] / width


def longest_zero_run_hours(a: np.ndarray) -> float:
    best = cur = 0
    for v in a:
        cur = cur + 1 if v == 0 else 0
        best = max(best, cur)
    return best / 60


def movement_features(df: pd.DataFrame) -> dict[str, float]:
    act = df["activity"].to_numpy(dtype=float)
    minute_of_day = (df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute).to_numpy()

    profile = pd.Series(act).groupby(minute_of_day).mean().reindex(range(MIN_PER_DAY)).to_numpy()
    m10_all = circular_window(profile, 600)
    l5_all = circular_window(profile, 300)
    m10, l5 = m10_all.max(), l5_all.min()

    # Hourly means per kept day, concatenated. Days may be non-consecutive (a dropped
    # clock-change day), so we build them per day instead of resampling the whole span.
    hourly = act.reshape(-1, 60).mean(axis=1)
    x_bar = hourly.mean()
    total_var = ((hourly - x_bar) ** 2).mean()
    hour_means = hourly.reshape(-1, 24).mean(axis=0)
    IS = ((hour_means - x_bar) ** 2).mean() / total_var
    IV = (np.diff(hourly) ** 2).mean() / total_var

    return {
        "mean_act": act.mean(),
        "pct_zero": (act == 0).mean() * 100,
        "M10": m10,
        "L5": l5,
        "RA": (m10 - l5) / (m10 + l5),
        "IS": IS,
        "IV": IV,
        "M10_start_h": m10_all.argmax() / 60,
        "L5_start_h": l5_all.argmin() / 60,
    }


def day_qc(number: str, df: pd.DataFrame) -> list[dict]:
    """One row per kept day with simple plausibility checks (nothing is dropped)."""
    out = []
    for date, g in df.groupby("date"):
        a = g["activity"].to_numpy()
        pz = (a == 0).mean() * 100
        run = longest_zero_run_hours(a)
        sd = a.std()
        out.append({
            "number": number, "date": date,
            "mean": a.mean(), "sd": sd, "pct_zero": pz, "longest_zero_run_h": run,
            "few_zeros": pz < QC_FEW_ZEROS_PCT,
            "flat": sd < QC_FLAT_SD,
            "long_zero_run": run > NONWEAR_HOURS,
        })
    return out


# --------------------------------------------------------------------------- info files


def age_midpoint(age: pd.Series) -> pd.Series:
    return age.str.split("-", expand=True).astype(int).mean(axis=1)


def clean_info(group: str, info: pd.DataFrame) -> pd.DataFrame:
    info = info.copy()
    info["age"] = info["age"].replace({"55-60": "55-59"})   # schizophrenia_3 typo
    info["age_mid"] = age_midpoint(info["age"])
    info = info.drop(columns=["acc_time"])

    if group == "depression":
        # Codes as documented for the Depresjon dataset (same 2003 recordings).
        info["afftype"] = info["afftype"].map({1: "bipolar II", 2: "unipolar", 3: "bipolar I"})
        info["melancholia"] = info["melanch"].map({1: True, 2: False}).astype("boolean")
        info["inpatient"] = info["inpatient"].eq(1)
        info["married"] = info["marriage"].eq(1)
        info["working"] = info["work"].eq(1)
        info["madrs_change"] = info["madrs2"] - info["madrs1"]
        info = info.drop(columns=["melanch", "marriage", "work"])
        # `migraine` is 0/1 with no documented coding; kept as-is.

    elif group == "schizophrenia":
        info["paranoid"] = info["schtype"].eq("paranoid")
        info["migraine"] = info["migraine"].eq("schizophrenia + migraine")
        info["clozapine"] = info["cloz"].eq("clozapine")
        info["traditional_neuroleptic"] = info["antipsych"].str.startswith("tradional")  # sic
        info["mood_stabilizer"] = info["moodst"].eq("mood stabilizer")
        info = info.drop(columns=["schtype", "cloz", "antipsych", "moodst"])

    elif group in ("adhd", "clinical"):
        flags = ["adhd", "add", "bipolar", "unipolar", "anxiety", "substance", "other",
                 "ct", "mdq_pos", "med"]
        for c in flags:
            info[c] = info[c].map({1: True, 0: False}).astype("boolean")
        # Per-drug columns are 1 or NA: NA means "not on this drug" when `med` is known.
        for c in [c for c in info.columns if c.startswith("med_")]:
            info[c] = info[c].eq(1).astype("boolean").mask(info["med"].isna())
        info = info.rename(columns={"days": "recording_days"})

    return info


# --------------------------------------------------------------------------- pipeline


def verify_against_authors(group: str, number: str, df_no_dst_fix: pd.DataFrame, days: int) -> bool:
    """2003 only: our per-day mean and % zeros must match the authors' features.csv."""
    feat = verify_against_authors.feat  # type: ignore[attr-defined]
    theirs = feat[feat["user"] == number].reset_index(drop=True)
    ours_df, _, _ = select_days(df_no_dst_fix, 2003, days)
    g = ours_df.groupby("date")["activity"]
    mean, pz = g.mean().to_numpy(), (g.apply(lambda a: (a == 0).mean() * 100)).to_numpy()
    return (len(mean) == len(theirs)
            and np.allclose(mean, theirs["mean"]) and np.allclose(pz, theirs["pctZeros"]))


def process_group(group: str) -> tuple[pd.DataFrame, list[pd.DataFrame], list[dict], list[dict]]:
    cohort = COHORTS[group]
    info_raw = load_info(group)
    info = clean_info(group, info_raw)

    rows, minutes, selection, qc = [], [], [], []
    for _, r in info_raw.iterrows():
        number = r["number"]
        raw = load_activity(group, number)
        dedup, n_dup = drop_duplicate_hour(raw)
        clean, keep, short = select_days(dedup, cohort, r["days"])
        check_clean(number, clean)

        matches = None
        if cohort == 2003:
            matches = verify_against_authors(group, number, raw, int(r["days"]))

        qc += [{"group": group, "cohort": cohort, **d} for d in day_qc(number, clean)]
        zero_run = longest_zero_run_hours(clean["activity"].to_numpy())
        rows.append({
            "number": number,
            "days_kept": len(keep),
            "first_kept": keep[0],
            "last_kept": keep[-1],
            "dst_minutes_removed": n_dup if keep[0] <= "2003-10-26" <= keep[-1] else 0,
            "longest_zero_run_h": zero_run,
            **movement_features(clean),
        })
        selection.append({
            "number": number, "group": group, "cohort": cohort,
            "dates_in_file": raw["date"].nunique(), "days_kept": len(keep),
            "first_kept": keep[0], "last_kept": keep[-1],
            "short_days_dropped": ";".join(short),
            "duplicate_minutes_removed": n_dup,
            "matches_features_csv": matches,
        })
        clean = clean.assign(number=number, group=group, cohort=cohort)
        minutes.append(clean[["number", "group", "cohort", "timestamp", "date", "activity"]])

    feats = pd.DataFrame(rows)
    table = info.merge(feats, on="number", validate="one_to_one")
    table.insert(1, "group", group)
    table.insert(2, "cohort", cohort)
    table["possible_nonwear"] = table["longest_zero_run_h"] > NONWEAR_HOURS
    table["enough_days"] = table["days_kept"] >= MIN_DAYS
    table["device_floor"] = table["pct_zero"] < DEVICE_FLOOR_PCT_ZERO
    table.loc[table["device_floor"], "pct_zero"] = np.nan
    assert len(table) == len(info_raw) and table["number"].is_unique
    return table, minutes, selection, qc


def main() -> None:
    assert DATA.exists(), f"Unzip the dataset first: {DATA}"
    OUT.mkdir(exist_ok=True)
    verify_against_authors.feat = pd.read_csv(DATA / "features.csv")  # type: ignore[attr-defined]

    tables, minutes, selection, qc = [], [], [], []
    for group in COHORTS:
        t, m, s, q = process_group(group)
        tables.append(t)
        minutes += m
        selection += s
        qc += q
        print(f"{group:14s} {len(t):3d} people, {t['days_kept'].sum():4d} days kept")

    sel = pd.DataFrame(selection)
    mism = sel[(sel["cohort"] == 2003) & ~sel["matches_features_csv"].astype(bool)]
    assert mism.empty, f"Day selection disagrees with features.csv for: {mism['number'].tolist()}"
    print("2003 cohort: day selection matches the authors' features.csv for every person.")

    floor = set(pd.concat(tables).query("device_floor")["number"])
    assert floor == EXPECTED_DEVICE_FLOOR, f"device_floor flags changed: {sorted(floor)}"

    # Put shared columns first, group-specific info columns after, features last.
    all_ = pd.concat(tables, ignore_index=True)
    lead = ["number", "group", "cohort", "gender", "age", "age_mid"]
    feat_cols = list(tables[0].columns[tables[0].columns.get_loc("days_kept"):])
    middle = [c for c in all_.columns if c not in lead + feat_cols]
    all_ = all_[lead + middle + feat_cols]

    all_.to_csv(OUT / "features_all.csv", index=False)
    for cohort in (2003, 2009):
        part = all_[all_["cohort"] == cohort].dropna(axis=1, how="all")
        part.to_csv(OUT / f"features_{cohort}.csv", index=False)
    # Convenience copies, one per condition, with only that group's columns. Same rows
    # and values as features_all.csv; compare groups with the cohort tables.
    for group in COHORTS:
        part = all_[all_["group"] == group].dropna(axis=1, how="all")
        part.to_csv(OUT / f"features_{group}.csv", index=False)
    sel.to_csv(OUT / "day_selection.csv", index=False)
    qc_df = pd.DataFrame(qc)
    qc_df = qc_df[["number"] + [c for c in qc_df.columns if c != "number"]]
    qc_df.to_csv(OUT / "day_qc.csv", index=False)
    pd.concat(minutes, ignore_index=True).to_csv(
        OUT / "activity_clean.csv.gz", index=False,
        compression={"method": "gzip", "mtime": 0})  # fixed header: same data, same bytes

    print(f"\nSaved {len(all_)} people x {all_.shape[1]} columns to outputs/features_all.csv")
    flagged = all_[all_["possible_nonwear"] | ~all_["enough_days"] | all_["device_floor"]]
    if not flagged.empty:
        print("\nPeople to check (flags are columns in the table, nobody is dropped):")
        print(flagged[["number", "days_kept", "longest_zero_run_h", "possible_nonwear",
                       "enough_days", "device_floor"]].round(1).to_string(index=False))

    raised = qc_df[["few_zeros", "flat", "long_zero_run"]]
    print(f"\nDay QC (report only): {raised.any(axis=1).sum()} of {len(qc_df)} kept days "
          f"raise a check: few_zeros {raised['few_zeros'].sum()}, flat {raised['flat'].sum()}, "
          f"long_zero_run {raised['long_zero_run'].sum()}. See outputs/day_qc.csv")


if __name__ == "__main__":
    main()
