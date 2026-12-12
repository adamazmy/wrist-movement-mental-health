# Wrist Movement and Mental Health

Can the way people move their wrist, as recorded by a wrist-worn activity sensor, tell us about their mental health?

This project uses the **OBF-Psychiatric** dataset to compare movement patterns between people with psychiatric conditions and healthy controls. We compare depression, schizophrenia and ADHD, and look at how medication, symptom severity, age and gender relate to movement.

## Contents

- [Research questions](#research-questions)
- [Dataset](#dataset)
- [Repository structure](#repository-structure)
- [Setup](#setup)
- [Use of AI](#use-of-ai)
- [Citation](#citation)

---

## Research questions

| # | Question | Main method |
| --- | --- | --- |
| **Q1** | How do the conditions differ in wrist movement, and can movement predict and categorise them? | Group statistics + machine learning |
| **Q2** | Does medication make patients' movement look closer to the control group? | Comparison with control baseline |
| **Q3** | How does symptom severity relate to movement in each condition? | Correlation and regression |
| **Q4** | How do age and gender affect movement, and do they explain the group differences? | Adjusted regression |

All four questions use the same movement features, computed per person:

| Feature | Meaning |
| --- | --- |
| `mean_act` | average activity count per minute |
| `pct_zero` | % of minutes with no movement |
| `M10` | average activity in the most active 10 hours of the day |
| `L5` | average activity in the least active 5 hours of the day |
| `RA` | relative amplitude: strength of the day/night contrast |
| `IS` | interdaily stability: how similar the days are to each other |
| `IV` | intradaily variability: how fragmented activity is within a day |

### Q1. How do the conditions differ, and can movement predict them?

**What we ask**

- How does each condition (depression, schizophrenia, ADHD) differ from healthy controls in activity level and daily rhythm?
- How do the conditions differ from each other (e.g. schizophrenia vs depression)?
- Can a model use movement alone to predict whether someone is a patient, and which condition they have?

**Groups**

Control, depression and schizophrenia are compared within the 2003 cohort; ADHD and clinical within the 2009 cohort. Groups are never compared across cohorts.

### Q2. Does medication make patients look closer to controls?

**What we ask**

- Do medicated and unmedicated patients differ in movement?
- Are medicated patients closer to, or further from, the control group?

> **Limitation:** medication was not randomly assigned. Sicker patients may receive more or stronger medication, so we can report associations, not causal effects.

### Q3. How does symptom severity relate to movement?

**What we ask**

- Within each patient group, do more severe symptoms go with lower, flatter or more irregular movement?

### Q4. How do age and gender affect movement?

**What we ask**

- Does movement change with age and gender?
- Are the Q1 to Q3 results still present after accounting for age and gender?

**Known imbalances**

- Schizophrenia is 86% gender 2 (19 of 22) vs 38% of controls (12 of 32).
- The schizophrenia group is older than the control group.
- Age is recorded only as bands, and the band widths differ between the 2003 and 2009 cohorts.

---

## Dataset

**OBF-Psychiatric**: minute-by-minute wrist activity counts from 162 people.

| Group | People | Cohort | Typical complete days | Severity score |
| --- | --- | --- | --- | --- |
| Control | 32 | 2003 | 11–19 | none |
| Depression | 23 | 2003 | 11–17 | MADRS |
| Schizophrenia | 22 | 2003 | 11–13 | BPRS |
| ADHD | 45 | 2009 | 5–9 | ASRS, MADRS, HADS |
| Clinical (no ADHD) | 40 | 2009 | 5–9 | ASRS, MADRS, HADS |

**How the files link**

- Each group has an info file, `<group>-info.csv`, with one row per person.
- Each group has a folder of activity files, `<group>/<group>_<n>.csv`, with one file per person.
- The `number` column in the info file equals the activity file name.

> **Important:** only compare groups within a cohort. The 2003 and 2009 recordings differ in length and probably in device, so cross-cohort comparisons are not valid.

### Getting the data

The dataset is included as `OBF-Psychiatric Dataset.zip`. Unzip it in the repo root:

```text
OBF-Psychiatric Dataset/
└── OBF-Psychiatric Dataset/
    ├── README.txt
    ├── control/  depression/  schizophrenia/  adhd/  clinical/
    ├── *-info.csv
    └── features.csv
```

The extracted folder is in `.gitignore`. **Never edit the raw CSVs**; all cleaning happens in code.

---

## Repository structure

```text
├── README.md
├── requirements.txt
├── OBF-Psychiatric Dataset.zip   raw data (unzip locally)
├── src/                          clean_data.py (cleaning) and ml_tools.py (analysis + ML)
├── app/                          explore_app.py, the interactive explorer
├── tests/                        python -m pytest tests
├── docs/                         cleaning_and_features.md: every cleaning step and feature explained
├── notebooks/                    02_stats, 03_ml, exploration
├── outputs/                      cleaned datasets (committed; other outputs are not)
└── report/                       write-up drafts
```

## Setup

```bash
git clone https://github.com/adamazmy/wrist-movement-mental-health.git
cd wrist-movement-mental-health
python -m venv .venv
```

Activate the environment:

- Windows: `.venv\Scripts\activate`
- macOS / Linux: `source .venv/bin/activate`

Then install the packages and unzip the data:

```bash
pip install -r requirements.txt
```

Unzip `OBF-Psychiatric Dataset.zip` in the repo root.

### Clean the data

Every cleaning step and every feature column is explained in [docs/cleaning_and_features.md](docs/cleaning_and_features.md).

```bash
python src/clean_data.py
```

This cleans all five groups and writes, to `outputs/`. The cleaned files are committed, so you can use them without re-running the script; re-run it if you change the cleaning rules.

| File | Contents |
| --- | --- |
| `features_all.csv` | one row per person (162): cleaned info columns + the nine movement features + QC flags |
| `features_2003.csv` / `features_2009.csv` | the same, split by cohort (use these for within-cohort comparisons) |
| `features_<group>.csv` | one file per condition (`control`, `depression`, `schizophrenia`, `adhd`, `clinical`) with only that group's columns; handy for within-group work such as Q3, but use the cohort tables to compare groups |
| `activity_clean.csv.gz` | cleaned minute-level data, kept days only |
| `day_selection.csv` | which days were kept per person and why |
| `day_qc.csv` | one row per kept day with simple checks (`few_zeros`, `flat`, `long_zero_run`); report only |

Rules: 2003 cohort uses the authors' day selection (drop day 1, keep the next `days − 1` complete days), which is checked against `features.csv` on every run. The autumn 2003 clock-change hour is de-duplicated. The 2009 cohort keeps every complete calendar day. Nobody is dropped; check these flags before analysis:

- `enough_days` is False with fewer than 3 days: adhd_26, adhd_57, adhd_59.
- `possible_nonwear` is True with a zero run of more than 12 h: clinical_32, clinical_36, clinical_70.
- `device_floor` is True when the sensor almost never reads 0 (its floor is about 3 counts): control_22, depression_2, depression_3. Their `pct_zero` is set to missing because it reflects the device, not behaviour; their other features are kept.

We do **not** remove outlier days by % zero minutes. Very inactive days are what we are studying, and a pooled box-plot rule removes mostly depression days (39 of the 60 days it flags), which would shrink the group differences.

### Explore the data

```bash
streamlit run app/explore_app.py
```

Opens an explorer in your browser. Pick a cohort, the groups, and which flagged people to leave out in the sidebar, then:

| Tab | What it does | Research question |
| --- | --- | --- |
| Compare groups | box plot of any feature per group, pairwise Mann-Whitney tests (Holm-corrected) with Cliff's delta, and a Kruskal-Wallis table of all features | Q1 |
| Daily rhythm | average 24-hour activity curve per group, and one person's recording day by day (actogram) | Q1 |
| Predict diagnosis | logistic regression or random forest, cross-validated per person; balanced accuracy against chance and an age + gender-only baseline, confusion matrix, feature importance, every person's prediction, optional permutation test | Q1, Q4 |
| Find clusters | PCA map and k-means clusters that never see the diagnosis, then how well clusters match the groups | Q1 |
| Symptom severity | Spearman correlation of every feature with MADRS, BPRS, ASRS, HADS or WURS inside one group | Q3 |
| Medication | medicated vs not, inside one group (Mann-Whitney, Holm-corrected) | Q2 |

The same functions work in a notebook:

```python
import sys; sys.path.insert(0, "src")
import ml_tools as mt

df = mt.select(mt.load_features(), cohort=2003)        # flagged people left out by default
mt.feature_overview(df)                                 # which features differ between groups
res = mt.classify(df, ["control", "depression"], mt.FEATURES)
res.summary                                             # vs age + gender baseline and chance
res.importance, res.predictions
```

Groups from different cohorts are refused, and every model score is cross-validated so nobody is scored by a model trained on them. With 50 to 80 people per cohort, treat results as exploratory.

---

## Use of AI

We used AI to help with some of the tools in this repository and with proofreading. All research, analysis and notebook exploration are our own.

---

## Citation

Any work using this dataset must cite:

> Enrique Garcia-Ceja, Andrea Stautland, Michael A. Riegler, Pål Halvorsen, Salvador Hinojosa, Gilberto Ochoa-Ruiz, Ketil Joachim Oedegaard, and Petter Jakobsen, "OBF-Psychiatric, a motor activity dataset of depressed, schizophrenic, and attention deficit hyperactivity disorder patients", 2024.
