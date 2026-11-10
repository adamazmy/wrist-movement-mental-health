# Wrist Movement and Mental Health

Can the way people move their wrist, as recorded by a wrist-worn activity sensor, tell us about their mental health?
This project uses the **OBF-Psychiatric** dataset to compare movement patterns between people with psychiatric conditions and healthy controls. Our main focus is **schizophrenia**.

---

## Research questions

### Main question
> **Do wrist movement patterns differ between people with schizophrenia and healthy controls, and can movement alone predict schizophrenia?**

### Sub-questions

| # | Question | Approach | Data |
|---|---|---|---|
| **RQ1** | Do schizophrenia patients differ from controls in activity level and daily rhythm (e.g. mean activity, % inactive minutes, M10, L5, relative amplitude, IS, IV)? | Statistics: Mann-Whitney U, effect sizes, Holm correction, regression adjusted for age and gender | schizophrenia vs control |
| **RQ2** | Can a machine learning model classify schizophrenia vs control from movement features? | ML: logistic regression and random forest, leave-one-subject-out CV, permutation test | schizophrenia vs control |
| **RQ3** | Within schizophrenia, is movement related to symptom severity (BPRS) and medication (e.g. clozapine)? | Statistics: Spearman correlation, subgroup comparison | schizophrenia only |
| **RQ4** | Do depressed patients differ from controls, and does movement track depression severity (MADRS)? | Same methods as RQ1 to RQ3 | depression vs control |
| **RQ5** *(extension)* | Can movement tell different conditions apart (schizophrenia vs depression; ADHD vs other psychiatric patients)? | ML / statistics | schizophrenia vs depression; ADHD vs clinical |

### Expected direction (hypotheses)
- Schizophrenia: **lower** daytime activity, **more** inactive minutes, **weaker** day/night rhythm (lower RA, lower IS).
- Higher BPRS is associated with lower or more irregular activity.
- Medication (especially clozapine) may lower activity. This is a confounder we must discuss.

---

## Dataset

**OBF-Psychiatric**: minute-by-minute wrist activity counts from 162 people.

| Group | People | Cohort | Typical complete days | Severity score |
|---|---|---|---|---|
| Control | 32 | 2003 | 11–19 | none |
| Depression | 23 | 2003 | 11–17 | MADRS |
| Schizophrenia | 22 | 2003 | 11–13 | BPRS |
| ADHD | 45 | 2009 | 5–9 | ASRS, MADRS, HADS |
| Clinical (no ADHD) | 40 | 2009 | 5–9 | ASRS, MADRS, HADS |

**How the files link:** each group has an info file (`<group>-info.csv`, one row per person) and a folder of activity files (`<group>/<group>_<n>.csv`, one file per person). The `number` column in the info file equals the activity file name.

**Important:** only compare groups **within a cohort**. The 2003 and 2009 recordings differ in length and probably in device, so cross-cohort comparisons are not valid.

### Getting the data
The dataset is included as `OBF-Psychiatric Dataset.zip`. Unzip it in the repo root:

```
OBF-Psychiatric Dataset/
└── OBF-Psychiatric Dataset/
    ├── README.txt
    ├── control/  depression/  schizophrenia/  adhd/  clinical/
    ├── *-info.csv
    └── features.csv
```

The extracted folder is in `.gitignore`. **Never edit the raw CSVs.** All cleaning happens in code.

---

## Cleaning rules (v0.1, summary)

Full details per group are in the team's *OBF-Psychiatric Data Cleaning Reference* doc (ask for access).

1. Keep only the first `days x 1440` minutes per person (`days` from the info file). Data after that is mostly non-wear.
2. Day = midnight to midnight; a day is complete if it has 1380 minutes or more. Drop partial first and last days.
3. Drop duplicate timestamps (daylight-saving repeats).
4. Days per person: **first 7 complete days** (2003 cohort), **first 5** (2009 cohort).
5. Medication `med_*` NA → 0. Questionnaire scores NA → stay NA (never fill with 0).

Any change to these rules bumps the version and is announced to the team.

---

## Repository structure

```
├── README.md
├── requirements.txt
├── OBF-Psychiatric Dataset.zip    raw data (unzip locally)
├── src/                           shared code, e.g. 01_features.py (data lead owns this)
├── notebooks/                     02_stats, 03_ml, exploration
├── outputs/                       generated feature tables and figures (not committed)
└── report/                        write-up drafts
```

## Setup

```bash
git clone <repo-url>
cd <repo-folder>
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Then unzip `OBF-Psychiatric Dataset.zip` in the repo root.

## Team workflow

- Everyone uses the **same feature tables** produced by `src/01_features.py`. Request new features; don't compute your own copies.
- **Statistics:** one row per person. **ML:** split by person (leave-one-subject-out), never by day.
- Work on a branch, open a pull request, and get one teammate to review before merging into `main`.
- Clear notebook outputs before committing to keep diffs readable.

| Role | Owner |
|---|---|
| Data and features | |
| Statistics: group comparison | |
| Statistics: severity, medication, figures | |
| Machine learning | |
| Report and integration | |

---

## Citation

Any work using this dataset must cite:

> Enrique Garcia-Ceja, Andrea Stautland, Michael A. Riegler, Pål Halvorsen, Salvador Hinojosa, Gilberto Ochoa-Ruiz, Ketil Joachim Oedegaard, and Petter Jakobsen, "OBF-Psychiatric, a motor activity dataset of depressed, schizophrenic, and attention deficit hyperactivity disorder patients", 2024.
