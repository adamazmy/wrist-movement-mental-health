# Wrist Movement and Mental Health

Can the way people move their wrist, as recorded by a wrist-worn activity sensor, tell us about their mental health?
This project uses the **OBF-Psychiatric** dataset to compare movement patterns between people with psychiatric conditions and healthy controls. We compare depression, schizophrenia and ADHD, and look at how medication, symptom severity, age and gender relate to movement.

---

## Research questions

All four questions use the same movement features, computed per person: mean activity, % inactive (zero) minutes, M10 (most active 10 hours), L5 (least active 5 hours), relative amplitude (RA), interdaily stability (IS) and intradaily variability (IV).

### Q1. How do the conditions differ in wrist movement, and can movement predict and categorise them?

**What we ask**
- How does each condition (depression, schizophrenia, ADHD) differ from healthy controls in activity level and daily rhythm?
- How do the conditions differ from each other (e.g. schizophrenia vs depression)?
- Can a model use movement alone to predict whether someone is a patient, and which condition they have?

**How**
- *Statistics:* Mann-Whitney U per feature, effect sizes, Holm correction; average 24-hour activity curve per group.
- *Machine learning:* logistic regression and random forest, leave-one-subject-out cross-validation, permutation test against chance.
  - Binary: each condition vs control.
  - Multi-class: control vs depression vs schizophrenia.
  - Within the 2009 cohort: ADHD vs clinical (patients without ADHD).

**Groups compared:** control, depression, schizophrenia (2003 cohort); ADHD vs clinical (2009 cohort). Groups are not compared across cohorts.

### Q2. Does medication make patients' movement look closer to the control group?

**What we ask**
- Do medicated and unmedicated patients differ in movement?
- Are medicated patients closer to, or further from, the control group?

**How**
- Express each patient's features as z-scores relative to the control group (0 = typical control), then compare medicated vs unmedicated patients.
- Use the trained Q1 model's probability of "control" as a second measure of closeness to control.

**Data available**

| Group | Medication variables |
|---|---|
| Schizophrenia | `cloz` (clozapine), `antipsych` (traditional neuroleptic), `moodst` (mood stabiliser) |
| ADHD and clinical | `med` (any), `med_antidepr`, `med_moodstab`, `med_antipsych`, `med_anxiety_benzo`, `med_sleep`, `med_stimulants` |
| Depression | none recorded, so Q2 cannot be answered for this group |

**Limitation:** medication was not randomly assigned. Sicker patients may receive more or stronger medication, so we can only report associations, not effects.

### Q3. How does symptom severity relate to movement in each condition?

**What we ask:** within each patient group, do more severe symptoms go with lower, flatter or more irregular movement?

**How:** Spearman correlation between each feature and the severity score; regression adjusted for age and gender.

| Group | Severity score |
|---|---|
| Schizophrenia | `bprs` (Brief Psychiatric Rating Scale) |
| Depression | `madrs1` (MADRS at start), `madrs2` (at end) |
| ADHD and clinical | `asrs` (ADHD symptoms), `madrs` (depression), `hads_a` / `hads_d` (anxiety / depression) |
| Control | none (healthy reference) |

Missing scores stay NA; report the number of people used in each test.

### Q4. How do age and gender affect movement, and do they explain the group differences?

**What we ask**
- Does movement change with age and gender?
- Are the Q1 to Q3 results still present after accounting for age and gender?

**How**
- Table 1: age and gender per group, with tests for imbalance (chi-square or Fisher's exact test; Mann-Whitney on age band midpoints).
- Regression models with group + age + gender; sensitivity analysis within one gender.

**Known imbalances**
- Schizophrenia is 86% gender 2 (19 of 22) vs 38% of controls (12 of 32).
- The schizophrenia group is older than the control group.
- Age is recorded only as bands, and the band widths differ between the 2003 and 2009 cohorts.

### Expected direction (hypotheses)
- **Q1:** patients show lower daytime activity and weaker day/night rhythms than controls, most strongly in schizophrenia and depression; ADHD shows more fragmented activity (higher IV).
- **Q2:** sedating medication (e.g. clozapine) is associated with lower activity, moving patients further from controls rather than closer.
- **Q3:** higher severity scores are associated with lower activity and weaker rhythms.
- **Q4:** activity decreases with age, so age and gender adjustments will shrink but not remove the group differences.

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
