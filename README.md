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

## Citation

Any work using this dataset must cite:

> Enrique Garcia-Ceja, Andrea Stautland, Michael A. Riegler, Pål Halvorsen, Salvador Hinojosa, Gilberto Ochoa-Ruiz, Ketil Joachim Oedegaard, and Petter Jakobsen, "OBF-Psychiatric, a motor activity dataset of depressed, schizophrenic, and attention deficit hyperactivity disorder patients", 2024.
