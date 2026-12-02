# Cleaning and feature engineering

This file explains every step between the raw OBF-Psychiatric files and the tables in `outputs/`. It also explains every column we create. The code is `src/clean_data.py` (cleaning and features) and `src/ml_tools.py` (helpers used by the explorer app).

To rebuild everything from the raw data:

```bash
python src/clean_data.py     # about a minute; writes outputs/
python -m pytest tests       # checks the tools and the headline numbers
```

---

## 1. The raw data

The dataset has one minute-by-minute activity file per person (`timestamp`, `date`, `activity`), plus one `<group>-info.csv` file per group with demographics and clinical scores.

The data comes from **two separate studies** (Garcia-Ceja et al., *Scientific Data* 12, 32, 2025: "originally collected for two different studies"). They must never be compared with each other.

| | Study 1 (`cohort` = 2003) | Study 2 (`cohort` = 2009) |
| --- | --- | --- |
| Recorded | 2002-2006 | 2009-2011 |
| Groups | control (32), depression (23), schizophrenia (22) | adhd (45), clinical (40) |
| Comparison group | healthy controls | `clinical` = other psychiatric patients, **not** healthy people |
| Recording length | about 2 weeks | about 1 week |
| Scores | MADRS (depression), BPRS (schizophrenia) | ASRS, WURS, MADRS, HADS |

The `cohort` column keeps the values 2003 and 2009 so existing code still works. Depression and schizophrenia share the same 32 controls.

---

## 2. Cleaning steps, in order

### Step 1. Fix the autumn clock change (Study 1)

On 2003-10-26, clocks went back one hour, so 02:00-02:59 appears twice in the files. We keep the first copy of each repeated minute.

- Code: `drop_duplicate_hour`.
- Recorded in: `dst_minutes_removed` (per person) and `duplicate_minutes_removed` (in `day_selection.csv`).

### Step 2. Choose which days to keep

**Study 1** follows the authors' own rule: drop the first day (it is partial, starting whenever the watch was put on), then keep the next `days - 1` dates, where `days` comes from the info file.

**Study 2** has no authors' rule, and its `days` column is a fractional recording length. We keep every complete calendar day. That drops the partial first and last dates.

- Code: `select_days`.

### Step 3. Keep only complete days

Any kept date shorter than 1,440 minutes is dropped. In practice this only removes **2003-03-30**, the 23-hour spring clock-change day, for the 4 controls whose window includes it. The authors drop it too.

The script then checks that **every kept day is exactly 1,440 continuous minutes** with no gaps (`check_clean`), and stops with an error otherwise.

### Step 4. Check against the authors (Study 1)

For every Study 1 person, our day selection gives exactly the same per-day mean and % zero minutes as the authors' `features.csv` (`verify_against_authors`). If even one person disagrees, the script stops.

This is how we know our day selection is the published one.

### Step 5. Clean the info files

| Change | Why |
| --- | --- |
| `age` "55-60" becomes "55-59" (schizophrenia_3) | a typo: every other age band is 5 years wide |
| new `age_mid` = middle of the age band (e.g. "30-34" gives 32) | age is only given as a band; models need a number |
| drop `acc_time` | not needed |
| depression: `afftype` codes become text (1 = bipolar II, 2 = unipolar, 3 = bipolar I) | codes as documented for these recordings |
| depression: `melanch`, `inpatient`, `marriage`, `work` become True/False (`melancholia`, `inpatient`, `married`, `working`) | 1/2 codes are easy to misread |
| depression: new `madrs_change` = `madrs2 - madrs1` | change in depression score during the recording |
| schizophrenia: text columns become True/False: `paranoid`, `migraine`, `clozapine`, `traditional_neuroleptic`, `mood_stabilizer` | usable as yes/no medication groups |
| adhd / clinical: 0/1 diagnosis and medication columns become True/False | consistency |
| adhd / clinical: `med_*` columns are 1 or empty; empty becomes False when `med` is known | empty meant "not on this drug", not "unknown" |
| adhd / clinical: `days` renamed `recording_days` | it is a fractional length, not a day count like Study 1's `days` |

### Step 6. Flag questionable recordings (nobody is deleted)

We flag people whose recording may not reflect behaviour. They stay in every file, and the analysis decides whether to leave them out.

| Flag | Rule | Why | Who |
| --- | --- | --- | --- |
| `possible_nonwear` | longest run of zero minutes over **12 hours** | nobody is perfectly still for 12+ hours, so the watch was probably off | clinical_32, clinical_36, clinical_70 |
| `enough_days` (False) | fewer than **3** complete days | rhythm features (IS, M10, L5) need several days | adhd_26, adhd_57, adhd_59 |
| `device_floor` | under **1%** zero minutes over all kept days | the sensor bottoms out at about 3 counts and almost never reads 0, even asleep | control_22, depression_2, depression_3 |

For `device_floor` people, `pct_zero` is set to missing (it measures the device, not the person). Their other features are kept.

By default, the explorer app leaves out `possible_nonwear` and too-few-days people. Every Study 1 person passes those two checks, so Study 1 results use all 77 people.

### Step 7. Day-level checks (report only)

Every kept day gets three checks in `outputs/day_qc.csv`. **Nothing is dropped**; these are for looking at.

| Check | Rule | Days |
| --- | --- | --- |
| `few_zeros` | under 5% zero minutes that day (sleep alone should give more) | 58 |
| `long_zero_run` | a zero run over 12 hours | 4 |
| `flat` | standard deviation under 10 counts: the signal barely moves (control_1, 2003-03-23, a sensor fault) | 1 |

Out of 1,399 kept days in total.

### What we deliberately did not do: remove "outlier" days

The team notebooks removed days whose % zero minutes fell outside the box-plot fences (Q1 − 1.5 × IQR, Q3 + 1.5 × IQR), pooled over all 897 Study 1 days. That keeps 6.7%-68.6% and removes 60 days:

- 47 days with **too few zeros**. 41 of them belong to the 3 device-floor people, a real sensor problem that the rule catches by accident.
- 13 days with **too many zeros**. All 13 are patients' days (10 depression, 3 schizophrenia, 0 control).

Very inactive days are exactly what we are studying, so removing them shrinks the difference between groups. We handle the sensor problem directly with `device_floor` instead.

### Result

| Group | People | Days kept | Days per person (min / median / max) |
| --- | --- | --- | --- |
| control | 32 | 366 | 7 / 12 / 19 |
| depression | 23 | 268 | 4 / 12 / 17 |
| schizophrenia | 22 | 263 | 11 / 12 / 13 |
| adhd | 45 | 253 | 1 / 6 / 9 |
| clinical | 40 | 249 | 5 / 6 / 9 |

People have different numbers of days. Every feature below is an average or a ratio over the kept days, so it does not grow with recording length, and people with 7 days and 19 days can be compared.

---

## 3. The movement features

All features are computed per person, over that person's kept days only (`movement_features` in `src/clean_data.py`). `activity` is the watch's movement count for one minute.

The rhythm features are the standard non-parametric circadian measures used in actigraphy research (Witting et al., 1990; Van Someren et al., 1999).

### How much someone moves

| Column | How it is computed | How to read it |
| --- | --- | --- |
| `mean_act` | mean activity over every kept minute | overall activity level; higher = moves more |
| `pct_zero` | % of kept minutes with activity exactly 0 | time spent completely still (sleep included); missing for device-floor people |

### The average day: M10 and L5

First we build each person's **average 24-hour profile**: for each minute of the day (00:00, 00:01, ..., 23:59), the mean activity at that minute across all kept days. Then we slide a window over it. The window wraps around midnight, so 22:00 to 08:00 is a valid 10-hour window.

| Column | How it is computed | How to read it |
| --- | --- | --- |
| `M10` | highest mean activity over any 10 consecutive hours of the average day | how active the active part of the day is |
| `L5` | lowest mean activity over any 5 consecutive hours | how still the quietest part (usually the night) is; higher = restless nights |
| `M10_start_h` | clock time (in hours) at which the M10 window starts; 10.5 = 10:30 | when the active part of the day begins |
| `L5_start_h` | clock time at which the L5 window starts | when the quietest 5 hours begin, a rough "sleep time" |

### How regular the rhythm is

| Column | How it is computed | Range | How to read it |
| --- | --- | --- | --- |
| `RA` (relative amplitude) | (M10 − L5) / (M10 + L5) | 0 to 1 | contrast between day and night; near 1 = very active days and very still nights |
| `IS` (interdaily stability) | from hourly means: variance of the average 24-hour profile divided by the total hour-to-hour variance | 0 to 1 | how similar each day is to the others; 1 = the same pattern every day |
| `IV` (intradaily variability) | from hourly means: mean squared change from one hour to the next, divided by the total variance | about 0 to 2 | how fragmented a day is; high = frequent switching between rest and activity |

For IS and IV, the minutes are first averaged into hours, one day at a time, because the kept days are not always consecutive (a dropped clock-change day leaves a gap).

### Computed in the app (not stored in the CSVs)

| Columns | How it is computed | Used for |
| --- | --- | --- |
| `h00` ... `h23` | mean activity in each clock hour, averaged over kept days, then `log1p` | the "24-hour profile" feature set in Predict diagnosis and Find clusters, and the Daily rhythm curve |
| `too_few_days` | `not enough_days` | the sidebar filter |

---

## 4. Output files

| File | One row per | Contents |
| --- | --- | --- |
| `features_all.csv` | person (162) | cleaned info columns, day-selection summary, the 9 features, the flags |
| `features_2003.csv` / `features_2009.csv` | person in one study | the same, split by study; **use these to compare groups** |
| `features_<group>.csv` | person in one group | only that group's columns; handy for within-group work (e.g. symptom scores) |
| `activity_clean.csv.gz` | minute | `number, group, cohort, timestamp, date, activity`, kept days only |
| `day_selection.csv` | person | dates in file, days kept, first/last kept, short days dropped, duplicate minutes removed, match with `features.csv` |
| `day_qc.csv` | kept day | day mean, SD, % zeros, longest zero run, and the three checks |

### Every column of `features_all.csv`

**Everyone**

| Column | Meaning |
| --- | --- |
| `number` | person id, e.g. `control_1` |
| `group` | control, depression, schizophrenia, adhd, clinical |
| `cohort` | 2003 = Study 1, 2009 = Study 2 |
| `gender` | 1 or 2, as in the raw data |
| `age`, `age_mid` | age band, and its midpoint |
| `days_kept`, `first_kept`, `last_kept` | number of kept days and the date range |
| `dst_minutes_removed` | duplicated clock-change minutes removed (0 for most people) |
| `longest_zero_run_h` | longest run of zero minutes, in hours (used for `possible_nonwear`) |
| `mean_act` ... `L5_start_h` | the 9 movement features (section 3) |
| `possible_nonwear`, `enough_days`, `device_floor` | the flags (step 6) |

**Study 1 only**

| Column | Group | Meaning |
| --- | --- | --- |
| `days` | all three | the authors' recording length (used for day selection) |
| `afftype` | depression | bipolar I, bipolar II or unipolar |
| `inpatient`, `melancholia`, `married`, `working` | depression | yes/no |
| `madrs1`, `madrs2`, `madrs_change` | depression | MADRS at the start and end of the recording, and the change |
| `migraine` | depression, schizophrenia | yes/no (depression: 0/1 as in the raw data, coding undocumented) |
| `bprs` | schizophrenia | BPRS symptom score |
| `paranoid` | schizophrenia | paranoid subtype |
| `clozapine`, `traditional_neuroleptic`, `mood_stabilizer` | schizophrenia | medication, yes/no |

**Study 2 only**

| Column | Meaning |
| --- | --- |
| `recording_days` | fractional recording length from the info file |
| `adhd`, `add`, `bipolar`, `unipolar`, `anxiety`, `substance`, `other` | diagnoses, yes/no |
| `ct`, `mdq_pos` | yes/no, as in the raw data |
| `asrs`, `wurs`, `madrs`, `hads_a`, `hads_d` | symptom scores: adult ADHD, childhood ADHD, depression, anxiety, depression |
| `med` | on any medication |
| `med_antidepr`, `med_moodstab`, `med_antipsych`, `med_anxiety_benzo`, `med_sleep`, `med_stimulants` | on that kind of drug |

---

## 5. From features to results

`src/ml_tools.py` takes `features_all.csv` and:

1. **Selects** one study and its groups (`select`). Mixing the two studies raises an error. Flagged people are left out as chosen.
2. **Compares groups** (`compare_groups`, `feature_overview`): Mann-Whitney and Kruskal-Wallis tests, Holm-corrected, with Cliff's delta as the effect size. `adjusted_differences` repeats the comparison controlling for age and gender.
3. **Predicts diagnosis** (`classify`): logistic regression or random forest. Missing-value filling and scaling happen inside each cross-validation fold, so no person is scored by a model that saw them. It reports balanced accuracy against chance and against an age + gender-only model, with an optional permutation test.
4. **Reduces dimensions** (`embed_and_cluster`): PCA to 2 components for the map, and k-means clusters that never see the diagnosis. Afterwards we check how well the clusters match the groups (adjusted Rand index).

The explorer app (`streamlit run app/explore_app.py`) puts a screen on each of these steps.
