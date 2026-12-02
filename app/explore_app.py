"""Interactive explorer for the cleaned OBF-Psychiatric data.

Run from the repo root:

    streamlit run app/explore_app.py

All analysis code lives in src/ml_tools.py; this file is only the interface.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ml_tools as mt  # noqa: E402

st.set_page_config(page_title="Wrist movement explorer", layout="wide")

# One fixed colour per group; the comparison group is blue in each cohort. At most three
# groups share a chart, which keeps the palette colour-blind safe for scatter plots.
COLORS = {
    "control": "#257de0", "depression": "#f47230", "schizophrenia": "#00b894",
    "clinical": "#257de0", "adhd": "#f47230",
}
CLUSTER_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"]
SYMBOLS = {"control": "circle", "depression": "diamond", "schizophrenia": "square",
           "clinical": "circle", "adhd": "diamond"}
FEATURE_SETS = {
    "Movement summary (9 features)": mt.FEATURES,
    "24-hour profile (24 hourly means)": mt.HOURS,
    "Both": mt.FEATURES + mt.HOURS,
}


def label(f: str) -> str:
    if f in mt.FEATURE_LABELS:
        return mt.FEATURE_LABELS[f]
    if f in mt.HOURS:
        return f"Activity {f[1:]}:00-{f[1:]}:59 (log)"
    return f


# --------------------------------------------------------------------------- data


@st.cache_data(show_spinner="Loading the cleaned tables...")
def features() -> pd.DataFrame:
    return mt.load_features()


@st.cache_data(show_spinner="Loading minute-level data...")
def minutes() -> pd.DataFrame:
    return mt.load_minutes()


@st.cache_data
def day_checks() -> pd.DataFrame:
    path = mt.OUT / "day_qc.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def profiles() -> pd.DataFrame:
    return mt.hourly_profiles(minutes())


def selection(cohort: int, groups: tuple[str, ...], exclude: tuple[str, ...]) -> pd.DataFrame:
    d = mt.select(features(), cohort=cohort, groups=list(groups), exclude=exclude)
    return mt.add_profiles(d, profiles())


@st.cache_data(show_spinner="Training and cross-validating...")
def run_classifier(cohort, groups, exclude, feats, model, repeats, n_perm):
    d = selection(cohort, groups, exclude)
    return mt.classify(d, list(groups), list(feats), model=model, n_repeats=repeats,
                       n_permutations=n_perm)


# --------------------------------------------------------------------------- sidebar

try:
    ALL = features()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

st.sidebar.title("Wrist movement explorer")
# The data comes from two separate studies (Garcia-Ceja et al., Scientific Data 2025). Internally
# they are keyed 2003 / 2009 (the `cohort` column); on screen they are named by study and years.
STUDY = {2003: "Study 1: depression & schizophrenia, recorded 2002-06",
         2009: "Study 2: ADHD, recorded 2009-11"}
cohort = st.sidebar.radio(
    "Study", [2003, 2009],
    format_func=lambda c: f"{STUDY[c]} ({', '.join(mt.COHORT_GROUPS[c])})",
    help="The data was collected in two separate studies, years apart, with different "
         "recording lengths and questionnaires. Groups are only compared inside one study. "
         "Study 2 has no healthy controls: 'clinical' is other psychiatric patients.")
groups = st.sidebar.multiselect("Groups", mt.COHORT_GROUPS[cohort],
                                default=mt.COHORT_GROUPS[cohort])
st.sidebar.markdown("**Leave out people flagged for**")
exclude = tuple(f for f, text in mt.EXCLUDABLE.items()
                if st.sidebar.checkbox(text, value=f != "device_floor", key=f"ex_{f}"))
if not groups:
    st.info("Pick at least one group in the sidebar.")
    st.stop()

data = selection(cohort, tuple(groups), exclude)
counts = data["group"].value_counts().reindex(groups).fillna(0).astype(int)
dropped = len(mt.select(ALL, cohort=cohort, groups=groups, exclude=())) - len(data)
st.sidebar.markdown("**People in view**")
st.sidebar.dataframe(counts.rename("people"), width="stretch")
if dropped:
    st.sidebar.caption(f"{dropped} flagged people left out.")
if "device_floor" not in exclude:
    st.sidebar.caption("Device-floor people stay in; their missing % zero is filled with the "
                       "median inside each model.")

# Stateful tabs: the selection survives reruns, and only the open tab's code runs.
(tab_compare, tab_rhythm, tab_predict, tab_cluster, tab_severity, tab_med,
 tab_help) = st.tabs([
    "Compare groups", "Daily rhythm", "Predict diagnosis", "Find clusters",
    "Symptom severity", "Medication", "How to read this"], key="tab", on_change="rerun")


# --------------------------------------------------------------------------- compare

with tab_compare:
    if tab_compare.open:
        st.subheader("How do the groups differ on one feature?")
        c1, c2 = st.columns([2, 1])
        feat = c1.selectbox("Feature", mt.FEATURES, format_func=label, key="cmp_feat")
        show_points = c2.toggle("Show every person", value=True)
        fig = px.box(data, x="group", y=feat, color="group", color_discrete_map=COLORS,
                     category_orders={"group": groups}, points="all" if show_points else False,
                     hover_data=["number", "age", "gender"], labels={feat: label(feat), "group": ""})
        fig.update_traces(marker=dict(size=8, opacity=0.75), line=dict(width=2))
        fig.update_layout(showlegend=False, height=420, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")

        if len(groups) >= 2:
            pairs = mt.compare_groups(data, feat, groups)
            st.markdown("**Pairwise tests** (Mann-Whitney U, Holm-corrected; Cliff's delta = effect size)")
            st.dataframe(pairs.style.format({"median_a": "{:.2f}", "median_b": "{:.2f}",
                                             "cliffs_delta": "{:+.2f}", "p": "{:.4f}",
                                             "p_holm": "{:.4f}"}), width="stretch", hide_index=True)
            st.markdown("**All features at once** (Kruskal-Wallis across the groups, Holm-corrected)")
            ov = mt.feature_overview(data)
            ov.insert(1, "label", ov["feature"].map(label))
            st.dataframe(ov.style.format({c: ("{:.2g}" if c in ("p", "p_holm") else "{:.2f}")
                                          for c in ov.columns if c not in ("feature", "label")}),
                         width="stretch", hide_index=True)

            ref = mt.REFERENCE[cohort]
            if ref in groups:
                st.markdown(f"**Adjusted for age and gender** (each group vs {ref}, in standard "
                            "deviations; OLS, Holm-corrected)")
                adj = mt.adjusted_differences(data, ref)
                adj.insert(1, "label", adj["feature"].map(label))
                st.dataframe(adj.style.format({"diff_sd": "{:+.2f}", "diff_sd_adjusted": "{:+.2f}",
                                               "p_adjusted": "{:.2g}", "p_holm": "{:.2g}"}),
                             width="stretch", hide_index=True)
                st.caption("diff_sd = difference before adjusting; diff_sd_adjusted = after "
                           "accounting for age and gender. If the two are close, demographics "
                           "do not explain the difference.")
        else:
            st.info("Pick two or more groups to test differences.")


# --------------------------------------------------------------------------- rhythm

with tab_rhythm:
    if tab_rhythm.open:
        st.subheader("The average day, hour by hour")
        prof = profiles().join(data.set_index("number")["group"], how="inner")
        long = prof.melt(id_vars="group", var_name="hour", value_name="activity")
        long["hour"] = long["hour"].str[1:].astype(int)
        agg = (long.groupby(["group", "hour"])["activity"]
               .agg(mean="mean", se=lambda s: s.std() / np.sqrt(len(s))).reset_index())
        fig = go.Figure()
        for g in groups:
            a = agg[agg["group"] == g]
            fig.add_trace(go.Scatter(
                x=np.r_[a["hour"], a["hour"][::-1]],
                y=np.r_[a["mean"] + a["se"], (a["mean"] - a["se"])[::-1]],
                fill="toself", fillcolor=COLORS[g], opacity=0.15, line=dict(width=0),
                hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=a["hour"], y=a["mean"], name=f"{g} (n={counts[g]})",
                                     mode="lines", line=dict(color=COLORS[g], width=2),
                                     hovertemplate=f"{g}<br>%{{x}}:00  mean %{{y:.0f}}<extra></extra>"))
        ref = mt.REFERENCE[cohort]
        others = [g for g in groups if g != ref] if ref in groups else []
        hourly = {g: mt.hourly_differences(data, g, ref) for g in others}
        for g, h in hourly.items():
            sig = h[h["p_holm"] < 0.05]["hour"]
            a = agg[(agg["group"] == g) & agg["hour"].isin(sig)]
            fig.add_trace(go.Scatter(
                x=a["hour"], y=a["mean"], mode="markers", name=f"{g}: differs from {ref}",
                marker=dict(size=9, color="white", line=dict(width=2, color=COLORS[g])),
                hovertemplate=f"{g} differs from {ref} at %{{x}}:00<extra></extra>"))
        fig.update_layout(height=400, margin=dict(t=10), hovermode="x unified",
                          xaxis=dict(title="Hour of day", dtick=2),
                          yaxis=dict(title="Mean activity per minute"),
                          legend=dict(orientation="h", y=-0.22, yanchor="top"))
        st.plotly_chart(fig, width="stretch")
        st.caption("Line = group mean of each person's average for that hour; band = ± 1 standard "
                   f"error; hollow dots = hours where the group differs from {ref} "
                   "(Mann-Whitney, Holm-corrected over the 24 hours).")
        for g, h in hourly.items():
            sig = h[h["p_holm"] < 0.05]
            st.markdown(f"**{g} vs {ref}:** " + (
                "differs at " + ", ".join(f"{x:02d}:00" for x in sig["hour"])
                if len(sig) else "no hour differs after correction"))
        if hourly:
            with st.expander("Hour-by-hour test table"):
                tab = pd.concat([h.assign(group=g) for g, h in hourly.items()])
                st.dataframe(tab[["group", "hour", "median_group", "median_reference",
                                  "cliffs_delta", "p", "p_holm"]].style.format(precision=3),
                             width="stretch", hide_index=True)

        st.subheader("One person's recording")
        people = data.sort_values(["group", "number"])["number"].tolist()
        who = st.selectbox("Person", people, key="actogram_person")
        mat = mt.daily_matrix(minutes(), who, resolution_min=10)
        fig = px.imshow(np.log1p(mat), aspect="auto", color_continuous_scale="Blues",
                        labels=dict(x="Time of day", y="Day", color="log(1 + activity)"))
        fig.update_xaxes(tickmode="array", tickvals=list(mat.columns[::12]), tickangle=0)
        fig.update_yaxes(type="category")
        fig.update_layout(height=max(250, 28 * len(mat) + 80), margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        qc = day_checks()
        if not qc.empty:
            checks = ["few_zeros", "flat", "long_zero_run"]
            odd = qc[(qc["number"] == who) & qc[checks].any(axis=1)]
            if not odd.empty:
                st.warning("Days flagged in day_qc.csv: " + "; ".join(
                    f"{r.date} ({', '.join(c for c in checks if r[c])})"
                    for _, r in odd.iterrows()))
        st.caption("Each row is one kept day; darker = more movement. Night-time rest shows as a "
                   "pale vertical band; a person with a regular routine has the band in the same place every day.")

        row = data.set_index("number").loc[who]
        grp_med = data[data["group"] == row["group"]][mt.FEATURES].median()
        ctrl = mt.REFERENCE[cohort]
        ctrl_med = data[data["group"] == ctrl][mt.FEATURES].median() if ctrl in groups else None
        comp = pd.DataFrame({"feature": [label(f) for f in mt.FEATURES],
                             who: row[mt.FEATURES].to_numpy(dtype=float),
                             f"{row['group']} median": grp_med.to_numpy()})
        if ctrl_med is not None and row["group"] != ctrl:
            comp[f"{ctrl} median"] = ctrl_med.to_numpy()
        flags = [t for f, t in mt.EXCLUDABLE.items() if row[f]]
        st.markdown(f"**{who}**: {row['group']}, age {row['age']}, gender {row['gender']}, "
                    f"{int(row['days_kept'])} days kept" + (f". Flags: {', '.join(flags)}" if flags else ""))
        st.dataframe(comp.style.format(precision=2), width="stretch", hide_index=True)


# --------------------------------------------------------------------------- predict

with tab_predict:
    if tab_predict.open:
        st.subheader("Can movement alone tell the groups apart?")
        if len(groups) < 2:
            st.info("Pick two or more groups in the sidebar.")
        else:
            c1, c2, c3 = st.columns(3)
            fset = c1.selectbox("Features", list(FEATURE_SETS) + ["Choose my own"])
            if fset == "Choose my own":
                feats = st.multiselect("Pick features", mt.FEATURES + mt.HOURS,
                                       default=["mean_act", "RA", "IS", "IV"],
                                       help="Codes as in the README; h00-h23 = hourly activity")
            else:
                feats = FEATURE_SETS[fset]
            model = c2.selectbox("Model", ["logreg", "forest"], format_func={
                "logreg": "Logistic regression (fast, readable)",
                "forest": "Random forest (non-linear, slower)"}.get)
            repeats = c3.slider("Cross-validation repeats", 1, 20, 10 if model == "logreg" else 5,
                                help="Each repeat reshuffles the 5 folds; more = steadier estimate, slower.")
            n_perm = st.slider("Permutation test (shuffles of the labels; 0 = off)", 0, 500, 0, step=50,
                               help="Checks how often random labels score as well. 100-200 is enough; "
                                    "slow with the random forest.")
            # Results stay on screen until an option changes; then Run must be pressed again.
            key = (cohort, tuple(groups), exclude, tuple(feats), model, repeats, n_perm)
            clicked = st.button("Run", type="primary", disabled=not feats)
            res = None
            if not feats:
                st.warning("Pick at least one feature.")
            elif clicked or st.session_state.get("ran_key") == key:
                st.session_state["ran_key"] = key
                try:
                    res = run_classifier(*key)
                except ValueError as e:
                    st.error(str(e))
            else:
                st.caption("Set the options and press Run. Logistic regression takes a few seconds; "
                           "the random forest 10-30 s.")

            if res is not None:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Balanced accuracy", f"{res.balanced_accuracy:.0%}",
                          f"{res.balanced_accuracy - res.chance:+.0%} vs chance")
                m2.metric("AUC", f"{res.auc:.2f}", help="0.5 = guessing, 1 = perfect ranking")
                if res.baseline:
                    m3.metric("Age + gender only", f"{res.baseline['balanced_accuracy']:.0%}",
                              help="Same model using only age and gender: what demographics alone explain")
                m4.metric("Chance", f"{res.chance:.0%}")
                if res.permutation_p is not None:
                    st.markdown(f"Permutation test: **p = {res.permutation_p:.3f}** "
                                f"({n_perm} label shuffles).")
                for n in res.notes:
                    st.warning(n)

                cl, cr = st.columns(2)
                conf = res.confusion
                share = conf.div(conf.sum(axis=1), axis=0)
                fig = px.imshow(share, text_auto=False, color_continuous_scale="Blues", zmin=0, zmax=1,
                                labels=dict(x="Predicted", y="Actual", color="share of row"))
                fig.update_traces(text=conf.to_numpy(), texttemplate="%{text}",
                                  hovertemplate="Actual %{y}, predicted %{x}: %{text} people<extra></extra>")
                fig.update_layout(height=360, margin=dict(t=30), title="Who was predicted as what")
                cl.plotly_chart(fig, width="stretch")

                imp = res.importance.head(12).iloc[::-1]
                fig = go.Figure(go.Bar(x=imp["importance"], y=[label(f) for f in imp["feature"]],
                                       orientation="h", marker_color="#257de0",
                                       error_x=dict(type="data", array=imp["sd"], thickness=1),
                                       hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
                fig.update_layout(height=360, margin=dict(t=30), title="What the model relies on",
                                  xaxis_title="Drop in balanced accuracy when shuffled")
                cr.plotly_chart(fig, width="stretch")

                st.markdown("**Every person's out-of-fold prediction** (misclassified first)")
                pred = res.predictions.sort_values(["correct", "group"])
                st.dataframe(pred.style.format(precision=2), width="stretch", hide_index=True)
                st.download_button("Download predictions (CSV)", pred.to_csv(index=False),
                                   file_name=f"predictions_{'_'.join(groups)}.csv")


# --------------------------------------------------------------------------- cluster

with tab_cluster:
    if tab_cluster.open:
        st.subheader("Do natural movement types match the diagnoses?")
        st.caption("The clustering never sees the diagnosis. Afterwards we check whether the clusters "
                   "line up with the groups.")
        c1, c2 = st.columns([3, 1])
        cfeats = c1.multiselect("Features", mt.FEATURES + mt.HOURS, default=mt.FEATURES,
                                key="cl_feats", help="Codes as in the README; h00-h23 = hourly activity")
        k = c2.slider("Clusters (k-means)", 0, 5, 3, help="0 = only the 2-D map, no clustering")
        if len(cfeats) < 2:
            st.warning("Pick at least two features.")
        else:
            emb = mt.embed_and_cluster(data, cfeats, k=k or None)
            pts = emb.coords
            fig = go.Figure()
            # Colour = cluster (or group when not clustering); shape = group. Two short legends
            # instead of one entry per cluster x group combination.
            color_key = "cluster" if k else "group"
            color_levels = [f"cluster {i + 1}" for i in range(k)] if k else groups
            color_of = ({c: CLUSTER_COLORS[i] for i, c in enumerate(color_levels)} if k else COLORS)
            for c in color_levels:
                p = pts[pts[color_key] == c]
                fig.add_trace(go.Scatter(
                    x=p["PC1"], y=p["PC2"], mode="markers", name=c, legendgroup="colour",
                    legendgrouptitle_text="Cluster" if k else "Group",
                    marker=dict(size=10, color=color_of[c], symbol=p["group"].map(SYMBOLS),
                                line=dict(width=1.5, color="white")),
                    customdata=p[["number", "group"]],
                    hovertemplate="%{customdata[0]} (%{customdata[1]})<extra>" + c + "</extra>"))
            if k:
                for g in groups:
                    fig.add_trace(go.Scatter(
                        x=[None], y=[None], mode="markers", name=g, legendgroup="shape",
                        legendgrouptitle_text="Group (shape)",
                        marker=dict(size=10, color="#8a8a8a", symbol=SYMBOLS[g])))
            fig.update_layout(height=480, margin=dict(t=10), legend=dict(groupclick="toggleitem"),
                              xaxis_title=f"PC1 ({emb.explained[0]:.0%} of variation)",
                              yaxis_title=f"PC2 ({emb.explained[1]:.0%} of variation)")
            st.plotly_chart(fig, width="stretch")
            st.caption("Colour = cluster, shape = diagnosis." if k else "Colour and shape = diagnosis.")

            if k:
                m1, m2 = st.columns(2)
                m1.metric("Cluster separation (silhouette)", f"{emb.silhouette:.2f}",
                          help="-1 to 1. Above 0.5 = clear clusters; below 0.25 = weak structure")
                m2.metric("Match with diagnosis (ARI)", f"{emb.ari:.2f}",
                          help="0 = clusters unrelated to diagnosis, 1 = identical")
                cl, cr = st.columns(2)
                cl.markdown("**People per cluster and group**")
                cl.dataframe(emb.crosstab, width="stretch")
                cr.markdown("**What each cluster looks like** (medians)")
                prof_tab = mt.cluster_profiles(data, emb.coords["cluster"],
                                               [f for f in mt.FEATURES if f in cfeats] or cfeats)
                cr.dataframe(prof_tab.style.format(precision=2), width="stretch")
            with st.expander("What the two map axes are made of (PCA loadings)"):
                st.dataframe(emb.loadings.rename(index=label).style.format(precision=2)
                             .background_gradient(cmap="RdBu", vmin=-1, vmax=1), width="stretch")


# --------------------------------------------------------------------------- severity

with tab_severity:
    if tab_severity.open:
        st.subheader("Does movement track symptom severity within a group?")
        options = [g for g in groups if g in mt.SEVERITY]
        if not options:
            st.info("The control group has no symptom scores; pick a patient group.")
        else:
            c1, c2, c3 = st.columns(3)
            g = c1.selectbox("Group", options)
            score = c2.selectbox("Score", mt.SEVERITY[g], help=(
                "MADRS = depression severity, BPRS = psychiatric symptoms, ASRS = adult ADHD "
                "symptoms, WURS = childhood ADHD symptoms, HADS = anxiety (a) / depression (d)"))
            f = c3.selectbox("Feature", mt.FEATURES, format_func=label, key="sev_feat")
            sub = data[data["group"] == g].dropna(subset=[score, f])
            fig = px.scatter(sub, x=score, y=f, trendline="ols", hover_data=["number", "age"],
                             color_discrete_sequence=[COLORS[g]], labels={f: label(f)})
            fig.update_traces(marker=dict(size=10, line=dict(width=1.5, color="white")))
            fig.update_layout(height=400, margin=dict(t=10))
            st.plotly_chart(fig, width="stretch")
            corr = mt.severity_correlations(data, g, score)
            corr.insert(1, "label", corr["feature"].map(label))
            st.markdown(f"**Spearman correlation of every feature with {score}** "
                        f"(n = {len(sub)}, Holm-corrected)")
            st.dataframe(corr.style.format(precision=3), width="stretch", hide_index=True)


# --------------------------------------------------------------------------- medication

with tab_med:
    if tab_med.open:
        st.subheader("Do medicated patients move differently?")
        st.caption("Medication was not randomised: sicker patients may get more of it, so a "
                   "difference is an association, not an effect of the drug.")
        options = [g for g in groups if mt.medication_columns(data, g)]
        if not options:
            st.info("No selected group has a medication column with at least 3 people on and 3 "
                    "off. Depression has no medication data; try schizophrenia, ADHD or clinical.")
        else:
            c1, c2, c3 = st.columns(3)
            g = c1.selectbox("Group", options, key="med_group")
            med = c2.selectbox("Medication", mt.medication_columns(data, g), key="med_col",
                               help="med = on any psychiatric medication; the others are one "
                                    "drug type each")
            f = c3.selectbox("Feature", mt.FEATURES, format_func=label, key="med_feat")
            d = data[data["group"] == g].copy()
            d["status"] = np.where(d[med].astype(str).str.lower() == "true", f"on {med}",
                                   f"not on {med}")
            ref = mt.REFERENCE[cohort]
            show = d
            if ref in groups and ref != g:
                show = pd.concat([d, data[data["group"] == ref].assign(status=f"{ref} (reference)")])
            order = [f"not on {med}", f"on {med}", f"{ref} (reference)"]
            fig = px.box(show, x="status", y=f, points="all", color="status",
                         category_orders={"status": order}, hover_data=["number"],
                         color_discrete_sequence=["#8a8a8a", COLORS[g], COLORS[ref]],
                         labels={f: label(f), "status": ""})
            fig.update_traces(marker=dict(size=8, opacity=0.75), line=dict(width=2))
            fig.update_layout(showlegend=False, height=400, margin=dict(t=10))
            st.plotly_chart(fig, width="stretch")
            res = mt.medication_differences(data, g, med)
            res.insert(1, "label", res["feature"].map(label))
            st.markdown(f"**On vs not on {med}, inside {g}** (Mann-Whitney, Holm over features)")
            st.dataframe(res.style.format(precision=3), width="stretch", hide_index=True)


# --------------------------------------------------------------------------- help

with tab_help:
    if tab_help.open:
        st.markdown("""
    **Balanced accuracy**: the average of the hit rate in each group, so a model cannot look
    good by always guessing the biggest group. Chance is 50% for two groups, 33% for three.

    **AUC**: how well the model ranks people (0.5 = guessing, 1 = perfect).

    **Age + gender only**: the same model trained on demographics alone. If it scores close
    to the movement model, the "movement difference" may really be an age or gender difference
    (schizophrenia is mostly gender 2 and older than control).

    **Cross-validation**: the model is trained on 4/5 of the people and tested on the other
    1/5, rotated so everyone is tested once, then reshuffled and repeated. Nobody is ever
    scored by a model that saw them.

    **Permutation test**: shuffles the group labels many times and refits. The p-value is how
    often random labels did as well as the real ones.

    **Importance**: how much balanced accuracy drops when one feature is scrambled on test
    people. It shows what *this model* uses, not what causes the illness; correlated features
    share credit.

    **Cliff's delta**: from -1 to 1, how often a person of group A is higher than one of group B
    minus the reverse. About 0.15 is small, 0.33 medium, 0.47 large.

    **Silhouette / ARI**: how distinct the clusters are, and how much they agree with the
    diagnoses (0 = not at all).

    **Two studies**: Study 1 (control, depression, schizophrenia, recorded 2002-06) and Study 2
    (ADHD and other patients, recorded 2009-11) were collected separately, so they are never
    mixed. In the data files they are the `cohort` column, 2003 and 2009. Depression and
    schizophrenia were recruited separately but share the same control group.

    **Limits**: 50-80 people per study, so treat every result as exploratory. Medication was
    not randomised.
    """)
