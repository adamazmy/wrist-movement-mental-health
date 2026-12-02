"""Headless smoke test of the Streamlit app: every tab renders without an exception."""

from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = Path(__file__).resolve().parents[1] / "app" / "explore_app.py"
DATA = Path(__file__).resolve().parents[1] / "outputs" / "features_all.csv"

pytestmark = pytest.mark.skipif(not DATA.exists(), reason="outputs not built")


def run(at_or_widget):
    """Run the app (or the app behind a widget that was just changed) and check it."""
    at = at_or_widget.run(timeout=180)
    assert not at.exception, [e.value for e in at.exception]
    return at


def open_tab(at, name):
    """Tabs are stateful (only the open one runs), so switch through session state."""
    at.session_state["tab"] = name
    return run(at)


def test_app_renders_2003_and_runs_a_model():
    at = run(st_testing.AppTest.from_file(str(APP), default_timeout=180))
    assert [t.label for t in at.tabs][:3] == ["Compare groups", "Daily rhythm", "Predict diagnosis"]
    at = open_tab(at, "Predict diagnosis")
    at = run(at.button[0].click())                  # the only button: Run (logistic regression)
    labels = [m.label for m in at.metric]
    assert "Balanced accuracy" in labels and "Age + gender only" in labels


@pytest.mark.parametrize("tab", ["Compare groups", "Daily rhythm", "Find clusters", "Medication",
                                 "Symptom severity", "How to read this"])
def test_every_tab_renders(tab):
    at = open_tab(run(st_testing.AppTest.from_file(str(APP), default_timeout=180)), tab)
    assert at.subheader or at.markdown


def test_app_renders_2009_cohort():
    at = run(st_testing.AppTest.from_file(str(APP), default_timeout=180))
    run(at.sidebar.radio[0].set_value(2009))
    assert any("adhd" in str(d.value) for d in at.sidebar.dataframe)


def test_app_with_one_group_explains_instead_of_failing():
    at = run(st_testing.AppTest.from_file(str(APP), default_timeout=180))
    at = run(at.sidebar.multiselect[0].set_value(["depression"]))
    at = open_tab(at, "Predict diagnosis")
    assert any("two or more groups" in i.value for i in at.info)
