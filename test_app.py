"""Run from the project folder:  python test_app.py"""
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from predictor import CLASS_NAMES, FEATURES, load_artifacts, predict  # noqa

APP = str(ROOT / "app.py")
TEST_SET = pd.read_csv(ROOT / "data" / "test_set.csv")
# Ten random testing records, five from each class.
SAMPLE = pd.concat(g.sample(5, random_state=7)
                   for _, g in TEST_SET.groupby("class"))
VALID = dict(variance=2.0466, skewness=2.03, curtosis=2.1761, entropy=-0.0836)


def submit(values):
    at = AppTest.from_file(APP, default_timeout=30).run()
    for name in FEATURES:
        if values.get(name) is not None:
            at.number_input(key=name).set_value(values[name])
    [b for b in at.button if b.label == "Predict"][0].click()
    at.run()
    assert not at.exception
    return at


def shown_class(at):
    text = " ".join(e.value for e in list(at.success) + list(at.error))
    if "**Inauthentic banknote**" in text:
        return "Inauthentic"
    if "**Authentic banknote**" in text:
        return "Authentic"
    return None


@pytest.mark.parametrize("row", SAMPLE.to_dict("records"))
def test_valid_records(row):
    at = submit({f: row[f] for f in FEATURES})
    assert shown_class(at) == CLASS_NAMES[int(row["class"])]


def test_all_testing_records_match_saved_model():
    model, scaler, _ = load_artifacts()
    expected = model.predict(scaler.transform(TEST_SET[FEATURES].to_numpy()))
    got = [predict(r, model, scaler)["class"]
           for r in TEST_SET[FEATURES].to_dict("records")]
    assert got == expected.tolist()


@pytest.mark.parametrize("change, message", [
    (dict(variance=None), "Variance is missing"),
    (dict(variance=50.0), "Variance is 50, which is outside"),
    (dict(entropy=-20.0), "Entropy is -20, which is outside"),
])
def test_invalid_input_is_rejected(change, message):
    at = submit({**VALID, **change})
    assert shown_class(at) is None
    assert message in at.error[0].value


def test_all_empty_lists_every_field():
    at = submit({})
    assert shown_class(at) is None
    assert at.error[0].value.count("is missing") == 4


@pytest.mark.parametrize("side", [0, 1])
def test_range_limits_are_accepted(side):
    _, _, info = load_artifacts()
    at = submit({f: info["ranges"][f][side] for f in FEATURES})
    assert shown_class(at) is not None


def test_same_input_gives_same_result():
    a, b = submit(VALID), submit(VALID)
    assert a.success[0].value == b.success[0].value


def test_low_confidence_warning():
    at = submit(dict(variance=1.0, skewness=0.1,
                     curtosis=-0.2, entropy=-1.0))
    assert "Low confidence" in at.warning[0].value


def test_example_and_clear_buttons():
    at = AppTest.from_file(APP, default_timeout=30).run()
    [b for b in at.button if b.label == "Inauthentic example"][0].click().run()
    assert at.number_input(key="variance").value == -0.8734
    [b for b in at.button if b.label == "Clear"][0].click().run()
    assert at.number_input(key="variance").value is None


def test_missing_model_shows_message(tmp_path):
    script = (f"import sys, predictor, streamlit as st\n"
              f"st.cache_resource.clear()\n"
              f"predictor.load_artifacts.__defaults__ = "
              f"({str(tmp_path / 'none.joblib')!r},)\n"
              f"exec(open({APP!r}, encoding='utf-8').read())\n")
    default = load_artifacts.__defaults__
    try:
        at = AppTest.from_string(script, default_timeout=30).run()
        assert "could not be loaded" in at.error[0].value
        assert not at.number_input
    finally:
        load_artifacts.__defaults__ = default
        import streamlit as st
        st.cache_resource.clear()


if __name__ == "__main__":
    sys.exit(pytest.main(["-v", __file__]))
