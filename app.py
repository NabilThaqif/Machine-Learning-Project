"""Banknote Authentication System.   Run:  streamlit run app.py"""
import streamlit as st

from predictor import FEATURES, load_artifacts, predict, validate

HELP = {
    "variance": "Variance of the wavelet-transformed banknote image.",
    "skewness": "Skewness of the wavelet-transformed banknote image.",
    "curtosis": "Curtosis (kurtosis) of the wavelet-transformed banknote image.",
    "entropy": "Entropy of the banknote image.",
}
# Two rows from the testing set, which the model did not see in training.
EXAMPLES = {
    "authentic": {"variance": 2.0466, "skewness": 2.03,
                  "curtosis": 2.1761, "entropy": -0.0836},
    "inauthentic": {"variance": -0.8734, "skewness": 1.6533,
                    "curtosis": -2.1964, "entropy": -0.7806},
}
LOW_CONFIDENCE = 0.80

st.set_page_config(page_title="Banknote Authentication System",
                   page_icon=":material/payments:", layout="centered")


@st.cache_resource
def get_artifacts():
    """Load the saved files once and reuse them for every prediction."""
    return load_artifacts()


def fill(values):
    for name in FEATURES:
        st.session_state[name] = values[name] if values else None
    st.session_state.pop("submitted", None)


def percent(p):
    """Avoid showing a rounded 100% or 0% as if the model were certain."""
    if p > 0.9999:
        return "> 99.99%"
    if p < 0.0001:
        return "< 0.01%"
    return f"{p:.2%}"


try:
    model, scaler, info = get_artifacts()
except Exception:
    st.error("The trained model could not be loaded. "
             "Run `python train_model.py`, then restart the application.")
    st.stop()

ranges = info["ranges"]

with st.sidebar:
    st.header("About the model")
    layers = ", ".join(str(n) for n in model.hidden_layer_sizes)
    activation = {"relu": "ReLU"}.get(model.activation, model.activation)
    st.markdown(
        f"**Type:** Multi-Layer Perceptron ({info['config_name']})\n\n"
        f"**Hidden layers:** {layers} neurons\n\n"
        f"**Activation:** {activation}\n\n"
        f"**Solver:** {model.solver.capitalize()}\n\n"
        f"**Test accuracy:** {info['test_accuracy']:.2%} "
        f"on {info['n_test']} records")
    st.divider()
    st.caption("This application uses numerical features extracted from "
               "banknote images. It does not scan images, and it is a "
               "coursework project, not a tool for checking real money.")

st.title("Banknote Authentication System")
st.write("Enter the four image features of a banknote to predict whether it "
         "is authentic or inauthentic.")

st.subheader("1. Enter banknote features")
c1, c2, c3 = st.columns(3)
c1.button("Authentic example", on_click=fill,
          args=(EXAMPLES["authentic"],), width="stretch")
c2.button("Inauthentic example", on_click=fill,
          args=(EXAMPLES["inauthentic"],), width="stretch")
c3.button("Clear", on_click=fill, args=(None,), width="stretch")

with st.form("features"):
    values = {}
    columns = st.columns(2)
    for i, name in enumerate(FEATURES):
        low, high = ranges[name]
        with columns[i % 2]:
            values[name] = st.number_input(
                name.capitalize(), value=None, step=0.1, format="%.4f",
                key=name, help=HELP[name], placeholder="Enter a number")
            st.caption(f"Accepted range: {low:g} to {high:g}")
    if st.form_submit_button("Predict", type="primary", width="stretch"):
        st.session_state["submitted"] = True

if st.session_state.get("submitted"):
    st.subheader("2. Prediction result")
    errors = validate(values, ranges)
    if errors:
        st.error("**No prediction was made. Please correct the following:**\n\n"
                 + "\n".join(f"- {e}" for e in errors))
    else:
        result = predict(values, model, scaler)
        confidence = max(result["probabilities"].values())
        message = (f"**{result['name']} banknote**\n\nThe model gives this "
                   f"class a probability of "
                   f"{percent(confidence).replace('>', 'more than')}.")
        if result["class"] == 0:
            st.success(message, icon=":material/verified:")
        else:
            st.error(message, icon=":material/gpp_bad:")
        if confidence < LOW_CONFIDENCE:
            st.warning("Low confidence: the model is less certain about this "
                       "result, so treat it with caution.")
        st.markdown("**Prediction probabilities**")
        for name, p in result["probabilities"].items():
            st.progress(p, text=f"{name}: {percent(p)}")
