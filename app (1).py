"""Hybrid Autonomous Health Coach
Classic ML (gradient boosting) predicts risk -> Claude turns it into a caring action plan.
Educational prototype only: NOT a medical device and NOT a diagnosis.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

CLAUDE_MODEL = "claude-sonnet-5-5"   # change to "claude-sonnet-4-6" if your account prefers it
FALLBACK_MODEL = "claude-sonnet-4-6"
GEMINI_MODELS = ["gemini-2.5-flash", "gemini-2.0-flash"]  # free-tier friendly; override with secret GEMINI_MODEL
FEATURES = ["Age", "BMI", "Glucose", "BloodPressure", "DailySteps"]
LABELS = {
    "Age": "Age",
    "BMI": "BMI",
    "Glucose": "Fasting glucose",
    "BloodPressure": "Systolic BP",
    "DailySteps": "Daily steps",
}

st.set_page_config(page_title="Hybrid Autonomous Health Coach", page_icon="🩺", layout="wide")


# --------------------------------------------------------------------------- #
# 1. Synthetic data + model (trained once at startup, cached)
# --------------------------------------------------------------------------- #
def make_dataset(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Realistic synthetic cardiometabolic cohort (clinically plausible relationships)."""
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(46, 15, n), 18, 85)
    bmi = np.clip(rng.normal(27 + 0.04 * (age - 46), 5.5, n), 16, 50)
    steps = np.clip(rng.normal(6500 - 25 * (age - 46) - 60 * (bmi - 27), 3000, n), 500, 20000)
    glucose = np.clip(rng.normal(98 + 0.25 * (age - 46) + 1.4 * (bmi - 27) - 0.0015 * (steps - 6500), 18, n), 70, 300)
    bp = np.clip(rng.normal(118 + 0.35 * (age - 46) + 0.7 * (bmi - 27), 13, n), 90, 200)

    z = (-2.6 + 0.035 * (age - 46) + 0.08 * (bmi - 27) + 0.045 * (glucose - 100)
         + 0.018 * (bp - 120) - 0.00022 * (steps - 6500) + rng.normal(0, 0.6, n))
    risk = 1 / (1 + np.exp(-z))
    y = (rng.random(n) < risk).astype(int)
    return pd.DataFrame({"Age": age, "BMI": bmi, "Glucose": glucose,
                         "BloodPressure": bp, "DailySteps": steps, "Outcome": y})


@st.cache_resource(show_spinner="Training risk model on synthetic cohort...")
def train_model():
    df = make_dataset()
    X, y = df[FEATURES], df["Outcome"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=7, stratify=y)
    model = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.08, random_state=7)
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "ROC-AUC": roc_auc_score(y_te, proba),
        "Accuracy": accuracy_score(y_te, pred),
        "Precision": precision_score(y_te, pred),
        "Recall": recall_score(y_te, pred),
        "Prevalence": float(y.mean()),
        "Rows": len(df),
    }
    importances = pd.Series(model.feature_importances_, index=FEATURES)
    medians = X_tr.median()
    return model, metrics, importances, medians


def explain_local(model, patient: pd.DataFrame, medians: pd.Series) -> pd.Series:
    """Per-patient contribution: how much risk changes if a feature is set to the cohort median."""
    base = model.predict_proba(patient)[0, 1]
    out = {}
    for f in FEATURES:
        alt = patient.copy()
        alt[f] = medians[f]
        out[f] = base - model.predict_proba(alt)[0, 1]  # + means this feature raises risk
    return pd.Series(out)


# --------------------------------------------------------------------------- #
# 2. Claude integration + demo fallback
# --------------------------------------------------------------------------- #
def get_secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return None


def get_api_key():
    return get_secret("ANTHROPIC_API_KEY")


def build_prompt(p: dict, risk_pct: float, drivers: list[str]) -> str:
    return f"""You are a warm, encouraging preventive-health coach. A classic ML model has estimated this person's cardiometabolic risk. Turn it into a plan they will actually follow.

Patient stats:
- Age: {p['Age']:.0f}
- BMI: {p['BMI']:.1f}
- Fasting glucose: {p['Glucose']:.0f} mg/dL
- Systolic blood pressure: {p['BloodPressure']:.0f} mmHg
- Daily steps: {p['DailySteps']:.0f}

ML model risk score: {risk_pct:.0f}%
Biggest risk drivers (from the model): {', '.join(drivers)}

Write in markdown with exactly two sections:
### Your 3-Step Daily Action Plan
Three small, specific, realistic steps for TODAY, each tied to one of the drivers above, with a short "why".
### 2 Questions to Ask Your Doctor
Two clear, personalized questions.

Rules: empathetic and non-judgmental, plain language, no diagnosis, no medication advice, never alarming. Under 220 words. End with one short sentence reminding them this is educational support, not medical advice."""


def call_claude(prompt: str, api_key: str) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=api_key, timeout=25.0)
    for model in (CLAUDE_MODEL, FALLBACK_MODEL):
        try:
            msg = client.messages.create(model=model, max_tokens=700,
                                         messages=[{"role": "user", "content": prompt}])
            return "".join(b.text for b in msg.content if b.type == "text")
        except anthropic.NotFoundError:
            continue  # model name not available on this account -> try fallback model
    raise RuntimeError("No Claude model available")


def call_gemini(prompt: str, api_key: str) -> str:
    """Free alternative: Google Gemini via plain REST (no extra SDK needed)."""
    import requests
    models = [get_secret("GEMINI_MODEL")] if get_secret("GEMINI_MODEL") else GEMINI_MODELS
    last = None
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        r = requests.post(url, headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                          json={"contents": [{"parts": [{"text": prompt}]}],
                                "generationConfig": {"maxOutputTokens": 900, "temperature": 0.7}},
                          timeout=25)
        if r.status_code == 404:  # model name retired -> try next
            last = r.text
            continue
        r.raise_for_status()
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts)
    raise RuntimeError(f"No Gemini model available: {last}")


def demo_plan(p: dict, risk_pct: float, contrib: pd.Series) -> str:
    advice = {
        "DailySteps": "Add a 10-minute walk after each meal. Small walks help your muscles use glucose and are easy to repeat daily.",
        "Glucose": "Swap one sugary drink or refined-carb snack for water, nuts, or fruit with protein. Steadier glucose is one of the most powerful levers you have.",
        "BMI": "Fill half your plate with vegetables at dinner tonight. Gradual, sustainable changes beat crash diets.",
        "BloodPressure": "Cut back on one salty processed food today and try 5 minutes of slow breathing before bed.",
        "Age": "Book your routine preventive check-up if it is overdue. Screening matters more as the years add up.",
    }
    top = [f for f in contrib.sort_values(ascending=False).index if contrib[f] > 0][:3]
    for f in ["DailySteps", "Glucose", "BMI"]:  # always give 3 steps
        if len(top) < 3 and f not in top:
            top.append(f)
    steps = "\n".join(f"{i}. **{LABELS[f]}:** {advice[f]}" for i, f in enumerate(top, 1))
    tone = ("You are in a good place, so the goal is simply to keep it that way."
            if risk_pct < 25 else "You have real, practical levers to pull, and small steps add up quickly.")
    return f"""### Your 3-Step Daily Action Plan
{tone}

{steps}

### 2 Questions to Ask Your Doctor
1. Given my glucose of {p['Glucose']:.0f} mg/dL and blood pressure of {p['BloodPressure']:.0f} mmHg, how often should I be screened?
2. Which lifestyle change would make the biggest difference for someone with my numbers?

*Demo mode: pre-written template. This is educational support, not medical advice.*"""


# --------------------------------------------------------------------------- #
# 3. UI
# --------------------------------------------------------------------------- #
model, metrics, importances, medians = train_model()

st.title("🩺 Hybrid Autonomous Health Coach")
st.caption("Classic ML predicts the risk  →  Claude explains it and builds a personalized plan.")

with st.sidebar:
    st.header("Patient inputs")
    age = st.slider("Age", 18, 85, 52)
    bmi = st.slider("BMI", 16.0, 50.0, 31.0, 0.5)
    glucose = st.slider("Fasting glucose (mg/dL)", 70, 300, 128)
    bp = st.slider("Systolic blood pressure (mmHg)", 90, 200, 138)
    steps = st.slider("Daily steps", 500, 20000, 3500, 100)
    st.divider()
    api_key = get_api_key()
    gemini_key = get_secret("GEMINI_API_KEY")
    demo_mode = st.toggle("Demo Mode (No API Key)", value=not (api_key or gemini_key),
                          help="Use a pre-written plan instead of calling an AI.")
    provider = None
    if not demo_mode:
        options = (["Google Gemini (free tier)"] if gemini_key else []) + (["Claude (Anthropic)"] if api_key else [])
        if options:
            provider = st.selectbox("AI provider", options)
        else:
            st.warning("No API key found in secrets. Switching to demo mode.")
            demo_mode = True
    st.caption("⚠️ Educational prototype. Not a medical device. Not a diagnosis.")

patient = {"Age": age, "BMI": bmi, "Glucose": glucose, "BloodPressure": bp, "DailySteps": steps}
patient_df = pd.DataFrame([patient])[FEATURES]
risk = float(model.predict_proba(patient_df)[0, 1]) * 100
contrib = explain_local(model, patient_df, medians)

col1, col2 = st.columns([1, 2])
with col1:
    st.subheader("Predicted risk score")
    band, color = (("Lower", "#2e9e6b") if risk < 25 else ("Moderate", "#e0a526") if risk < 50 else ("Elevated", "#d64545"))
    st.markdown(f"<div style='font-size:72px;font-weight:700;color:{color};line-height:1'>{risk:.0f}%</div>"
                f"<div style='font-size:20px;color:{color}'>{band} risk</div>", unsafe_allow_html=True)
    st.progress(min(int(risk), 100))
    st.caption("Cardiometabolic risk from a gradient-boosting model trained on a synthetic cohort.")
    with st.expander("Model performance (held-out test set)"):
        c1, c2 = st.columns(2)
        c1.metric("ROC-AUC", f"{metrics['ROC-AUC']:.2f}")
        c2.metric("Accuracy", f"{metrics['Accuracy']:.2f}")
        c1.metric("Precision", f"{metrics['Precision']:.2f}")
        c2.metric("Recall", f"{metrics['Recall']:.2f}")
        st.caption(f"{metrics['Rows']:,} synthetic patients, {metrics['Prevalence']:.0%} prevalence.")

with col2:
    st.subheader("What is driving this patient's risk?")
    s = contrib.sort_values()
    fig = go.Figure(go.Bar(
        x=(s.values * 100), y=[LABELS[i] for i in s.index], orientation="h",
        marker_color=["#d64545" if v > 0 else "#2e9e6b" for v in s.values],
        text=[f"{v*100:+.1f} pts" for v in s.values], textposition="outside"))
    fig.update_layout(height=330, margin=dict(l=10, r=40, t=10, b=10),
                      xaxis_title="Change in risk vs. typical patient (percentage points)",
                      yaxis_title=None)
    st.plotly_chart(fig, width="stretch")
    st.caption("Red = pushes risk up, green = pulls it down (per-patient, vs. cohort median).")
    with st.expander("Global feature importance (whole model)"):
        g = importances.sort_values()
        gfig = go.Figure(go.Bar(x=g.values, y=[LABELS[i] for i in g.index], orientation="h",
                                marker_color="#2b7a9b"))
        gfig.update_layout(height=250, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(gfig, width="stretch")

st.divider()
st.subheader("🤖 Personalized coaching plan")
if st.button("Generate my plan", type="primary"):
    drivers = [f"{LABELS[f]} ({patient[f]:,.0f})" for f in contrib.sort_values(ascending=False).index[:3]]
    with st.spinner("The AI is writing your plan..." if not demo_mode else "Building demo plan..."):
        try:
            if demo_mode:
                st.session_state["plan"] = demo_plan(patient, risk, contrib)
                st.session_state["source"] = "Demo mode"
            elif provider and provider.startswith("Google"):
                st.session_state["plan"] = call_gemini(build_prompt(patient, risk, drivers), gemini_key)
                st.session_state["source"] = "Google Gemini"
            else:
                st.session_state["plan"] = call_claude(build_prompt(patient, risk, drivers), api_key)
                st.session_state["source"] = "Claude"
        except Exception as e:  # never die on stage: fall back gracefully
            st.warning(f"AI API unavailable ({type(e).__name__}). Showing demo plan instead.")
            st.session_state["plan"] = demo_plan(patient, risk, contrib)
            st.session_state["source"] = "Demo mode (fallback)"

if "plan" in st.session_state:
    st.markdown(st.session_state["plan"])
    st.caption(f"Source: {st.session_state['source']}  |  Plan reflects the inputs at the time you clicked Generate.")
else:
    st.info("Adjust the sliders, then click **Generate my plan**.")
