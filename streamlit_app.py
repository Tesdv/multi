import streamlit as st

import joblib, pandas as pd
from detector.detect import detect_words, smooth_predictions

model = joblib.load("models/latin_lang_logreg.pkl")


st.set_page_config(
    page_title="Multilingual Language Detector",
    layout="wide"
)

st.title("🌍 Multilingual Language Detector")
st.caption("Token-level language detection with optional smoothing")

# --------------------------------------------------
# Controls
# --------------------------------------------------
text = st.text_area(
    "Enter text",
    height=150,
    placeholder="ini is a mixed sentence 日本語 test"
)

threshold = st.slider(
    "Confidence threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.10,
    step=0.05
)

enable_smoothing = st.checkbox("Enable smoothing (neighbor-based)", value=True)

run = st.button("Detect")

# --------------------------------------------------
# Run detection
# --------------------------------------------------
if run and text.strip():

    # raw detection (full probabilities)
    raw_results = detect_words(
        text,
        model=pipeline,
        threshold=threshold
    )

    st.subheader("🔍 Raw token predictions")

    rows = []
    for token, probs in raw_results:
        if probs:
            for lang, p in probs:
                rows.append({
                    "Token": token,
                    "Language": lang,
                    "Confidence": round(p, 4)
                })
        else:
            rows.append({
                "Token": token,
                "Language": "Unknown",
                "Confidence": "-"
            })

    df_raw = pd.DataFrame(rows)

    st.dataframe(
        df_raw,
        use_container_width=True
    )

    # --------------------------------------------------
    # Smoothing
    # --------------------------------------------------
    if enable_smoothing:
        st.subheader("🧠 Smoothed predictions")

        smoothed = smooth_predictions(raw_results)

        df_smooth = pd.DataFrame(
            smoothed,
            columns=["Token", "Final Language"]
        )

        st.dataframe(
            df_smooth,
            use_container_width=True
        )

    else:
        st.info("Smoothing disabled — showing raw predictions only.")

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.markdown("---")
st.caption(
    "Design: Script gate → Length gate → ML (Latin-only). "
    "Short/ambiguous tokens are intentionally rejected."
)