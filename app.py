import json
import sys
import types
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Tuple, Optional

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================
# PICKLE CLASS NAMESPACE PATCH
# ============================================
class TextPreprocessor:
    @staticmethod
    def preprocess(text: str) -> str:
        return str(text).lower().strip()


if 'main' not in sys.modules:
    sys.modules['main'] = types.ModuleType('main')

sys.modules['main'].TextPreprocessor = TextPreprocessor

# ============================================
# PAGE CONFIG & STYLING
# ============================================
st.set_page_config(
    page_title="Sentiment Analysis Pro",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .header-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem; border-radius: 15px; color: white; text-align: center; margin-bottom: 2rem;
    }
    .sentiment-box {
        padding: 1.5rem; border-radius: 12px; text-align: center; color: white; margin: 1rem 0;
    }
    .pos { background: linear-gradient(135deg, #4CAF50, #45a049); }
    .neu { background: linear-gradient(135deg, #FFA726, #f57c00); }
    .neg { background: linear-gradient(135deg, #f44336, #da190b); }
    </style>
""", unsafe_allow_html=True)

# ============================================
# SESSION STATE INITIALIZATIONS
# ============================================
if 'history' not in st.session_state:
    st.session_state.history = []

if 'text_input' not in st.session_state:
    st.session_state.text_input = ""


# ============================================
# MODEL & PREDICTION UTILITIES
# ============================================
@st.cache_resource
def load_artifacts() -> Tuple[Any, Any, Any, Optional[Dict[str, Any]]]:
    model_dir = Path('model')
    try:
        loaded_model = joblib.load(model_dir / 'sentiment_model.pkl')
        loaded_vectorizer = joblib.load(model_dir / 'tfidf_vectorizer.pkl')

        preprocessor_path = model_dir / 'preprocessor.pkl'
        loaded_preprocessor = joblib.load(preprocessor_path) if preprocessor_path.exists() else None

        metadata_file = model_dir / 'model_metadata.json'
        loaded_metadata: Optional[Dict[str, Any]] = None
        if metadata_file.exists():
            with open(metadata_file, 'r', encoding='utf-8') as f:
                loaded_metadata = json.load(f)

        return loaded_model, loaded_vectorizer, loaded_preprocessor, loaded_metadata
    except Exception as e:
        st.error(f"Error loading model artifacts: {e}")
        return None, None, None, None


model, vectorizer, preprocessor, metadata = load_artifacts()


def predict_text(text: str) -> Optional[Dict[str, Any]]:
    if not model or not vectorizer:
        st.error("Model or vectorizer artifacts are missing.")
        return None

    # Preprocess text
    if preprocessor and hasattr(preprocessor, 'preprocess'):
        clean_txt: str = str(preprocessor.preprocess(text))
    elif preprocessor and callable(preprocessor):
        clean_txt = str(preprocessor(text))
    else:
        clean_txt = str(text).lower().strip()

    vec = vectorizer.transform([clean_txt])
    raw_pred = str(model.predict(vec)[0]).lower()

    probs_dict: Optional[Dict[str, float]] = None
    conf_score: float = 1.0

    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(vec)[0]
        class_names = [str(c).lower() for c in model.classes_]
        probs_dict = {name: float(p) for name, p in zip(class_names, probabilities)}
        conf_score = float(max(probabilities))

        # Binary to Multi-Class Neutral Fallback
        if 'neutral' not in probs_dict and conf_score < 0.55:
            raw_pred = 'neutral'
            probs_dict['neutral'] = 1.0 - conf_score

    # Normalize prediction label
    if raw_pred in ['0', 'negative', 'neg']:
        final_pred = 'negative'
    elif raw_pred in ['4', '1', 'positive', 'pos']:
        final_pred = 'positive'
    else:
        final_pred = 'neutral'

    return {
        'prediction': final_pred,
        'confidence': conf_score,
        'probabilities': probs_dict,
        'processed_text': clean_txt
    }


SENTIMENT_MAP: Dict[str, Tuple[str, str]] = {
    'positive': ('😊', 'pos'),
    'neutral': ('😐', 'neu'),
    'negative': ('😞', 'neg')
}


# Callbacks for safe session state updates
def set_sample_text(sample_text: str) -> None:
    st.session_state.text_input = sample_text


def clear_text_input() -> None:
    st.session_state.text_input = ""


# ============================================
# SIDEBAR NAVIGATION & STATS
# ============================================
with st.sidebar:
    st.title("🎭 Sentiment Pro")
    st.divider()

    st.subheader("📊 Model Info")
    if metadata and isinstance(metadata, dict):
        st.info(f"""
        **Model:** {metadata.get('model_name', 'N/A')}  
        **Accuracy:** {float(metadata.get('accuracy', 0)):.2%}  
        **F1-Score:** {float(metadata.get('f1_score', 0)):.2%}  
        **Classes:** {', '.join(map(str, metadata.get('classes', [])))}
        """)
    else:
        st.info("No metadata file found.")

    st.divider()
    st.subheader("📈 Quick Stats")
    history_data = st.session_state.history

    if history_data:
        col1, col2 = st.columns(2)
        col1.metric("Total", len(history_data))
        col1.metric("😊 Pos", sum(1 for h in history_data if h['sentiment'] == 'positive'))
        col2.metric("😐 Neu", sum(1 for h in history_data if h['sentiment'] == 'neutral'))
        col2.metric("😞 Neg", sum(1 for h in history_data if h['sentiment'] == 'negative'))

        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.history = []
            st.rerun()
    else:
        st.caption("No text analyzed yet.")

    st.divider()
    st.markdown("### ℹ️ About\nNLP Sentiment analysis powered by Scikit-Learn & Streamlit.")

# ============================================
# HEADER & MAIN TABS
# ============================================
st.markdown("""
    <div class="header-box">
        <h1>🎭 Sentiment Analysis Pro</h1>
        <p>Intelligent Multi-Class Text Sentiment Classifier</p>
    </div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["📝 Analyze Text", "📊 Dashboard", "📚 Batch Analysis", "ℹ️ Help"])

# --------------------------------------------
# TAB 1: SINGLE TEXT ANALYSIS
# --------------------------------------------
with tab1:
    st.subheader("📝 Enter Text for Analysis")
    col1, col2 = st.columns([2, 1])

    with col1:
        user_input = st.text_area(
            "Input Text",
            height=140,
            placeholder="Paste your text or tweet here...",
            key="text_input"
        )
        btn_col1, btn_col2 = st.columns(2)

        analyze_clicked = btn_col1.button("🔍 Analyze", type="primary", use_container_width=True)
        btn_col2.button("🔄 Clear Input", use_container_width=True, on_click=clear_text_input)

    with col2:
        st.subheader("💡 Sample Texts")
        samples = [
            "I absolutely love this product! It exceeded all my expectations!",
            "This is the worst experience I've ever had. Completely disappointed!",
            "The package was delivered today at 2 PM.",
            "Great customer service and fast shipping. Highly recommended!",
            "The movie was okay, not great but not terrible either."
        ]
        for i, sample_str in enumerate(samples):
            st.button(
                f"Example {i + 1}",
                key=f"ex_{i}",
                use_container_width=True,
                on_click=set_sample_text,
                args=(sample_str,)
            )

    if analyze_clicked:
        user_text: str = str(user_input or "").strip()
        if not user_text:
            st.warning("Please input text before analyzing.")
        else:
            with st.spinner("Analyzing..."):
                res = predict_text(user_text)
                if res and isinstance(res, dict):
                    pred_str: str = str(res.get('prediction', 'neutral'))
                    conf_val: float = float(res.get('confidence', 1.0))
                    probs_val = res.get('probabilities')
                    clean_txt_val: str = str(res.get('processed_text', ''))

                    st.session_state.history.append({
                        'text': user_text,
                        'sentiment': pred_str,
                        'confidence': conf_val,
                        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    })

                    st.divider()
                    emoji, css_cls = SENTIMENT_MAP.get(pred_str, ('😐', 'neu'))

                    st.markdown(f"""
                        <div class="sentiment-box {css_cls}">
                            <h2>{emoji} {pred_str.upper()}</h2>
                            <h4>Confidence: {conf_val:.1%}</h4>
                        </div>
                    """, unsafe_allow_html=True)

                    if isinstance(probs_val, dict):
                        st.subheader("📈 Probability Distribution")
                        df_prob = pd.DataFrame(
                            list(probs_val.items()),
                            columns=['Sentiment', 'Probability']
                        )
                        fig = px.bar(
                            df_prob, x='Sentiment', y='Probability', text_auto='.1%',
                            color='Sentiment',
                            color_discrete_map={'positive': '#4CAF50', 'neutral': '#FFA726', 'negative': '#F44336'}
                        )
                        fig.update_layout(height=350, showlegend=False, yaxis_range=[0, 1])
                        st.plotly_chart(fig, use_container_width=True)

                    with st.expander("🔍 View Preprocessed Text"):
                        st.write("**Cleaned Tokens:**", clean_txt_val)

# --------------------------------------------
# TAB 2: DASHBOARD
# --------------------------------------------
with tab2:
    st.subheader("📊 Analysis Dashboard")
    if st.session_state.history:
        df_hist = pd.DataFrame(st.session_state.history)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Analyses", len(df_hist))
        c2.metric("😊 Positive", int((df_hist['sentiment'] == 'positive').sum()))
        c3.metric("😐 Neutral", int((df_hist['sentiment'] == 'neutral').sum()))
        c4.metric("😞 Negative", int((df_hist['sentiment'] == 'negative').sum()))

        st.divider()
        col1, col2 = st.columns(2)

        with col1:
            st.write("#### Sentiment Distribution")
            fig_pie = px.pie(
                df_hist, names='sentiment', hole=0.4,
                color='sentiment',
                color_discrete_map={'positive': '#4CAF50', 'neutral': '#FFA726', 'negative': '#F44336'}
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col2:
            st.write("#### Confidence Spread")
            fig_box = px.box(
                df_hist, x='sentiment', y='confidence', color='sentiment',
                color_discrete_map={'positive': '#4CAF50', 'neutral': '#FFA726', 'negative': '#F44336'}
            )
            st.plotly_chart(fig_box, use_container_width=True)

        st.subheader("📜 Recent History")
        st.dataframe(df_hist, use_container_width=True)

        st.download_button(
            "📥 Download History CSV",
            data=df_hist.to_csv(index=False),
            file_name=f"sentiment_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    else:
        st.info("No records found in current session.")

# --------------------------------------------
# TAB 3: BATCH PROCESSING
# --------------------------------------------
with tab3:
    st.subheader("📚 Batch File Upload")
    uploaded_file = st.file_uploader("Upload CSV (must contain a 'text' column)", type=['csv'])

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)

            if isinstance(batch_df, pd.DataFrame):
                st.write("Preview:", batch_df.head())

                if 'text' in batch_df.columns:
                    if st.button("🔍 Analyze CSV", type="primary", use_container_width=True):
                        results = []
                        total_rows = len(batch_df)
                        progress_bar = st.progress(0)

                        for idx, raw_txt in enumerate(batch_df['text']):
                            res_item = predict_text(str(raw_txt))
                            if res_item and isinstance(res_item, dict):
                                results.append({
                                    'text': raw_txt,
                                    'sentiment': res_item['prediction'],
                                    'confidence': res_item['confidence']
                                })
                            if total_rows > 0:
                                progress_bar.progress((idx + 1) / total_rows)

                        res_df = pd.DataFrame(results)
                        st.subheader("Results Overview")
                        st.dataframe(res_df, use_container_width=True)

                        st.download_button(
                            "📥 Download Processed Results",
                            data=res_df.to_csv(index=False),
                            file_name=f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
                else:
                    st.error("CSV file must have a column named 'text'.")
        except Exception as err:
            st.error(f"Error parsing file: {err}")
    else:
        st.info("Download sample CSV format below if needed:")
        sample_df = pd.DataFrame(
            {'text': ["I love this product!", "Terrible experience.", "The package arrived at 2 PM."]})
        st.download_button("📥 Sample CSV", sample_df.to_csv(index=False), "sample.csv", "text/csv")

# --------------------------------------------
# TAB 4: HELP & DOCUMENTATION
# --------------------------------------------
with tab4:
    st.subheader("ℹ️ Documentation")
    st.markdown("""
    #### 📖 How to Use
    1. **Analyze Text:** Paste individual text or tweets to get sentiment predictions.
    2. **Dashboard:** Inspect real-time charts based on ongoing query history.
    3. **Batch Analysis:** Process bulk dataset files via `.csv` upload.

    #### 🎯 Sentiment Categories
    - **Positive (😊):** Satisfied, happy, or constructive commentary.
    - **Neutral (😐):** Objective statements, facts, or balanced feedback.
    - **Negative (😞):** Disapproval, frustration, or critical feedback.

    #### 🔧 Architecture Summary
    - **Classifier:** Multi-Class Logistic Regression / Naive Bayes
    - **Features:** TF-IDF Vectorization
    - **Preprocessing:** Clean text, Lemmatization, Stop-words removal
    """)

# ============================================
# FOOTER
# ============================================
st.divider()
st.caption("© Sentiment Analysis Pro | Built with Streamlit & Machine Learning")

if model is None:
    st.error("""
    ⚠️ **Model Artifacts Missing!**  
    Please ensure `sentiment_model.pkl`, `tfidf_vectorizer.pkl`, and `preprocessor.pkl` are located inside the `model/` directory.
    """)