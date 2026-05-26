import streamlit as st
import pandas as pd
import plotly.express as px
import os
import sys

# Add root directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.hallucination_map.pipeline import HallucinationPipeline
from dashboard.database import init_db, log_evaluation, get_all_evaluations

# Initialize Database
init_db()

# Page config
st.set_page_config(page_title="HallucinationMap", layout="wide")
st.title("HallucinationMap Dashboard")
st.markdown("LLM Uncertainty-Driven Hallucination Detection Pipeline")

# Initialize Pipeline (cache to avoid reloading models)
@st.cache_resource
def get_pipeline():
    # Allow overriding via environment variable
    use_openai = os.environ.get("USE_OPENAI") == "1"
    return HallucinationPipeline(use_openai=use_openai)

try:
    with st.spinner("Loading LLM Models... (This may take a moment)"):
        pipeline = get_pipeline()
except Exception as e:
    st.error(f"Failed to load pipeline: {e}")
    st.stop()

# Sidebar for Navigation
mode = st.sidebar.selectbox("Mode", ["Live Inference", "Batch Mode", "Historical View", "Analytics View"])

if mode == "Live Inference":
    st.header("Live Inference Mode")
    question = st.text_input("Enter a question to ask the LLM:")
    fast_mode = st.checkbox("Fast Mode (Entropy Only, N=1)", value=False)
    
    if st.button("Generate & Evaluate"):
        if question:
            with st.spinner("Generating and calculating uncertainty..."):
                result = pipeline.evaluate_question(question, n_samples=1 if fast_mode else 3, fast_mode=fast_mode)
                
                # Log to DB
                log_evaluation(
                    question=result["question"],
                    model_answer=result["main_answer"],
                    entropy_score=result["entropy_score"],
                    consistency_score=result["consistency_score"],
                    semantic_variance=result["semantic_variance"],
                    risk_score=result["risk_score"],
                    risk_level=result["risk_level"]
                )
                
                # Display Results
                st.subheader("Model Answer")
                st.write(result["main_answer"])
                
                st.subheader("Hallucination Risk Analysis")
                cols = st.columns(4)
                
                # Color code risk
                risk_color = "green" if result["risk_level"] == "LOW" else "orange" if result["risk_level"] == "MEDIUM" else "red"
                
                cols[0].metric(label="Overall Risk Score", value=f"{result['risk_score']:.3f}", delta=result["risk_level"], delta_color="inverse")
                cols[1].metric(label="Entropy Score", value=f"{result['entropy_score']:.3f}")
                cols[2].metric(label="Consistency Score", value=f"{result['consistency_score']:.3f}")
                cols[3].metric(label="Semantic Variance", value=f"{result['semantic_variance']:.3f}")
                
                if not fast_mode:
                    with st.expander("View Sampled Answers (Self-Consistency)"):
                        for i, ans in enumerate(result["sampled_answers"]):
                            st.write(f"**Sample {i+1}:** {ans}")

elif mode == "Batch Mode":
    st.header("Batch Evaluation Mode")
    st.markdown("Upload a CSV file with a `question` column to run the pipeline in bulk.")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    fast_mode = st.checkbox("Fast Mode (Entropy Only, N=1)", value=False)
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        if "question" not in df.columns:
            st.error("CSV must contain a 'question' column.")
        else:
            if st.button("Run Batch Pipeline"):
                progress_bar = st.progress(0)
                results = []
                
                for i, row in df.iterrows():
                    question = row["question"]
                    ground_truth = row.get("expected_answer", None)
                    
                    res = pipeline.evaluate_question(question, n_samples=1 if fast_mode else 3, fast_mode=fast_mode)
                    
                    # Log to DB
                    log_evaluation(
                        question=res["question"],
                        model_answer=res["main_answer"],
                        entropy_score=res["entropy_score"],
                        consistency_score=res["consistency_score"],
                        semantic_variance=res["semantic_variance"],
                        risk_score=res["risk_score"],
                        risk_level=res["risk_level"],
                        ground_truth=ground_truth
                    )
                    
                    res["ground_truth"] = ground_truth
                    results.append(res)
                    progress_bar.progress((i + 1) / len(df))
                
                st.success("Batch processing complete!")
                results_df = pd.DataFrame(results)
                
                # Keep only relevant columns for display
                display_cols = ["question", "main_answer", "risk_level", "risk_score", "ground_truth"]
                st.dataframe(results_df[display_cols])
                
                csv = results_df.to_csv(index=False).encode('utf-8')
                st.download_button("Download Results CSV", csv, "batch_results.csv", "text/csv")

elif mode == "Historical View":
    st.header("Historical Evaluations")
    evals = get_all_evaluations()
    if evals:
        df = pd.DataFrame(evals)
        
        # Filters
        risk_filter = st.selectbox("Filter by Risk Level", ["ALL", "LOW", "MEDIUM", "HIGH"])
        if risk_filter != "ALL":
            df = df[df["risk_level"] == risk_filter]
            
        st.dataframe(df[["timestamp", "question", "model_answer", "risk_level", "risk_score", "entropy_score", "consistency_score", "semantic_variance", "ground_truth", "is_correct"]])
    else:
        st.info("No evaluations logged yet.")

elif mode == "Analytics View":
    st.header("Analytics View")
    evals = get_all_evaluations()
    if evals:
        df = pd.DataFrame(evals)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Risk Level Distribution")
            fig1 = px.pie(df, names="risk_level", title="Distribution of Risk Levels")
            st.plotly_chart(fig1)
            
        with col2:
            st.subheader("Uncertainty Scores Over Time")
            fig2 = px.line(df, x="timestamp", y=["entropy_score", "consistency_score", "semantic_variance", "risk_score"], title="Scores over time")
            st.plotly_chart(fig2)
            
        st.subheader("Risk Score Distribution")
        fig3 = px.histogram(df, x="risk_score", nbins=20, title="Histogram of Risk Scores")
        st.plotly_chart(fig3)
        
        if df["is_correct"].notnull().any():
            st.subheader("Confusion Matrix (Risk vs Correctness)")
            valid_df = df.dropna(subset=["is_correct"])
            
            # Map correctness to "Hallucination" or "Correct"
            valid_df["Status"] = valid_df["is_correct"].apply(lambda x: "Correct" if x == 1 else "Hallucination")
            
            fig4 = px.scatter(valid_df, x="risk_score", y="Status", color="risk_level", title="Risk Score vs Actual Correctness")
            st.plotly_chart(fig4)
            
    else:
        st.info("No evaluations logged yet. Generate some data to view analytics.")
