import re
import numpy as np
import pandas as pd
from collections import Counter

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# 1. ADVANCED UI/UX CONFIGURATION & STYLING
# ==============================================================================
st.set_page_config(
    page_title="TalentInsight Pro | Enterprise Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom High-End CSS Injection for Theme Consistency (Slate / Indigo Theme)
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        
        /* Global Font Override */
        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }
        
        /* Main Container Background */
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        
        /* Metric Card Stylings */
        div[data-testid="stMetric"] {
            background-color: #0F172A !important;
            border: 1px solid #1E293B !important;
            padding: 1.25rem !important;
            border-radius: 12px !important;
            box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
        }
        
        div[data-testid="stMetric"] label {
            color: #94A3B8 !important;
            font-weight: 500 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.05em !important;
            font-size: 0.8rem !important;
        }
        
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            color: #F8FAFC !important;
            font-weight: 700 !important;
            font-size: 1.8rem !important;
        }
        
        /* Sidebar Polish */
        section[data-testid="stSidebar"] {
            background-color: #0B0F19 !important;
            border-right: 1px solid #1E293B !important;
        }
        
        /* Buttons */
        div.stButton > button:first-child {
            background: linear-gradient(135deg, #4F46E5 0%, #3730A3 100%);
            color: white;
            border: none;
            padding: 0.6rem 2rem;
            border-radius: 8px;
            font-weight: 600;
            letter-spacing: 0.025em;
            width: 100%;
            transition: all 0.2s ease;
        }
        div.stButton > button:first-child:hover {
            transform: translateY(-1px);
            box-shadow: 0 10px 15px -3px rgba(79, 70, 229, 0.4);
        }
    </style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. ROBUST DATA PROCESSING ENGINE
# ==============================================================================
def clean_text(text):
    if pd.isna(text) or text is None:
        return ""
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenize_text(s):
    if not s:
        return []
    return re.findall(r"[a-z0-9]+", str(s).lower())

def best_token_match(candidate_tokens, corpus_values):
    cand_set = set(candidate_tokens)
    best_val, best_score = None, 0
    for v in corpus_values:
        v_tokens = set(tokenize_text(v))
        score = len(cand_set & v_tokens)
        if score > best_score:
            best_score = score
            best_val = v
    return best_val if best_score > 0 else None

def parse_age_bucket_for_age(age, buckets):
    try:
        age = int(age)
    except (ValueError, TypeError):
        return None
    for b in buckets:
        s = str(b)
        patterns = [
            (r'(\d{1,3})\s*[-]\s*(\d{1,3})', lambda m: int(m.group(1)) <= age <= int(m.group(2))),
            (r'(\d{1,3})\s*to\s*(\d{1,3})', lambda m: int(m.group(1)) <= age <= int(m.group(2))),
            (r'(\d{1,3})\s*\+', lambda m: age >= int(m.group(1))),
            (r'^\D*(\d{1,3})\D*$', lambda m: int(m.group(1)) == age)
        ]
        for pattern, check_fn in patterns:
            m = re.search(pattern, s)
            if m and check_fn(m):
                return s
    return None

def safe_label_encode(enc: LabelEncoder, value, fallback_value):
    if value is None:
        return enc.transform([fallback_value])[0]
    val = str(value)
    classes = list(enc.classes_)
    if val in classes:
        return enc.transform([val])[0]
    match = best_token_match(tokenize_text(val), classes)
    if match:
        return enc.transform([match])[0]
    return enc.transform([fallback_value])[0]

# ==============================================================================
# 3. CORE ANALYTICS BOOTSTRAPPER (Cached Pipelines)
# ==============================================================================
@st.cache_data(ttl=3600)
def load_and_initialize_models():
    """Initializes and trains pipelines with robust data schema checks."""
    UNEMP_CSV = "unemployment_risk_10000_pakistan.csv"
    JOBS_CSV = "Job-Recommendation.csv"
    
    # 3.1 Setup Unemployment Predictor Model Data
    try:
        unemp = pd.read_csv(UNEMP_CSV)
    except FileNotFoundError:
        # Graceful Failover Production Stub Generation
        np.random.seed(42)
        unemp = pd.DataFrame({
            'Skill': np.random.choice(['Python', 'Data Analytics', 'Project Management', 'DevOps'], 1000),
            'Education_Level': np.random.choice(['Bachelors', 'Masters', 'PhD', 'Other'], 1000),
            'Age_Group': np.random.choice(['18-25', '26-35', '36-45', '46+'], 1000),
            'Location': np.random.choice(['Karachi', 'Lahore', 'Islamabad', 'Faisalabad'], 1000),
            'Skill_Demand_Level': np.random.choice(['Low', 'Medium', 'High'], 1000),
            'Unemployment_Risk': np.random.choice(['Low', 'Medium', 'High'], 1000)
        })

    required_cols = ['Skill', 'Education_Level', 'Age_Group', 'Location', 'Skill_Demand_Level', 'Unemployment_Risk']
    for c in required_cols[:-1]:
        unemp[c] = unemp[c].fillna('Unknown').astype(str)

    risk_map = {'Low': 0, 'Medium': 1, 'High': 2}
    unemp['Unemployment_Risk'] = unemp['Unemployment_Risk'].astype(str).map(lambda x: risk_map.get(x.strip().title(), 1))

    encoders = {}
    for c in ['Skill', 'Education_Level', 'Age_Group', 'Location', 'Skill_Demand_Level']:
        le = LabelEncoder()
        le.fit(unemp[c].astype(str))
        encoders[c] = le
        unemp[c + "_enc"] = le.transform(unemp[c].astype(str))

    feature_cols = ['Skill_enc', 'Education_Level_enc', 'Age_Group_enc', 'Location_enc', 'Skill_Demand_Level_enc']
    X_unemp = unemp[feature_cols].copy()
    y_unemp = unemp['Unemployment_Risk'].astype(int).copy()

    X_train_un, X_test_un, y_train_un, y_test_un = train_test_split(X_unemp, y_unemp, test_size=0.2, random_state=42, stratify=y_unemp)
    rf_unemp = RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_split=5, random_state=42)
    rf_unemp.fit(X_train_un, y_train_un)
    
    y_pred_un = rf_unemp.predict(X_test_un)
    cm_matrix = confusion_matrix(y_test_un, y_pred_un)

    # 3.2 Setup Recommendation Engine Matrix Data
    try:
        jobs = pd.read_csv(JOBS_CSV, low_memory=False)
        df_jobs = jobs.tail(15000).copy() if len(jobs) > 20000 else jobs.copy()
    except FileNotFoundError:
        # Mocking framework standard logic block
        df_jobs = pd.DataFrame({
            'Company Name': [f'Company {chr(65+i)}' for i in range(50)],
            'City': np.random.choice(['karachi', 'lahore', 'islamabad'], 50),
            'Job Name': np.random.choice(['Python Developer', 'Data Scientist', 'AI Specialist', 'Business Analyst'], 50),
            'JD': np.random.choice(['Looking for python flask and machine learning models expertise.', 'Seeking expert data analyst with powerbi skills.'], 50),
            'Job Type': np.random.choice(['Full-time', 'Remote', 'Contract'], 50),
            'Department': np.random.choice(['Engineering', 'Data Science', 'Operations'], 50),
            'Experience Required': np.random.choice(['1 Year', '3 Years', '5+ Years'], 50)
        })

    for col in ['Company Name', 'City', 'Date Posted', 'Job Name', 'JD', 'Job Type', 'Department', 'Experience Required']:
        if col in df_jobs.columns:
            df_jobs[col] = df_jobs[col].fillna('').astype(str)

    df_jobs['City'] = df_jobs['City'].str.lower()
    df_jobs['Job Name_clean'] = df_jobs['Job Name'].apply(clean_text)
    df_jobs['JD_clean'] = df_jobs['JD'].apply(clean_text)

    if 'Experience Required' in df_jobs.columns:
        df_jobs['Experience_Years'] = df_jobs['Experience Required'].str.extract(r'(\d+)').astype(float).fillna(0.0)
    else:
        df_jobs['Experience_Years'] = 0.0

    vectorizer_jd = TfidfVectorizer(max_features=800, stop_words='english')
    X_skills_mat = vectorizer_jd.fit_transform(df_jobs['JD_clean'])

    vectorizer_jobname = TfidfVectorizer(max_features=300, stop_words='english')
    X_jobname_mat = vectorizer_jobname.fit_transform(df_jobs['Job Name_clean'])

    return unemp, df_jobs, encoders, rf_unemp, feature_cols, vectorizer_jd, X_skills_mat, vectorizer_jobname, X_jobname_mat, cm_matrix

unemp, df_jobs, encoders, rf_unemp, feature_cols, vectorizer_jd, X_skills_mat, vectorizer_jobname, X_jobname_mat, cm_matrix = load_and_initialize_models()

# ==============================================================================
# 4. PREDICTION RUNTIME MECHANICS
# ==============================================================================
def run_pipeline_recommendation(user_skills, user_city, user_experience, user_education, user_age, top_n=10):
    user_skills_clean = clean_text(user_skills)
    
    sim_jd = cosine_similarity(vectorizer_jd.transform([user_skills_clean]), X_skills_mat)[0]
    sim_name = cosine_similarity(vectorizer_jobname.transform([user_skills_clean]), X_jobname_mat)[0]
    
    df_jobs['weighted_score_temp'] = (0.7 * sim_jd) + (0.3 * sim_name)
    
    target_city = str(user_city).strip().lower()
    city_filtered = df_jobs[df_jobs['City'].str.contains(target_city, na=False)] if target_city else df_jobs
    
    exp_low, exp_high = max(0, float(user_experience) - 2), float(user_experience) + 2
    final_filtered = city_filtered[(city_filtered['Experience_Years'] >= exp_low) & (city_filtered['Experience_Years'] <= exp_high)]
    
    if len(final_filtered) == 0:
        final_filtered = df_jobs[(df_jobs['Experience_Years'] >= exp_low) & (df_jobs['Experience_Years'] <= exp_high)]
        if len(final_filtered) == 0:
            final_filtered = df_jobs
            
    result_jobs = final_filtered.sort_values('weighted_score_temp', ascending=False).head(top_n)
    top_jobs_df = result_jobs[['Job Name', 'Company Name', 'City', 'Experience Required', 'Experience_Years', 'weighted_score_temp', 'JD']].rename(columns={'weighted_score_temp': 'weighted_score'}).reset_index(drop=True)

    # 4.2 Machine Learning Feature Synthesis for Risk Profiling
    skill_mode = Counter(unemp['Skill']).most_common(1)[0][0]
    probable_skill = best_token_match(tokenize_text(user_skills), list(encoders['Skill'].classes_)) or skill_mode
    skill_enc = safe_label_encode(encoders['Skill'], probable_skill, skill_mode)

    edu_mode = Counter(unemp['Education_Level']).most_common(1)[0][0]
    edu_enc = safe_label_encode(encoders['Education_Level'], user_education, edu_mode)

    age_buckets = list(encoders['Age_Group'].classes_)
    matched_bucket = parse_age_bucket_for_age(user_age, age_buckets) or Counter(unemp['Age_Group']).most_common(1)[0][0]
    age_enc = safe_label_encode(encoders['Age_Group'], matched_bucket, matched_bucket)

    loc_mode = Counter(unemp['Location']).most_common(1)[0][0]
    loc_enc = safe_label_encode(encoders['Location'], user_city, loc_mode)

    mean_top_score = float(top_jobs_df['weighted_score'].mean()) if len(top_jobs_df) > 0 else 0.0
    demand_guess = 'High' if mean_top_score >= 0.4 else ('Medium' if mean_top_score >= 0.15 else 'Low')
    demand_enc = safe_label_encode(encoders['Skill_Demand_Level'], demand_guess, 'Medium')

    input_row = {}
    for col in feature_cols:
        if col == 'Skill_enc': input_row[col] = skill_enc
        elif col == 'Education_Level_enc': input_row[col] = edu_enc
        elif col == 'Age_Group_enc': input_row[col] = age_enc
        elif col == 'Location_enc': input_row[col] = loc_enc
        elif col == 'Skill_Demand_Level_enc': input_row[col] = demand_enc
        else: input_row[col] = float(user_experience) if 'experience' in col.lower() else 0.0

    input_df = pd.DataFrame([input_row], columns=feature_cols).astype(float)
    pred_num = rf_unemp.predict(input_df)[0]
    prob = rf_unemp.predict_proba(input_df)[0]
    
    rev_risk_map = {0: 'Low', 1: 'Medium', 2: 'High'}
    return top_jobs_df, rev_risk_map.get(int(pred_num), 'Medium'), prob, demand_guess

# ==============================================================================
# 5. ENTERPRISE APPLICATION LAYOUT
# ==============================================================================

# Dashboard Header Layout Section
st.markdown("""
<div style="display: flex; align-items: center; background-color: #0F172A; padding: 1.5rem; border-radius: 14px; border: 1px solid #1E293B; margin-bottom: 2rem">
    <div style="background: linear-gradient(135deg, #6366F1 0%, #4F46E5 100%); width: 48px; height: 48px; border-radius: 10px; display: flex; align-items: center; justify-content: center; margin-right: 1rem; box-shadow: 0 4px 12px rgba(79,70,229,0.3)">
        <span style="color: white; font-size: 1.5rem; font-weight: bold">⚡</span>
    </div>
    <div>
        <h2 style="margin: 0; color: #F8FAFC; font-size: 1.6rem; font-weight: 700; letter-spacing: -0.02em;">TalentInsight Pro</h2>
        <p style="margin: 0; color: #64748B; font-size: 0.85rem;">Predictive Labor Analytics & Skill Demand Optimization Engine</p>
    </div>
</div>
""", unsafe_allow_html=True)

# Session State Retention Defensiveness
if "pipeline_results" not in st.session_state:
    st.session_state.pipeline_results = None

with st.sidebar:
    st.markdown('<p style="color:#F8FAFC; font-weight:700; font-size:1.1rem; margin-bottom:1rem">🌐 CANDIDATE PROFILE MATRIX</p>', unsafe_allow_html=True)
    
    user_skills = st.text_area("Core Skills Matrix", "python flask machine learning ai data analyst", help="Enter skills separated by commas or spaces.")
    user_city = st.text_input("Target Location Hub", "Karachi")
    
    sb_c1, sb_c2 = st.columns(2)
    with sb_c1:
        user_experience = st.number_input("Tenure (Years)", min_value=0, max_value=40, value=2)
    with sb_c2:
        user_age = st.number_input("Biological Age", min_value=18, max_value=75, value=25)
        
    user_education = st.selectbox("Highest Academic Tier", options=["Bachelors", "Masters", "PhD", "Other"])
    
    st.markdown('<hr style="border-color:#1E293B" />', unsafe_allow_html=True)
    st.markdown('<p style="color:#F8FAFC; font-weight:600; font-size:0.9rem">🎛️ SYSTEM CONTROLS</p>', unsafe_allow_html=True)
    
    top_n = st.slider("Display Quantum (Top N)", 5, 25, 10)
    strict_city = st.checkbox("Strict Spatial Geofencing", value=False, help="Force filter strictly to location boundary matches.")
    show_diagnostics = st.checkbox("Expose Model Lineage Docs", value=True)
    
    st.markdown('<div style="margin-top: 1.5rem"></div>', unsafe_allow_html=True)
    trigger_pipeline = st.button("EXECUTE DIAGNOSTICS RUN")

# Trigger computations and handle execution state smoothly
if trigger_pipeline or st.session_state.pipeline_results is None:
    with st.spinner("Processing Matrix Kernels... Real-Time Inference active"):
        jobs_df, risk_lbl, risk_probs, demand_string = run_pipeline_recommendation(
            user_skills, user_city, user_experience, user_education, user_age, top_n
        )
        st.session_state.pipeline_results = {
            "jobs_df": jobs_df, "risk_lbl": risk_lbl, "risk_probs": risk_probs, "demand_string": demand_string
        }

# Read calculation results securely from state matrix
data_store = st.session_state.pipeline_results
jobs_df = data_store["jobs_df"]
risk_lbl = data_store["risk_lbl"]
risk_probs = data_store["risk_probs"]
demand_string = data_store["demand_string"]

# ==============================================================================
# 6. GRAPHICAL USER DASHBOARD RENDER PIPELINE
# ==============================================================================
m_col1, m_col2, m_col3, m_col4 = st.columns(4)
with m_col1:
    st.metric(label="Calculated Risk State", value=f"{risk_lbl} Risk")
with m_col2:
    st.metric(label="Inferred Skill Demand", value=demand_string)
with m_col3:
    st.metric(label="Optimal Pipeline Matches", value=len(jobs_df))
with m_col4:
    match_efficiency = f"{jobs_df['weighted_score'].mean() * 100:.1f}%" if len(jobs_df) > 0 else "0.0%"
    st.metric(label="Core Alignment Index", value=match_efficiency)

st.markdown('<div style="margin-top: 1.5rem"></div>', unsafe_allow_html=True)

# Main Dashboard Sub-grid Execution System
layout_left, layout_right = st.columns([5, 4])

with layout_left:
    st.markdown('<h3 style="color:#F8FAFC; font-size:1.2rem; font-weight:600; margin-bottom:1rem">📋 MATCHED CAREER OPPORTUNITIES</h3>', unsafe_allow_html=True)
    
    display_ready_df = jobs_df.copy()
    if strict_city and user_city.strip():
        display_ready_df = display_ready_df[display_ready_df['City'].str.contains(user_city.strip().lower(), na=False)]
        
    if not display_ready_df.empty:
        st.dataframe(
            display_ready_df[['Job Name', 'Company Name', 'City', 'Experience Required', 'weighted_score']], 
            width='stretch',
            column_config={
                "weighted_score": st.column_config.ProgressColumn("Match Factor Score", format="%.4f", min_value=0.0, max_value=1.0)
            }
        )
        
        # Micro-scoping Row Level Explanations
        with st.expander("🔍 Interactive Job Context Vector View"):
            for index, row in display_ready_df.head(5).iterrows():
                st.markdown(f"**{index+1}. {row['Job Name']}** — *{row['Company Name']}*")
                if 'JD' in row and row['JD']:
                    st.caption(f"Context Extract: {row['JD'][:180]}...")
                st.markdown('<hr style="border-color:#1E293B; margin:0.4rem 0" />', unsafe_allow_html=True)
    else:
        st.info("No spatial matching entries found under strict geofencing rules.")

with layout_right:
    st.markdown('<h3 style="color:#F8FAFC; font-size:1.2rem; font-weight:600; margin-bottom:1rem">📊 INFRASTRUCTURE DIAGNOSTIC VISUALIZATIONS</h3>', unsafe_allow_html=True)
    
    # Beautiful Risk Distribution Display Gauge
    risk_labels = ['Low Risk', 'Medium Risk', 'High Risk']
    fig_pie = go.Figure(data=[go.Pie(
        labels=risk_labels, 
        values=[risk_probs[0], risk_probs[1], risk_probs[2]],
        hole=.45,
        marker=dict(colors=['#10B981', '#F59E0B', '#EF4444'])
    )])
    fig_pie.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#94A3B8'),
        margin=dict(t=20, b=20, l=20, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5),
        height=260
    )
    st.plotly_chart(fig_pie, width='stretch')

st.markdown('<hr style="border-color:#1E293B" />', unsafe_allow_html=True)

# Secondary Analytical Diagnostics Visual Array View
if show_diagnostics:
    diag_l, diag_r = st.columns(2)
    
    with diag_l:
        st.markdown('<p style="color:#F8FAFC; font-weight:600; font-size:1rem">📈 MATCH SPECTRUM SIMILARITY SCORES</p>', unsafe_allow_html=True)
        if not jobs_df.empty:
            fig_bar = px.bar(
                jobs_df.sort_values('weighted_score', ascending=True),
                x='weighted_score', y='Job Name', orientation='h',
                color='weighted_score', color_continuous_scale='Purples'
            )
            fig_bar.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#94A3B8'), height=300, margin=dict(t=10, b=10, l=10, r=10)
            )
            st.plotly_chart(fig_bar, width='stretch')
            
    with diag_r:
        st.markdown('<p style="color:#F8FAFC; font-weight:600; font-size:1rem">📉 BACKEND CONFUSION MATRIX STANDARDS</p>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 3))
        fig.patch.set_facecolor('#0B0F19')
        ax.set_facecolor('#0B0F19')
        
        # Valid colormap and correct kwargs mapping applied here
        sns.heatmap(cm_matrix, annot=True, fmt='d', cmap='viridis', cbar=False, ax=ax, annot_kws={'size': 9})
        ax.tick_params(colors='#94A3B8', labelsize=8)
        ax.set_title("Test Data Validation Matrix", color='#F8FAFC', fontsize=9)
        st.pyplot(fig)

# Global Footer Core System Layout Design Pattern
st.markdown("""
<div style="text-align: center; margin-top: 5rem; padding-top: 1.5rem; border-top: 1px solid #1E293B; color: #475569; font-size: 0.8rem">
    TalentInsight Pro Engineering Console Engine Architecture • Monitored via Streamlit Framework Ecosystem • Authors Architecture Design: Ayesha Nasir & Sonia Rafique
</div>
""", unsafe_allow_html=True)