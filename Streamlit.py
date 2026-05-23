import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ----------------------------------------------------------------
# 1. إعدادات الصفحة وتحميل البيانات والموديل
# ----------------------------------------------------------------
st.set_page_config(page_title="Football Match Predictor", layout="wide", page_icon="⚽")

@st.cache_resource
def load_assets():
    # تحميل الموديل المدرب والـ Scaler أو الـ Pipeline اللي عملته
    model = joblib.load("calibrated_xgb_model.pkl") 
    # تحميل الداتا فريم النهائي اللي فيه الـ features لكل الفرق
    df_teams = pd.read_csv("teams_features_cleaned.csv") 
    return model, df_teams

model, df_teams = load_assets()

# ----------------------------------------------------------------
# 2. القائمة الجانبية للتنقل (Sidebar Navigation)
# ----------------------------------------------------------------
st.sidebar.title("⚽ Football Analytics Hub")
page = st.sidebar.radio("Go to:", ["Overview", "Team Comparison", "Match Predictor & Simulation"])

# ----------------------------------------------------------------
# الصفحة الأولى: Overview
# ----------------------------------------------------------------
if page == "Overview":
    st.title("📊 Tournament Overview")
    st.markdown("---")
    
    # كروت الأرقام الرئيسية (KPIs)
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Teams", len(df_teams))
    col2.metric("Avg FIFA Rating", f"{df_teams['fifa_points'].mean():.1f}")
    col3.metric("Total Market Value (€M)", f"{df_teams['market_value_million_eur'].sum():,.0f}")
    
    st.subheader("🌍 Team Distribution by Confederation")
    # رسم بياني لتوزيع الفرق
    conf_counts = df_teams['confederation'].value_counts().reset_index()
    fig_donut = px.pie(conf_counts, names='confederation', values='count', hole=0.4, color_discrete_sequence=px.colors.sequential.RdBu)
    st.plotly_chart(fig_donut, use_container_width=True)

# ----------------------------------------------------------------
# الصفحة الثانية: Team Comparison
# ----------------------------------------------------------------
elif page == "Team Comparison":
    st.title("⚔️ Team Head-to-Head Comparison")
    st.markdown("---")
    
    # اختيار الفرق للمقارنة
    col1, col2 = st.columns(2)
    with col1:
        team_a = st.selectbox("Select Team A", df_teams['team_name'].unique(), index=0)
    with col2:
        team_b = st.selectbox("Select Team B", df_teams['team_name'].unique(), index=1)
        
    if team_a == team_b:
        st.warning("Please select two different teams for comparison.")
    else:
        # جلب بيانات الفرقتين
        data_a = df_teams[df_teams['team_name'] == team_a].iloc[0]
        data_b = df_teams[df_teams['team_name'] == team_b].iloc[0]
        
        # رسم الـ Radar Chart للـ Derived Features اللي أنت حسبتها
        categories = ['goal_efficiency', 'attack_potency', 'defensive_solidity', 'squad_quality', 'possession_dominance']
        
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(r=[data_a[c] for c in categories], theta=categories, fill='toself', name=team_a))
        fig_radar.add_trace(go.Scatterpolar(r=[data_b[c] for c in categories], theta=categories, fill='toself', name=team_b))
        
        fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), showlegend=True, title=f"{team_a} vs {team_b} Feature Breakdown")
        st.plotly_chart(fig_radar, use_container_width=True)

# ----------------------------------------------------------------
# الصفحة الثالثة: Predictor & Simulation
# ----------------------------------------------------------------
elif page == "Match Predictor & Simulation":
    st.title("🔮 Match Predictor & What-If Simulation")
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        home_team = st.selectbox("Home Team", df_teams['team_name'].unique(), index=0)
    with col2:
        away_team = st.selectbox("Away Team", df_teams['team_name'].unique(), index=1)
        
    st.sidebar.subheader("🎛️ What-If Simulation Sliders")
    # السيناريوهات البديلة (What-If) من الـ Sidebar
    host_adv = st.sidebar.slider("Host Advantage (Home Team)", 0.0, 1.0, 1.0 if home_team == "البلد المضيف" else 0.0)
    travel_dist = st.sidebar.slider("Away Team Travel Distance Penalty", 0.0, 1.0, 0.2)
    
    if st.button("🚀 Predict Match Outcome", type="primary"):
        # 1. بناء الـ Feature Vector للمباراة بناءً على الفرقتين والـ Sliders
        # هنا هتعمل نفس الـ Feature Engineering اللي في كودك بالظبط
        match_features = {}
        
        # مثال لدمج الميزات (تعدل حسب الـ Columns اللي الموديل مستنيها بالظبط)
        data_home = df_teams[df_teams['team_name'] == home_team].iloc[0]
        data_away = df_teams[df_teams['team_name'] == away_team].iloc[0]
        
        # حساب الفروقات أو الـ Features المشتركة للموديل
        match_features['strength_index_diff'] = data_home['strength_index'] - data_away['strength_index']
        match_features['squad_quality_diff'] = data_home['squad_quality'] - data_away['squad_quality']
        match_features['host_advantage'] = host_adv
        match_features['travel_distance_avg'] = travel_dist
        # ... كمل باقي الـ 15 أو 20 Feature اللي الموديل اتدرب عليهم
        
        # تحويلها لـ DataFrame بنفس ترتيب الـ columns للموديل
        input_df = pd.DataFrame([match_features])
        
        # 2. عمل الـ Prediction (الاحتمالات)
        probabilities = model.predict_proba(input_df)[0] # [prob_loss/draw, prob_win]
        win_prob = probabilities[1] * 100
        
        # 3. عرض النتيجة بشكل مبهر (Gauge Chart)
        st.subheader("🏆 Prediction Result")
        
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = win_prob,
            title = {'text': f"Probability of {home_team} Winning (%)"},
            gauge = {
                'axis': {'range': [0, 100]},
                'bar': {'color': "darkgreen"},
                'steps': [
                    {'range': [0, 45], 'color': "lightcoral"},
                    {'range': [45, 55], 'color': "lightyellow"},
                    {'range': [55, 100], 'color': "lightgreen"}]}))
        
        st.plotly_chart(fig_gauge, use_container_width=True)
        
        # مستوى ثقة الموديل بناءً على الـ Probabilities
        if 45 <= win_prob <= 55:
            st.info("⚖️ **Match Insight:** This match is highly competitive and risky. A draw or close numbers are expected.")
        elif win_prob > 55:
            st.success(f"📈 **Match Insight:** {home_team} has a statistical edge based on squad ratings and recent form.")
        else:
            st.error(f"📉 **Match Insight:** {away_team} is favored by the model to dominate this matchup.")