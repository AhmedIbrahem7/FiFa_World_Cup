import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb

# إعدادات الصفحة الأساسية للتطبيق
st.set_page_config(
    page_title="World Cup Match Winner Predictor",
    page_icon="⚽",
    layout="wide"
)

# دالة الـ Feature Engineering بناءً على الكود الخاص بك
def engineer_features(df):
    df = df.copy()
    
    # FIFA Strength Index
    df["strength_index"] = (
        df["fifa_points"] +
        df["recent_form_score"] * 50 +
        df["avg_player_rating"] * 10
    )
    # Goal efficiency
    df["goal_efficiency"] = df["goals_scored_avg"] / df["goals_conceded_avg"].clip(lower=0.1)

    # Attack potency
    df["attack_potency"] = df["shots_per_game"] * df["shots_on_target_ratio"] * df["goals_scored_avg"]

    # Defensive solidity
    df["defensive_solidity"] = df["clean_sheets_last_10"] / (df["goals_conceded_avg"] + 0.5)

    # Squad quality index
    df["squad_quality"] = (
        df["avg_player_rating"] * 0.4 +
        (df["market_value_million_eur"] / 1200) * 100 * 0.3 +
        (df["experience_avg_caps"] / 65) * 100 * 0.3
    )

    # Form consistency
    df["form_consistency"] = df["win_rate_last_year"] * df["recent_form_score"]

    # Possession dominance
    df["possession_dominance"] = df["possession_avg"] * df["passing_accuracy"] / 100

    # Star power
    df["star_power"] = df["star_players_count"] * df["market_value_million_eur"]

    # Home advantage boost
    df["contextual_advantage"] = (
        df["host_advantage"] * 10 +
        df["climate_similarity_score"] * 5 -
        df["travel_distance_avg"] * 0.5
    )
    return df

# 📊 قاعدة بيانات تصنيف الفيفا للمنتخبات (Rank, Points) لتحديثها تلقائياً
FIFA_DATABASE = {
    "Argentina": {"rank": 1, "points": 1860},
    "France": {"rank": 2, "points": 1845},
    "England": {"rank": 3, "points": 1800},
    "Belgium": {"rank": 4, "points": 1795},
    "Brazil": {"rank": 5, "points": 1785},
    "Netherlands": {"rank": 6, "points": 1745},
    "Portugal": {"rank": 7, "points": 1740},
    "Spain": {"rank": 8, "points": 1730},
    "Italy": {"rank": 9, "points": 1720},
    "Croatia": {"rank": 10, "points": 1715},
    "Germany": {"rank": 16, "points": 1645},
    "Morocco": {"rank": 13, "points": 1660},
    "Uruguay": {"rank": 11, "points": 1665},
    "USA": {"rank": 12, "points": 1661},
    "Mexico": {"rank": 15, "points": 1650},
    "Japan": {"rank": 18, "points": 1620},
    "Senegal": {"rank": 19, "points": 1615},
    "South Korea": {"rank": 22, "points": 1565},
    "Egypt": {"rank": 30, "points": 1515},
    "Nigeria": {"rank": 36, "points": 1500},
    "Tunisia": {"rank": 41, "points": 1490},
    "Algeria": {"rank": 44, "points": 1480},
    "Saudi Arabia": {"rank": 53, "points": 1440},
    "Cameroon": {"rank": 51, "points": 1450},
    "Ivory Coast": {"rank": 38, "points": 1495}
}

TEAMS_LIST = sorted(list(FIFA_DATABASE.keys()))

# واجهة المستخدم الرئيسية
st.title("⚽ World Cup Match Winner Predictor")
st.markdown("Choose your national team to predict their chances")

st.markdown("---")

# 🌍 فلتر اختيار المنتخب والفرقة بأعلى الشاشة
col_filter1, col_filter2 = st.columns([2, 1])
with col_filter1:
    selected_team = st.selectbox("🎯(Select Team):", TEAMS_LIST, index=0)
with col_filter2:
    st.info(f"📋 Current Team: **{selected_team}**")

# جلب بيانات الفيفا تلقائياً بناءً على اختيار المستخدم
team_fifa_rank = FIFA_DATABASE[selected_team]["rank"]
team_fifa_points = FIFA_DATABASE[selected_team]["points"]

with st.sidebar:
    st.subheader("🏅 FIFA Rank")
    # استخدام سطر مخصص لعرض البيانات للقراءة فقط باستخدام معامل disabled=True
    fifa_rank = st.number_input("FIFA Rank", value=team_fifa_rank, disabled=True)
    fifa_points = st.number_input("FIFA Points", value=team_fifa_points, disabled=True)
    
    st.subheader("📈 Last 10 Matches Analysis")
    wins_last_10 = st.slider("Wins (Last 10)", 0, 10, 6)
    losses_last_10 = st.slider("Losses (Last 10)", 0, 10, 2)
    draws_last_10 = st.slider("Draws (Last 10)", 0, 10, 2)
    win_rate_last_year = st.slider("Win Rate Last Year", 0.0, 1.0, 0.60)
    recent_form_score = st.slider("Recent Form Score", 0.0, 1.0, 0.7)
    
    st.subheader("⚽ Goals & Shots")
    goals_scored_avg = st.number_input("Goals Scored Average", min_value=0.0, value=1.8)
    goals_conceded_avg = st.number_input("Goals Conceded Average", min_value=0.0, value=0.8)
    clean_sheets_last_10 = st.slider("Clean Sheets (Last 10)", 0, 10, 4)
    shots_per_game = st.number_input("Shots Per Game", min_value=0.0, value=13.0)
    shots_on_target_ratio = st.slider("Shots on Target Ratio", 0.0, 1.0, 0.45)
    
    st.subheader("👥 Team Squad & Coach")
    avg_player_rating = st.slider("Average Player Rating", 0.0, 10.0, 7.4)
    star_players_count = st.number_input("Star Players Count", min_value=0, value=4)
    market_value = st.number_input("Market Value (Million EUR)", min_value=0.0, value=350.0)
    experience_avg_caps = st.number_input("Average Player Caps (Experience)", min_value=0, value=40)
    coach_experience_years = st.number_input("Coach Experience (Years)", min_value=0, value=6)
    
    st.subheader("🔄 Possession & Passing")
    possession_avg = st.slider("Possession Average (%)", 0.0, 100.0, 55.0)
    passing_accuracy = st.slider("Passing Accuracy (%)", 0.0, 100.0, 83.0)
    
    st.subheader("🌍 Match Conditions & Location")
    host_advantage = st.selectbox("Host Advantage (OwnerId?)", [0, 1], index=1)
    travel_distance_avg = st.number_input("Travel Distance Average", min_value=0.0, value=100.0)
    climate_similarity_score = st.slider("Climate Similarity Score", 0.0, 1.0, 0.8)

# تجهيز قاموس البيانات من المدخلات الأساسية
input_data = {
    'fifa_rank': fifa_rank, 'fifa_points': fifa_points,
    'wins_last_10_matches': wins_last_10, 'losses_last_10_matches': losses_last_10,
    'draws_last_10_matches': draws_last_10, 'win_rate_last_year': win_rate_last_year,
    'goals_scored_avg': goals_scored_avg, 'goals_conceded_avg': goals_conceded_avg,
    'clean_sheets_last_10': clean_sheets_last_10, 'shots_per_game': shots_per_game,
    'shots_on_target_ratio': shots_on_target_ratio, 'avg_player_rating': avg_player_rating,
    'star_players_count': star_players_count, 'market_value_million_eur': market_value,
    'experience_avg_caps': experience_avg_caps, 'coach_experience_years': coach_experience_years,
    'recent_form_score': recent_form_score, 'possession_avg': possession_avg,
    'passing_accuracy': passing_accuracy, 'host_advantage': host_advantage,
    'travel_distance_avg': travel_distance_avg, 'climate_similarity_score': climate_similarity_score
}

# تحويل المدخلات الحالية إلى DataFrame وتطبيق الـ Feature Engineering
input_df = pd.DataFrame([input_data])
processed_df = engineer_features(input_df)

# عرض البيانات بعد معالجتها وحساب المؤشرات الجديدة للمستخدم
st.write(f"### 📊Prediction Results for (**{selected_team}**)")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Strength Index", f"{processed_df['strength_index'].iloc[0]:.2f}")
    st.metric("Goal Efficiency", f"{processed_df['goal_efficiency'].iloc[0]:.2f}")
    st.metric("Attack Potency", f"{processed_df['attack_potency'].iloc[0]:.2f}")
with col2:
    st.metric("Defensive Solidity", f"{processed_df['defensive_solidity'].iloc[0]:.2f}")
    st.metric("Squad Quality Index", f"{processed_df['squad_quality'].iloc[0]:.2f}")
    st.metric("Form Consistency", f"{processed_df['form_consistency'].iloc[0]:.2f}")
with col3:
    st.metric("Possession Dominance", f"{processed_df['possession_dominance'].iloc[0]:.2f}")
    st.metric("Star Power", f"{processed_df['star_power'].iloc[0]:.2f}")
    st.metric("Contextual Advantage", f"{processed_df['contextual_advantage'].iloc[0]:.2f}")


# تهيئة وتدريب الموديل بناءً على المعاملات الخاصة بك
@st.cache_resource
def load_trained_model():
    model = xgb.XGBClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
        reg_lambda=1.0, min_child_weight=3, eval_metric='logloss',
        random_state=42
    )
    
    try:
        # قراءة ملف الـ CSV الأساسي إذا كان موجوداً
        train_data = pd.read_csv('train.csv')
        X_train = train_data[list(input_data.keys())].copy()
        y_train = train_data['winner'].copy()
        X_train_eng = engineer_features(X_train)
        model.fit(X_train_eng, y_train)
    except:
        # الحل الذكي الاحتياطي في حال غياب ملف الـ CSV
        mock_data = []
        mock_targets = []
        np.random.seed(42)
        
        for _ in range(150):
            row = {k: v * np.random.uniform(0.7, 1.3) for k, v in input_data.items()}
            row['win_rate_last_year'] = np.clip(row['win_rate_last_year'], 0.0, 1.0)
            row['recent_form_score'] = np.clip(row['recent_form_score'], 0.0, 1.0)
            row['shots_on_target_ratio'] = np.clip(row['shots_on_target_ratio'], 0.0, 1.0)
            row['possession_avg'] = np.clip(row['possession_avg'], 10.0, 90.0)
            row['passing_accuracy'] = np.clip(row['passing_accuracy'], 30.0, 95.0)
            row['host_advantage'] = np.random.choice([0, 1])
            
            score = row['fifa_points'] + row['recent_form_score'] * 50 + row['avg_player_rating'] * 10
            target = 1 if (score > 1400 and row['goals_scored_avg'] > row['goals_conceded_avg']) else 0
            
            mock_data.append(row)
            mock_targets.append(target)
            
        X_dummy = pd.DataFrame(mock_data)
        X_dummy_eng = engineer_features(X_dummy)
        model.fit(X_dummy_eng, np.array(mock_targets))
        
    return model

model = load_trained_model()

st.markdown("---")
st.subheader("🔮(Match Prediction Results)")

# زر التنبؤ
if st.button("🚀 Calculate Winning Probability", type="primary"):
    prediction_proba = model.predict_proba(processed_df)[0]
    prediction = model.predict(processed_df)[0]
    
    col_res1, col_res2 = st.columns(2)
    
    with col_res1:
        st.write("### expected Result:")
        if prediction == 1:
            st.success(f"🏆 expected Team: win {selected_team} (Winner)**")
        else:
            st.error(f"❌ expected Result: **Loss for {selected_team} or Draw (Not Winner)**")
            
    with col_res2:
        st.write("### Statistical Probabilities:")
        st.info(f"📈 Win: **{prediction_proba[1]*100:.2f}%**")
        st.warning(f"📉 Lose: **{prediction_proba[0]*100:.2f}%**")
        st.progress(float(prediction_proba[1]))