# ⚽ FIFA World Cup Predictor & Analytics Dashboard

An end-to-end Machine Learning and Interactive Web Application designed to predict FIFA World Cup match outcomes and analyze team strengths using advanced feature engineering. Powered by **XGBoost** and **Streamlit**.

🌍 **Live Demo:** [Click Here to View the Dashboard](https://YOUR_STREAMLIT_URL_HERE.streamlit.app) *(Replace with your actual Streamlit link)*

---

## 📌 Project Overview
This project goes beyond simple win/loss predictions by leveraging granular football metrics and historical data to simulate match outcomes. The machine learning engine evaluates team qualities, recent forms, and tactical components, converting statistical insights into actionable business and sports analytics.

### Key Features of the Dashboard:
1. **Tournament Overview:** High-level metrics showing team distributions across confederations, market values, and FIFA point benchmarks.
2. **Head-to-Head Tactical Comparison:** Interactive radar charts comparing any two teams across custom derived features like attack potency, goal efficiency, and defensive solidity.
3. **What-If Match Simulation:** A prediction engine that allows users to tweak variables (e.g., host advantage, travel distance penalty) dynamically using sliders to see how win probabilities change in real-time.

---

## 🛠️ Data & Feature Engineering (The Secret Sauce)
The predictive power of this model comes from highly curated, custom-engineered features derived from raw team and player datasets:

*   **`strength_index` & `squad_quality`:** Engineered indices combining average player ratings and the count of star players to capture the realistic weight of a team.
*   **`attack_potency` & `goal_efficiency`:** Measures how clinical a team is in front of goal based on recent matches.
*   **`defensive_solidity`:** Tracks clean sheets and goals conceded trends.
*   **Form Analytics:** Captures historical consistency over the last 10 matches (`wins_last_10_matches`, etc.).
*   **Contextual Features:** Includes situational factors like `host_advantage` and `travel_distance_avg`.

---

## 🤖 Machine Learning Model
*   **Core Classifier:** `XGBClassifier` optimized for predicting multi-class outcomes (Win, Draw, Loss) or binary match dynamics.
*   **Probability Calibration:** Calibrated using `CalibratedClassifierCV` to ensure the prediction probabilities (e.g., *Sweden has a 68% chance of winning*) are statistically precise and reliable for risk assessment.
*   **Model Performance:** Evaluated thoroughly using AUC-ROC metrics to guarantee stable decision boundaries before deployment.

---

## 📂 Project Structure
```text
├── World_Cup_Prediction/    # Core ML pipeline, notebooks, or scripts
├── Worldcup.ipynb           # Data Exploration, Feature Engineering & Model Training
├── Streamlit.py             # Streamlit Dashboard Web Application Code
├── historical_teams_data.csv# Cleaned historical team stats
├── predictions_data.csv     # Model outputs / inference data
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation