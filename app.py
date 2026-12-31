import streamlit as st
import pandas as pd
import joblib
from soil_health import diagnose_soil
from db import save_prediction, get_history, clear_history
from analytics import load_clean_crop_data, load_clean_yield_data, get_overview_metrics, get_state_yield_summary
from train_crop import train_crop_model
from train_fertilizer import train_fertilizer_model
from train_yield import train_yield_model

# Maps Crop Recommendation labels to matching names in Fertilizer & Yield datasets
CROP_TO_FERTILIZER = {
    "Rice": "Paddy",
    "Chickpea": "Pulses",
    "Blackgram": "Pulses",
    "Kidneybeans": "Pulses",
    "Lentil": "Pulses",
    "Mothbeans": "Pulses",
    "Mungbean": "Pulses",
    "Pigeonpeas": "Pulses",
}

CROP_TO_YIELD = {
    "Cotton": "Cotton(Lint)",
    "Chickpea": "Gram",
    "Blackgram": "Urad",
    "Mungbean": "Moong(Green Gram)",
    "Lentil": "Masoor",
    "Pigeonpeas": "Arhar/Tur",
    "Kidneybeans": "Other Kharif Pulses",
    "Mothbeans": "Moth",
}

# 1. Page Configuration
st.set_page_config(page_title="Smart Crop, Soil & Fertilizer Advisor", page_icon="🌾", layout="wide")

st.title("🌾 Smart Crop, Soil & Fertilizer Yield Advisor")
st.write("An AI-powered decision support system for precision agriculture.")
st.write("---")

# 2. Load Models and Encoders (auto-retrain if sklearn version differs on cloud)
@st.cache_resource
def load_all_models():
    try:
        crop_m = joblib.load("models/crop_model.pkl")
    except Exception:
        crop_m = train_crop_model()

    try:
        fert_m = joblib.load("models/fertilizer_model.pkl")
        fert_enc = joblib.load("models/fertilizer_encoders.pkl")
    except Exception:
        fert_m, fert_enc = train_fertilizer_model()

    try:
        yield_m = joblib.load("models/yield_model.pkl")
        yield_enc = joblib.load("models/yield_encoders.pkl")
    except Exception:
        yield_m, yield_enc = train_yield_model()

    return crop_m, fert_m, fert_enc, yield_m, yield_enc

crop_model, fert_model, fert_encoders, yield_model, yield_encoders = load_all_models()
tab1, tab2, tab3 = st.tabs([
    "🌟 Smart Advisor",
    "📊 Analytics & Power BI",
    "🗄️ Consultation History"
])
with tab1:
    # 3. Input Form
    st.subheader("📋 Enter Field & Soil Measurements")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**🧪 Soil Nutrients**")
        n = st.number_input("Nitrogen (N) kg/ha", min_value=0.0, max_value=200.0, value=90.0)
        p = st.number_input("Phosphorus (P) kg/ha", min_value=0.0, max_value=200.0, value=42.0)
        k = st.number_input("Potassium (K) kg/ha", min_value=0.0, max_value=250.0, value=43.0)
        ph = st.number_input("Soil pH", min_value=3.0, max_value=10.0, value=6.5, step=0.1)

    with col2:
        st.markdown("**🌦️ Weather & Soil Type**")
        temp = st.number_input("Temperature (°C)", min_value=5.0, max_value=55.0, value=25.0)
        humidity = st.number_input("Humidity (%)", min_value=10.0, max_value=100.0, value=80.0)
        moisture = st.number_input("Soil Moisture (%)", min_value=5.0, max_value=100.0, value=40.0)
        soil_type = st.selectbox("Soil Type", fert_encoders['soil_encoder'].classes_)

    with col3:
        st.markdown("**📍 Location & Field Size**")
        rainfall = st.number_input("Rainfall (mm)", min_value=10.0, max_value=4000.0, value=1100.0)
        state = st.selectbox("State", yield_encoders['states'])
        season = st.selectbox("Season", yield_encoders['seasons'])
        area = st.number_input("Field Area (Hectares)", min_value=0.1, max_value=1000.0, value=2.0)

    st.write("---")

    # 4. Prediction Button & Result Display
    if st.button("🚀 Get Smart Farming Advice", type="primary", use_container_width=True):
        # A. Predict Crop & Top-3 Probabilities
        crop_input = pd.DataFrame([{
            'N': n, 'P': p, 'K': k,
            'temperature': temp, 'humidity': humidity,
            'ph': ph, 'rainfall': rainfall
        }])
        probs = crop_model.predict_proba(crop_input)[0]
        crop_probs = sorted(
            zip(crop_model.classes_, probs * 100),
            key=lambda item: item[1],
            reverse=True
        )
        top_3_crops = [(name.title(), round(float(score), 1)) for name, score in crop_probs[:3]]
        recommended_crop, top_confidence = top_3_crops[0]

        # B. Predict Fertilizer
        soil_code = fert_encoders['soil_encoder'].transform([soil_type])[0]
        fert_crop_classes = fert_encoders['crop_encoder'].classes_
        mapped_fert_crop = CROP_TO_FERTILIZER.get(recommended_crop, recommended_crop)
        target_crop = mapped_fert_crop if mapped_fert_crop in fert_crop_classes else fert_crop_classes[0]
        crop_code = fert_encoders['crop_encoder'].transform([target_crop])[0]
        
        fert_input = pd.DataFrame([{
            'Temparature': temp, 'Humidity': humidity, 'Moisture': moisture,
            'Soil_Code': soil_code, 'Crop_Code': crop_code,
            'Nitrogen': n, 'Potassium': k, 'Phosphorous': p
        }])
        fert_code_pred = fert_model.predict(fert_input)[0]
        recommended_fertilizer = fert_encoders['fertilizer_encoder'].inverse_transform([fert_code_pred])[0]

        # C. Predict Yield
        yield_crop_classes = yield_encoders['crops']
        mapped_yield_crop = CROP_TO_YIELD.get(recommended_crop, recommended_crop)
        y_crop = mapped_yield_crop if mapped_yield_crop in yield_crop_classes else yield_crop_classes[0]
        
        y_crop_code = yield_encoders['crop_encoder'].transform([y_crop])[0]
        y_season_code = yield_encoders['season_encoder'].transform([season])[0]
        y_state_code = yield_encoders['state_encoder'].transform([state])[0]
        
        fert_qty = area * 120.0
        pest_qty = area * 0.45
        
        yield_input = pd.DataFrame([{
            'Crop_Code': y_crop_code,
            'Season_Code': y_season_code,
            'State_Code': y_state_code,
            'Area': area,
            'Annual_Rainfall': rainfall,
            'Fertilizer': fert_qty,
            'Pesticide': pest_qty
        }])
        predicted_yield = round(float(yield_model.predict(yield_input)[0]), 2)
        total_harvest = round(predicted_yield * area, 2) 
        save_prediction(
            n, p, k, ph,
            temp, humidity, moisture, rainfall,
            soil_type, state, season, area,
            recommended_crop, recommended_fertilizer, predicted_yield
        )
        st.toast("Saved to consultation history!", icon="🗄️")
        # D. Display Results
        st.subheader("🎯 Recommendations for Your Field:")
        
        r1, r2, r3 = st.columns(3)
        
        with r1:
            st.success("### 🌾 Best Crop to Grow")
            st.write(f"## **{recommended_crop}**")
            st.caption(f"Model Confidence: **{top_confidence}%**")
            
        with r2:
            st.info("### 🧪 Best Fertilizer")
            st.write(f"## **{recommended_fertilizer}**")
            st.caption(f"Optimized for {soil_type} soil.")
            
        with r3:
            st.warning("### 📈 Expected Harvest Yield")
            st.write(f"## **{predicted_yield} T/Ha**")
            st.caption(f"Total: ~**{total_harvest} Tonnes** for {area} Ha.")

        # E. Top-3 Crop Options & Soil Health Diagnosis
        st.write("")
        d_col1, d_col2 = st.columns([1, 1.4])

        with d_col1:
            st.subheader("🌿 Top-3 Crop Options")
            for rank, (crop_name, prob) in enumerate(top_3_crops, start=1):
                st.write(f"**{rank}. {crop_name}** — {prob}% match")
                st.progress(min(max(prob / 100.0, 0.0), 1.0))

        with d_col2:
            st.subheader("🩺 Soil Health Diagnosis")
            health_report = diagnose_soil(n, p, k, ph)
            values_map = {
                "Nitrogen (N)": f"{n} kg/ha",
                "Phosphorus (P)": f"{p} kg/ha",
                "Potassium (K)": f"{k} kg/ha",
                "Soil pH": f"{ph}",
            }
            h_cols = st.columns(2)
            for idx, (nutrient, (status, tip)) in enumerate(health_report.items()):
                with h_cols[idx % 2]:
                    st.metric(nutrient, values_map[nutrient], status)
                    st.caption(tip)
with tab2:
    st.subheader("📊 Agricultural Data Analytics & Power BI Exports")
    crop_df = load_clean_crop_data()
    yield_df = load_clean_yield_data()
    metrics = get_overview_metrics(crop_df, yield_df)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Crop Records", metrics["crop_records"])
    m2.metric("Distinct Crops", metrics["unique_crops"])
    m3.metric("Yield Records", metrics["yield_records"])
    m4.metric("States Covered", metrics["states_covered"])
    st.write("---")
    metric_choice = st.selectbox(
        "Compare Metric Across Crops:",
        ["N", "P", "K", "ph", "rainfall", "temperature", "humidity"]
    )
    crop_chart_data = crop_df.groupby("label")[metric_choice].mean().sort_values(ascending=False)
    st.bar_chart(crop_chart_data)
    st.write("---")
    st.subheader("📁 Download Clean Datasets for Power BI")
    state_summary = get_state_yield_summary(yield_df)
    p1, p2 = st.columns(2)
    with p1:
        st.download_button(
            "⬇️ Download Clean Crop Data (CSV)",
            data=crop_df.to_csv(index=False).encode("utf-8"),
            file_name="clean_crop_data.csv",
            mime="text/csv"
        )
    with p2:
        st.download_button(
            "⬇️ Download State Yield Summary (CSV)",
            data=state_summary.to_csv(index=False).encode("utf-8"),
            file_name="state_crop_yield_summary.csv",
            mime="text/csv"
        )

with tab3:
    st.subheader("🗄️ Past Consultation History")
    history_df = get_history()
    if history_df.empty:
        st.info("No consultations recorded yet. Submit a soil test above to save your first record!")
    else:
        st.dataframe(history_df, use_container_width=True)
        h1, h2 = st.columns(2)
        with h1:
            csv_bytes = history_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download History as CSV",
                data=csv_bytes,
                file_name="consultation_history.csv",
                mime="text/csv"
            )
        with h2:
            if st.button("🗑️ Clear History"):
                clear_history()
                st.rerun()