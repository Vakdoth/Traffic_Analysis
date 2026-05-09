import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# --- SET PAGE CONFIG ---
st.set_page_config(page_title="RTA Accident Analysis", layout="wide")

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    h1 { color: #1e3d59; }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD AND PREPROCESS DATA ---
@st.cache_data
def load_and_clean_data(uploaded_file):
    # Directly read the uploaded file object from Streamlit
    df = pd.read_csv(uploaded_file)
    
    # Handle Missing Values
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        df[col] = df[col].fillna('Unknown')
    
    df['Number_of_vehicles_involved'] = df['Number_of_vehicles_involved'].fillna(df['Number_of_vehicles_involved'].median())
    df['Number_of_casualties'] = df['Number_of_casualties'].fillna(df['Number_of_casualties'].median())
    
    # Convert Time and Extract Hour
    df['Time'] = pd.to_datetime(df['Time'], format='%H:%M:%S', errors='coerce')
    df['Hour'] = df['Time'].dt.hour.fillna(df['Time'].dt.hour.median())
    
    # Standardize Data
    df['Type_of_vehicle'] = df['Type_of_vehicle'].replace({
        'Lorry (41?100Q)': 'Lorry (41-100Q)',
        'Lorry (11?40Q)': 'Lorry (11-40Q)',
        'Public (13?45 seats)': 'Public (13-45 seats)'
    })
    
    # Clean strings
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].str.strip().str.title()
        
    return df

# --- TRAINING LOGIC ---
@st.cache_resource
def train_model(df):
    le_dict = {}
    ml_df = df.copy()
    
    # Drop non-feature columns
    X = ml_df.drop(['Accident_severity', 'Time'], axis=1)
    y = ml_df['Accident_severity']
    
    for col in X.columns:
        if X[col].dtype == 'object' or X[col].dtype.name == 'category':
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            le_dict[col] = le
            
    le_y = LabelEncoder()
    y_encoded = le_y.fit_transform(y.astype(str))
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    acc = accuracy_score(y_test, model.predict(X_test))
    return model, le_dict, le_y, acc, X.columns

# --- APP UI ---
def main():
    st.title("🚗 Road Traffic Accident (RTA) Analysis Dashboard")
    
    # Sidebar for data upload
    with st.sidebar:
        st.header("Settings")
        uploaded_file = st.file_uploader("Upload RTA Dataset.csv", type="csv")
        
    if uploaded_file is not None:
        # Load and Clean
        df = load_and_clean_data(uploaded_file)
        
        # Train Model
        with st.spinner('Building Intelligence...'):
            model, encoders, target_encoder, accuracy, feature_cols = train_model(df)
        
        # Dashboard Tabs
        tab1, tab2, tab3 = st.tabs(["📊 Visual Analytics", "🔮 Severity Predictor", "📑 Raw Data"])
        
        with tab1:
            st.subheader("Accident Insights")
            c1, c2 = st.columns(2)
            with c1:
                fig, ax = plt.subplots()
                sns.countplot(data=df, x='Accident_severity', palette='viridis', ax=ax)
                st.pyplot(fig)
            with c2:
                fig, ax = plt.subplots()
                sns.histplot(df['Hour'], bins=24, kde=True, color='orange', ax=ax)
                st.pyplot(fig)

        with tab2:
            st.subheader("Predict Accident Severity")
            st.write(f"Model Confidence: {accuracy:.2%}")
            
            with st.form("prediction_form"):
                cols = st.columns(3)
                user_inputs = {}
                important_features = ['Day_of_week', 'Age_band_of_driver', 'Sex_of_driver', 
                                     'Type_of_vehicle', 'Light_conditions', 'Weather_conditions']
                
                for i, feat in enumerate(important_features):
                    with cols[i % 3]:
                        user_inputs[feat] = st.selectbox(feat.replace('_', ' '), df[feat].unique())
                
                if st.form_submit_button("Run Prediction"):
                    input_row = []
                    for col in feature_cols:
                        if col in user_inputs:
                            val = user_inputs[col]
                            encoded_val = encoders[col].transform([str(val)])[0]
                            input_row.append(encoded_val)
                        else:
                            input_row.append(0) 
                    
                    prediction = model.predict([input_row])
                    result = target_encoder.inverse_transform(prediction)[0]
                    st.success(f"Estimated Severity: **{result}**")

        with tab3:
            st.dataframe(df)
    else:
        st.info("Please upload the CSV file in the sidebar to start the analysis.")

if __name__ == "__main__":
    main()