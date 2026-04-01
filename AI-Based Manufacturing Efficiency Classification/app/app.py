import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import warnings

warnings.filterwarnings("ignore")

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Manufacturing AI", layout="wide")
st.title("🏭 AI-Based Manufacturing Efficiency Dashboard")

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                        "data", "Thales_Group_Manufacturing.csv")
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df

df = load_data()

# =========================
# PREPROCESSING
# =========================
@st.cache_data
def preprocess(df):

    df = df.copy()

    # Datetime
    df['Datetime'] = pd.to_datetime(
        df['Date'].astype(str) + ' ' + df['Timestamp'].astype(str),
        errors='coerce'
    )

    df = df.dropna(subset=['Datetime'])
    df = df.sort_values(by=['Machine_ID', 'Datetime'])

    # Drop
    df = df.drop(columns=['Date', 'Timestamp', 'Datetime'])

    # FIXED (no warning)
    df = df.ffill()

    # Feature Engineering
    df['Energy_Efficiency'] = df['Production_Speed_units_per_hr'] / (df['Power_Consumption_kW'] + 1)
    df['Error_Ratio'] = df['Error_Rate_%'] / (df['Production_Speed_units_per_hr'] + 1)
    df['Network_Health'] = 100 - (df['Packet_Loss_%'] + df['Network_Latency_ms']/5)

    # Target Encoding
    le = LabelEncoder()
    df['Efficiency_Status'] = le.fit_transform(df['Efficiency_Status'])

    # Features
    X = df.drop('Efficiency_Status', axis=1)
    y = df['Efficiency_Status']

    # One-hot encoding
    X = pd.get_dummies(X, columns=['Operation_Mode'], drop_first=True)

    # KEEP FEATURE NAMES (IMPORTANT FIX)
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    return df, X, X_scaled, y, scaler, le

df, X, X_scaled, y, scaler, le = preprocess(df)

# =========================
# MODEL TRAINING
# =========================
@st.cache_resource
def train_model(X_scaled, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    return model

model = train_model(X_scaled, y)

# =========================
# SIDEBAR INPUT
# =========================
st.sidebar.header("🔧 Input Parameters")

temp = st.sidebar.slider("Temperature (°C)", 0, 100, 50)
vibration = st.sidebar.slider("Vibration (Hz)", 0, 100, 30)
power = st.sidebar.slider("Power (kW)", 0, 500, 200)
latency = st.sidebar.slider("Latency (ms)", 0, 200, 50)
packet = st.sidebar.slider("Packet Loss (%)", 0, 100, 10)
defect = st.sidebar.slider("Defect Rate (%)", 0, 100, 5)
error = st.sidebar.slider("Error Rate (%)", 0, 100, 5)
speed = st.sidebar.slider("Production Speed", 0, 500, 200)

# Feature Engineering
energy = speed / (power + 1)
error_ratio = error / (speed + 1)
network = 100 - (packet + latency/5)

# =========================
# CREATE INPUT DATAFRAME (FIXED)
# =========================
input_df = pd.DataFrame(columns=X.columns)
input_df.loc[0] = 0

def set_val(name, val):
    if name in input_df.columns:
        input_df.at[0, name] = val

set_val('Temperature_C', temp)
set_val('Vibration_Hz', vibration)
set_val('Power_Consumption_kW', power)
set_val('Network_Latency_ms', latency)
set_val('Packet_Loss_%', packet)
set_val('Quality_Control_Defect_Rate_%', defect)
set_val('Error_Rate_%', error)
set_val('Production_Speed_units_per_hr', speed)
set_val('Energy_Efficiency', energy)
set_val('Error_Ratio', error_ratio)
set_val('Network_Health', network)

# Scale (NO WARNING NOW)
input_scaled = scaler.transform(input_df)

# =========================
# PREDICTION
# =========================
st.subheader("🔮 Prediction")

if st.button("Predict"):
    pred = model.predict(input_scaled)
    prob = model.predict_proba(input_scaled)

    result = le.inverse_transform(pred)[0]
    confidence = np.max(prob)

    st.success(f"Efficiency: {result}")
    st.info(f"Confidence: {confidence:.2f}")

# =========================
# VISUALIZATION
# =========================
st.subheader("📊 Visualizations")

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots()
    df['Efficiency_Status'].value_counts().plot(kind='bar', ax=ax)
    ax.set_title("Efficiency Distribution")
    st.pyplot(fig)

with col2:
    fig, ax = plt.subplots()
    df.groupby('Machine_ID')['Production_Speed_units_per_hr'].mean().plot(kind='bar', ax=ax)
    ax.set_title("Machine Performance")
    st.pyplot(fig)

# =========================
# FEATURE IMPORTANCE
# =========================
st.subheader("🔥 Feature Importance")

feat_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values(by='Importance', ascending=False)

fig, ax = plt.subplots(figsize=(8,5))
ax.barh(feat_df['Feature'][:10], feat_df['Importance'][:10])
ax.invert_yaxis()
st.pyplot(fig)

# =========================
# MACHINE ANALYSIS
# =========================
st.subheader("🏭 Machine Analysis")

machine = st.selectbox("Select Machine", df['Machine_ID'].unique())
filtered = df[df['Machine_ID'] == machine]

fig, ax = plt.subplots()
filtered['Production_Speed_units_per_hr'].plot(ax=ax)
ax.set_title("Production Trend")
st.pyplot(fig)

# =========================
# FOOTER
# =========================
st.markdown("---")
st.write("✅ Fully Fixed & Professional Manufacturing AI Dashboard")