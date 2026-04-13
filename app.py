import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Set page configuration
st.set_page_config(page_title="Iris Classification App", layout="centered", page_icon="🌸")

st.title("Iris Species Classification 🌸")
st.write("This app predicts the **Iris flower species** based on its sepal and petal measurements.")

# Caching data loading
@st.cache_data
def load_data():
    df = pd.read_csv("Iris.csv")
    return df

# Caching model training
@st.cache_resource
def train_model(_df):
    df = _df.drop("Id", axis=1)
    X = df.drop("Species", axis=1)
    y = df["Species"]
    
    # Using RandomForestClassifier as per the notebook
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    
    return model, X.columns

# Load data and train model
try:
    df = load_data()
    model, feature_names = train_model(df)
except FileNotFoundError:
    st.error("Error loading dataset: File not found. Please ensure 'Iris.csv' is in the same directory.")
    st.stop()
except Exception as e:
    st.error(f"An unexpected error occurred: {e}")
    st.stop()

# Sidebar for user input features
st.sidebar.header("Input Features")

def user_input_features():
    v_sepal_length = st.sidebar.slider("Sepal Length (cm)", float(df['SepalLengthCm'].min()), float(df['SepalLengthCm'].max()), float(df['SepalLengthCm'].mean()))
    v_sepal_width = st.sidebar.slider("Sepal Width (cm)", float(df['SepalWidthCm'].min()), float(df['SepalWidthCm'].max()), float(df['SepalWidthCm'].mean()))
    v_petal_length = st.sidebar.slider("Petal Length (cm)", float(df['PetalLengthCm'].min()), float(df['PetalLengthCm'].max()), float(df['PetalLengthCm'].mean()))
    v_petal_width = st.sidebar.slider("Petal Width (cm)", float(df['PetalWidthCm'].min()), float(df['PetalWidthCm'].max()), float(df['PetalWidthCm'].mean()))
    
    data = {
        'SepalLengthCm': v_sepal_length,
        'SepalWidthCm': v_sepal_width,
        'PetalLengthCm': v_petal_length,
        'PetalWidthCm': v_petal_width
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

if st.checkbox("Show Raw Dataset"):
    st.subheader("Iris Dataset")
    st.dataframe(df.head(10))

st.subheader("Your Input Parameters")
st.write(input_df)

# Predict the species
prediction = model.predict(input_df)
prediction_proba = model.predict_proba(input_df)

st.subheader("Prediction Result")
st.success(f"The predicted species is: **{prediction[0]}**")

st.subheader("Prediction Probabilities")
proba_df = pd.DataFrame(prediction_proba, columns=model.classes_)
st.write(proba_df)
