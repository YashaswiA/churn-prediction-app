import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Customer Churn Prediction", layout="centered")

st.title("Customer Churn Prediction App")
st.write("Enter customer details below to predict if they will exit the bank.")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

@st.cache_resource
def load_model():
    if os.path.exists("churn_model.pkl"):
        return joblib.load("churn_model.pkl")
    # Train the model if not exists
    if os.path.exists("Churn_Modelling.csv"):
        st.info("Model not found. Training model now, please wait...")
        df = pd.read_csv("Churn_Modelling.csv")
        X = df.drop(['RowNumber', 'CustomerId', 'Surname', 'Exited'], axis=1)
        y = df['Exited']
        categorical_features = ['Geography', 'Gender']
        numerical_features = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary']
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numerical_features),
                ('cat', OneHotEncoder(drop='first'), categorical_features)
            ])
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
        ])
        pipeline.fit(X, y)
        joblib.dump(pipeline, 'churn_model.pkl')
        return pipeline
    return None

model = load_model()

if model is None:
    st.error("Model file 'churn_model.pkl' not found, and 'Churn_Modelling.csv' is missing to train a new one. Please ensure the CSV is present.")
else:
    # Creating layout for inputs
    col1, col2 = st.columns(2)
    
    with col1:
        credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=650)
        geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.number_input("Age", min_value=18, max_value=100, value=35)
        tenure = st.number_input("Tenure (Years)", min_value=0, max_value=10, value=5)
        
    with col2:
        balance = st.number_input("Account Balance", min_value=0.0, value=50000.0)
        num_products = st.number_input("Number of Products", min_value=1, max_value=4, value=1)
        has_cr_card = st.selectbox("Has Credit Card?", [1, 0])
        is_active = st.selectbox("Is Active Member?", [1, 0])
        est_salary = st.number_input("Estimated Salary", min_value=0.0, value=60000.0)
    
    submit = st.button("Predict")
    
    if submit:
        # Create a dataframe for the input
        input_data = pd.DataFrame({
            'CreditScore': [credit_score],
            'Geography': [geography],
            'Gender': [gender],
            'Age': [age],
            'Tenure': [tenure],
            'Balance': [balance],
            'NumOfProducts': [num_products],
            'HasCrCard': [has_cr_card],
            'IsActiveMember': [is_active],
            'EstimatedSalary': [est_salary]
        })
        
        # Predict
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]
        
        st.subheader("Prediction Result")
        if prediction == 1:
            st.error(f"High risk of Churn! (Probability: {probability:.2f})")
        else:
            st.success(f"Customer will likely Stay. (Probability: {1-probability:.2f})")
