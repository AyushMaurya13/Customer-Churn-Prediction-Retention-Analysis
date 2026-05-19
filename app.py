import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv('data/customer_data.csv')
    return df

@st.cache_resource
def load_models():
    model = joblib.load('models/random_forest_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    encoders = joblib.load('models/encoders.pkl')
    return model, scaler, encoders

def main():
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Dashboard", "Predict Churn"])
    
    try:
        df = load_data()
        model, scaler, encoders = load_models()
    except Exception as e:
        st.error(f"Error loading data or models: {e}. Please ensure you've run the training script.")
        return
        
    if page == "Dashboard":
        st.title("Customer Churn Dashboard")
        st.markdown("Overview of the customer base and churn metrics.")
        
        # Key Metrics
        col1, col2, col3, col4 = st.columns(4)
        total_customers = len(df)
        churn_rate = df['Churn'].mean() * 100
        avg_tenure = df['Tenure_Months'].mean()
        avg_clv = df['CLV'].mean()
        
        col1.metric("Total Customers", f"{total_customers:,}")
        col2.metric("Overall Churn Rate", f"{churn_rate:.1f}%")
        col3.metric("Avg Tenure (Months)", f"{avg_tenure:.1f}")
        col4.metric("Avg CLV", f"${avg_clv:.2f}")
        
        st.divider()
        
        col_plot1, col_plot2 = st.columns(2)
        
        with col_plot1:
            st.subheader("Churn Distribution")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.countplot(data=df, x='Churn', ax=ax, palette=['#2ECC71', '#E74C3C'])
            ax.set_xticklabels(['Retained (0)', 'Churned (1)'])
            st.pyplot(fig)
            
        with col_plot2:
            st.subheader("Churn by Contract Type")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.countplot(data=df, x='Contract_Type', hue='Churn', ax=ax, palette=['#2ECC71', '#E74C3C'])
            st.pyplot(fig)
            
        st.subheader("Data Preview")
        st.dataframe(df.head(10))
        
    elif page == "Predict Churn":
        st.title("Churn Prediction Tool")
        st.markdown("Select a customer from the database to predict their churn probability.")
        
        customer_id = st.selectbox("Select Customer ID", df['CustomerID'].tolist())
        
        if customer_id:
            customer_data = df[df['CustomerID'] == customer_id].iloc[0]
            
            st.subheader(f"Customer Details (ID: {customer_id})")
            
            # Display some key details
            c1, c2, c3, c4 = st.columns(4)
            c1.write(f"**Contract:** {customer_data['Contract_Type']}")
            c2.write(f"**Tenure:** {customer_data['Tenure_Months']} months")
            c3.write(f"**Monthly Charge:** ${customer_data['Monthly_Charge']:.2f}")
            c4.write(f"**Support Tickets:** {customer_data['Support_Tickets']}")
            
            # Prediction logic
            if st.button("Predict Churn Risk"):
                # Prepare data for prediction
                input_df = customer_data.to_frame().T.drop(['CustomerID', 'Churn'], axis=1, errors='ignore')
                
                # Apply encoding
                for col, le in encoders.items():
                    if col in input_df.columns:
                        # Handle unseen categories gracefully
                        try:
                            input_df[col] = le.transform(input_df[col].astype(str))
                        except ValueError:
                            # If unseen, default to 0
                            input_df[col] = 0
                            
                # Apply scaling
                input_scaled = scaler.transform(input_df)
                
                # Predict
                prob = model.predict_proba(input_scaled)[0][1]
                pred = model.predict(input_scaled)[0]
                
                st.divider()
                st.subheader("Prediction Results")
                
                res_col1, res_col2 = st.columns(2)
                
                with res_col1:
                    if prob > 0.5:
                        st.error(f"High Risk of Churn!")
                    else:
                        st.success(f"Low Risk of Churn.")
                
                with res_col2:
                    st.metric("Churn Probability", f"{prob * 100:.1f}%")
                
                st.progress(float(prob))
                
                if prob > 0.5:
                    st.warning("Recommendation: Proactive retention strategy advised. Consider reaching out with a discount or personalized offer.")

if __name__ == "__main__":
    main()
