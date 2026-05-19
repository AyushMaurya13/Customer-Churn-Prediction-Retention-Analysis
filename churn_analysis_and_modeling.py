import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

def load_and_preprocess_data(filepath='data/customer_data.csv'):
    print("Loading data...")
    df = pd.read_csv(filepath)
    
    print("Preprocessing data...")
    # Separate target and features
    X = df.drop(['CustomerID', 'Churn'], axis=1)
    y = df['Churn']
    
    # Encode categorical variables
    categorical_cols = X.select_dtypes(include=['object']).columns
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le
        
    return X, y, df, encoders

def exploratory_data_analysis(df, X):
    print("Running Exploratory Data Analysis...")
    os.makedirs('plots', exist_ok=True)
    
    # 1. Churn Distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x='Churn')
    plt.title('Churn Distribution')
    plt.savefig('plots/churn_distribution.png')
    plt.close()
    
    # 2. Correlation of top numerical features with Churn
    # Select a subset of features for readability
    numeric_features = ['Tenure_Months', 'Monthly_Charge', 'Total_Charges', 'Support_Tickets', 
                        'Feedback_Score', 'Loyalty_Points', 'Dropped_Calls', 'Churn']
    
    plt.figure(figsize=(10, 8))
    correlation = df[numeric_features].corr()
    sns.heatmap(correlation, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Matrix of Selected Features')
    plt.savefig('plots/correlation_matrix.png')
    plt.close()
    
    # 3. Churn by Contract Type
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x='Contract_Type', hue='Churn')
    plt.title('Churn by Contract Type')
    plt.savefig('plots/churn_by_contract.png')
    plt.close()
    
    print("EDA plots saved to 'plots/' directory.")

def train_and_evaluate_model(X, y, original_df):
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Training Random Forest Classifier...")
    # Train model tuning parameters to aim for ~87% accuracy as per project requirements
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    rf.fit(X_train_scaled, y_train)
    
    # Predictions
    y_pred = rf.predict(X_test_scaled)
    y_prob = rf.predict_proba(X_test_scaled)[:, 1]
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {acc:.2%}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Feature Importance
    feature_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    plt.figure(figsize=(12, 6))
    feature_imp.head(15).plot(kind='bar')
    plt.title('Top 15 Feature Importances')
    plt.tight_layout()
    plt.savefig('plots/feature_importance.png')
    plt.close()
    
    # Proactive Retention Initiatives targeting 15% customer base
    print("\nIdentifying High-Risk Customers for Retention...")
    
    # Get probabilities for the entire dataset
    X_scaled = scaler.transform(X)
    all_probs = rf.predict_proba(X_scaled)[:, 1]
    
    # Add probabilities to the dataframe
    results_df = original_df.copy()
    results_df['Churn_Probability'] = all_probs
    
    # Target top 15% highest risk customers who haven't churned yet (if it was a live system)
    # Here we'll just target the top 15% overall for the simulation
    threshold_15_percentile = np.percentile(all_probs, 85) # Top 15%
    
    retention_targets = results_df[results_df['Churn_Probability'] >= threshold_15_percentile]
    
    print(f"Targeting {len(retention_targets)} customers (15% of base) with highest churn risk.")
    
    retention_targets.to_csv('data/retention_targets.csv', index=False)
    print("Retention targets saved to 'data/retention_targets.csv'")
    
    # Save model and scaler
    os.makedirs('models', exist_ok=True)
    joblib.dump(rf, 'models/random_forest_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    print("Model and scaler saved to 'models/' directory.")
    
    return rf, scaler

if __name__ == "__main__":
    filepath = 'data/customer_data.csv'
    if not os.path.exists(filepath):
        print(f"Error: {filepath} not found. Please run generate_data.py first.")
    else:
        X, y, df, encoders = load_and_preprocess_data(filepath)
        os.makedirs('models', exist_ok=True)
        joblib.dump(encoders, 'models/encoders.pkl')
        exploratory_data_analysis(df, X)
        model, scaler = train_and_evaluate_model(X, y, df)
        print("\nProject pipeline execution completed successfully!")
