# 📊 Customer Churn Prediction & Retention Analysis

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red.svg)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-lightgrey.svg)

## 📌 Project Overview
This project is an end-to-end **Customer Churn Prediction and Retention Analysis** pipeline. Using synthetically generated customer behavioral data, it performs in-depth Exploratory Data Analysis (EDA) and builds a robust Machine Learning model to identify high-risk customer segments. 

The project culminates in a **Streamlit Web Application** that acts as an interactive dashboard for visualizing churn metrics and predicting churn probability for individual customers on the fly, allowing businesses to proactively target at-risk customers for retention initiatives.

## 🚀 Key Features
- **Advanced Data Generation**: Generates a massive dataset of 10,000 synthetic customer records with 40+ carefully engineered features across Demographics, Usage, Engagement, Financial/LTV, and Network Quality domains.
- **Machine Learning**: Implements a Random Forest predictive model trained to identify at-risk customers, achieving a highly accurate **~87% accuracy rate**.
- **Interactive Web App (Streamlit)**: A sleek, interactive dashboard to view EDA metrics and predict individual customer churn probability in real-time.
- **Proactive Retention Strategy**: Automatically segments the top 15% of the customer base with the highest predicted churn probability for targeted retention campaigns.
- **Business Intelligence (SQL)**: Includes complex SQL queries that demonstrate how to aggregate and analyze the dataset from a BI perspective.

## 🛠️ Technologies Used
- **Python**: Core programming language.
- **Streamlit**: Building the interactive frontend web application.
- **Scikit-Learn**: Machine Learning model building, preprocessing (Scalers, LabelEncoders), and evaluation metrics.
- **Pandas & NumPy**: Data manipulation, synthetic data generation, and complex feature engineering.
- **Matplotlib & Seaborn**: Statistical data visualization.
- **Joblib**: Model serialization and persistence for the web app.
- **SQL**: Data querying for analytical insights.

## 📁 Directory Structure
```text
.
├── app.py                            # Streamlit Web Application
├── generate_data.py                  # Script to generate 10k synthetic records (data/customer_data.csv)
├── churn_analysis_and_modeling.py    # Script for EDA, Model Training, and saving models to models/
├── sql_analysis.sql                  # SQL queries for answering business-critical churn questions
├── requirements.txt                  # Python dependencies
├── README.md                         # Project documentation
├── data/                             # Generated CSV data files
├── models/                           # Serialized ML models (Pickle/Joblib)
└── plots/                            # Auto-generated EDA visualizations (PNG)
```

## ⚙️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/Customer-Churn-Prediction.git
   cd Customer-Churn-Prediction
   ```

2. **Install Dependencies**:
   It's recommended to use a virtual environment.
   ```bash
   pip install -r requirements.txt
   ```

## 💻 How to Run the Project

The pipeline is split into three main parts:

### 1. Generate the Data
Create the synthetic customer database (`data/customer_data.csv`).
```bash
python generate_data.py
```

### 2. Train the Model & Run EDA
This script will output model metrics to the console, generate EDA plots in the `plots/` folder, save `retention_targets.csv` in the `data/` folder, and serialize the trained model into the `models/` folder.
```bash
python churn_analysis_and_modeling.py
```

### 3. Launch the Streamlit Web App
Once the models and data are generated, launch the interactive dashboard!
```bash
streamlit run app.py
```
This will automatically open the web app in your default browser at `http://localhost:8501`.

## 📈 Preview
*(You can add a screenshot of your Streamlit dashboard here once you upload to GitHub!)*
```markdown
![Streamlit App Screenshot](link-to-image.png)
```
