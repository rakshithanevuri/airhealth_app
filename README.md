# AirHealth – Air Quality & Health Prediction

AirHealth is a machine learning-powered web application that analyzes air quality and weather parameters to predict potential health impact categories. It provides an interactive dashboard for manual predictions, real-time weather data retrieval, and city-wise comparisons.

## 📸 Application Screenshots

### 1. Home – Application Overview

![AirHealth Home](screenshots/home.png)

### 2. Manual Prediction

![AirHealth Manual Prediction](screenshots/manual_prediction.png)

### 3. City Comparison

![AirHealth City Comparison](screenshots/city_comparison.png)

## 🚀 Features

- **Manual Prediction:** Enter air quality and weather parameters to generate predictions.
- **Real-Time Weather Data:** Retrieve weather information for supported cities using the OpenWeatherMap API.
- **City Comparison:** Compare air quality and predicted health categories across different cities.
- **AQI-Based Insights:** Display air-quality-related information and identify dominant pollutants.
- **Health Recommendations:** Provide recommendations based on application predictions and air-quality analysis.
- **Interactive Dashboard:** Explore inputs, predictions, and comparisons through a Streamlit interface.

## 🧠 Machine Learning Approach

The project uses a Stacking Classifier ensemble model consisting of:

- CatBoost
- XGBoost
- Random Forest
- Logistic Regression (Final Estimator)

### Input Features

The model uses eight input features:

1. PM10
2. PM2.5
3. NO2
4. SO2
5. O3
6. Temperature
7. Humidity
8. Wind Speed

A pre-trained model and scaler are used to generate predictions.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn, CatBoost, XGBoost |
| Visualization | Matplotlib |
| Web Framework | Streamlit |
| API Integration | OpenWeatherMap API |
| Model Persistence | Joblib |
| Version Control | Git, GitHub, Git LFS |

## 📂 Project Structure

```text
airhealth_app/
│
├── app.py
├── ensemble_model.pkl
├── scaler.pkl
├── city_health_comparison.csv
├── shap_explanation_manual.csv
├── requirements.txt
├── runtime.txt
├── verify_model.py
├── README.md
├── .gitignore
├── .gitattributes
│
└── screenshots/
    ├── home.png
    ├── manual_prediction.png
    └── city_comparison.png
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/rakshithanevuri/airhealth_app.git
cd airhealth_app
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure OpenWeatherMap API Key

Create a `.streamlit/secrets.toml` file and add:

```toml
OPENWEATHER_API_KEY = "your_api_key_here"
```

Keep your API key private. Never upload your secrets file to GitHub.

### 5. Run the Application

```bash
streamlit run app.py
```

## 🧪 Model Verification

To verify the saved model, run:

```bash
python verify_model.py
```

## ⚠️ Disclaimer

AirHealth is an educational machine learning project developed for air-quality analysis and prediction experimentation. Its predictions and recommendations are not medical diagnoses or substitutes for professional medical advice. The model's outputs should not be interpreted as clinically validated health-risk assessments.

## 👩‍💻 Author

**Rakshitha Nevuri**

GitHub: [github.com/rakshithanevuri](https://github.com/rakshithanevuri)

