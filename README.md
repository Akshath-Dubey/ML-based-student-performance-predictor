# 🎓 Student Performance Predictor

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Live-brightgreen)

An interactive machine learning dashboard that predicts student academic performance based on behavioral, demographic, and engagement metrics. Built with **Streamlit** and **scikit-learn**, the app compares five classification models and uses a majority-vote ensemble to deliver predictions along with personalized recommendations.

---

## ✨ Key Features

- **Multi-Model Ensemble Prediction:** Evaluates input metrics across five classifiers and determines the final result via majority voting.
- **Automated Training & Comparison:** Trains models dynamically and displays test accuracies in both tabular and interactive bar chart formats.
- **Actionable Insights:** Generates tailored recommendations based on predicted performance levels.
- **Interactive Dashboard:** Clean, user-friendly interface built for quick exploration by educators, parents, and students.

---

## 🤖 Machine Learning Pipeline

**Dataset:** `AI-Data.csv` (University of Jordan `xAPI-Edu-Data` dataset)

1. **Data Preprocessing**
   - Label encoding for categorical features
   - Stratified **70–30** train-test split to preserve class distribution
2. **Model Training**
   - Trains 5 classifiers on student behavioral and academic features:
     - **Decision Tree**
     - **Random Forest**
     - **Perceptron**
     - **Logistic Regression**
     - **Multi-Layer Perceptron (MLP)**
   - Evaluates model accuracy on the held-out test set
3. **Prediction & Recommendations**
   - Users input student metrics through the Streamlit UI
   - Each model produces an individual prediction
   - **Majority vote** determines the final classification, accompanied by a personalized recommendation

---

## 🛠️ Tech Stack

- **Language:** Python
- **Web Framework:** [Streamlit](https://streamlit.io/)
- **Data & ML:** Pandas, scikit-learn
- **Visualization:** Matplotlib, Seaborn, Plotly

---

## 🖥️ Run Locally

```bash
# 1. Clone the repository
git clone [https://github.com/Akshath-Dubey/ML-based-student-performance-predictor.git](https://github.com/Akshath-Dubey/ML-based-student-performance-predictor.git)

# 2. Navigate to the project directory
cd ML-based-student-performance-predictor

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Streamlit app
streamlit run app.py
