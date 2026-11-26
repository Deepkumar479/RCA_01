# Ecommerce Customers — Linear Regression & Streamlit Web App

An end-to-end Machine Learning project that predicts **Yearly Amount Spent** by ecommerce customers using **Multiple Linear Regression**, featuring an interactive web application built with **Streamlit** and **Plotly**.

---

## 📌 Project Overview

This project analyzes customer behavior data from an ecommerce platform to identify the key factors influencing customer spending. It also evaluates whether businesses should focus more on improving their mobile app experience or website engagement.

### Features

- **`Avg. Session Length`**: Average duration of in-store style advice sessions (minutes).
- **`Time on App`**: Average time spent on the mobile application (minutes).
- **`Time on Website`**: Average time spent on the website (minutes).
- **`Length of Membership`**: Number of years the customer has been a member.

### Target Variable

- **`Yearly Amount Spent`**: Total annual amount spent by the customer (USD).

---

## 📂 Dataset

The dataset used in this project is **Ecommerce Customers**, sourced from Kaggle.

- **Dataset Name:** Focusing on Mobile App or Website
- **Source:** Kaggle
- **Dataset Link:** [Ecommerce Customers Dataset – Kaggle](https://www.kaggle.com/datasets/kolawale/focusing-on-mobile-app-or-website)
- **Format:** CSV

The dataset contains customer information, session durations, mobile app usage, website usage, membership duration, and yearly spending.

---

## 🚀 Key Results & Insights

### Model Performance

**Evaluation Settings:**
- Test Size: `0.3`
- Random State: `42`
- Algorithm: Multiple Linear Regression

| Evaluation Metric | Result |
|---|---:|
| R² Score | `0.9809` |
| Mean Absolute Error (MAE) | `$8.43` |
| Root Mean Squared Error (RMSE) | `$10.19` |

The model explains approximately **98.1% of the variance** in yearly customer spending.

### Feature Coefficients

1. **Length of Membership:** +$61.67 per additional year
2. **Time on App:** +$38.60 per additional minute
3. **Avg. Session Length:** +$25.72 per additional minute
4. **Time on Website:** +$0.46 per additional minute

### Key Takeaway

Customer membership duration is the strongest predictor of yearly spending, followed by mobile app engagement.

Time spent on the website has a comparatively small linear relationship with yearly spending in this model.

---

## 📁 Repository Structure

```text
RCA_01/
│
├── Ecommerce Customers.csv   # Dataset
├── Project01.ipynb            # Jupyter Notebook
├── app.py                     # Streamlit Web Application
├── requirements.txt           # Python Dependencies
├── .gitignore                 # Git Ignore Configuration
└── README.md                  # Project Documentation
```

---

## 💻 Interactive Streamlit Web Application

The application provides four interactive sections:

### 1. Predict Spend
- Adjust customer engagement metrics using interactive sliders.
- Predict expected yearly spending.
- Compare predictions against the dataset average.
- View a waterfall breakdown of prediction contributions.

### 2. Model & Coefficients
- View model performance metrics.
- Explore the learned mathematical equation.
- Analyze feature coefficients through interactive charts.

### 3. Evaluation & Residuals
- Actual vs. Predicted scatter plot.
- Ideal prediction reference line (y = x).
- Residual distribution histogram.
- Normal Q-Q probability plot.

### 4. Data & EDA
- Feature vs. target scatter plots.
- OLS regression trends.
- Feature correlation matrix.
- Dataset summary and descriptive statistics.

---

## 🛠️ Local Setup & Execution

### 1. Clone the Repository

```bash
git clone https://github.com/Deepkumar479/RCA_01.git
cd RCA_01
```

### 2. Create and Activate a Virtual Environment

**Windows:**

```bash
python -m venv .venv
.\.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

Open the following URL in your browser:

```text
http://localhost:8501
```

---

## 📊 Running the Jupyter Notebook

1. Open `Project01.ipynb` in VS Code or Jupyter Lab.
2. Select your Python environment/kernel.
3. Ensure the dataset CSV file is available in the project directory.
4. Run all cells sequentially to perform EDA, model training, prediction, and evaluation.

---

## 🧰 Technologies Used

- **Python** – Programming Language
- **Pandas & NumPy** – Data Manipulation
- **Matplotlib & Seaborn** – Data Visualization
- **Scikit-learn** – Machine Learning
- **Streamlit** – Web Application
- **Plotly** – Interactive Visualizations
- **Jupyter Notebook** – Development and Analysis

---

## 👨‍💻 Author

**Deepkumar Sultan**

GitHub: [@Deepkumar479](https://github.com/Deepkumar479)

---

*If you find this project useful, consider giving the repository a ⭐ on GitHub.*
