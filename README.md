# Ecommerce Customers — Linear Regression & Streamlit Web App

An end-to-end Machine Learning project predicting **Yearly Amount Spent** by ecommerce customers using **Multiple Linear Regression**, featuring an interactive web application built with **Streamlit** and **Plotly**.

---

## 📌 Project Overview

This project analyzes customer behavior data from an Ecommerce platform to identify key drivers of customer spending and evaluate whether the business should focus more on mobile app experience or website development.

### Features
* **`Avg. Session Length`**: Average duration of in-store style advice sessions (minutes).
* **`Time on App`**: Average time spent on the mobile app (minutes).
* **`Time on Website`**: Average time spent on the website (minutes).
* **`Length of Membership`**: Number of years the customer has been a member.

### Target
* **`Yearly Amount Spent`**: Total annual dollars spent by the customer.

---

## 🚀 Key Results & Insights

* **Model Performance (Test Split = 0.3, Random State = 42)**:
  * **$R^2$ Score**: `0.9809` (explains ~98.1% of spending variance)
  * **Mean Absolute Error (MAE)**: `$8.43`
  * **Root Mean Squared Error (RMSE)**: `$10.19`

* **Feature Coefficients**:
  1. **Length of Membership**: **+$61.67** per additional year
  2. **Time on App**: **+$38.60** per additional minute
  3. **Avg. Session Length**: **+$25.72** per additional minute
  4. **Time on Website**: **+$0.46** per additional minute

> **Key Takeaway**: Customer membership duration is by far the strongest predictor of spend, followed by app engagement. Time spent on the website has negligible linear impact on yearly revenue.

---

## 📁 Repository Structure

```text
├── Ecommerce Customers     # Dataset (CSV format)
├── Project01.ipynb         # Jupyter Notebook with data exploration, modeling & evaluation
├── app.py                  # Interactive Streamlit web application
├── requirements.txt        # Python package dependencies
├── .gitignore              # Files and folders excluded from version control
└── README.md               # Project documentation
```

---

## 💻 Interactive Streamlit Web App

The application provides 4 interactive views:
1. **Predict Spend**: Sliders to simulate custom engagement metrics, calculate expected yearly spending, compare against the dataset average, and view a waterfall breakdown.
2. **Model & Coefficients**: Live performance metrics, learned mathematical equation, and coefficient impact charts.
3. **Evaluation & Residuals**: Interactive Actual vs. Predicted scatter plot (with ideal $y = x$ line), residual distribution histogram, and Normal Q-Q probability plot.
4. **Data & EDA**: Feature-vs-target scatter plots with OLS regression trends, feature correlation matrix, and dataset summary.

---

## 🛠️ Local Setup & Execution

### 1. Clone the repository
```bash
git clone https://github.com/Deepkumar479/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Create and activate a virtual environment
```bash
# Windows
python -m venv .venv
.\.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit web application
```bash
streamlit run app.py
```
Open **http://localhost:8501** in your browser.

---

## 📊 Running the Jupyter Notebook
Open `Project01.ipynb` in VS Code or Jupyter Lab, select your Python kernel, and run all cells sequentially.
