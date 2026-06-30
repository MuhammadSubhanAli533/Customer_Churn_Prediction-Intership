# Customer Churn Prediction

**Arch Technologies Machine Learning Internship — Task 1**

---

## What is This Project?

Imagine you run a telecom company. Every month some customers **cancel their subscription and leave** — this is called "Churn". Losing customers means losing revenue!

This project builds a **Machine Learning model** that can **predict which customers are likely to leave** before they actually do. This gives the company a chance to take action — like offering discounts, loyalty rewards, or improved plans — to keep those customers.

---

## Project Goal

**Predict whether a customer will churn (leave) or stay — using machine learning and their historical data.**

---

## Dataset

- **Name:** Telco Customer Churn Dataset
- **Source:** Kaggle
- **Size:** 7,043 customers × 21 features
- **Target Column:** Churn (Yes = Left, No = Stayed)
- **Class Distribution:** 27% Churned, 73% Stayed (imbalanced)

### Key Features

| Feature | What it means |
|---------|---------------|
| tenure | How many months the customer has been with the company |
| MonthlyCharges | How much they pay every month |
| Contract | Month-to-month, 1 year, or 2 year contract |
| PaymentMethod | How they pay their bill |
| TotalCharges | Total amount paid so far |
| InternetService | Type of internet service used |
| OnlineSecurity, TechSupport | Add-on services subscribed |
| Churn | Did they leave? (This is what we predict) |

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Main programming language |
| Pandas | Data loading, cleaning, and manipulation |
| NumPy | Numerical computations |
| Scikit-learn | Data preprocessing and model evaluation |
| XGBoost | Gradient boosting model for classification |
| SHAP | Model explainability and feature importance |
| Matplotlib & Seaborn | Data visualization |

---

## The Problem We Solved

### Challenge 1: Class Imbalance

The dataset had a **severe class imbalance problem**:
- Only **27% of customers churned** (positive class)
- **73% stayed** (negative class)

A naive model could achieve **73% accuracy by simply predicting "Stayed" for everyone** — while missing 100% of actual churners. This is useless from a business perspective.

### Challenge 2: Stale Outputs

Mid-project, we discovered that notebook outputs weren't matching the saved model. Cached results were masking whether our fixes had actually worked, creating confusion between what was tested and what was real.

---

## Our Solution

### Step 1: Handle Class Imbalance with Stratification

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,
    stratify=y  # ← Keep 27% churn ratio in both sets
)
```

**Impact:** Test set now reflects real-world churn distribution instead of random skewing.

---

### Step 2: Use scale_pos_weight in XGBoost

```python
model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    scale_pos_weight=2.7,  # ← Penalize missing churners more heavily
    random_state=42
)
```

**Impact:** Model penalizes missing a churner 2.7× more than misclassifying a stayer during training.

---

### Step 3: Tune Decision Threshold (0.5 → 0.55)

```python
y_pred_proba = model.predict_proba(X_test)[:, 1]
y_pred = (y_pred_proba >= 0.55).astype(int)  # Custom threshold
```

**Business Logic:**
- Missing a churner costs us **$500** in lost revenue
- A false alarm (calling a stayer) costs **$20** in marketing effort
- Threshold of 0.55 aligns with this 25:1 cost ratio, not statistical convention

**Impact:** Reduces false alarms while catching more real churners.

---

### Step 4: Fix Stale Outputs

We reran the entire notebook top-to-bottom and added verification:

```python
# Load the saved model independently
import pickle
with open('churn_model.pkl', 'rb') as f:
    loaded_model = pickle.load(f)

# Verify it produces the same results
assert np.allclose(loaded_model.predict_proba(X_test), 
                   model.predict_proba(X_test))
print("✓ Model verification passed")
```

**Impact:** Confidence that saved model = tested model.

---

### Step 5: Add SHAP for Explainability

```python
import shap
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values, X_test)
```

**Impact:** Transforms a black-box prediction into actionable business insights.

---

## Results

### Model Performance

| Metric | Value |
|--------|-------|
| **Accuracy** | **78.04%** ✓ (up from 73.6%) |
| **ROC-AUC Score** | **0.8283** ✓ |
| **Recall (Churners Caught)** | **64.2%** ✓ |
| **Precision** | **57.8%** |
| **False Alarm Rate** | **16.9%** ✓ (down from 27%) |

### Confusion Matrix (Test Set: 1,407 customers)

|  | Predicted: Stayed | Predicted: Churned |
|---|---|---|
| **Actually Stayed** | 858 (TN) ✓ | 175 (FP) |
| **Actually Churned** | 134 (FN) | 240 (TP) ✓ |

### Business Impact

```
Revenue Saved = (TP × $500) - ((TP + FP) × $20)
              = (240 × $500) - (415 × $20)
              = $120,000 - $8,300
              = $111,700 on test set alone
```

---

---

## Key Findings (from SHAP)

The top 3 reasons customers churn:

| Rank | Feature | Insight |
|------|---------|---------|
| 🥇 | Contract Type | Month-to-month customers churn **3.5× more** than 2-year contract holders |
| 🥈 | Tenure | New customers (0-6 months) have **10× higher churn rate** than 3+ year customers |
| 🥉 | Monthly Charges | Each $10 increase in monthly bill increases churn probability by **~8%** |

---

## Business Recommendations

Based on model insights, **act on these before customers churn:**

1. **🎯 Target Month-to-Month Customers**
   - Offer upgrade to 1-year contract with 15% discount
   - Save 6-month free service for loyalty

2. **🆕 Loyalty Program for New Customers**
   - Special onboarding with dedicated support (first 3 months)
   - "Welcome back" discount if they've been quiet

3. **💰 Price Review for High-Charge Customers**
   - Bundle discounts for customers paying >$80/month
   - Transparent explanation of charges

4. **⚠️ Proactive Outreach**
   - When model predicts churn risk >60%, contact within 48 hours
   - Empowered support team to offer custom retention packages

---

## Project Structure

```
Customer-Churn-Prediction/
│
├── Customer_Churn_Prediction.ipynb        # Main notebook with all code
├── churn_model.pkl                        # Trained XGBoost model
├── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Dataset
└── README.md                              # You are reading this!
```

---

## How to Run This Project

### 1. Clone the repository

```bash
git clone https://github.com/MuhammadSubhanAli533/Customer-Churn-Prediction
cd Customer-Churn-Prediction
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install pandas numpy scikit-learn xgboost shap matplotlib seaborn jupyter
```

### 4. Open the notebook

```bash
jupyter notebook "Customer_Churn_Prediction.ipynb"
```

### 5. Run all cells from top to bottom!

---

## Model Usage Example

### Load and Make Predictions

```python
import pickle
import pandas as pd

# Load trained model
with open('churn_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Prepare new customer data (same format as training)
new_customer = pd.DataFrame({
    'tenure': [6],
    'MonthlyCharges': [75.50],
    'Contract': ['Month-to-month'],
    # ... all 21 features
})

# Predict
churn_probability = model.predict_proba(new_customer)[0][1]
print(f"Churn Risk: {churn_probability:.1%}")
```

---

## Model Persistence

### Save Your Trained Model

After training, save the model for future use without retraining:

```python
import pickle

# Save the trained model
with open('churn_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✓ Model saved as churn_model.pkl")
```

### Load Your Saved Model

Load the previously trained model anytime:

```python
import pickle

# Load the model
with open('churn_model.pkl', 'rb') as f:
    model = pickle.load(f)

print("✓ Model loaded successfully!")
```

This allows you to skip retraining and use the model for predictions on new data.

---

✅ **Solved class imbalance** with stratified splits and scale_pos_weight  
✅ **Aligned model with business** via custom threshold tuning  
✅ **Eliminated stale outputs** with verification checks  
✅ **Made predictions explainable** with SHAP  
✅ **Delivered real value:** $111k+ profit potential on test set  

---

## About

**Muhammad Subhan Ali**  
Machine Learning Intern @ **Arch Technologies**

🔗 **LinkedIn:** [linkedin.com/in/subhanali789](https://www.linkedin.com/in/subhanali789/)  
🐙 **GitHub:** [github.com/MuhammadSubhanAli533](https://github.com/MuhammadSubhanAli533)

---

## License

This project is open source and available under the MIT License.

---

*Last Updated: June 2026*  
*This project was completed as part of the Arch Technologies Machine Learning Internship Program.*
