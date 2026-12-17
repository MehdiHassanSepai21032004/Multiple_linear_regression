Product Sales Analysis and Total Price Prediction
A Python-based data analysis and machine learning project that explores a product sales dataset and uses Multiple Linear Regression to predict TotalPrice from order-level numerical features.
Project overview
This project demonstrates a basic end-to-end regression workflow:
1. Load and inspect a CSV sales dataset with Pandas.
2. Explore numerical relationships using Seaborn pair plots.
3. Examine correlations using a heatmap.
4. Select predictor variables and a target variable.
5. Split the data into training and testing sets.
6. Train a Scikit-learn Linear Regression model.
7. Generate predictions and evaluate model performance.
Dataset
The dataset file is Product-Sales-Region.csv.
- Rows: 1,500
- Columns: 19
- Format: CSV
Dataset fields
Column	Description
knime	Date-like field included in the source dataset
Region	Sales region
Product	Product category or name
Quantity	Number of units ordered
UnitPrice	Price per unit
StoreLocation	Store associated with the order
CustomerType	Customer segment
Discount	Discount value recorded for the order
Salesperson	Salesperson associated with the order
TotalPrice	Recorded total order price; prediction target
PaymentMethod	Payment method
Promotion	Promotion code or label
Returned	Return indicator recorded in the dataset
OrderID	Order identifier
CustomerName	Customer name in the source data
ShippingCost	Shipping cost
OrderDate	Order date
DeliveryDate	Delivery date
RegionManager	Manager associated with the region
Data-quality note: The supplied CSV contains 370 missing values in Promotion. The other 18 columns have no missing values in the inspected file. The example regression uses only four numeric predictors, so missing Promotion values do not affect that model.
Privacy: The dataset includes customer names and order identifiers. Before making this repository public, remove or anonymize personal or otherwise sensitive business information unless you have permission to publish it.

Regression objective
The model uses the following independent variables:
- Quantity
- UnitPrice
- Discount
- ShippingCost
The dependent variable (target) is:
- TotalPrice
The multiple linear regression model has the general form:
\[
\widehat{TotalPrice} =
\beta_0 +
\beta_1(Quantity) +
\beta_2(UnitPrice) +
\beta_3(Discount) +
\beta_4(ShippingCost)
\]
The coefficients are estimated from the training data.
Technologies and libraries
- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook (if running the original notebook-style code)
Repository structure
A suggested repository layout:
product-sales-analysis/
├── data/
│   └── Product-Sales-Region.csv
├── notebooks/
│   └── product_sales_analysis.ipynb
├── README.md
└── requirements.txt
Only commit the CSV if you are permitted to share it and it has been appropriately anonymized.
Installation
1. Clone the repository:
   git clone https://github.com/<your-username>/<repository-name>.git
   cd <repository-name>
2. (Optional but recommended) Create and activate a virtual environment:
   python -m venv .venv
   macOS/Linux:
   source .venv/bin/activate
   Windows:
   .venv\Scripts\activate
3. Install dependencies:
   pip install -r requirements.txt
Requirements
Create a requirements.txt file with:
pandas
matplotlib
seaborn
scikit-learn
jupyter
How to run
Place the CSV in the data/ directory, then run the notebook or Python script from the repository root. Use a relative path rather than a computer-specific absolute path:
import pandas as pd

dataset = pd.read_csv("data/Product-Sales-Region.csv")
print(dataset.head())
Example regression workflow
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load data
dataset = pd.read_csv("data/Product-Sales-Region.csv")

# Explore numerical variables
print(dataset.head())
print(dataset.info())
print(dataset.describe())
print(dataset.isnull().sum())

# Pair plot
sns.pairplot(dataset.select_dtypes(include="number"))
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(
    dataset.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# Define predictors and target
X = dataset[
    ["Quantity", "UnitPrice", "Discount", "ShippingCost"]
]
y = dataset["TotalPrice"]

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=0
)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)

print("R²:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", mean_squared_error(y_test, y_pred) ** 0.5)

print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)

# Compare actual and predicted values
comparison = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": y_pred
})
print(comparison.head(10))
Model evaluation
The workflow reports these metrics:
Metric	Meaning
R² (coefficient of determination)	Measures the proportion of target variance explained by the model on the test set
MAE (Mean Absolute Error)	Average absolute prediction error, in the target's units
MSE (Mean Squared Error)	Average squared prediction error
RMSE (Root Mean Squared Error)	Square root of MSE, in the target's units
No model-performance score is stated here because it must be calculated by running the model on the dataset.
Important modelling considerations
- Confirm how TotalPrice is defined in the source system, including whether discounts, shipping, taxes, and other charges are included.
- Check for data leakage and avoid using information that would not be available at the time a prediction is made.
- The recorded TotalPrice may be calculated directly from order fields such as quantity, unit price, and discount. If so, this regression may reproduce an existing pricing calculation rather than discover a general sales relationship.
- Check residuals, outliers, and the assumptions of linear regression before interpreting coefficients.
- The current example uses a random 80/20 split. For time-dependent forecasting, use a chronological split instead.
Possible future improvements
- Add residual plots and actual-versus-predicted visualizations.
- Compare Linear Regression with other regression algorithms.
- Use cross-validation and hyperparameter/model comparisons.
- Investigate regional, product, and customer-segment sales patterns.
- Build a reproducible preprocessing and modelling pipeline.
License
Add a license file (for example, MIT) only after deciding how you want others to use and redistribute this project.
