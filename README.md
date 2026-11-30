# Inventory and Sales Forecaster

This project explores an inventory-management dataset and compares machine-learning approaches for forecasting daily product sales and inventory levels. The analysis is implemented in Jupyter notebooks and uses one stock-keeping unit as a working example, while the final notebook applies the workflow to the five highest-selling inventory items.

## Objectives

- Combine purchasing, sales, and beginning/ending inventory records.
- Clean and transform the source data into a daily transaction-level dataset.
- Detect outliers and explore trends and feature relationships.
- Engineer time-series features such as lags, rolling means, day-of-week, and Fourier transforms.
- Compare multi-output XGBoost and LSTM forecasts for:
  - `QuantitySold`
  - `InventoryLevel`

## Dataset

The source data is the [Inventory Analysis Case Study](https://www.kaggle.com/datasets/bhanupratapbiswas/inventory-analysis-case-study) dataset from Kaggle. It contains purchase prices, vendor invoices, purchase transactions, beginning and ending inventory, and sales records.

The notebooks expect the following files in `Datasets/manufacturing company - multivariate/`:

- `2017PurchasePricesDec.csv`
- `InvoicePurchases12312016.csv`
- `PurchasesFINAL12312016.csv`
- `BegInvFINAL12312016.csv`
- `EndInvFINAL12312016.csv`
- `SalesFINAL12312016.csv`

`Datasets/` is excluded by `.gitignore`, so download the source files separately.

## Repository layout

```text
.
├── Notebooks/
│   ├── Data Cleaning and Manipulation.ipynb
│   ├── Visualization.ipynb
│   ├── Outlier Detection.ipynb
│   ├── Feature Selection and Test Training.ipynb
│   └── Final Model Training.ipynb
├── Images/
└── README.md
```

- `Data Cleaning and Manipulation.ipynb` prepares the transaction dataset.
- `Visualization.ipynb` contains exploratory forecasting visualizations.
- `Outlier Detection.ipynb` identifies unusual sales and restocking values.
- `Feature Selection and Test Training.ipynb` evaluates features and models on an individual product.
- `Final Model Training.ipynb` trains XGBoost and LSTM models for multiple top-selling products.

## Reproduce the analysis

### 1. Clone the repository

```bash
git clone <repository-url>
cd inventory-and-sales-forecaster
```

Replace `<repository-url>` with the URL of this repository.

### 2. Download and place the dataset

1. Download the dataset from Kaggle.
2. Create this directory:

```text
Datasets/manufacturing company - multivariate/
```

3. Place the six source CSV files listed above in that directory.

### 3. Create a Python environment

Python 3.10 or a compatible 3.x release is recommended. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install jupyter pandas numpy matplotlib seaborn scipy statsmodels scikit-learn scikeras tensorflow keras xgboost
```

On macOS, TensorFlow support can vary by Python architecture and version. If installation fails, use the TensorFlow version and Python environment supported by your machine.

### 4. Start Jupyter

```bash
jupyter notebook
```

Open and run the notebooks in this order:

1. `Notebooks/Data Cleaning and Manipulation.ipynb`
2. `Notebooks/Visualization.ipynb`
3. `Notebooks/Outlier Detection.ipynb`
4. `Notebooks/Feature Selection and Test Training.ipynb`
5. `Notebooks/Final Model Training.ipynb`

Run each notebook from top to bottom using **Run All**. The first notebook writes `Datasets/jan_to_feb_transactions.csv`, which is read by the later notebooks.

> Notebook paths assume the kernel is started from the `Notebooks/` directory or that Jupyter resolves relative paths correctly. The notebooks use paths beginning with `../Datasets/`.

## Modeling workflow

The final modeling notebook:

1. Selects the five inventory IDs with the most transaction records.
2. Completes missing dates for each inventory ID and prepares a daily series.
3. Creates day-of-week, three-period lag, rolling-average, and Fourier-transform features.
4. Applies `log1p` transformations and reverses them before reporting predictions.
5. Splits the series chronologically rather than with a random train/test split.
6. Tunes XGBoost and LSTM hyperparameters with cross-validation.
7. Reports RMSE, MAE, $R^2$, and MAPE for both forecast targets.
8. Visualizes predictions for February 26–29, 2016.

XGBoost is implemented with `MultiOutputRegressor`. The LSTM uses sequence windows, two LSTM layers, dropout, and a two-output dense layer.

## Reproducing model metrics

Hyperparameter grids and random seeds are defined in the notebooks. Grid-search and neural-network training can take substantial time because the final notebook evaluates five products with 5-fold cross-validation.

When rerunning an experiment:

- Keep the source CSV filenames unchanged.
- Run notebooks in the documented order.
- Preserve the chronological split.
- Use the notebook's `get_prediction_metrics` output to compare training and test RMSE, MAE, $R^2$, and MAPE.
- Check that the feature matrix contains no missing values after lag and rolling-feature creation.

## Notes and limitations

- Some notebooks contain exploratory analysis and experimental code in addition to the final workflow.
- The source coverage is limited to the supplied 2016 and 2017 records.
- Missing dates are filled with an inventory-ID/daily-date product index, so downstream results depend on how gaps and missing values are represented.
- This is a short-horizon, single-product modeling exercise rather than a production forecasting system.
- Results may differ slightly with different dependency versions, hardware, or TensorFlow random initialization.

