# Cleveland Heart Disease — Logistic Regression 

Minimal logistic regression (NumPy gradient descent) on the Cleveland Heart Disease dataset.

- **One data file only**: place the Kaggle CSV at `data/cleveland.csv`.
---

## Data (required)

This repo **does not** redistribute the dataset.

1. Download the CSV from Kaggle:  
   https://www.kaggle.com/datasets/ritwikb3/heart-disease-cleveland/data

2. Place the file at:
```
data/cleveland.csv
```

> On first run, the script will:
> - Detect `cleveland.csv`
> - Clean rows with `?`
> - Keep/convert the label to **0/1**
> - Write:
>   - `data/cleveland-train.csv`
>   - `data/cleveland-test.csv`  
> Both with headers and `target` as the last column.

---

## How to run
```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate

# Install requirements
pip install -r requirements.txt

# Run the model
python src/logisticRegression.py
```

---

## Outputs
Saved to `assets/`:
- `loss_curve.png`
- `loss_curve_10000.png`
- `loss_curve_100000.png`
- `loss_curve_1000000.png`
- `confusion_matrix.png`
- `metrics.json`

---

## Repo structure
```
.
├── assets/                  # Output plots & metrics
│   ├── loss_curve.png
│   ├── loss_curve_10000.png
│   ├── loss_curve_100000.png
│   ├── loss_curve_1000000.png
│   ├── confusion_matrix.png
│   └── metrics.json
│
├── data/                    # Input data folder (user-provided)
│   ├── cleveland.csv        # Downloaded from Kaggle (required)
│   ├── cleveland-train.csv  # Auto-created on first run
│   └── cleveland-test.csv   # Auto-created on first run
│
├── src/
│   └── logisticRegression.py # Main implementation
│
├── requirements.txt
├── LICENSE
└── README.md
```

---

## License
Code: **MIT License** (see `LICENSE` file)  
Data: **Not included**. Please follow the Kaggle dataset’s terms of use.
