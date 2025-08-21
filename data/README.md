# Data: Cleveland Heart Disease

**Source (download):** https://www.kaggle.com/datasets/ritwikb3/heart-disease-cleveland/data

This repository does **not** redistribute the dataset.

Place the Kaggle CSV at:
```
data/cleveland.csv
```

On first run, the script will generate randomized, stratified splits with headers:
```
data/cleveland-train.csv
data/cleveland-test.csv
```
- The label is in the **last** column named `target` with values **0/1**.
- Cleaning: rows containing `?` are removed before splitting.
