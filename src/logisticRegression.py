# Author: Marwa Bahr (2025)
# Originality Statement:
#   The ideas and implementation in this project are my own.
#   ChatGPT was used as an editorial/coding assistant for refactoring,
#   formatting, and documentation. I take full responsibility for the
#   correctness and originality of the content.
#
# Dataset:
#   Cleveland Heart Disease (downloaded by the user from Kaggle; not
#   redistributed in this repository).

# The following code applies logistic regression with gradient descent

# Imports
import os, time
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # non-interactive backend for saving files
import matplotlib.pyplot as plt

ASSETS_DIR = "assets"
os.makedirs(ASSETS_DIR, exist_ok=True)


def ensure_splits_from_kaggle(
        source_path="data/cleveland.csv",
        train_path="data/cleveland-train.csv",
        test_path="data/cleveland-test.csv",
        test_size=0.30,
        seed=42,
):
    """
    If only `data/cleveland.csv` exists, create randomized, stratified
    train/test CSVs with a header and a 0/1 label in the LAST column named 'target'.
    Prefers keeping existing 0/1 labels as-is.
    """
    import os
    import numpy as np
    import pandas as pd

    if os.path.exists(train_path) and os.path.exists(test_path):
        print("Found existing train/test CSVs — using them.")
        return
    if not os.path.exists(source_path):
        print(f"No {source_path} found — skipping auto-split.")
        return

    df = pd.read_csv(source_path)
    df = df.replace("?", np.nan).dropna().copy()

    # Find the label column
    label_col = None
    for cand in ["target", "num", "label", "class", "heartdisease::category|-1|1"]:
        if cand in df.columns:
            label_col = cand
            break
    if label_col is None:
        label_col = df.columns[-1]

    # --- Make y as 0/1, preferring existing 0/1 first ---
    y_raw = df[label_col]
    y_num = pd.to_numeric(y_raw, errors="coerce")

    if set(pd.unique(y_num.dropna())) <= {0, 1}:
        # already 0/1 → keep
        y01 = y_num.fillna(0).astype(int)
    elif set(pd.unique(y_raw.dropna())) <= {-1, 1}:
        # {-1,1} → {0,1}
        y01 = y_raw.replace({-1: 0, 1: 1, "-1": 0, "1": 1}).astype(int)
    elif y_num.notna().all() and y_num.max() > 1:
        # UCI style 0..4 → disease if >0
        y01 = (y_num > 0).astype(int)
    else:
        # common string cases
        y01 = y_raw.replace({"negative": 0, "Negative": 0, "positive": 1, "Positive": 1}).astype(int)

    # Put label last and name it 'target'
    df = df.drop(columns=[label_col])
    df["target"] = y01

    # Stratified split (no sklearn)
    rng = np.random.RandomState(seed)
    test_parts, train_parts = [], []
    for cls, g in df.groupby("target", sort=False):
        idx = np.arange(len(g));
        rng.shuffle(idx)
        k_test = int(round(len(g) * test_size))
        test_idx, train_idx = idx[:k_test], idx[k_test:]
        g = g.reset_index(drop=True)
        test_parts.append(g.iloc[test_idx])
        train_parts.append(g.iloc[train_idx])

    test_df = pd.concat(test_parts, ignore_index=True).sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
    train_df = pd.concat(train_parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"Created {train_path} ({len(train_df)} rows) and {test_path} ({len(test_df)} rows) from {source_path}.")


###################################################################
# Process data
###################################################################
# Auto-create randomized stratified splits 
ensure_splits_from_kaggle()

# Load training and testing data
train_df = pd.read_csv("data/cleveland-train.csv", header=0)
test_df = pd.read_csv("data/cleveland-test.csv", header=0)

# Print data & dataset size
print(train_df.head())
print(train_df.shape)

print(test_df.head())
print(test_df.shape)

# Split features and labels
X_train = train_df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce").values
y_train = train_df.iloc[:, -1].astype(int).to_numpy().reshape(-1, 1)

X_test = test_df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce").values
y_test = test_df.iloc[:, -1].astype(int).to_numpy().reshape(-1, 1)

###################################################################
# Add intercept (bias term)
###################################################################

# Check the size before
print("Shape of X_train before adding intercept:", X_train.shape)

# Add intercept term (column of 1s)
X_train = np.hstack([np.ones((X_train.shape[0], 1)), X_train])
X_test = np.hstack([np.ones((X_test.shape[0], 1)), X_test])

# Check the size after
print("Shape of X_train after adding intercept:", X_train.shape)

###################################################################
# Initialize Weights & Hyper-parameters
###################################################################
# Initialize weight vector with zeros
w = np.zeros((X_train.shape[1], 1))

# Set hyper-parameters
learning = 1e-5  # learning rate
tolerance = 1e-3  # tolerance
max_iter = 100000  # max iterations

print("Initialized weight shape:", w.shape)
print("Learning rate (η):", learning)
print("Tolerance (ε):", tolerance)
print("Max iterations:", max_iter)


###################################################################
# Gradient Descent & Performance Metrics
###################################################################
# Sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# Cross-entropy loss
def cross_entropy(y, y_hat):
    eps = 1e-15
    y_hat = np.clip(y_hat, eps, 1 - eps)
    return -np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))


# classification error
def classification_error(y, y_hat):
    predictions = (y_hat >= 0.5).astype(int)
    return np.mean(predictions != y)


def run_logistic_regression(X_train, y_train, X_test, y_test, learning_rate, max_iter, tolerance):
    w = np.zeros((X_train.shape[1], 1))
    losses = []

    start_time = time.time()

    for i in range(max_iter):
        y_hat = sigmoid(X_train @ w)
        grad = X_train.T @ (y_hat - y_train)

        if i % 500 == 0:
            losses.append(cross_entropy(y_train, y_hat))

        if np.all(np.abs(grad) < tolerance):
            print(f"Converged at iteration {i}")
            break

        w -= learning_rate * grad

    end_time = time.time()

    # Final predictions
    y_hat_train = sigmoid(X_train @ w)
    y_hat_test = sigmoid(X_test @ w)

    # Performance metrics
    train_loss = cross_entropy(y_train, y_hat_train)
    train_error = classification_error(y_train, y_hat_train)
    test_error = classification_error(y_test, y_hat_test)
    time_elapsed = end_time - start_time

    # Print metrics
    print(f"\n=== Results for max_iter = {max_iter} ===")
    print(f"Iterations run: {i + 1}")
    print("Final training cross-entropy loss:", train_loss)
    print("Training classification error:", train_error)
    print("Test classification error:", test_error)
    print("Training time (seconds):", time_elapsed)

    return w, train_loss, train_error, test_error, time_elapsed, i + 1, losses


_, train_loss, train_err, test_err, runtime, iters, losses = run_logistic_regression(
    X_train, y_train, X_test, y_test, learning, max_iter, tolerance)

############################
# Confusion Matrix
############################
# --- Confusion matrix (NumPy only) ---
y_prob_test = 1 / (1 + np.exp(-(X_test @ _)))  # _ is w returned above
y_pred_test = (y_prob_test >= 0.5).astype(int)

tn = int(((1 - y_test) * (1 - y_pred_test)).sum())
tp = int((y_test * y_pred_test).sum())
fp = int(((1 - y_test) * y_pred_test).sum())
fn = int(((y_test) * (1 - y_pred_test)).sum())
cm = np.array([[tn, fp], [fn, tp]])

fig, ax = plt.subplots()
im = ax.imshow(cm, cmap="Blues")
ax.set_title("Confusion Matrix — Test")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_xticks([0, 1]);
ax.set_yticks([0, 1])
ax.set_xticklabels(["0", "1"]);
ax.set_yticklabels(["0", "1"])

# annotate cells
for (i, j), v in np.ndenumerate(cm):
    ax.text(j, i, str(v), ha="center", va="center")

plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig(f"{ASSETS_DIR}/confusion_matrix.png", dpi=200, bbox_inches="tight")
plt.close()

############################
# Metric file
############################
import json

metrics = {
    "train_loss": float(train_loss),
    "train_error": float(train_err),
    "test_error": float(test_err),
    "iterations": int(iters),
    "runtime_seconds": float(runtime),
}
with open(f"{ASSETS_DIR}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

############################
# Plot the Loss Curve - 100,000
############################
plt.plot(range(0, len(losses) * 500, 500), losses)
plt.xlabel("Iteration")
plt.ylabel("Cross-Entropy Loss")
plt.title("Training Loss over 100,000 Max Iterations")
plt.grid(True)
plt.savefig(f"{ASSETS_DIR}/loss_curve.png", dpi=200, bbox_inches="tight")

###################################################################
# Different Max Iteration Values
###################################################################
max_iters = [10000, 100000, 1000000]

for max_iter in max_iters:
    w, train_loss, train_err, test_err, runtime, iters, losses = run_logistic_regression(
        X_train, y_train, X_test, y_test,
        learning_rate=learning,
        max_iter=max_iter,
        tolerance=tolerance
    )

    # loss curve
    plt.figure()
    plt.plot(range(0, len(losses) * 500, 500), losses)
    plt.xlabel("Iteration")
    plt.ylabel("Cross-Entropy Loss")
    plt.title(f"Loss Curve (max_iter = {max_iter})")
    plt.grid(True)
    plt.savefig(f"{ASSETS_DIR}/loss_curve_{max_iter}.png", dpi=200, bbox_inches="tight")

###################################################################
# Normalization - Scaling features
###################################################################
# exclude the intercept column and Compute training means and stds
X_train_raw = X_train[:, 1:]
X_test_raw = X_test[:, 1:]

mean = np.mean(X_train_raw, axis=0)
std = np.std(X_train_raw, axis=0)

# Normalize using the std and mean derived from the training data
X_train_scaled = (X_train_raw - mean) / std
X_test_scaled = (X_test_raw - mean) / std

# Add intercept column back
X_train_norm = np.hstack([np.ones((X_train_scaled.shape[0], 1)), X_train_scaled])
X_test_norm = np.hstack([np.ones((X_test_scaled.shape[0], 1)), X_test_scaled])

# Display transformed data
print("X_train_norm shape:", X_train_norm.shape)
print("Feature means (should be 0):", np.round(X_train_scaled.mean(axis=0), 2))
print("Feature stds (should be 1):", np.round(X_train_scaled.std(axis=0), 2))

###################################################################
# Different Learning Rates
###################################################################
learning_rates = [1e-4, 1e-3, 1e-2]
tolerance = 1e-6
max_iter = 100000  # or more if needed

for lr in learning_rates:
    print(f"\n--- Training with learning rate = {lr} ---")
    w, train_loss, train_err, test_err, time_elapsed, iters_run, losses = run_logistic_regression(
        X_train_norm, y_train,
        X_test_norm, y_test,
        learning_rate=lr,
        max_iter=max_iter,
        tolerance=tolerance
    )
