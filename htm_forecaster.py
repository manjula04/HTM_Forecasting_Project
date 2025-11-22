# HTM Forecasting Project - Combined Code
# STEP 1: Generate synthetic multivariate time series (5 features, 12k rows)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.arima.model import ARIMA

np.random.seed(42)
n = 12000
t = np.arange(n)

data = pd.DataFrame({
    'sensor1': 0.6*np.sin(2*np.pi*t/24) + 0.001*t + np.random.normal(0,0.15,n),
    'sensor2': 0.4*np.cos(2*np.pi*t/50) + 0.0008*t + np.random.normal(0,0.12,n),
    'sensor3': 0.5*np.sin(2*np.pi*t/100 + 1.2) + np.random.normal(0,0.12,n),
    'sensor4': 0.3*np.cos(2*np.pi*t/168 + 2.1) + 0.0005*t + np.random.normal(0,0.10,n),
    'sensor5': 1.0*np.sin(2*np.pi*t/24) + 0.5*np.cos(2*np.pi*t/365) + np.random.normal(0,0.2,n)
}, index=pd.date_range("2000-01-01", periods=n, freq="h"))

print("shape:", data.shape)
print("head:")
display(data.head())
data.to_csv("synthetic_multivariate.csv", index=True)

# STEP 2: Split dataset
target = data['sensor1']
n_total = len(target)
train_end = int(n_total * 0.70)
val_end = int(n_total * 0.85)

train = target.iloc[:train_end]
val = target.iloc[train_end:val_end]
test = target.iloc[val_end:]

print("Train:", train.shape)
print("Val:", val.shape)
print("Test:", test.shape)

plt.figure(figsize=(12,4))
plt.plot(train.index, train, label="train")
plt.plot(val.index, val, label="val")
plt.plot(test.index, test, label="test")
plt.title("sensor1 time series splits")
plt.legend()
plt.show()

# STEP 3: Minimal HTM-like sequence learner
class MiniHTM:
    def __init__(self, n_bits=512, active_bits=20, learning_rate=0.05):
        self.n_bits = n_bits
        self.active_bits = active_bits
        self.learning_rate = learning_rate
        self.transition = np.zeros((n_bits, n_bits))
        self.prev_sdr = None

    def encode(self, value, vmin, vmax):
        value = (value - vmin) / (vmax - vmin + 1e-9)
        center = int(value * (self.n_bits - 1))
        sdr = np.zeros(self.n_bits)
        left = max(center - self.active_bits//2, 0)
        right = min(center + self.active_bits//2, self.n_bits)
        sdr[left:right] = 1
        return sdr

    def learn(self, sdr):
        if self.prev_sdr is not None:
            self.transition += self.learning_rate * np.outer(self.prev_sdr, sdr)
        self.prev_sdr = sdr.copy()

    def predict_sdr(self):
        if self.prev_sdr is None:
            return None
        return self.prev_sdr @ self.transition

    def decode(self, pred_sdr):
        idx = np.arange(self.n_bits)
        return np.sum(idx * pred_sdr) / (np.sum(pred_sdr) + 1e-9)

    def fit(self, series):
        vmin, vmax = series.min(), series.max()
        for x in series:
            sdr = self.encode(x, vmin, vmax)
            self.learn(sdr)
        self.vmin, self.vmax = vmin, vmax

    def predict(self, x):
        sdr = self.encode(x, self.vmin, self.vmax)
        self.learn(sdr)
        pred_sdr = self.predict_sdr()
        if pred_sdr is None:
            return None
        pred = self.decode(pred_sdr)
        return pred * (self.vmax - self.vmin) / self.n_bits

# STEP 4: Train HTM
htm = MiniHTM(n_bits=512, active_bits=20, learning_rate=0.02)
htm.fit(train.values)
print("HTM training complete.")

# STEP 5: Predict on test
clean_test = test.values.flatten()
htm_preds = np.array([htm.predict(float(v)) for v in clean_test])
print("HTM Predictions generated:", htm_preds.shape)

# STEP 6: Evaluation metrics & plot
htm_mae = mean_absolute_error(test.values, htm_preds)
htm_rmse = np.sqrt(mean_squared_error(test.values, htm_preds))
print("HTM RMSE:", htm_rmse)
print("HTM MAE:", htm_mae)

plt.figure(figsize=(12,5))
plt.plot(test.values, label='Actual')
plt.plot(htm_preds, label='HTM Predicted')
plt.legend()
plt.title('HTM Forecast vs Actual')
plt.show()

# STEP 7: Linear Regression benchmark
X_train_lr = train.values[:-1].reshape(-1, 1)
y_train_lr = train.values[1:]
X_test_lr = test.values[:-1].reshape(-1, 1)
y_test_lr = test.values[1:]

lr = LinearRegression()
lr.fit(X_train_lr, y_train_lr)
lr_preds = lr.predict(X_test_lr)
lr_rmse = np.sqrt(mean_squared_error(y_test_lr, lr_preds))
lr_mae = mean_absolute_error(y_test_lr, lr_preds)
print("Linear Regression RMSE, MAE:", lr_rmse, lr_mae)

# STEP 8: ARIMA benchmark
arima_model = ARIMA(train, order=(5,1,0))
arima_fit = arima_model.fit()
arima_preds = arima_fit.forecast(steps=len(test))
arima_rmse = np.sqrt(mean_squared_error(test, arima_preds))
arima_mae = mean_absolute_error(test, arima_preds)
print("ARIMA RMSE, MAE:", arima_rmse, arima_mae)

# STEP 9: Compare all models
naive_preds = train.values[-1] + np.zeros_like(test.values)  # simple naive baseline
naive_rmse = np.sqrt(mean_squared_error(test.values, naive_preds))
naive_mae = mean_absolute_error(test.values, naive_preds)

results = pd.DataFrame({
    "Model": ["HTM", "Naive", "Linear Regression", "ARIMA"],
    "RMSE": [htm_rmse, naive_rmse, lr_rmse, arima_rmse],
    "MAE": [htm_mae, naive_mae, lr_mae, arima_mae]
})
print("\nModel Comparison:")
display(results)
