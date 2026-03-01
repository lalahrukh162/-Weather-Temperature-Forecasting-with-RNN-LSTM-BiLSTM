# 🌤️ Weather Temperature Forecasting with RNN, LSTM & BiLSTM

A deep learning project that forecasts air temperature using time series data from a weather station. Three sequence models — SimpleRNN, LSTM, and Bidirectional LSTM — are trained and compared head-to-head on the same dataset.

---

## 📁 Project Structure

```
time_series_foecasting.ipynb       # Main notebook
weather_forecasting_Interns.csv    # Training dataset
weather_testing.csv                # Ground truth for new data evaluation
mpi_roof.csv                       # New (unseen) data for final prediction
```

---

## 📊 Dataset

The training dataset (`weather_forecasting_Interns.csv`) contains meteorological readings with the following input features:

| Feature | Description |
|---|---|
| `p (mbar)` | Atmospheric pressure |
| `Tpot (K)` | Potential temperature |
| `Tdew (degC)` | Dew point temperature |
| `rh (%)` | Relative humidity |
| `VPmax (mbar)` | Saturation vapour pressure |
| `VPact (mbar)` | Vapour pressure |
| `VPdef (mbar)` | Vapour pressure deficit |
| `sh (g/kg)` | Specific humidity |
| `H2OC (mmol/mol)` | Water vapour concentration |
| `rho (g/m**3)` | Air density |
| `wv (m/s)` | Wind velocity |
| `max. wv (m/s)` | Maximum wind velocity |
| `wd (deg)` | Wind direction |
| `T (degC)` | **Target** — Air temperature |

**Train/Test Split:** 80% training, 20% testing (no shuffling to preserve temporal order)

---

## 🔧 Preprocessing

- **Scaler:** `RobustScaler` applied separately to features (`scaler_X`) and target (`scaler_y`) — robust to outliers in weather data
- **Sequence Generation:** A sliding window of size **10** converts the tabular data into 3D sequences `(samples, window_size, features)` for the recurrent models
- Inverse transform is applied after prediction to restore temperatures to °C

---

## 🧠 Models

All three models share the same architecture pattern and hyperparameters for a fair comparison:

| Model | Architecture |
|---|---|
| **SimpleRNN** | `SimpleRNN(50)` → `Dense(1)` |
| **LSTM** | `LSTM(50)` → `Dense(1)` |
| **Bidirectional LSTM** | `Bidirectional(LSTM(50))` → `Dense(1)` |

**Training config:**
- Optimizer: `Adam(lr=0.0005)`
- Loss: Mean Squared Error
- Epochs: 5
- Batch size: 64
- Validation split: 10%
- `shuffle=False` to preserve time order

---

## 📈 Evaluation Metrics

Each model is evaluated on the held-out test set using:

| Metric | Description |
|---|---|
| **MAE** | Mean Absolute Error |
| **RMSE** | Root Mean Squared Error |
| **MSE** | Mean Squared Error |
| **R²** | Coefficient of determination |

A results table is printed at the end comparing all three models side by side.

---

## 📉 Visualizations

- **Training & Validation Loss Curves** — One subplot per model showing loss over epochs
- **Actual vs. Predicted Temperature** — First 500 test samples plotted per model
- **Last 10 Predictions Table** — Index, actual value, predicted value, and absolute error printed for each model

---

## 🔮 Prediction on New Data

The notebook includes a full evaluation loop on unseen data (`mpi_roof.csv`), compared against ground truth from `weather_testing.csv`:

1. New data is scaled using the already-fitted `scaler_X`
2. Sequences are created using `create_sequences_no_target()`
3. Each model predicts and results are inverse-transformed back to °C
4. MAE, RMSE, and a detailed last-10-predictions table are printed per model

---

## 🚀 Getting Started

### Requirements

```bash
pip install pandas numpy matplotlib scikit-learn tensorflow
```

### Run

```bash
jupyter notebook time_series_foecasting.ipynb
```

Make sure all three CSV files are in the same directory as the notebook.

---

## 👩‍💻 Author

**Lalah Rukh** — AI/ML Engineering Intern  
[GitHub](https://github.com/) · [LinkedIn](https://linkedin.com/)
