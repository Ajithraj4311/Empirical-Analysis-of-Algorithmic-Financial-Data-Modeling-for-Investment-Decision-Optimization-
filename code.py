import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pywt

from sklearn.preprocessing import MinMaxScaler
from sklearn.covariance import EllipticEnvelope
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# =========================================================
# SETTINGS
# =========================================================
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 14
plt.rcParams["font.weight"] = "bold"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

DATA_PATH = r"/mnt/data/googl_data_2020_2025.csv"   # uploaded dataset
OUTPUT_DIR = "GOOGL_DSA_RE_NET_Using_Uploaded_Dataset"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_COL = "Close"
LOOKBACK = 30
BATCH_SIZE = 32
EPOCHS = 80
LEARNING_RATE = 1e-3
HIDDEN_SIZE = 64
EVENT_SIZE = 16
DROPOUT = 0.2
WPT_WAVELET = "db4"
WPT_LEVEL = 3

# =========================================================
# LOAD AND CLEAN YOUR DATASET
# =========================================================
def load_uploaded_google_data(path):
    """
    Your CSV has this structure:
    row 0 -> ticker names
    row 1 -> 'Date' header row
    row 2+ -> actual data

    We convert it into:
    Date, Adj Close, Close, High, Low, Open, Volume
    """
    raw = pd.read_csv(path)

    # Rename first column
    raw = raw.rename(columns={"Price": "Date"})

    # Remove the first two non-data rows
    raw = raw.iloc[2:].reset_index(drop=True)

    # Keep required columns
    required_cols = ["Date", "Adj Close", "Close", "High", "Low", "Open", "Volume"]
    raw = raw[required_cols].copy()

    # Convert types
    raw["Date"] = pd.to_datetime(raw["Date"], utc=True, errors="coerce").dt.tz_localize(None)

    for col in ["Adj Close", "Close", "High", "Low", "Open", "Volume"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    # Sort and reset
    raw = raw.sort_values("Date").reset_index(drop=True)

    return raw


def hot_deck_imputation(df, cols):
    df = df.copy()
    for col in cols:
        if df[col].isna().sum() > 0:
            series = df[col].copy()

            for idx in series[series.isna()].index:
                donor = np.nan

                prev_idx = idx - 1
                while prev_idx >= 0:
                    if pd.notna(series.iloc[prev_idx]):
                        donor = series.iloc[prev_idx]
                        break
                    prev_idx -= 1

                if pd.isna(donor):
                    next_idx = idx + 1
                    while next_idx < len(series):
                        if pd.notna(series.iloc[next_idx]):
                            donor = series.iloc[next_idx]
                            break
                        next_idx += 1

                if pd.notna(donor):
                    series.iloc[idx] = donor

            df[col] = series.ffill().bfill()
    return df


def detect_and_clip_outliers(df, cols, contamination=0.05):
    df = df.copy()
    X = df[cols].copy()

    ee = EllipticEnvelope(contamination=contamination, random_state=SEED)
    labels = ee.fit_predict(X)
    outlier_idx = np.where(labels == -1)[0]

    lower = X.quantile(0.01)
    upper = X.quantile(0.99)

    for idx in outlier_idx:
        for c in cols:
            df.loc[idx, c] = np.clip(df.loc[idx, c], lower[c], upper[c])

    return df, len(outlier_idx)


def add_eda_features(df):
    df = df.copy()

    df["Daily_Range"] = df["High"] - df["Low"]
    df["Daily_Return"] = df["Close"].pct_change().fillna(0.0)
    df["Volatility_10"] = df["Daily_Return"].rolling(10).std().fillna(0.0)

    df["MA_10"] = df["Close"].rolling(10).mean().bfill()
    df["MA_50"] = df["Close"].rolling(50).mean().bfill()
    df["MA_200"] = df["Close"].rolling(200).mean().bfill()

    return df


def add_event_features(df):
    df = df.copy()

    df["Return"] = df["Close"].pct_change().fillna(0.0)
    df["Volume_Change"] = df["Volume"].pct_change().replace([np.inf, -np.inf], 0).fillna(0.0)
    df["Rolling_Vol"] = df["Return"].rolling(10).std().fillna(0.0)

    ret_thr = df["Return"].abs().quantile(0.90)
    vol_thr = df["Volume_Change"].abs().quantile(0.90)

    df["Event_Flag"] = (
        (df["Return"].abs() > ret_thr) |
        (df["Volume_Change"].abs() > vol_thr)
    ).astype(int)

    return df


# =========================================================
# SAVE TABLES
# =========================================================
def save_summary_stats(df):
    feature_cols = ["Open", "Close", "High", "Low", "Adj Close", "Volume"]
    stats = pd.DataFrame({
        "Feature": feature_cols,
        "Mean": [df[c].mean() for c in feature_cols],
        "Median": [df[c].median() for c in feature_cols],
        "Std_Dev": [df[c].std() for c in feature_cols],
        "Min": [df[c].min() for c in feature_cols],
        "Max": [df[c].max() for c in feature_cols],
    })
    stats.to_csv(os.path.join(OUTPUT_DIR, "summary_statistics.csv"), index=False)
    return stats


def compute_yearly_risk_metrics(df):
    temp = df.copy()
    temp["Year"] = temp["Date"].dt.year
    temp["Daily_Return"] = temp["Close"].pct_change().fillna(0.0)

    rows = []
    for year, group in temp.groupby("Year"):
        avg_daily_return = group["Daily_Return"].mean() * 100
        annual_volatility = group["Daily_Return"].std() * np.sqrt(252) * 100

        cum = (1 + group["Daily_Return"]).cumprod()
        running_max = cum.cummax()
        max_drawdown = (cum / running_max - 1).min() * 100

        sharpe = 0.0
        if group["Daily_Return"].std() != 0:
            sharpe = (group["Daily_Return"].mean() / group["Daily_Return"].std()) * np.sqrt(252)

        rows.append([year, avg_daily_return, annual_volatility, max_drawdown, sharpe])

    result = pd.DataFrame(rows, columns=[
        "Year", "Average_Daily_Return_%", "Annual_Volatility_%", "Maximum_Drawdown_%", "Sharpe_Ratio"
    ])
    result.to_csv(os.path.join(OUTPUT_DIR, "risk_metrics_by_year.csv"), index=False)
    return result


# =========================================================
# PLOTS
# =========================================================
def plot_close_and_moving_averages(df):
    plt.figure(figsize=(12, 6), dpi=300)
    plt.plot(df["Date"], df["Close"], linewidth=2, label="Close")
    plt.plot(df["Date"], df["MA_10"], linewidth=2, label="MA 10")
    plt.plot(df["Date"], df["MA_50"], linewidth=2, label="MA 50")
    plt.plot(df["Date"], df["MA_200"], linewidth=2, label="MA 200")
    plt.title("Trend Analysis of Google Stock Prices", fontweight="bold")
    plt.xlabel("Date", fontweight="bold")
    plt.ylabel("Price", fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "trend_analysis.png"))
    plt.close()


def plot_daily_return(df):
    plt.figure(figsize=(12, 6), dpi=300)
    plt.plot(df["Date"], df["Daily_Return"] * 100, linewidth=1.5, label="Daily Return (%)")
    plt.title("Percentage Change in Stock Prices", fontweight="bold")
    plt.xlabel("Date", fontweight="bold")
    plt.ylabel("Return (%)", fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "percentage_change.png"))
    plt.close()


def plot_volume(df):
    plt.figure(figsize=(12, 6), dpi=300)
    plt.plot(df["Date"], df["Volume"] / 1e6, linewidth=2, label="Trading Volume (M)")
    plt.title("Analysis of Google Stock Trading Volume", fontweight="bold")
    plt.xlabel("Date", fontweight="bold")
    plt.ylabel("Volume (Millions)", fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "trading_volume.png"))
    plt.close()


def plot_volatility(df):
    plt.figure(figsize=(12, 6), dpi=300)
    plt.plot(df["Date"], df["Volatility_10"] * 100, linewidth=2, label="10-Day Volatility (%)")
    plt.title("Stock Price Volatility Analysis", fontweight="bold")
    plt.xlabel("Date", fontweight="bold")
    plt.ylabel("Volatility (%)", fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "volatility_analysis.png"))
    plt.close()


def plot_actual_vs_predicted(dates, y_true, y_pred, filename):
    plt.figure(figsize=(12, 6), dpi=300)
    plt.plot(dates, y_true, linewidth=2, label="Actual Close")
    plt.plot(dates, y_pred, linewidth=2, label="Predicted Close")
    plt.title("Actual vs Predicted Google Stock Prices", fontweight="bold")
    plt.xlabel("Date", fontweight="bold")
    plt.ylabel("Close Price", fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename))
    plt.close()


def plot_loss_curves(history, filename):
    plt.figure(figsize=(10, 6), dpi=300)
    plt.plot(history["train_loss"], linewidth=2, label="Training Loss")
    if len(history["val_loss"]) > 0:
        plt.plot(history["val_loss"], linewidth=2, label="Validation Loss")
    plt.title("Training and Validation Loss", fontweight="bold")
    plt.xlabel("Epoch", fontweight="bold")
    plt.ylabel("MAE Loss", fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename))
    plt.close()


# =========================================================
# WPT FEATURES
# =========================================================
def wpt_window_features(window_2d, wavelet="db4", level=3):
    feats = []

    for j in range(window_2d.shape[1]):
        signal = window_2d[:, j]
        wp = pywt.WaveletPacket(data=signal, wavelet=wavelet, mode="symmetric", maxlevel=level)
        nodes = wp.get_level(level, order="freq")

        for node in nodes:
            coeff = np.asarray(node.data)
            feats.extend([
                np.mean(coeff),
                np.std(coeff),
                np.min(coeff),
                np.max(coeff),
                np.sum(coeff ** 2)
            ])

    return np.array(feats, dtype=np.float32)


def build_feature_matrix(df):
    base_cols = [
        "Open", "High", "Low", "Close", "Adj Close", "Volume",
        "Daily_Range", "Daily_Return", "Volatility_10",
        "MA_10", "MA_50", "MA_200"
    ]
    event_cols = ["Return", "Volume_Change", "Rolling_Vol", "Event_Flag"]
    return base_cols, event_cols


def create_sequences(df, feature_scaler=None, target_scaler=None, fit_scalers=True):
    base_cols, event_cols = build_feature_matrix(df)

    X_base = df[base_cols].values.astype(np.float32)
    X_event = df[event_cols].values.astype(np.float32)
    y = df[[TARGET_COL]].values.astype(np.float32)

    if feature_scaler is None:
        feature_scaler = MinMaxScaler()
    if target_scaler is None:
        target_scaler = MinMaxScaler()

    if fit_scalers:
        X_base_scaled = feature_scaler.fit_transform(X_base)
        y_scaled = target_scaler.fit_transform(y)
    else:
        X_base_scaled = feature_scaler.transform(X_base)
        y_scaled = target_scaler.transform(y)

    X_seq_raw, X_seq_wpt, X_seq_event, y_seq, dates = [], [], [], [], []

    for i in range(LOOKBACK, len(df)):
        past_base = X_base_scaled[i - LOOKBACK:i]
        past_event = X_event[i - LOOKBACK:i]
        wpt_feat = wpt_window_features(past_base, wavelet=WPT_WAVELET, level=WPT_LEVEL)

        X_seq_raw.append(past_base)
        X_seq_wpt.append(wpt_feat)
        X_seq_event.append(past_event)
        y_seq.append(y_scaled[i])
        dates.append(df.iloc[i]["Date"])

    return (
        np.array(X_seq_raw, dtype=np.float32),
        np.array(X_seq_wpt, dtype=np.float32),
        np.array(X_seq_event, dtype=np.float32),
        np.array(y_seq, dtype=np.float32),
        dates,
        feature_scaler,
        target_scaler
    )


# =========================================================
# DATASET CLASS
# =========================================================
class StockDataset(Dataset):
    def __init__(self, x_raw, x_wpt, x_event, y):
        self.x_raw = torch.tensor(x_raw, dtype=torch.float32)
        self.x_wpt = torch.tensor(x_wpt, dtype=torch.float32)
        self.x_event = torch.tensor(x_event, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x_raw[idx], self.x_wpt[idx], self.x_event[idx], self.y[idx]


# =========================================================
# MODEL
# =========================================================
class InputAttention(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.attn = nn.Linear(input_dim, input_dim)

    def forward(self, x):
        weights = torch.softmax(self.attn(x), dim=-1)
        return x * weights


class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, h_seq):
        score = torch.tanh(self.W(h_seq))
        alpha = torch.softmax(self.v(score), dim=1)
        context = torch.sum(alpha * h_seq, dim=1)
        return context, alpha


class DSA_RE_NET(nn.Module):
    def __init__(self, raw_input_dim, wpt_dim, event_input_dim,
                 hidden_dim=64, event_dim=16, dropout=0.2):
        super().__init__()

        self.input_attention = InputAttention(raw_input_dim)

        self.encoder = nn.LSTM(
            input_size=raw_input_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.temporal_attention = TemporalAttention(hidden_dim)

        self.wpt_proj = nn.Sequential(
            nn.Linear(wpt_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.event_encoder = nn.LSTM(
            input_size=event_input_dim,
            hidden_size=event_dim,
            batch_first=True
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim + event_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x_raw, x_wpt, x_event):
        x_att = self.input_attention(x_raw)
        h_seq, _ = self.encoder(x_att)
        context, alpha = self.temporal_attention(h_seq)

        wpt_vec = self.wpt_proj(x_wpt)

        _, (h_e, _) = self.event_encoder(x_event)
        event_vec = h_e[-1]

        fused = torch.cat([context, wpt_vec, event_vec], dim=1)
        out = self.head(fused)

        return out, alpha


# =========================================================
# TRAINING AND EVALUATION
# =========================================================
def train_model(model, train_loader, val_loader=None, epochs=50, lr=1e-3):
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "val_loss": []}

    best_val = np.inf
    best_state = None
    patience = 12
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        train_losses = []

        for x_raw, x_wpt, x_event, y in train_loader:
            x_raw = x_raw.to(DEVICE)
            x_wpt = x_wpt.to(DEVICE)
            x_event = x_event.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()
            preds, _ = model(x_raw, x_wpt, x_event)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        avg_train = np.mean(train_losses)
        history["train_loss"].append(avg_train)

        avg_val = np.nan
        if val_loader is not None:
            model.eval()
            val_losses = []

            with torch.no_grad():
                for x_raw, x_wpt, x_event, y in val_loader:
                    x_raw = x_raw.to(DEVICE)
                    x_wpt = x_wpt.to(DEVICE)
                    x_event = x_event.to(DEVICE)
                    y = y.to(DEVICE)

                    preds, _ = model(x_raw, x_wpt, x_event)
                    loss = criterion(preds, y)
                    val_losses.append(loss.item())

            avg_val = np.mean(val_losses)
            history["val_loss"].append(avg_val)

            if avg_val < best_val:
                best_val = avg_val
                best_state = model.state_dict()
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

        print(f"Epoch [{epoch+1}/{epochs}] Train MAE: {avg_train:.6f} | Val MAE: {avg_val:.6f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history


def predict_model(model, loader):
    model.eval()
    preds, trues = [], []

    with torch.no_grad():
        for x_raw, x_wpt, x_event, y in loader:
            x_raw = x_raw.to(DEVICE)
            x_wpt = x_wpt.to(DEVICE)
            x_event = x_event.to(DEVICE)

            out, _ = model(x_raw, x_wpt, x_event)
            preds.extend(out.cpu().numpy().flatten())
            trues.extend(y.numpy().flatten())

    return np.array(preds), np.array(trues)


def inverse_transform_predictions(y_scaled_true, y_scaled_pred, target_scaler):
    y_true = target_scaler.inverse_transform(y_scaled_true.reshape(-1, 1)).flatten()
    y_pred = target_scaler.inverse_transform(y_scaled_pred.reshape(-1, 1)).flatten()
    return y_true, y_pred


def calculate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)

    denom = np.where(np.abs(y_true) < 1e-8, 1e-8, np.abs(y_true))
    mape = np.mean(np.abs((y_true - y_pred) / denom))

    r2 = r2_score(y_true, y_pred)

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MAPE": mape,
        "R2": r2
    }


# =========================================================
# SINGLE SPLIT EXPERIMENT
# =========================================================
def single_split_experiment(df):
    print("\n================ SINGLE SPLIT EXPERIMENT ================\n")

    train_df = df[(df["Date"] >= "2020-01-01") & (df["Date"] <= "2024-12-31")].reset_index(drop=True)
    test_df  = df[(df["Date"] >= "2025-01-01") & (df["Date"] <= "2025-12-31")].reset_index(drop=True)

    val_size = int(len(train_df) * 0.15)
    inner_train_df = train_df.iloc[:-val_size].reset_index(drop=True)
    val_df = train_df.iloc[-val_size:].reset_index(drop=True)

    Xtr_raw, Xtr_wpt, Xtr_event, ytr, _, feat_scaler, targ_scaler = create_sequences(
        inner_train_df, fit_scalers=True
    )
    Xval_raw, Xval_wpt, Xval_event, yval, _, _, _ = create_sequences(
        val_df, feature_scaler=feat_scaler, target_scaler=targ_scaler, fit_scalers=False
    )
    Xte_raw, Xte_wpt, Xte_event, yte, test_dates, _, _ = create_sequences(
        test_df, feature_scaler=feat_scaler, target_scaler=targ_scaler, fit_scalers=False
    )

    train_ds = StockDataset(Xtr_raw, Xtr_wpt, Xtr_event, ytr)
    val_ds = StockDataset(Xval_raw, Xval_wpt, Xval_event, yval)
    test_ds = StockDataset(Xte_raw, Xte_wpt, Xte_event, yte)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = DSA_RE_NET(
        raw_input_dim=Xtr_raw.shape[2],
        wpt_dim=Xtr_wpt.shape[1],
        event_input_dim=Xtr_event.shape[2],
        hidden_dim=HIDDEN_SIZE,
        event_dim=EVENT_SIZE,
        dropout=DROPOUT
    ).to(DEVICE)

    model, history = train_model(model, train_loader, val_loader, epochs=EPOCHS, lr=LEARNING_RATE)
    plot_loss_curves(history, "single_split_loss_curve.png")

    pred_scaled, true_scaled = predict_model(model, test_loader)
    y_true, y_pred = inverse_transform_predictions(true_scaled, pred_scaled, targ_scaler)

    metrics = calculate_metrics(y_true, y_pred)

    pd.DataFrame([metrics]).to_csv(os.path.join(OUTPUT_DIR, "single_split_metrics.csv"), index=False)

    pred_df = pd.DataFrame({
        "Date": test_dates,
        "Actual_Close": y_true,
        "Predicted_Close": y_pred
    })
    pred_df.to_csv(os.path.join(OUTPUT_DIR, "single_split_predictions.csv"), index=False)

    plot_actual_vs_predicted(test_dates, y_true, y_pred, "single_split_actual_vs_predicted.png")

    print("Single Split Metrics")
    for k, v in metrics.items():
        if k == "R2":
            print(f"{k}: {v * 100:.2f}%")
        else:
            print(f"{k}: {v:.6f}")

    return metrics


# =========================================================
# WALK-FORWARD VALIDATION
# =========================================================
def year_subset(df, start_year, end_year):
    return df[(df["Date"].dt.year >= start_year) & (df["Date"].dt.year <= end_year)].reset_index(drop=True)


def walk_forward_validation(df):
    print("\n================ WALK-FORWARD VALIDATION ================\n")

    splits = [
        ((2020, 2020), (2021, 2021)),
        ((2020, 2021), (2022, 2022)),
        ((2020, 2022), (2023, 2023)),
        ((2020, 2023), (2024, 2024)),
        ((2020, 2024), (2025, 2025)),
    ]

    results = []

    for idx, (train_years, test_years) in enumerate(splits, start=1):
        print(f"\nFold {idx}: Train {train_years[0]}-{train_years[1]} | Test {test_years[0]}-{test_years[1]}")

        train_df = year_subset(df, train_years[0], train_years[1])
        test_df = year_subset(df, test_years[0], test_years[1])

        if len(train_df) <= LOOKBACK or len(test_df) <= LOOKBACK:
            print("Skipped due to insufficient data.")
            continue

        val_size = max(int(len(train_df) * 0.15), LOOKBACK + 5)
        inner_train_df = train_df.iloc[:-val_size].reset_index(drop=True)
        val_df = train_df.iloc[-val_size:].reset_index(drop=True)

        Xtr_raw, Xtr_wpt, Xtr_event, ytr, _, feat_scaler, targ_scaler = create_sequences(
            inner_train_df, fit_scalers=True
        )
        Xval_raw, Xval_wpt, Xval_event, yval, _, _, _ = create_sequences(
            val_df, feature_scaler=feat_scaler, target_scaler=targ_scaler, fit_scalers=False
        )
        Xte_raw, Xte_wpt, Xte_event, yte, _, _, _ = create_sequences(
            test_df, feature_scaler=feat_scaler, target_scaler=targ_scaler, fit_scalers=False
        )

        train_ds = StockDataset(Xtr_raw, Xtr_wpt, Xtr_event, ytr)
        val_ds = StockDataset(Xval_raw, Xval_wpt, Xval_event, yval)
        test_ds = StockDataset(Xte_raw, Xte_wpt, Xte_event, yte)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

        model = DSA_RE_NET(
            raw_input_dim=Xtr_raw.shape[2],
            wpt_dim=Xtr_wpt.shape[1],
            event_input_dim=Xtr_event.shape[2],
            hidden_dim=HIDDEN_SIZE,
            event_dim=EVENT_SIZE,
            dropout=DROPOUT
        ).to(DEVICE)

        model, _ = train_model(
            model,
            train_loader,
            val_loader,
            epochs=max(25, EPOCHS // 2),
            lr=LEARNING_RATE
        )

        pred_scaled, true_scaled = predict_model(model, test_loader)
        y_true, y_pred = inverse_transform_predictions(true_scaled, pred_scaled, targ_scaler)
        metrics = calculate_metrics(y_true, y_pred)

        results.append({
            "Training_Period": f"{train_years[0]}-{train_years[1]}",
            "Testing_Period": f"{test_years[0]}-{test_years[1]}",
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "R2_Score_%": metrics["R2"] * 100
        })

    result_df = pd.DataFrame(results)
    result_df.to_csv(os.path.join(OUTPUT_DIR, "walk_forward_validation_results.csv"), index=False)

    if len(result_df) > 0:
        plt.figure(figsize=(10, 6), dpi=300)
        plt.plot(result_df["Testing_Period"], result_df["MAE"], marker="o", linewidth=2, label="MAE")
        plt.plot(result_df["Testing_Period"], result_df["RMSE"], marker="s", linewidth=2, label="RMSE")
        plt.title("Walk-Forward Validation Errors", fontweight="bold")
        plt.xlabel("Testing Period", fontweight="bold")
        plt.ylabel("Error", fontweight="bold")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "walk_forward_errors.png"))
        plt.close()

        plt.figure(figsize=(10, 6), dpi=300)
        plt.plot(result_df["Testing_Period"], result_df["R2_Score_%"], marker="o", linewidth=2, label="R² Score (%)")
        plt.title("Walk-Forward Validation R²", fontweight="bold")
        plt.xlabel("Testing Period", fontweight="bold")
        plt.ylabel("R² Score (%)", fontweight="bold")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "walk_forward_r2.png"))
        plt.close()

    return result_df


# =========================================================
# MAIN
# =========================================================
def main():
    print("Loading uploaded dataset...")
    df = load_uploaded_google_data(DATA_PATH)
    print("Loaded shape:", df.shape)
    print(df.head())

    numeric_cols = ["Adj Close", "Close", "High", "Low", "Open", "Volume"]

    # Missing value handling
    df = hot_deck_imputation(df, numeric_cols)

    # Outlier handling
    df, outlier_count = detect_and_clip_outliers(df, numeric_cols, contamination=0.05)
    print("Outlier rows detected:", outlier_count)

    # Feature engineering
    df = add_eda_features(df)
    df = add_event_features(df)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = hot_deck_imputation(df, [c for c in df.columns if c != "Date"])

    # Save cleaned dataset
    df.to_csv(os.path.join(OUTPUT_DIR, "cleaned_google_stock_data.csv"), index=False)

    # Tables
    stats = save_summary_stats(df)
    risk = compute_yearly_risk_metrics(df)

    print("\nSummary Statistics:\n", stats)
    print("\nYearly Risk Metrics:\n", risk)

    # Graphs
    plot_close_and_moving_averages(df)
    plot_daily_return(df)
    plot_volume(df)
    plot_volatility(df)

    # Model
    single_metrics = single_split_experiment(df)
    wf_results = walk_forward_validation(df)

    pd.DataFrame([{
        "Single_Split_MAE": single_metrics["MAE"],
        "Single_Split_MSE": single_metrics["MSE"],
        "Single_Split_RMSE": single_metrics["RMSE"],
        "Single_Split_MAPE": single_metrics["MAPE"],
        "Single_Split_R2": single_metrics["R2"]
    }]).to_csv(os.path.join(OUTPUT_DIR, "final_results_summary.csv"), index=False)

    print("\nWalk Forward Results:\n", wf_results)
    print(f"\nAll outputs saved in folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()