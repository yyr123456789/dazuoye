import RPi.GPIO as GPIO
import Adafruit_DHT
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import warnings
warnings.filterwarnings('ignore')

DHT_SENSOR = Adafruit_DHT.DHT11
DHT_PIN = 4
COLLECTION_DURATION = 2 * 24 * 60
SAMPLING_INTERVAL = 30
DATA_PATH = "sensor_data.csv"

def collect_sensor_data():
    GPIO.setmode(GPIO.BCM)
    data = []
    start_time = time.time()
    print("开始采集传感器数据...")
    while (time.time() - start_time) < COLLECTION_DURATION * 60:
        humidity, temperature = Adafruit_DHT.read(DHT_SENSOR, DHT_PIN)
        timestamp = pd.Timestamp.now()
        if humidity is not None and temperature is not None:
            data.append([timestamp, temperature, humidity])
            print(f"{timestamp} - 温度: {temperature:.1f}°C, 湿度: {humidity:.1f}%")
        else:
            print("传感器读取失败，跳过本次采样")
        time.sleep(SAMPLING_INTERVAL * 60)
    df = pd.DataFrame(data, columns=["timestamp", "temperature", "humidity"])
    df.to_csv(DATA_PATH, index=False)
    GPIO.cleanup()
    print(f"数据采集完成，已保存至{DATA_PATH}")
    return df

def preprocess_data(df):
    df["temp_smoothed"] = df["temperature"].rolling(window=3, center=True).mean()
    df["humid_smoothed"] = df["humidity"].rolling(window=3, center=True).mean()
    df = df.dropna()
    scaler = MinMaxScaler(feature_range=(0, 1))
    df["temp_normalized"] = scaler.fit_transform(df[["temp_smoothed"]])
    df["humid_normalized"] = scaler.fit_transform(df[["humid_smoothed"]])
    print("数据预处理完成")
    return df, scaler

def analyze_and_visualize(df):
    stats = df[["temperature", "humidity"]].describe()
    print("=== 描述性统计结果 ===")
    print(stats)
    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.figure(figsize=(12, 6))
    plt.subplot(2, 1, 1)
    plt.plot(df["timestamp"], df["temperature"], label="原始温度", color="red", alpha=0.5)
    plt.plot(df["timestamp"], df["temp_smoothed"], label="平滑后温度", color="darkred")
    plt.title("温度时间序列趋势")
    plt.ylabel("温度(°C)")
    plt.legend()
    plt.subplot(2, 1, 2)
    plt.plot(df["timestamp"], df["humidity"], label="原始湿度", color="blue", alpha=0.5)
    plt.plot(df["timestamp"], df["humid_smoothed"], label="平滑后湿度", color="darkblue")
    plt.title("湿度时间序列趋势")
    plt.xlabel("时间")
    plt.ylabel("湿度(%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("time_series_plot.png")
    plt.show()
    print("可视化图表已保存为time_series_plot.png")

def linear_regression_prediction(df, predict_hours=12):
    df["hours"] = (df["timestamp"] - df["timestamp"].min()).dt.total_seconds() / 3600
    X = df[["hours"]].values
    y_humid = df["humid_normalized"].values
    model = LinearRegression()
    model.fit(X, y_humid)
    last_hour = df["hours"].iloc[-1]
    future_hours = np.array([[last_hour + i] for i in range(1, predict_hours + 1)])
    pred_humid_norm = model.predict(future_hours)
    mse = mean_squared_error(y_humid, model.predict(X))
    print(f"线性回归MSE: {mse:.4f}")
    return future_hours, pred_humid_norm, model

class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=2, output_size=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(data, seq_length):
    xs = []
    ys = []
    for i in range(len(data) - seq_length):
        x = data[i:i+seq_length]
        y = data[i+seq_length]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def lstm_prediction(df, scaler, seq_length=6, predict_hours=12):
    data = df["humid_normalized"].values.reshape(-1, 1)
    X, y = create_sequences(data, seq_length)
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)
    model = LSTMModel()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    epochs = 100
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")
    last_seq = data[-seq_length:]
    last_seq = torch.tensor(last_seq.reshape(1, seq_length, 1), dtype=torch.float32)
    pred_humid_norm = []
    for _ in range(predict_hours):
        pred = model(last_seq)
        pred_humid_norm.append(pred.item())
        new_seq = torch.cat([last_seq[:, 1:, :], pred.reshape(1, 1, 1)], dim=1)
        last_seq = new_seq
    pred_humid = scaler.inverse_transform(np.array(pred_humid_norm).reshape(-1, 1))
    return pred_humid

def main():
    df = collect_sensor_data()
    df, scaler = preprocess_data(df)
    analyze_and_visualize(df)
    future_hours, lr_pred, lr_model = linear_regression_prediction(df)
    lstm_pred = lstm_prediction(df, scaler)
    print("=== 预测结果 ===")
    print(f"未来12小时湿度线性回归预测（归一化）: {lr_pred.flatten()}")
    print(f"未来12小时湿度LSTM预测（实际值）: {lstm_pred.flatten()}")

if __name__ == "__main__":
    main()
