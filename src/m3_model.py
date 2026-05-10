import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- 1. 核心修复：环境配置 ---
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

from m1_data import load_data, clean_and_feature_engineering

# --- 3. 路径配置 ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- 4. 加速配置 ---
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(4)

def run_m3():
    print("正在加载数据...")
    file_path = os.path.join(BASE_DIR, 'data', 'yellow_tripdata_2023-01.parquet')
    df = load_data(file_path)
    df = clean_and_feature_engineering(df)


    df = df.head(5000)
    print(f"数据取样完成，当前数据量: {len(df)} 条")

    feature_cols = ['pickup_hour', 'PULocationID', 'trip_distance', 'payment_type']
    X = df[feature_cols]
    y = df['total_amount']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("正在构建神经网络...")
    model = Sequential([
        Input(shape=(X_train_scaled.shape[1],)),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse')

    print("正在训练模型...")
    history = model.fit(X_train_scaled, y_train,
                        epochs=50,
                        batch_size=32,
                        validation_split=0.1,
                        verbose=0)

    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Neural Network Training Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    loss_plot_path = os.path.join(OUTPUT_DIR, 'nn_loss_curve.png')
    plt.savefig(loss_plot_path)
    print(f"Loss 曲线已保存: {loss_plot_path}")

    y_pred_nn = model.predict(X_test_scaled).flatten()
    mae_nn = mean_absolute_error(y_test, y_pred_nn)
    rmse_nn = np.sqrt(mean_squared_error(y_test, y_pred_nn))

    print("\n--- 神经网络结果 ---")
    print(f"MAE: {mae_nn:.4f}")
    print(f"RMSE: {rmse_nn:.4f}")

    print("\n正在运行随机森林对比...")
    rf = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)

    mae_rf = mean_absolute_error(y_test, y_pred_rf)
    rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))

    print("\n--- 随机森林结果 ---")
    print(f"MAE: {mae_rf:.4f}")
    print(f"RMSE: {rmse_rf:.4f}")

    print("\n--- 分析结论 ---")
    if rmse_nn < rmse_rf:
        print("神经网络在此任务上表现更好 (RMSE 更低)。")
    else:
        print("随机森林在此任务上表现更好 (RMSE 更低)。")

if __name__ == "__main__":
    run_m3()