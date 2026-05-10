import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from m1_data import load_data, clean_and_feature_engineering

# --- 1. 路径与配置 ---
# 设置保存路径为 src 的上一级目录下的 outputs
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 绘图设置
sns.set(style="whitegrid")
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def save_fig(name):
    path = os.path.join(OUTPUT_DIR, f"{name}.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存: {path}")

# --- 2. 主程序 ---
if __name__ == "__main__":
    # 2.1 加载数据
    data_path = os.path.join(BASE_DIR, "data", "yellow_tripdata_2023-01.parquet")
    df = load_data(data_path)
    if df is None:
        exit()

    # 2.2 清洗数据 (调用 M1)
    df = clean_and_feature_engineering(df)

    # 2.3 【关键修复】M1未计算时长，这里手动计算
    print("\n正在计算行程时长...")
    if 'tpep_pickup_datetime' in df.columns and 'tpep_dropoff_datetime' in df.columns:
        # 确保时间格式
        df['tpep_pickup_datetime'] = pd.to_datetime(df['tpep_pickup_datetime'])
        df['tpep_dropoff_datetime'] = pd.to_datetime(df['tpep_dropoff_datetime'])
        # 计算时长（分钟）
        df['trip_duration'] = (df['tpep_dropoff_datetime'] - df['tpep_pickup_datetime']).dt.total_seconds() / 60
        # 去除异常时长（小于0或大于24小时的极端值）
        df = df[(df['trip_duration'] > 0) & (df['trip_duration'] < 1440)]
        print("行程时长计算完成。")
    else:
        print("警告：缺少时间列，无法计算时长。")

    print("\n开始绘图分析...")

    # --- 3. 绘图任务 ---

    # 图1：时间模式 (上下车时间分布)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    sns.histplot(df['pickup_hour'], bins=24, kde=False, color='skyblue')
    plt.title('Pickup Hour Distribution')
    plt.xlabel('Hour of Day')

    plt.subplot(1, 2, 2)
    sns.histplot(df['pickup_dayofweek'], bins=7, kde=False, color='salmon')
    plt.title('Pickup Day of Week Distribution')
    plt.xlabel('Day of Week (0=Mon)')
    plt.tight_layout()
    save_fig("1_time_pattern")

    # 图2：地点热力 (上车地点 Top 10)
    plt.figure(figsize=(10, 6))
    top_locations = df['PULocationID'].value_counts().head(10).index
    # 修复 Seaborn 警告：使用 color 代替 palette
    sns.countplot(data=df[df['PULocationID'].isin(top_locations)],
                  y='PULocationID',
                  order=top_locations,
                  color='#a6cee3')
    plt.title('Top 10 Pickup Locations')
    plt.xlabel('Count')
    plt.ylabel('Location ID')
    plt.tight_layout()
    save_fig("2_location_heatmap")

    # 图3：费用分析 (车费分布)
    plt.figure(figsize=(10, 6))
    # 限制金额范围以便观察（去除极值）
    df_fare = df[df['fare_amount'] < 100]
    sns.histplot(df_fare['fare_amount'], bins=50, color='green', alpha=0.7)
    plt.title('Fare Amount Distribution (<$100)')
    plt.xlabel('Fare Amount ($)')
    plt.ylabel('Frequency')
    plt.tight_layout()
    save_fig("3_fare_analysis")

    # 图4：乘客与费用关系 (箱线图)
    plt.figure(figsize=(10, 6))
    # 限制乘客数量范围以便观察
    df_pass = df[(df['passenger_count'] > 0) & (df['passenger_count'] <= 6)]
    # 修复 Seaborn 警告：使用 color
    sns.boxplot(data=df_pass, x='passenger_count', y='total_amount', color='#fdbf6f')
    plt.title('Total Amount by Passenger Count')
    plt.xlabel('Passenger Count')
    plt.ylabel('Total Amount ($)')
    plt.tight_layout()
    save_fig("4_insight_passenger_fare")

    print("\n 所有分析完成！")