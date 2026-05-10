import os
import pandas as pd

def load_data(file_path):
    """
    1. 加载数据
    """
    if not os.path.exists(file_path):
        print(f"错误：找不到文件 {file_path}")
        return None

    try:
        print(f"正在读取数据: {file_path} ...")
        df = pd.read_parquet(file_path)
        print("数据读取成功！")
        return df
    except Exception as e:
        print(f"读取文件时出错: {e}")
        return None

def generate_quality_report(df):
    """
    2. 生成数据质量报告 (缺失率、异常值)
    """
    print("\n--- 正在生成数据质量报告 ---")

    # 2.1 缺失率统计
    print("\n[缺失率统计]:")
    missing_rate = df.isnull().mean() * 100
    # 只显示有缺失值的列
    missing_rate = missing_rate[missing_rate > 0]
    if missing_rate.empty:
        print("所有列均无缺失值。")
    else:
        print(missing_rate)

    # 2.2 异常值统计 (简单示例：检查负数车费)
    print("\n[异常值统计]:")
    if 'total_amount' in df.columns:
        negative_fare_count = (df['total_amount'] < 0).sum()
        print(f"总费用(total_amount)小于0的记录数: {negative_fare_count}")

def clean_and_feature_engineering(df):
    """
    3. 数据清洗与特征工程
    """
    print("\n--- 正在进行数据清洗与特征工程 ---")
    df = df.copy()

    # 3.1 清洗：去除无效数据 (例如总费用小于等于0的订单)
    if 'total_amount' in df.columns:
        initial_count = len(df)
        df = df[df['total_amount'] > 0]
        print(f"已移除 {initial_count - len(df)} 条总费用异常的记录。")

    # 3.2 特征工程：处理时间
    if 'tpep_pickup_datetime' in df.columns:
        # 确保时间列是 datetime 格式
        df['tpep_pickup_datetime'] = pd.to_datetime(df['tpep_pickup_datetime'])
        # 提取小时
        df['pickup_hour'] = df['tpep_pickup_datetime'].dt.hour
        # 提取星期几 (0=周一, 6=周日)
        df['pickup_dayofweek'] = df['tpep_pickup_datetime'].dt.dayofweek

    # 3.3 特征工程：处理分类变量 (示例)
    if 'RatecodeID' in df.columns:
        df['RatecodeID'] = df['RatecodeID'].astype(str)

    print("清洗与特征工程完成。")
    return df

# --- 本地测试入口 ---
if __name__ == "__main__":
    # 1. 自动计算文件的绝对路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(current_dir, "..", "data", "yellow_tripdata_2023-01.parquet")

    # 2. 打印路径用于确认
    print(f"当前尝试读取的路径: {path}")

    # 3. 执行加载
    data = load_data(path)

    if data is not None:
        # 4. 生成报告
        generate_quality_report(data)

        # 5. 清洗与特征工程
        processed_data = clean_and_feature_engineering(data)

        # 6. 打印最终结果预览
        print("\n--- 最终处理后的数据预览 (前5行) ---")
        print(processed_data.head())