import os
import warnings
import pandas as pd

# --- 1. 环境配置 ---
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# --- 2. 导入必要模块 ---
# 注意：这里的路径引用假设 m4_interface.py 在 src 文件夹内
from m1_data import load_data, clean_and_feature_engineering
from m3_model import run_m3

# --- 3. 路径配置 ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 这里的 .. 表示退回到项目根目录，再进入 outputs
OUTPUT_DIR = os.path.join(BASE_DIR, '..', 'outputs')

# --- 4. 数据加载 ---
print(">>> 系统初始化中...")
# 同样注意数据路径
file_path = os.path.join(BASE_DIR, '..', 'data', 'yellow_tripdata_2023-01.parquet')

try:
    df = load_data(file_path)
    df = clean_and_feature_engineering(df)
    # 为了演示流畅，限制数据量
    df = df.head(5000)
    print(">>> 数据加载完成！共 {} 条记录。".format(len(df)))
except Exception as e:
    print("!!! 数据加载失败，请检查路径: {}".format(e))
    df = pd.DataFrame() # 创建一个空表防止程序崩溃

print("-" * 30)

# --- 5. 辅助函数：展示图片 ---
def show_plot(image_name):
    path = os.path.join(OUTPUT_DIR, image_name)
    if os.path.exists(path):
        print("    [系统] 正在打开图片: {}".format(image_name))
        os.startfile(path)
    else:
        # 如果找不到，打印出它实际去哪个路径找了，方便你调试
        print("    [错误] 图片未找到！尝试寻找路径: {}".format(path))

# --- 6. 核心问答循环 ---
def run_m4():
    while True:
        print("\n请输入问题 (输入 q 退出):")
        user_input = input(">>> ")

        if user_input == 'q':
            print(">>> 再见！")
            break

        # --- 逻辑 1: 基础统计 ---
        elif "多少" in user_input or "统计" in user_input or "数据量" in user_input:
            if len(df) > 0:
                count = len(df)
                avg_dist = df['trip_distance'].mean()
                print("    当前数据集共有 {} 条订单".format(count))
                print("    平均行程距离为 {:.2f} 英里".format(avg_dist))
            else:
                print("    数据未加载。")

        # --- 逻辑 2: 时段分析  ---
        elif "时段" in user_input or "时间" in user_input or "几点" in user_input or "高峰" in user_input:
            print("    正在分析打车高峰时段...")
            # 对应截图中的 1_time_pattern.png
            show_plot("1_time_pattern.png")

        # --- 逻辑 3: 区域排名  ---
        elif "区域" in user_input or "排名" in user_input or "地点" in user_input or "热门" in user_input:
            print("    正在分析热门上车区域...")
            # 对应截图中的 2_location_heatmap.png
            show_plot("2_location_heatmap.png")

        # --- 逻辑 4: 费用分析  ---
        elif "费用" in user_input or "价格" in user_input or "多少钱" in user_input or "分析" in user_input:
            print("    正在分析费用情况...")
            # 对应截图中的 3_fare_analysis.png
            show_plot("3_fare_analysis.png")

        # --- 逻辑 5: 乘客与费用关系  ---
        elif "乘客" in user_input:
            print("    正在分析乘客数量与费用的关系...")
            # 对应截图中的 4_insight_passenger_fare.png
            show_plot("4_insight_passenger_fare.png")

        # --- 逻辑 6: 模型预测 ---
        elif "预测" in user_input or "模型" in user_input or "神经网络" in user_input or "训练" in user_input:
            print("    正在调用神经网络模型进行训练和预测...")
            run_m3()

        # --- 逻辑 7: 默认回复 ---
        else:
            print("    抱歉，我不太明白。你可以试着问：")
            print("    - 有多少条数据？")
            print("    - 哪个时段打车人多？")
            print("    - 哪个区域排名最高？")
            print("    - 费用分析")
            print("    - 运行模型预测")

if __name__ == "__main__":
    run_m4()