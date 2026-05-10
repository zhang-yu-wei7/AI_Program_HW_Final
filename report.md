人机协作开发报告：纽约出租车数据分析系统
姓名：张宇威
日期：2026年5月10日
1. AI 交互日志
在本项目中，我采用了“人类主导架构，AI 填充细节”的开发模式。以下是按模块记录的关键交互与决策过程。
M1 模块：数据加载与清洗
Prompt: "编写一个 Python 函数 load_data，使用 Pandas 读取 parquet 文件。如果文件不存在，需打印错误提示。"
AI 输出: 提供了使用 os.path.exists 和 pd.read_parquet 的标准代码。
决策: 采用。代码逻辑标准且健壮。
修正: AI 初始代码未处理日期格式。我补充了 pd.to_datetime 的转换逻辑，以确保后续时间特征提取不会报错。
M2 模块：可视化分析
Prompt: "使用 Matplotlib 和 Seaborn 绘制出租车上下车时间的分布图，并保存为 PNG。"
AI 输出: 生成了绘图代码，但在保存文件时使用了默认路径。
错误案例:
现象: 运行代码后，控制台显示“图片已保存”，但在项目文件夹中找不到图片。
原因: AI 默认将图片保存到了运行时的临时目录，而不是项目中的 outputs 文件夹。
修正: 我手动修改了 save_fig 函数，加入了 os.path.join(BASE_DIR, 'outputs', ...) 的路径拼接逻辑，强制指定保存位置。
M3 模块：模型预测
Prompt: "构建一个神经网络模型预测车费，并对比随机森林算法。"
AI 输出: 使用了 TensorFlow/Keras 构建了一个全连接神经网络。
错误案例:
现象: 运行报错，提示 CUDA error 或显存不足。
原因: 我的电脑没有 NVIDIA 显卡，或者 TensorFlow 尝试调用 GPU 失败。
修正: 我在代码头部添加了环境变量配置 os.environ['CUDA_VISIBLE_DEVICES'] = '-1'，强制 AI 使用 CPU 进行推理，解决了报错。
M4 模块：人机交互界面
Prompt: "写一个主程序，根据用户输入展示不同的分析图片。"
错误案例:
现象: 输入“时间”时，程序提示 FileNotFoundError: [Errno 2] No such file or directory: '.../time_analysis.png'。
原因: AI 产生了“幻觉”。它假设 M2 生成的图片名为 time_analysis.png，但实际上 M2 代码中保存的文件名是 1_time_pattern.png。
修正: 我没有修改 M2 的文件名，而是修改了 M4 的代码，将查找的文件名硬编码修正为真实的文件名 1_time_pattern.png，实现了模块间的正确对接。
2. 三阶段对比：以“数据清洗”为例
为了分析 AI 对开发效率的影响，我选取了 M1 模块中的“数据清洗与特征工程”功能，对比了三种开发模式的差异。
版本 A：Native 版（独立手写）
代码形态:
data = pd.read_csv('data.csv') # 容易忘记 parquet 需要引擎
data = data.dropna() # 简单粗暴删除，可能丢失信息
hours = []
for t in data['time']:
    hours.append(int(t.split(':')[0]))
data['hour'] = hours
分析: 效率低，容易犯错（如忘记处理 Parquet 格式），且代码不够 Pythonic（如使用循环而非向量化操作）。
版本 B：Prompt 版（AI 辅助）
Prompt: "帮我写一段代码，清洗数据，提取时间的小时数。"
代码形态:
def clean_data(df):
    df = df.dropna(subset=['total_amount'])
    df['pickup_hour'] = pd.to_datetime(df['tpep_pickup_datetime']).dt.hour
    return df
分析: 效率极高。AI 直接给出了 dt.hour 这种高效的向量化写法，比我手写的循环快得多。但我需要自己把这段代码复制粘贴到我的主程序中。
版本 C：Vibe 版（对话驱动/全权委托）
交互: "我要做一个出租车分析项目，帮我搞定数据清洗部分，要能处理缺失值和异常值。"
代码形态: AI 直接生成了包含 load_data、clean_and_feature_engineering 以及 if __name__ == "__main__" 测试逻辑的完整脚本。
分析: 速度最快，但理解深度最浅。AI 可能会默认一些我不需要的清洗规则（比如自动删除所有负数），如果我不仔细检查，可能会误删有效数据（例如某些特定场景下的负数可能代表退款，需特殊处理）。
总结: 在本次作业中，我主要采用了 Prompt 版。因为项目逻辑较复杂，完全依赖 Vibe 模式容易导致模块间接口不一致（如文件名错误），而 Native 模式则效率太低。
3. 反思：AI 工具的能力边界
通过本次作业，我对 AI 编程助手有了新的认识：
AI 是“博学的健忘症患者”：它精通语法、算法和库的用法（如 TensorFlow 的 API 调用），能瞬间写出我需要查很久文档的代码。但它没有“记忆”，它不知道我在 M2 模块里把文件命名为了 1_time_pattern.png，因此在写 M4 时它会凭空捏造一个名字。这告诉我，人类必须充当“架构师”和“连接器”，负责维护项目的一致性和上下文。
环境感知是短板：AI 无法感知我的硬件环境（是否有 GPU）或文件目录结构。它生成的代码往往是在“真空”环境中运行的理想代码。在实际运行前，必须有人类进行“落地”调整（如设置 CUDA_VISIBLE_DEVICES 或修正文件路径）。
Debug 能力甚至强于写代码能力：当我把报错信息（如 FileNotFoundError）发给 AI 时，它能迅速定位问题并给出修正方案。在本次开发中，“让 AI 写代码 -> 报错 -> 让 AI 改错” 的循环效率，远高于“自己思考 -> 自己写代码”。
综上所述，AI 极大地降低了编程的门槛和重复劳动的成本，但它并没有取代程序员。相反，它对程序员的代码审查能力和系统设计能力提出了更高的要求。

