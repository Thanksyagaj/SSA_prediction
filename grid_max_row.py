import pandas as pd

# === 设置文件路径和目标列名 ===
file_path = "expand_grid_ssa(Round_2_5_points_using_modulator).xlsx"  # 可以是 .xlsx 或 .csv
target_column = "SSA_pred"   # 例如：'SSA_pred'

# === 读取文件（自动识别格式）===
if file_path.endswith(".csv"):
    df = pd.read_csv(file_path)
else:
    df = pd.read_excel(file_path)

# === 查找最大值所在的整行 ===
max_idx = df[target_column].idxmax()      # 最大值对应的索引
max_row = df.loc[max_idx]                 # 获取该行

# === 输出结果 ===
print("最大值所在行：")
print(max_row)

# === 可选：保存为新文件 ===
max_row.to_frame().T.to_excel("max_value_row.xlsx", index=False)
