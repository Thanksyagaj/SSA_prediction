import pandas as pd

# 文件路径
remain_path = "uio66_few_shot_v4/model_input_filtered.csv"
filter_path = "uio66_few_shot_v4/model_input_filter.csv"

# 读取两个 CSV 文件
remain_df = pd.read_csv(remain_path)
filter_df = pd.read_csv(filter_path)

# 获取第一列的列名作为唯一标识符
identifier_col = remain_df.columns[0]

# 保留 remain_df 中不在 filter_df 中的行
diff_df = remain_df[~remain_df[identifier_col].isin(filter_df[identifier_col])]

# 输出结果（可选：保存为新文件）
output_path = "uio66_few_shot_v4/model_input_diff.csv"
diff_df.to_csv(output_path, index=False)
print(f"差集表格已保存至: {output_path}")


