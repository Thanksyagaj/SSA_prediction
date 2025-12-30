import pandas as pd
import numpy as np

# === Step 1: 读取原始数据和网格数据 ===
df_original = pd.read_csv("best_route_简化版_v3.csv")
df_grid = pd.read_csv("expand_grid_ssa.csv")  # 你刚才保存的模拟网格文件

# === Step 2: 为网格数据添加行号 ===
df_grid_with_index = df_grid.reset_index().rename(columns={'index': 'grid_row_index'})

# === Step 3: 定位原始9条路线在网格中的对应位置 ===
original_points = df_original[['OrganicLinker_amount', 'reaction_time_value', 'metal_amount']].round(2).values

matched_rows = []
for point in original_points:
    o, r, m = round(point[0], 2), point[1], round(point[2], 2)
    mask = (
        (df_grid_with_index['OrganicLinker_amount'].round(2) == o) &
        (df_grid_with_index['reaction_time_value'] == r) &
        (df_grid_with_index['metal_amount'].round(2) == m)
    )
    matched = df_grid_with_index[mask]
    if not matched.empty:
        matched_rows.append(matched)

# === Step 4: 合并结果并保存（可选） ===
matched_df = pd.concat(matched_rows, ignore_index=True)
matched_df.to_csv("matched_original_routes_in_grid.csv", index=False)

# === Step 5: 查看结果 ===
print(matched_df)
