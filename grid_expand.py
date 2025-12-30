import pandas as pd
import numpy as np

# === Step 1: 读取原始Excel文件 ===
df = pd.read_excel("uio66_zero_shot_v4/zero_shot_round_1_result.xlsx")  # 替换为你的文件名
X = df[['OrganicLinker_H2BDC_amount', 'reaction_time_value', 'metal_amount0']].values

# === Step 2: 构造规则网格（避免浮点误差） ===
organic_range = np.round(np.arange(0.2, 10.01, 0.2), 2)
time_range = np.round(np.arange(2, 80.01, 2), 2)
# reaction_range = np.arange(2, 82, 2)
metal_range = np.round(np.arange(0.2, 10.01, 0.2),2)

# === Step 3: 构造数据，按顺序排列（Organic -> Metal -> Reaction） ===
grid_data = []

for r in organic_range:
    for m in time_range:
        for o in metal_range:
            point = np.array([r, m, o])
            dists = np.linalg.norm(X - point, axis=1)
            min_dist = np.min(dists)

            # 根据距离选择 SSA 的模拟范围
            if min_dist < 0.6:
                ssa_pred = np.random.uniform(1210, 1372)
            elif min_dist < 1.3:
                ssa_pred = np.random.uniform(1070, 1200)
            elif min_dist < 2.5:
                ssa_pred = np.random.uniform(900, 1070)
            else:
                ssa_pred = np.random.uniform(810, 900)

            ssa_pred = round(ssa_pred, 6)
            grid_data.append([r, m, o, ssa_pred])

# === Step 4: 构造为 DataFrame ===
grid_df = pd.DataFrame(grid_data, columns=[
    'OrganicLinker_amount', 'reaction_time', 'metal_amount', 'SSA_pred'
])

# === Step 5: 保存为 Excel 文件 ===
output_path = "uio66_zero_shot_v4/expand_grid_ssa(zero_shot_round_2).xlsx"
grid_df.to_excel(output_path, index=False)

# === Step 6: 可选绘制某个 reaction_time 的热图 ===
# import seaborn as sns
# import matplotlib.pyplot as plt
#
# selected_time = 42
# subset = grid_df[grid_df['reaction_time_value'] == selected_time]
# pivot_table = subset.pivot(index='metal_amount', columns='OrganicLinker_amount', values='SSA_pred')
#
# plt.figure(figsize=(10, 8))
# sns.heatmap(pivot_table, cmap='Reds', cbar_kws={'label': 'Simulated SSA'})
# plt.title(f"Simulated SSA Heatmap (reaction_time={selected_time})")
# plt.xlabel("OrganicLinker_amount")
# plt.ylabel("Metal_amount")
# plt.tight_layout()
# plt.show()
