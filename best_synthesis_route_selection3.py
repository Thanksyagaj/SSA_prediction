import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score
import lightgbm as lgb
from scipy.stats import norm

# 1. 加载数据
data = pd.read_csv("uio66_few_shot_v4/model_input_new_data_filter_container_v2.csv")  # ← 替换为你的路径
X_df = data.drop(columns=['SSA', 'mof_identifier'], errors='ignore')

y = data['SSA'].values.astype(np.float32)

# LightGBM 自动处理缺失值，无需填充

# 2. K折交叉验证
def k_fold_model(params, X, y, k=10):
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    r2_scores, rmse_scores = [], []
    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        model = lgb.LGBMRegressor(n_estimators=100, random_state=42, **params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        r2_scores.append(r2_score(y_test, y_pred))
        rmse_scores.append(np.sqrt(mean_squared_error(y_test, y_pred)))
    return np.mean(r2_scores), np.mean(rmse_scores)

# 3. 多模型集成输出均值和方差
def ensemble_predictions(X, y, base_params, n_models=10):
    preds = []
    for seed in range(n_models):
        model = lgb.LGBMRegressor(n_estimators=100, random_state=seed, **base_params)
        model.fit(X, y)
        preds.append(model.predict(X))
    preds = np.stack(preds)
    return np.mean(preds, axis=0), np.std(preds, axis=0)

# 4. 采集函数计算
def compute_acquisition(mean_pred, std_pred, y_best):
    ei = (mean_pred - y_best) - 1.96 * std_pred
    pi = norm.cdf((mean_pred - y_best) / (std_pred + 1e-8))
    ucb = mean_pred + 1.96 * std_pred
    return ei, pi, ucb

# 5. 不重复推荐路线
def select_top_routes_distinct(X_df, scores_dict, mean_preds, std_preds, top_n=3):
    used_indices = set()
    top_routes, ssa_preds, ssa_stds, route_names = [], [], [], []
    for key, scores in scores_dict.items():
        available = [i for i in np.argsort(scores)[::-1] if i not in used_indices]
        selected = available[:top_n]
        for rank, i in enumerate(selected):
            top_routes.append(X_df.iloc[i])
            ssa_preds.append(mean_preds[i])
            ssa_stds.append(std_preds[i])
            route_names.append(f"{key}_top{rank+1}")
            used_indices.add(i)
    routes_df = pd.DataFrame(top_routes).reset_index(drop=True)
    routes_df['SSA_pred'] = ssa_preds
    routes_df['SSA_std'] = ssa_stds
    routes_df.index = route_names
    return routes_df

# 6. 执行主流程
best_params = {
    "max_depth": 6,
    "learning_rate": 0.05,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 1.0
}

r2_avg, rmse_avg = k_fold_model(best_params, X_df, y)
mean_preds, std_preds = ensemble_predictions(X_df, y, best_params)
y_best = np.max(y)
ei, pi, ucb = compute_acquisition(mean_preds, std_preds, y_best)

scores_dict = {"EI": ei, "PI": pi, "UCB": ucb}
top_routes = select_top_routes_distinct(X_df, scores_dict, mean_preds, std_preds)

# 保存推荐结果
top_routes.to_csv("best_route_lgbm.csv")
print(f"✅ 已保存至 best_route_lgbm.csv")
print(f"📈 10折交叉验证 R²: {r2_avg:.4f}, RMSE: {rmse_avg:.4f}")
