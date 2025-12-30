import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import norm
import optuna

# === 1. 加载数据 ===
data = pd.read_csv('uio66_few_shot_v4/model_input_new_data_filter_container_v2.csv')
X_df = data.iloc[:, 1:].drop(columns=['SSA'], errors='ignore').apply(pd.to_numeric, errors='coerce')
X_df = X_df.fillna(-20)
y = data['SSA'].values.astype(np.float32)

# 标准化特征
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_df.astype(np.float32))

# === 2. 模型训练 ===
def train_model(X, y, params):
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        **params
    )
    model.fit(X, y)
    return model

# === 3. 交叉验证 ===
def k_fold_model(model, X, y, kf):
    r2_scores = []
    rmse_scores = []
    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        r2_scores.append(r2_score(y_test, y_pred))
        rmse_scores.append(np.sqrt(mean_squared_error(y_test, y_pred)))

    return np.mean(r2_scores), np.mean(rmse_scores)

# === 4. Optuna 超参数优化 ===
def optimize_model(X, y, kf):
    def objective(trial):
        param = {
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
            'max_features': trial.suggest_categorical('max_features', [1, 'sqrt', 'log2', 0.5, 0.8]),
            'max_samples': trial.suggest_float('max_samples', 0.5, 1.0),
            'min_impurity_decrease': trial.suggest_float('min_impurity_decrease', 0.0, 0.1),
        }
        model = train_model(X, y, param)
        r2, _ = k_fold_model(model, X, y, kf)
        return r2

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=50)
    return study.best_params

# === 5. 样本级采集函数 ===
def compute_acquisition_functions(model, X_scaled, y_best):
    all_tree_preds = np.stack([tree.predict(X_scaled) for tree in model.estimators_], axis=1)
    mean_preds = np.mean(all_tree_preds, axis=1)
    std_preds = np.std(all_tree_preds, axis=1)

    ei = (mean_preds - y_best) - 1.96 * std_preds
    pi = norm.cdf((mean_preds - y_best) / (std_preds + 1e-8))
    ucb = mean_preds + 1.96 * std_preds

    return ei, pi, ucb, mean_preds, std_preds

def select_top_routes_distinct(X_df, scores_dict, pred_mean, pred_std, top_n=3):
    used_indices = set()
    top_routes = []
    ssa_preds = []
    ssa_stds = []
    route_names = []

    for key, scores in scores_dict.items():
        available = [i for i in np.argsort(scores)[::-1] if i not in used_indices]
        selected = available[:top_n]

        for idx_rank, i in enumerate(selected):
            top_routes.append(X_df.iloc[i])
            ssa_preds.append(pred_mean[i])
            ssa_stds.append(pred_std[i])
            route_names.append(f"{key}_top{idx_rank+1}")
            used_indices.add(i)

    routes_df = pd.DataFrame(top_routes).reset_index(drop=True)
    routes_df['SSA_pred'] = ssa_preds
    routes_df['SSA_std'] = ssa_stds
    routes_df.index = route_names
    return routes_df


# === 7. 主流程 ===
kf = KFold(n_splits=35, shuffle=True, random_state=42)

print("开始优化超参数...")
best_params = optimize_model(X_scaled, y, kf)
print("最优参数:", best_params)

final_model = train_model(X_scaled, y, best_params)
r2_avg, rmse_avg = k_fold_model(final_model, X_scaled, y, kf)
print(f"\n10折交叉验证平均 R²: {r2_avg:.4f}")
print(f"10折交叉验证平均 RMSE: {rmse_avg:.4f}")

# === 8. 获取采集函数得分并选 Top 路线（无重复） ===
y_best = np.max(y)
ei_scores, pi_scores, ucb_scores, mean_preds, std_preds = compute_acquisition_functions(final_model, X_scaled, y_best)

scores_dict = {
    "EI": ei_scores,
    "PI": pi_scores,
    "UCB": ucb_scores
}

top_routes = select_top_routes_distinct(X_df, scores_dict, mean_preds, std_preds, top_n=3)

# 保持整数特征精度
int_columns = X_df.columns[(X_df.dtypes == 'int64') | ((X_df % 1 == 0).all())]
top_routes[int_columns] = top_routes[int_columns].round().astype(int)

top_routes.to_csv('uio66_zero_shot_v4/best_route_filter_container_zero_shot.csv')
print("\n已成功保存至 best_route.csv！")

