import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import norm
import optuna

# Step 1: 加载数据并处理缺失
data = pd.read_csv('uio66_few_shot_v4/model_input_new_data_remain_container.csv')  # 替换为实际路径
X_full = data.iloc[:, 1:].drop(columns=['SSA'], errors='ignore').apply(pd.to_numeric, errors='coerce')
y = data['SSA'].values.astype(np.float32)
X_full = X_full.fillna(X_full.mean())

# Step 2: 用随机森林筛选前20重要特征
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_full)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_scaled, y)
importances = rf_model.feature_importances_
feature_names = X_full.columns
sorted_idx = np.argsort(importances)[::-1]
top_features = feature_names[sorted_idx[:20]]
X_top = X_full[top_features].copy()

# Step 3: 用Optuna调参
X = StandardScaler().fit_transform(X_top.values.astype(np.float32))
kf = KFold(n_splits=10, shuffle=True, random_state=42)

def train_model(X, y, params):
    model = HistGradientBoostingRegressor(max_iter=100, random_state=42, **params)
    model.fit(X, y)
    return model

def k_fold_model(model, X, y, kf):
    r2_scores, rmse_scores = [], []
    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        r2_scores.append(r2_score(y_test, y_pred))
        rmse_scores.append(np.sqrt(mean_squared_error(y_test, y_pred)))
    return np.mean(r2_scores), np.mean(rmse_scores)

def optimize_model(X, y, kf):
    def objective(trial):
        params = {
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 10, 100),
            'l2_regularization': trial.suggest_float('l2_regularization', 0.0, 10.0),
        }
        model = train_model(X, y, params)
        r2, _ = k_fold_model(model, X, y, kf)
        return r2

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=30)
    return study.best_params

print("开始调参...")
best_params = optimize_model(X, y, kf)
print("最优参数:", best_params)

# Step 4: 训练最终模型并评估
final_model = train_model(X, y, best_params)
avg_r2, avg_rmse = k_fold_model(final_model, X, y, kf)
print(f"\n10折交叉验证平均 R²: {avg_r2:.4f}")
print(f"10折交叉验证平均 RMSE: {avg_rmse:.4f}")

# Step 5: 推荐路线计算 EI, PI, UCB
def compute_ei(model, X, y_best):
    y_pred = model.predict(X)
    y_std = np.std(y_pred)
    return (y_pred - y_best) - 1.96 * y_std

def compute_pi(model, X, y_best):
    y_pred = model.predict(X)
    y_std = np.std(y_pred)
    return norm.cdf((y_pred - y_best) / y_std)

def compute_ucb(model, X):
    y_pred = model.predict(X)
    y_std = np.std(y_pred)
    return y_pred + 1.96 * y_std

def select_top_routes(X_original, scores, top_n=3):
    sorted_idx = np.argsort(scores)[::-1]
    return X_original.iloc[sorted_idx[:top_n]]

# 原始未标准化数据（用于输出推荐参数）
X_original = X_top.copy()
y_best = np.max(y)

ei_scores = compute_ei(final_model, X, y_best)
pi_scores = compute_pi(final_model, X, y_best)
ucb_scores = compute_ucb(final_model, X)

top_ei = select_top_routes(X_original, ei_scores, top_n=3)
top_pi = select_top_routes(X_original, pi_scores, top_n=3)
top_ucb = select_top_routes(X_original, ucb_scores, top_n=3)

top_routes = pd.concat([top_ei, top_pi, top_ucb])
top_routes.reset_index(drop=True, inplace=True)

# Step 6: 输出推荐路线
print("\n=== Top 9 推荐路线（各采集函数Top-3） ===")
print(top_routes)
