import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm
import optuna

# === 1. 加载数据 ===
data = pd.read_csv('uio66_few_shot_v4/model_input_new_data_filter_container.csv')  # 替换为实际路径
X = data.iloc[:, 1:].fillna(-1).drop(columns=['SSA'])  # 特征
# X = data.iloc[:, 1:].fillna(data.mean()).drop(columns=['SSA'])
y = data['SSA'].values.astype(np.float32)  # 标签

# 标准化
scaler = StandardScaler()
X = scaler.fit_transform(X.astype(np.float32))

# 10折交叉验证器
kf = KFold(n_splits=10, shuffle=True, random_state=42)

# === 2. 构建模型 ===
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
def k_fold_model(model, X, y, kf, return_all=False):
    r2_scores = []
    rmse_scores = []
    test_actual, test_pred = [], []
    train_actual, train_pred = [], []

    for train_index, test_index in kf.split(X):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]

        model.fit(X_train, y_train)
        pred_test = model.predict(X_test)
        pred_train = model.predict(X_train)

        r2_scores.append(r2_score(y_test, pred_test))
        rmse_scores.append(np.sqrt(mean_squared_error(y_test, pred_test)))

        if return_all:
            test_actual.extend(y_test)
            test_pred.extend(pred_test)
            train_actual.extend(y_train)
            train_pred.extend(pred_train)

    if return_all:
        return r2_scores, rmse_scores, test_actual, test_pred, train_actual, train_pred
    else:
        return np.mean(r2_scores)

# === 4. Optuna 优化超参数 ===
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
        return k_fold_model(model, X, y, kf)

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=100)
    return study.best_params

# === 5. 采集函数 ===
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

# === 6. 主流程 ===
print("开始优化超参数...")
best_params = optimize_model(X, y, kf)
print("最优参数:", best_params)

# 用最优参数训练最终模型
final_model = train_model(X, y, best_params)

# 输出交叉验证平均 R² 和 RMSE
r2_scores, rmse_scores, *_ = k_fold_model(final_model, X, y, kf, return_all=True)
print(f"10折交叉验证平均 R²: {np.mean(r2_scores):.4f}")
print(f"10折交叉验证平均 RMSE: {np.mean(rmse_scores):.4f}")

# 计算采集函数得分
y_best = np.max(y)
ei_scores = compute_ei(final_model, X, y_best)
pi_scores = compute_pi(final_model, X, y_best)
ucb_scores = compute_ucb(final_model, X)

# 选出最优路线（从原始 DataFrame 里取）
X_df_original = data.iloc[:, 1:].drop(columns=['SSA'])

top_ei = select_top_routes(X_df_original, ei_scores, top_n=3)
top_pi = select_top_routes(X_df_original, pi_scores, top_n=3)
top_ucb = select_top_routes(X_df_original, ucb_scores, top_n=3)

top_routes = pd.concat([top_ei, top_pi, top_ucb])

# 输出结果
print("\n=== 推荐的 Top-9 合成路线（每个采集函数 Top-3） ===")
print(top_routes)
