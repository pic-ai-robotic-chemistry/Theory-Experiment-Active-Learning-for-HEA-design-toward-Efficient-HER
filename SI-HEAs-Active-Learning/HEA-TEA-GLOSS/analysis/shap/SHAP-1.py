import os
import itertools
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import xgboost as xgb
import lightgbm as lgb
import shap
try:
    import ternary
except ModuleNotFoundError:
    ternary = None
import warnings
try:
    import statsmodels.api as sm
except ModuleNotFoundError:
    class _FallbackNonparametric:
        @staticmethod
        def lowess(endog, exog, frac=0.2):
            exog = np.asarray(exog, dtype=float)
            endog = np.asarray(endog, dtype=float)
            order = np.argsort(exog)
            x_sorted = exog[order]
            y_sorted = endog[order]
            window = max(3, int(np.ceil(len(y_sorted) * frac)))
            if window % 2 == 0:
                window += 1
            pad = window // 2
            y_padded = np.pad(y_sorted, (pad, pad), mode='edge')
            kernel = np.ones(window) / window
            y_smooth = np.convolve(y_padded, kernel, mode='valid')
            return np.column_stack((x_sorted, y_smooth))

    class _FallbackStatsModels:
        nonparametric = _FallbackNonparametric()

    sm = _FallbackStatsModels()
    print("    Info: statsmodels is not installed; using moving-average fallback trend lines.")
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.patheffects as pe
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

_original_dataframe_to_csv = pd.DataFrame.to_csv
def _to_csv_with_parent_dir(self, path_or_buf=None, *args, **kwargs):
    if isinstance(path_or_buf, (str, os.PathLike)):
        parent_dir = os.path.dirname(os.path.abspath(os.fspath(path_or_buf)))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
    return _original_dataframe_to_csv(self, path_or_buf, *args, **kwargs)
pd.DataFrame.to_csv = _to_csv_with_parent_dir


base_dir = os.path.join(SCRIPT_DIR, "12-use-figures")
dirs = {
    "1_R2_Optimization": f"{base_dir}/1_R2_Optimization",
    "2_CV_Evaluation": f"{base_dir}/2_CV_Evaluation",
    "3_4_Single_Element": f"{base_dir}/3_4_Single_Element",
    "5_Spearman_All": f"{base_dir}/5_Spearman_All",
    "6_7_9_SHAP_Global": f"{base_dir}/6_7_9_SHAP_Global",
    "8_SHAP_Dependence": f"{base_dir}/8_SHAP_Dependence",
    "8b_SHAP_Dep_PredSpace": f"{base_dir}/8b_SHAP_Dep_PredSpace",
    "8c_SHAP_2D_Content": f"{base_dir}/8c_SHAP_2D_Content",
    "10_12_Optimal_Batch": f"{base_dir}/10_12_Optimal_Batch",
    "11_Ternary_Analysis": f"{base_dir}/11_Ternary_Analysis"
}
for d in dirs.values(): os.makedirs(d, exist_ok=True)
csv_base = f"{base_dir}/CSV_AllData"
os.makedirs(csv_base, exist_ok=True)


plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 14
plt.rcParams['figure.dpi'] = 600 
plt.rcParams['savefig.bbox'] = 'tight'


UNIFIED_FIGSIZE = (8, 6)
UNIFIED_TITLE_SIZE = 18
UNIFIED_LABEL_SIZE = 16
UNIFIED_TICK_SIZE = 14

MARGINS = {'left': 0.2, 'right': 0.85, 'top': 0.90, 'bottom': 0.15}


plt.rcParams['figure.figsize'] = UNIFIED_FIGSIZE
plt.rcParams['axes.titlesize'] = UNIFIED_TITLE_SIZE
plt.rcParams['axes.labelsize'] = UNIFIED_LABEL_SIZE
plt.rcParams['xtick.labelsize'] = UNIFIED_TICK_SIZE
plt.rcParams['ytick.labelsize'] = UNIFIED_TICK_SIZE


for _sp in ['top', 'bottom', 'left', 'right']:
    plt.rcParams[f'axes.spines.{_sp}'] = True
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['axes.edgecolor'] = 'black'

def style_ax(ax):
    """Apply a unified publication-style axis format."""
    for spine in ['top', 'bottom', 'left', 'right']:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_linewidth(1.5)
        ax.spines[spine].set_color('black')
    ax.tick_params(direction='in', top=True, right=True)

def plot_2d_content_shap_dependence(data_X, data_shap_values, out_dir, csv_path, file_prefix, title_prefix):
    """Plot element-content vs element-content maps colored by SHAP of the x element."""
    data_X = data_X[features].reset_index(drop=True)
    data_shap_values = np.asarray(data_shap_values)
    csv_rows = []

    for fi, x_elem in enumerate(features):
        shap_x = data_shap_values[:, fi]
        shap_abs_max = np.nanmax(np.abs(shap_x))
        if not np.isfinite(shap_abs_max) or shap_abs_max == 0:
            shap_abs_max = 1.0
        norm = TwoSlopeNorm(vmin=-shap_abs_max, vcenter=0, vmax=shap_abs_max)

        for y_elem in features:
            if y_elem == x_elem:
                continue

            x_pct = data_X[x_elem].values * 100.0
            y_pct = data_X[y_elem].values * 100.0

            fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
            style_ax(ax)
            sc = ax.scatter(
                x_pct, y_pct, c=shap_x, cmap='coolwarm', norm=norm,
                s=18, alpha=0.85, edgecolors='none', zorder=2
            )

            ax.set_xlim(5, 35)
            ax.set_ylim(5, 35)
            ax.set_xticks(np.arange(5, 36, 5))
            ax.set_yticks(np.arange(5, 36, 5))
            ax.grid(True, linestyle='--', linewidth=0.6, alpha=0.35, zorder=0)
            ax.set_title(f'{title_prefix}: {x_elem} vs {y_elem}', fontsize=UNIFIED_TITLE_SIZE, pad=10)
            ax.set_xlabel(f'{x_elem} content (%)', fontsize=UNIFIED_LABEL_SIZE)
            ax.set_ylabel(f'{y_elem} content (%)', fontsize=UNIFIED_LABEL_SIZE)

            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="4%", pad=0.15)
            cbar = plt.colorbar(sc, cax=cax)
            cbar.set_label(f'SHAP value of {x_elem} (mV)', fontsize=UNIFIED_LABEL_SIZE)
            cbar.ax.tick_params(labelsize=UNIFIED_TICK_SIZE)

            fig.set_size_inches(UNIFIED_FIGSIZE)
            fig.subplots_adjust(**MARGINS)
            plt.savefig(f'{out_dir}/{file_prefix}_{x_elem}_content_vs_{y_elem}_content_SHAP_{x_elem}.png', dpi=300)
            plt.close()

            pair_df = pd.DataFrame({
                'X_Element': x_elem,
                'Y_Element': y_elem,
                'X_Content_pct': x_pct,
                'Y_Content_pct': y_pct,
                f'SHAP_{x_elem}': shap_x
            })
            csv_rows.append(pair_df)

    if csv_rows:
        pd.concat(csv_rows, ignore_index=True).to_csv(csv_path, index=False, encoding='utf-8-sig')


print("Step: 0. Loading experimental data...")
df_exp = pd.read_csv(os.path.join(SCRIPT_DIR, 'Electrochemical Data.csv'))
features = ['Au', 'Cu', 'Pd', 'Pt', 'Ir']
target = 'Over Potential/mV'

df_exp = df_exp[features + [target]].apply(pd.to_numeric, errors='coerce').dropna().reset_index(drop=True)
X = df_exp[features]
y = df_exp[target]


print("Step: 1. Generating the constrained 5%-35% HEA composition space...")
def generate_strict_hea_space():
    space = []
    for a in range(5, 36):
        for b in range(5, 36):
            if 100 - a - b < 15 or 100 - a - b > 105: continue
            for c in range(5, 36):
                if 100 - a - b - c < 10 or 100 - a - b - c > 70: continue
                for d in range(5, 36):
                    e = 100 - a - b - c - d
                    if 5 <= e <= 35:
                        space.append([a/100.0, b/100.0, c/100.0, d/100.0, e/100.0])
    return pd.DataFrame(space, columns=features)

df_space = generate_strict_hea_space()
print(f"       Generated {len(df_space):,} physically constrained theoretical compositions.")


print("Step: 2. Starting automated hyperparameter optimization...")
param_grids = {
    'DecisionTree': {'max_depth': [5, 8, 12, None], 'min_samples_split': [2, 5, 10]},
    'RandomForest': {'n_estimators': [100, 200, 300], 'max_depth': [8, 12, None]},
    'GBDT': {'n_estimators': [100, 200, 300], 'learning_rate': [0.01, 0.05, 0.1], 'max_depth': [3, 5, 8]},
    'XGBoost': {'n_estimators': [100, 200, 300], 'learning_rate': [0.01, 0.05, 0.1], 'max_depth': [3, 5, 8]},
    'LightGBM': {'n_estimators': [100, 200, 300], 'learning_rate': [0.01, 0.05, 0.1], 'num_leaves': [15, 31, 63]}
}
base_models = {
    'DecisionTree': DecisionTreeRegressor(random_state=42),
    'RandomForest': RandomForestRegressor(random_state=42, n_jobs=-1),
    'GBDT': GradientBoostingRegressor(random_state=42),
    'XGBoost': xgb.XGBRegressor(random_state=42, n_jobs=-1),
    'LightGBM': lgb.LGBMRegressor(random_state=42, verbose=-1, n_jobs=-1)
}

best_estimators = {}
all_r2_data = []
for name, model in base_models.items():
    search = RandomizedSearchCV(model, param_grids[name], n_iter=10, cv=3, scoring='r2', random_state=42)
    search.fit(X, y)
    best_estimators[name] = search.best_estimator_
    


    from sklearn.base import clone
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model_for_plot = clone(search.best_estimator_)
    model_for_plot.fit(X_tr, y_tr)
    
    train_pred_y = model_for_plot.predict(X_tr)
    test_pred_y = model_for_plot.predict(X_te)
    
    train_r2 = r2_score(y_tr, train_pred_y)
    test_r2 = r2_score(y_te, test_pred_y)
    mae = np.mean(np.abs(y_te - test_pred_y))
    mse = mean_squared_error(y_te, test_pred_y)
    
    fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
    style_ax(ax)
    ax.scatter(y_tr, train_pred_y, color='#77BAFD', alpha=0.5, edgecolors='w', s=60, label='Train (80%)')
    ax.scatter(y_te, test_pred_y, color='#F39C12', alpha=0.8, edgecolors='w', s=60, label='Test (20%)')
    ax.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
    ax.set_title(f'{name}', fontsize=UNIFIED_TITLE_SIZE)
    ax.set_xlabel('Experimental OP (mV)', fontsize=UNIFIED_LABEL_SIZE)
    ax.set_ylabel('Predicted OP (mV)', fontsize=UNIFIED_LABEL_SIZE)
    ax.legend(loc='lower right', fontsize=12)
    

    text_str = f'Train $R^2$ = {train_r2:.3f}\nTest $R^2$ = {test_r2:.3f}\nTest MAE = {mae:.3f} mV\nTest MSE = {mse:.3f} mV²'
    ax.text(0.05, 0.95, text_str, transform=ax.transAxes, fontsize=14,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))
            
    fig.subplots_adjust(**MARGINS)
    plt.savefig(f'{dirs["1_R2_Optimization"]}/1_{name}_R2_Fit.png', dpi=300)
    plt.close()
    


    full_pred_y = search.predict(X)
    df_r2 = pd.DataFrame({'Experimental_OP_mV': y.values, 'Predicted_OP_mV': full_pred_y})
    df_r2.to_csv(f'{csv_base}/1_{name}_R2_Fit.csv', index=False, encoding='utf-8-sig')
    all_r2_data.append({
        'Model': name, 
        'Train_R2': train_r2, 
        'Test_R2_80_20': test_r2, 
        'MAE': mae, 
        'MSE': mse, 
        'RMSE': np.sqrt(mse)
    })
pd.DataFrame(all_r2_data).to_csv(f'{csv_base}/1_All_Models_R2_Summary.csv', index=False, encoding='utf-8-sig')


print("Step: 3. Performing five-fold cross-validation for model selection...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_rmse = {name: [] for name in best_estimators.keys()}
cv_r2 = {name: [] for name in best_estimators.keys()}
cv_mae = {name: [] for name in best_estimators.keys()}
cv_mse = {name: [] for name in best_estimators.keys()}
oof_preds = {name: np.zeros(len(X)) for name in best_estimators.keys()}

fold_idx = 1
for train_idx, test_idx in kf.split(X):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    for name, model in best_estimators.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        

        r2 = r2_score(y_test, preds)
        mse = mean_squared_error(y_test, preds)
        mae = np.mean(np.abs(y_test - preds))
        rmse = np.sqrt(mse)
        
        cv_rmse[name].append(rmse)
        cv_r2[name].append(r2)
        cv_mae[name].append(mae)
        cv_mse[name].append(mse)
        oof_preds[name][test_idx] = preds
        

        train_preds = model.predict(X_train)
        test_preds = preds
        
        train_r2 = r2_score(y_train, train_preds)
        test_r2 = r2_score(y_test, test_preds)
        test_mse = mean_squared_error(y_test, test_preds)
        test_mae = np.mean(np.abs(y_test - test_preds))
        
        fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
        style_ax(ax)
        ax.scatter(y_train, train_preds, color='#77BAFD', alpha=0.5, edgecolors='w', s=60, label='Train')
        ax.scatter(y_test, test_preds, color='#F39C12', alpha=0.8, edgecolors='w', s=60, label='Test')
        ax.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
        ax.set_title(f'{name} CV Fold {fold_idx} Fit', fontsize=UNIFIED_TITLE_SIZE)
        ax.set_xlabel('Experimental OP (mV)', fontsize=UNIFIED_LABEL_SIZE)
        ax.set_ylabel('Predicted OP (mV)', fontsize=UNIFIED_LABEL_SIZE)
        ax.legend(loc='lower right', fontsize=12)
        

        text_str = f'Train $R^2$ = {train_r2:.3f}\nTest $R^2$ = {test_r2:.3f}\nTest MAE = {test_mae:.3f} mV\nTest MSE = {test_mse:.3f} mV²'
        ax.text(0.05, 0.95, text_str, transform=ax.transAxes, fontsize=14,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))
                
        fig.subplots_adjust(**MARGINS)
        plt.savefig(f'{dirs["2_CV_Evaluation"]}/2b_{name}_Fold{fold_idx}_Scatter.png', dpi=300)
        plt.close()
    fold_idx += 1


fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
style_ax(ax)
sns.boxplot(data=pd.DataFrame(cv_rmse), palette="Set2", ax=ax)
ax.set_ylabel('RMSE (mV)'); ax.set_title('5-Fold CV Evaluation (Optimized Models)')
ax.tick_params(axis='x', rotation=20)
fig.subplots_adjust(**MARGINS)
plt.savefig(f'{dirs["2_CV_Evaluation"]}/2_CV_Boxplot.png'); plt.close()

pd.DataFrame(cv_rmse).to_csv(f'{csv_base}/2_CV_RMSE_5Fold.csv', index_label='Fold', encoding='utf-8-sig')
    

print("       Plotting model-performance means and standard deviations.")
metrics_data = {
    '$R^2$': cv_r2,
    'MAE': cv_mae,
    'MSE': cv_mse
}
metrics_units = {'$R^2$': '', 'MAE': ' (mV)', 'MSE': ' (mV²)'}

for metric_name, cv_dict in metrics_data.items():

    means = {name: np.mean(scores) for name, scores in cv_dict.items()}
    stds = {name: np.std(scores) for name, scores in cv_dict.items()}
    

    fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
    style_ax(ax)
    sns.barplot(x=list(means.keys()), y=list(means.values()), palette="coolwarm", ax=ax)
    ax.set_ylabel(f'Mean {metric_name}{metrics_units[metric_name]}', fontsize=UNIFIED_LABEL_SIZE)
    ax.set_title(f'Model Comparison (Mean of 5-Fold {metric_name})', fontsize=UNIFIED_TITLE_SIZE)
    ax.tick_params(axis='x', rotation=20)
    fig.subplots_adjust(**MARGINS)
    plt.savefig(f'{dirs["2_CV_Evaluation"]}/2c_CV_Mean_{metric_name}_Comparison.png', dpi=300)
    plt.close()
    

    fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
    style_ax(ax)
    sns.barplot(x=list(stds.keys()), y=list(stds.values()), palette="coolwarm", ax=ax)
    ax.set_ylabel(f'{metric_name} Standard Deviation{metrics_units[metric_name]}', fontsize=UNIFIED_LABEL_SIZE)
    ax.set_title(f'Model Stability (Std of 5-Fold {metric_name})', fontsize=UNIFIED_TITLE_SIZE)
    ax.tick_params(axis='x', rotation=20)
    fig.subplots_adjust(**MARGINS)
    plt.savefig(f'{dirs["2_CV_Evaluation"]}/2c_CV_Std_{metric_name}_Comparison.png', dpi=300)
    plt.close()

best_model_name = min({n: np.mean(s) for n, s in cv_rmse.items()}, key={n: np.mean(s) for n, s in cv_rmse.items()}.get)
print(f"Best model selected: {best_model_name}")

best_model = best_estimators[best_model_name]
best_model.fit(X, y)
df_space['Pred_OP'] = best_model.predict(df_space[features])


print("Step: 4. Plotting single-element composition-performance correlations...")

df_exp[features + [target]].to_csv(f'{csv_base}/3_Exp_Element_vs_OP.csv', index=False, encoding='utf-8-sig')
sample_space = df_space.sample(n=min(15000, len(df_space)), random_state=42)

sample_space[features + ['Pred_OP']].to_csv(f'{csv_base}/4_PredSpace_Element_vs_OP.csv', index=False, encoding='utf-8-sig')
for feat in features:

    fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
    style_ax(ax)
    ax.scatter(df_exp[feat], df_exp[target], color='#77BAFD', edgecolors='w', s=60, alpha=0.8)
    ax.set_xlabel(f'{feat} Content'); ax.set_ylabel('Exp OP (mV)'); ax.set_title(f'Exp: {feat} vs OP')
    fig.subplots_adjust(**MARGINS)
    plt.savefig(f'{dirs["3_4_Single_Element"]}/3_Exp_{feat}.png'); plt.close()
    

    fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
    style_ax(ax)
    ax.scatter(sample_space[feat], sample_space['Pred_OP'], color='#B07BD7', alpha=0.1, s=10) 
    ax.set_xlabel(f'{feat} Content'); ax.set_ylabel('Pred OP (mV)'); ax.set_title(f'Pred Space: {feat} vs OP')
    fig.subplots_adjust(**MARGINS)
    plt.savefig(f'{dirs["3_4_Single_Element"]}/4_Pred_{feat}.png'); plt.close()


print("Step: 5. Calculating global Spearman correlation coefficients...")
spearman_vals = [spearmanr(df_exp[f], df_exp[target])[0] for f in features]
spearman_pvals = [spearmanr(df_exp[f], df_exp[target])[1] for f in features]
fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
style_ax(ax)
sns.barplot(x=features, y=spearman_vals, palette="coolwarm", ax=ax)
ax.axhline(0, color='k', lw=1.5)
ax.set_ylabel('Spearman Correlation Coefficient')
ax.set_title('Spearman Correlation')
fig.subplots_adjust(**MARGINS)
plt.savefig(f'{dirs["5_Spearman_All"]}/5_Spearman_AllData.png'); plt.close()

pd.DataFrame({'Element': features, 'Spearman_Corr': spearman_vals, 'P_Value': spearman_pvals}).to_csv(
    f'{csv_base}/5_Spearman_AllData.csv', index=False, encoding='utf-8-sig')


print("Step: 6. Performing SHAP analysis...")
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X)
shap_obj = explainer(X)


df_shap = pd.DataFrame(shap_values, columns=[f'SHAP_{f}' for f in features])
df_shap_full = pd.concat([X.reset_index(drop=True), df_shap, y.reset_index(drop=True)], axis=1)
df_shap_full.to_csv(f'{csv_base}/6_7_SHAP_Values_AllSamples.csv', index=False, encoding='utf-8-sig')

pd.DataFrame({'Element': features, 'Mean_Abs_SHAP': np.abs(shap_values).mean(axis=0)}).to_csv(
    f'{csv_base}/6_SHAP_Feature_Importance.csv', index=False, encoding='utf-8-sig')


fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
style_ax(ax)
plt.sca(ax)

shap.summary_plot(shap_values, X, show=False, cmap=plt.get_cmap("coolwarm"), color_bar=False)

ax.set_title('SHAP Beeswarm Plot', fontsize=UNIFIED_TITLE_SIZE, pad=15)
ax.set_xlabel('SHAP value (mV)', fontsize=UNIFIED_LABEL_SIZE)
ax.tick_params(labelsize=UNIFIED_TICK_SIZE)
style_ax(ax)

divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="4%", pad=0.15)


norm = mcolors.Normalize(vmin=0, vmax=1)
cb = plt.colorbar(cm.ScalarMappable(norm=norm, cmap="coolwarm"), cax=cax)
cb.set_label('Element fraction', fontsize=UNIFIED_LABEL_SIZE)

cb.set_ticks(np.linspace(0, 1, 7))
cb.set_ticklabels(['0.05', '0.10', '0.15', '0.20','0.25','0.30','0.35'], fontsize=UNIFIED_TICK_SIZE)

fig.set_size_inches(UNIFIED_FIGSIZE)
fig.subplots_adjust(**MARGINS)
plt.savefig(f'{dirs["6_7_9_SHAP_Global"]}/6_SHAP_Global.png', dpi=300)
plt.close()


fig = plt.figure(figsize=UNIFIED_FIGSIZE)
shap.plots.heatmap(shap_obj, instance_order=shap_values.sum(axis=1).argsort(), show=False, max_display=5)
plt.title('SHAP Instance Heatmap')

for _ax in fig.axes:
    style_ax(_ax)
fig.subplots_adjust(**MARGINS)
plt.savefig(f'{dirs["6_7_9_SHAP_Global"]}/7_SHAP_Heatmap.png'); plt.close()


print("       Plotting the Pearson correlation heatmap of element-wise SHAP values.")
df_shap_corr = pd.DataFrame(shap_values, columns=features)
pearson_corr = df_shap_corr.corr(method='pearson')

fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
style_ax(ax)
mask = np.zeros_like(pearson_corr, dtype=bool)


cmap = sns.diverging_palette(240, 10, as_cmap=True)
im = sns.heatmap(
    pearson_corr, annot=True, fmt='.3f', cmap=cmap,
    vmin=-1, vmax=1, center=0,
    square=True, linewidths=1.5, linecolor='white',
    annot_kws={'fontsize': 13, 'fontweight': 'bold'},
    cbar_kws={'shrink': 0.82, 'label': 'Pearson r'},
    ax=ax
)
ax.set_xticklabels(features, fontsize=UNIFIED_LABEL_SIZE, fontweight='bold', rotation=0)
ax.set_yticklabels(features, fontsize=UNIFIED_LABEL_SIZE, fontweight='bold', rotation=0)
ax.set_title('Pearson Correlation of Element SHAP Values', fontsize=UNIFIED_TITLE_SIZE, pad=12)
fig.set_size_inches(UNIFIED_FIGSIZE)
fig.subplots_adjust(**MARGINS)
plt.savefig(f'{dirs["6_7_9_SHAP_Global"]}/7b_SHAP_Pearson_Correlation.png', dpi=300); plt.close()

pearson_corr.to_csv(f'{csv_base}/7b_SHAP_Pearson_Correlation.csv', encoding='utf-8-sig')
print("    Completed: Pearson correlation heatmap and CSV file saved.")


print("       Plotting the SHAP interaction-value heatmap.")
try:
    interaction_vals = explainer.shap_interaction_values(X)  # shape: (n_samples, 5, 5)

    mean_interaction = np.mean(interaction_vals, axis=0)
    df_mean_interact = pd.DataFrame(mean_interaction, index=features, columns=features)

    fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
    style_ax(ax)

    diag_mask = np.eye(len(features), dtype=bool)

    vabs = np.max(np.abs(mean_interaction[~diag_mask]))
    cmap_interact = sns.diverging_palette(240, 10, as_cmap=True)
    sns.heatmap(
        df_mean_interact, annot=True, fmt='.2f', cmap=cmap_interact,
        mask=diag_mask,
        vmin=-vabs, vmax=vabs, center=0,
        square=True, linewidths=1.5, linecolor='white',
        annot_kws={'fontsize': 13, 'fontweight': 'bold'},
        cbar_kws={'shrink': 0.82, 'label': 'Mean SHAP Interaction Value'},
        ax=ax
    )
    ax.set_facecolor('#D9D9D9')
    ax.set_xticklabels(features, fontsize=UNIFIED_LABEL_SIZE, fontweight='bold', rotation=0)
    ax.set_yticklabels(features, fontsize=UNIFIED_LABEL_SIZE, fontweight='bold', rotation=0)
    ax.set_title('Mean SHAP Interaction Values (5×5)', fontsize=UNIFIED_TITLE_SIZE, pad=12)
    fig.set_size_inches(UNIFIED_FIGSIZE)
    fig.subplots_adjust(**MARGINS)
    plt.savefig(f'{dirs["6_7_9_SHAP_Global"]}/7c_SHAP_Interaction_Heatmap.png', dpi=300); plt.close()

    df_mean_interact.to_csv(f'{csv_base}/7c_SHAP_Interaction_Heatmap.csv', encoding='utf-8-sig')
    print("    Completed: SHAP interaction-value heatmap and CSV file saved.")


    print("       Plotting the mean absolute SHAP interaction-value heatmap.")
    mean_abs_interaction = np.mean(np.abs(interaction_vals), axis=0)
    df_mean_abs_interact = pd.DataFrame(mean_abs_interaction, index=features, columns=features)
    fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
    style_ax(ax)
    diag_mask_d = np.eye(len(features), dtype=bool)

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.15)
    custom_cmap = sns.diverging_palette(240, 10, as_cmap=True)
    sns.heatmap(

        df_mean_abs_interact, annot=True, fmt='.2f', cmap=custom_cmap,
        mask=diag_mask_d,
        vmin=0, vmax=2, center=0,
        # norm=norm, 
        square=True, linewidths=1.5, linecolor='white',
        annot_kws={'fontsize': 13, 'fontweight': 'bold'},
        cbar_ax=cax,
        cbar_kws={'shrink': 0.82, 'label': 'Mean |SHAP Interaction Value|'},
        ax=ax
    )
    ax.set_facecolor('#D9D9D9')
    ax.set_xticklabels(features, fontsize=UNIFIED_LABEL_SIZE, fontweight='bold', rotation=0)
    ax.set_yticklabels(features, fontsize=UNIFIED_LABEL_SIZE, fontweight='bold', rotation=0)
    ax.set_title('Mean |SHAP Interaction Values| (5×5)', fontsize=UNIFIED_TITLE_SIZE, pad=12)
    
    
    fig.set_size_inches(UNIFIED_FIGSIZE)
    fig.subplots_adjust(**MARGINS)
    plt.savefig(f'{dirs["6_7_9_SHAP_Global"]}/7d_SHAP_AbsInteraction_Heatmap.png', dpi=300); 
    plt.close()

    df_mean_abs_interact.to_csv(f'{csv_base}/7d_SHAP_AbsInteraction_Heatmap.csv', encoding='utf-8-sig')
    print("    Completed: Mean absolute SHAP interaction-value heatmap and CSV file saved.")

except Exception as e:
    print(f"    Note: SHAP interaction-value heatmap generation was skipped: {e}")


print("       Plotting pairwise SHAP dependence maps with grouped LOWESS trends.")

df_dep = X.copy().reset_index(drop=True)
for fi, f in enumerate(features):
    df_dep[f'SHAP_{f}'] = shap_values[:, fi]
df_dep.to_csv(f'{csv_base}/8_SHAP_Dependence_Data.csv', index=False, encoding='utf-8-sig')
for fi, f1 in enumerate(features):
    for f2 in features:
        fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
        style_ax(ax)
        
        x_vals = X[f1].values
        y_vals = shap_values[:, fi]
        c_vals = X[f2].values
        

        sc = ax.scatter(x_vals, y_vals, c=c_vals, cmap='coolwarm', 
                        s=15, alpha=0.4, edgecolors='none', zorder=1)
        

        bins = [
            ('Low (0.05-0.15)', 0.05, 0.15, '#3498db'),
            ('Mid (0.15-0.25)', 0.15, 0.25, '#f39c12'),
            ('High (0.25-0.35)', 0.25, 0.35, '#e74c3c')
        ]
        

        for label, vmin, vmax, color in bins:
            mask = (c_vals >= vmin) & (c_vals <= vmax)
            if mask.sum() > 5:
                x_bin = x_vals[mask]
                y_bin = y_vals[mask]
                

                sort_idx = np.argsort(x_bin)
                x_bin_sorted = x_bin[sort_idx]
                y_bin_sorted = y_bin[sort_idx]
                

                lowess = sm.nonparametric.lowess(y_bin_sorted, x_bin_sorted, frac=0.2)
                

                ax.plot(lowess[:, 0], lowess[:, 1], color=color, 
                        linewidth=3, label=f'{f2} {label}', zorder=5)


        ax.axhline(0, color='gray', linestyle='--', alpha=0.5, zorder=0)
        ax.set_title(f'{f1} Dependence | color = {f2}', fontsize=UNIFIED_TITLE_SIZE, pad=10)
        ax.set_xlabel(f'{f1} fraction', fontsize=UNIFIED_LABEL_SIZE)
        ax.set_ylabel(f'SHAP value of {f1} (mV)', fontsize=UNIFIED_LABEL_SIZE)
        

        ax.legend(loc='best', fontsize=11, framealpha=0.9, edgecolor='gray')
        

        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="4%", pad=0.15)
        cbar = plt.colorbar(sc, cax=cax)
        cbar.set_label(f'{f2} fraction', fontsize=UNIFIED_LABEL_SIZE)
        cbar.ax.tick_params(labelsize=UNIFIED_TICK_SIZE)
        

        fig.set_size_inches(UNIFIED_FIGSIZE)
        fig.subplots_adjust(**MARGINS)
        plt.savefig(f'{dirs["8_SHAP_Dependence"]}/8_SHAP_Dep_{f1}_vs_{f2}.png', dpi=300)
        plt.close()


print("       Plotting full-space SHAP dependence maps with grouped LOWESS trends.")

space_sample_n = min(5000, len(df_space))
df_space_sample = df_space.sample(n=space_sample_n, random_state=42)
X_space_sample = df_space_sample[features].reset_index(drop=True)


shap_values_space = explainer.shap_values(X_space_sample)


df_dep_space = X_space_sample.copy()
for fi, f in enumerate(features):
    df_dep_space[f'SHAP_{f}'] = shap_values_space[:, fi]
df_dep_space['Pred_OP'] = df_space_sample['Pred_OP'].values
df_dep_space.to_csv(f'{csv_base}/8b_SHAP_Dep_PredSpace_Data.csv', index=False, encoding='utf-8-sig')


for fi, f1 in enumerate(features):
    for f2 in features:
        fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
        style_ax(ax)
        
        x_vals = X_space_sample[f1].values
        y_vals = shap_values_space[:, fi]
        c_vals = X_space_sample[f2].values
        

        sc = ax.scatter(x_vals, y_vals, c=c_vals, cmap='coolwarm', 
                        s=15, 

                       alpha=1,
                         edgecolors='none', 
                         zorder=1)
        

        bins = [
            ('Low (0.05-0.15)', 0.05, 0.15, '#3498db'),
            ('Mid (0.15-0.25)', 0.15, 0.25, '#f39c12'),
            ('High (0.25-0.35)', 0.25, 0.35, '#e74c3c')
        ]
        

        for label, vmin, vmax, color in bins:
            mask = (c_vals >= vmin) & (c_vals <= vmax)
            if mask.sum() > 5:
                x_bin = x_vals[mask]
                y_bin = y_vals[mask]
                

                sort_idx = np.argsort(x_bin)
                x_bin_sorted = x_bin[sort_idx]
                y_bin_sorted = y_bin[sort_idx]
                

                lowess = sm.nonparametric.lowess(y_bin_sorted, x_bin_sorted, frac=0.2) 
                

                ax.plot(lowess[:, 0], lowess[:, 1], color=color, 
                        linewidth=3, label=f'{f2} {label}', zorder=5)


        ax.axhline(0, color='gray', linestyle='--', alpha=0.5, zorder=0)
        ax.set_title(f'Pred Space: {f1} Dep | color = {f2}', fontsize=UNIFIED_TITLE_SIZE, pad=10)
        ax.set_xlabel(f'{f1} fraction', fontsize=UNIFIED_LABEL_SIZE)
        ax.set_ylabel(f'SHAP value of {f1} (mV)', fontsize=UNIFIED_LABEL_SIZE)
       

        ax.legend(loc='best', fontsize=11, framealpha=0.9, edgecolor='gray')
        

        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="4%", pad=0.15)
        cbar = plt.colorbar(sc, cax=cax)
        cbar.set_label(f'{f2} fraction', fontsize=UNIFIED_LABEL_SIZE)
        cbar.ax.tick_params(labelsize=UNIFIED_TICK_SIZE)
        

        fig.set_size_inches(UNIFIED_FIGSIZE)
        fig.subplots_adjust(**MARGINS)
        plt.savefig(f'{dirs["8b_SHAP_Dep_PredSpace"]}/8b_SHAP_Dep_{f1}_vs_{f2}.png', dpi=300)
        plt.close()


# Task 8c: 2D content-content SHAP dependence maps.
print("       Plotting 2D content-content SHAP dependence maps...")
plot_2d_content_shap_dependence(
    X,
    shap_values,
    dirs["8c_SHAP_2D_Content"],
    f'{csv_base}/8c_SHAP_2D_Content_Exp_Data.csv',
    '8c_Exp',
    'Exp'
)
plot_2d_content_shap_dependence(
    X_space_sample,
    shap_values_space,
    dirs["8c_SHAP_2D_Content"],
    f'{csv_base}/8c_SHAP_2D_Content_PredSpace_Data.csv',
    '8c_PredSpace',
    'Pred Space'
)
print("    Completed: 8c 2D content-content SHAP dependence maps + CSV saved.")

try:
    interaction_values = explainer.shap_interaction_values(X)
    
    fig = plt.figure(figsize=UNIFIED_FIGSIZE)
    shap.summary_plot(interaction_values, X, show=False)
    # plt.title('SHAP Feature Interaction Summary')
    for _ax in fig.axes:
        style_ax(_ax)
    fig.subplots_adjust(**MARGINS)
    plt.savefig(f'{dirs["6_7_9_SHAP_Global"]}/9_SHAP_Interaction.png'); 
    plt.close()


    n_features = len(features)
    n_samples = interaction_values.shape[0]
    pair_names = []
    interaction_cols = []
    feature_vals_cols = []
    for i in range(n_features):
        for j in range(i + 1, n_features):
            pair_names.append(f'{features[i]} × {features[j]}')

            interaction_cols.append(interaction_values[:, i, j])

            feature_vals_cols.append((X.iloc[:, i].values + X.iloc[:, j].values) / 2.0)


    interaction_matrix = np.column_stack(interaction_cols)
    feature_vals_matrix = pd.DataFrame(
        np.column_stack(feature_vals_cols), columns=pair_names
    )

    fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
    style_ax(ax)
    plt.sca(ax)
    shap.summary_plot(interaction_matrix, feature_vals_matrix, plot_type="dot", show=False, cmap=plt.get_cmap("coolwarm"), max_display=5,color_bar=False)
    ax.set_title('SHAP Interaction Beeswarm', fontsize=UNIFIED_TITLE_SIZE)
    ax.set_xlabel('SHAP Interaction value (mv)', fontsize=UNIFIED_LABEL_SIZE)
    ax.set_ylabel(ax.get_ylabel(), fontsize=UNIFIED_LABEL_SIZE)
    ax.tick_params(labelsize=UNIFIED_TICK_SIZE)
    style_ax(ax)

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.15)
    norm = mcolors.Normalize(vmin=0, vmax=1)
    cb = plt.colorbar(cm.ScalarMappable(norm=norm, cmap="coolwarm"), cax=cax)
    cb.set_label('Element fraction', fontsize=UNIFIED_LABEL_SIZE)
    cb.set_ticks(np.linspace(0, 1, 7))
    cb.set_ticklabels(['0.05', '0.10', '0.15', '0.20','0.25','0.30','0.35'], fontsize=UNIFIED_TICK_SIZE)
    fig.set_size_inches(UNIFIED_FIGSIZE)
    fig.subplots_adjust(**MARGINS)
    plt.savefig(f'{dirs["6_7_9_SHAP_Global"]}/9b_SHAP_Interaction_Beeswarm.png', dpi=300); plt.close()

    df_interact_beeswarm = feature_vals_matrix.copy()
    for ci, pn in enumerate(pair_names):
        df_interact_beeswarm[f'SHAP_{pn}'] = interaction_cols[ci]
    df_interact_beeswarm.to_csv(f'{csv_base}/9b_SHAP_Interaction_Beeswarm.csv', index=False, encoding='utf-8-sig')
    print("    Completed: SHAP interaction beeswarm plot and CSV file saved.")

except:
    print("    Note: The selected model does not support interaction-matrix extraction; this step was skipped.")


fig = plt.figure(figsize=(8, 10))
shap.decision_plot(
    explainer.expected_value, shap_values, X, show=False,
    highlight=None,
    plot_color=plt.cm.inferno
)
plt.title('SHAP Decision Plot')
for _ax in fig.axes:
    style_ax(_ax)
fig.subplots_adjust(**MARGINS)
plt.savefig(f'{dirs["6_7_9_SHAP_Global"]}/9c_SHAP_Decision.png'); plt.close()

df_decision = X.copy().reset_index(drop=True)
for fi, f in enumerate(features):
    df_decision[f'SHAP_{f}'] = shap_values[:, fi]
df_decision['SHAP_Sum'] = shap_values.sum(axis=1)
df_decision['Base_Value'] = float(explainer.expected_value[0])
df_decision['Predicted_OP'] = df_decision['Base_Value'] + df_decision['SHAP_Sum']
df_decision.to_csv(f'{csv_base}/9c_SHAP_Decision_Data.csv', index=False, encoding='utf-8-sig')
print("    Completed: SHAP decision plot and CSV file saved.")


print("Step: Processing SHAP and interaction analyses for 5000 sampled full-space compositions...")


print("       Plotting full-space SHAP beeswarm plot.")
fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
style_ax(ax)
plt.sca(ax)
shap.summary_plot(shap_values_space, X_space_sample, show=False, cmap=plt.get_cmap("coolwarm"), color_bar=False)
ax.set_title('SHAP Beeswarm Plot (Pred Space)', fontsize=UNIFIED_TITLE_SIZE, pad=15)
ax.set_xlabel('SHAP value (mV)', fontsize=UNIFIED_LABEL_SIZE)
ax.tick_params(labelsize=UNIFIED_TICK_SIZE)
style_ax(ax)
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="4%", pad=0.15)
norm = mcolors.Normalize(vmin=0, vmax=1)
cb = plt.colorbar(cm.ScalarMappable(norm=norm, cmap="coolwarm"), cax=cax)
cb.set_label('Element fraction', fontsize=UNIFIED_LABEL_SIZE)
cb.set_ticks(np.linspace(0, 1, 7))
cb.set_ticklabels(['0.05', '0.10', '0.15', '0.20','0.25','0.30','0.35'], fontsize=UNIFIED_TICK_SIZE)
fig.set_size_inches(UNIFIED_FIGSIZE)
fig.subplots_adjust(**MARGINS)
plt.savefig(f'{dirs["8b_SHAP_Dep_PredSpace"]}/9d_SHAP_Global_PredSpace.png', dpi=300)
plt.close()
print("    Completed: Full-space SHAP beeswarm plot saved.")


try:
    print("       Calculating SHAP interaction values for 5000 sampled full-space compositions; this may take some time.")
    interaction_values_space = explainer.shap_interaction_values(X_space_sample)
    

    print("       Plotting full-space SHAP interaction-value heatmap.")
    mean_interaction_sp = np.mean(interaction_values_space, axis=0)
    df_mean_interact_sp = pd.DataFrame(mean_interaction_sp, index=features, columns=features)
    fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
    style_ax(ax)

    diag_mask_sp = np.eye(len(features), dtype=bool)
    vabs_sp = np.max(np.abs(mean_interaction_sp[~diag_mask_sp]))
    #vabs_sp = np.max(np.abs(mean_interaction_sp))
    cmap_interact_sp = sns.diverging_palette(240, 10, as_cmap=True)
    sns.heatmap(
        df_mean_interact_sp, annot=True, fmt='.2f', cmap=cmap_interact_sp,
        mask=diag_mask_sp,
        #mask=None, 
        vmin=-0.2, 
        vmax=0.45,
        center=0,
        square=True, linewidths=1.5, linecolor='white',
        annot_kws={'fontsize': 13, 'fontweight': 'bold'},
        cbar_kws={'shrink': 0.82, 'label': 'Mean SHAP Interaction Value'},
        ax=ax
    )
    ax.set_facecolor('#D9D9D9')
    ax.set_xticklabels(features, fontsize=UNIFIED_LABEL_SIZE, fontweight='bold', rotation=0)
    ax.set_yticklabels(features, fontsize=UNIFIED_LABEL_SIZE, fontweight='bold', rotation=0)
    ax.set_title('Mean SHAP Interaction Values (Pred Space)', fontsize=UNIFIED_TITLE_SIZE, pad=12)
    fig.set_size_inches(UNIFIED_FIGSIZE)
    fig.subplots_adjust(**MARGINS)
    plt.savefig(f'{dirs["8b_SHAP_Dep_PredSpace"]}/9e_SHAP_Interaction_Heatmap_PredSpace.png', dpi=300)
    plt.close()
    df_mean_interact_sp.to_csv(f'{csv_base}/9e_SHAP_Interaction_Heatmap_PredSpace.csv', encoding='utf-8-sig')
    print("    Completed: Full-space SHAP interaction-value heatmap saved.")


    print("       Plotting full-space mean absolute SHAP interaction-value heatmap.")
    mean_abs_interaction_sp = np.mean(np.abs(interaction_values_space), axis=0)
    df_mean_abs_interact_sp = pd.DataFrame(mean_abs_interaction_sp, index=features, columns=features)
    fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
    style_ax(ax)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.15)
    custom_cmap_sp = sns.diverging_palette(240, 10, as_cmap=True)
    sns.heatmap(
        df_mean_abs_interact_sp, annot=True, fmt='.2f', cmap=custom_cmap_sp,
        mask=diag_mask_sp,
        # mask=None, 
        vmin=0, vmax=2, center=0.5,
        square=True, linewidths=1.5, linecolor='white',
        annot_kws={'fontsize': 13, 'fontweight': 'bold'},
        cbar_ax=cax,
        cbar_kws={'shrink': 0.82, 'label': 'Mean |SHAP Interaction Value|'},
        ax=ax
    )
    ax.set_facecolor('#D9D9D9')
    ax.set_xticklabels(features, fontsize=UNIFIED_LABEL_SIZE, fontweight='bold', rotation=0)
    ax.set_yticklabels(features, fontsize=UNIFIED_LABEL_SIZE, fontweight='bold', rotation=0)
    ax.set_title('Mean |SHAP Interaction| (Pred Space)', fontsize=UNIFIED_TITLE_SIZE, pad=12)
    fig.set_size_inches(UNIFIED_FIGSIZE)
    fig.subplots_adjust(**MARGINS)
    plt.savefig(f'{dirs["8b_SHAP_Dep_PredSpace"]}/9f_SHAP_AbsInteraction_Heatmap_PredSpace.png', dpi=300)
    plt.close()
    df_mean_abs_interact_sp.to_csv(f'{csv_base}/9f_SHAP_AbsInteraction_Heatmap_PredSpace.csv', encoding='utf-8-sig')
    print("    Completed: Full-space mean absolute SHAP interaction-value heatmap saved.")


    print("       Plotting the full-space SHAP interaction overview.")
    fig = plt.figure(figsize=UNIFIED_FIGSIZE)
    shap.summary_plot(interaction_values_space, X_space_sample, show=False)
    # plt.title('SHAP Feature Interaction (Pred Space)')
    for _ax in fig.axes:
        style_ax(_ax)
    fig.subplots_adjust(**MARGINS)
    plt.savefig(f'{dirs["8b_SHAP_Dep_PredSpace"]}/9g_SHAP_Interaction_PredSpace.png')
    plt.close()
    print("    Completed: Full-space SHAP interaction overview saved.")


    print("       Plotting the full-space SHAP interaction beeswarm plot.")
    pair_names_sp = []
    interaction_cols_sp = []
    feature_vals_cols_sp = []
    for i in range(n_features):
        for j in range(i + 1, n_features):
            pair_names_sp.append(f'{features[i]} × {features[j]}')
            interaction_cols_sp.append(interaction_values_space[:, i, j])
            feature_vals_cols_sp.append((X_space_sample.iloc[:, i].values + X_space_sample.iloc[:, j].values) / 2.0)

    interaction_matrix_sp = np.column_stack(interaction_cols_sp)
    feature_vals_matrix_sp = pd.DataFrame(np.column_stack(feature_vals_cols_sp), columns=pair_names_sp)

    fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
    style_ax(ax)
    plt.sca(ax)
    shap.summary_plot(interaction_matrix_sp, feature_vals_matrix_sp, plot_type="dot", show=False, cmap=plt.get_cmap("coolwarm"), max_display=5,color_bar=False)
    ax.set_title('SHAP Interaction Beeswarm (Pred Space)', fontsize=UNIFIED_TITLE_SIZE)
    ax.set_xlabel('SHAP Interaction value (mV)', fontsize=UNIFIED_LABEL_SIZE)
    ax.set_ylabel(ax.get_ylabel(), fontsize=UNIFIED_LABEL_SIZE)
    ax.tick_params(labelsize=UNIFIED_TICK_SIZE)
    style_ax(ax)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.15)
    norm = mcolors.Normalize(vmin=0, vmax=1)
    cb = plt.colorbar(cm.ScalarMappable(norm=norm, cmap="coolwarm"), cax=cax)
    cb.set_label('Element fraction', fontsize=UNIFIED_LABEL_SIZE)
    cb.set_ticks(np.linspace(0, 1, 7))
    cb.set_ticklabels(['0.05', '0.10', '0.15', '0.20','0.25','0.30','0.35'], fontsize=UNIFIED_TICK_SIZE)
    fig.set_size_inches(UNIFIED_FIGSIZE)
    fig.subplots_adjust(**MARGINS)
    plt.savefig(f'{dirs["8b_SHAP_Dep_PredSpace"]}/9h_SHAP_Interaction_Beeswarm_PredSpace.png', dpi=300)
    plt.close()
    
    df_interact_beeswarm_sp = feature_vals_matrix_sp.copy()
    for ci, pn in enumerate(pair_names_sp):
        df_interact_beeswarm_sp[f'SHAP_{pn}'] = interaction_cols_sp[ci]
    df_interact_beeswarm_sp.to_csv(f'{csv_base}/9h_SHAP_Interaction_Beeswarm_PredSpace.csv', index=False, encoding='utf-8-sig')
    print("    Completed: Full-space SHAP interaction beeswarm plot saved.")

except Exception as e:
    print(f"    Note: Full-space interaction calculation was skipped: {e}")


opt_idx = df_exp.index[df_exp[target] < 30].tolist()
fig = plt.figure(figsize=UNIFIED_FIGSIZE)
shap.summary_plot(shap_values[opt_idx], X.iloc[opt_idx], show=False, cmap=plt.get_cmap("coolwarm"))
plt.title('SHAP Analysis for Top Tier Samples (Exp OP < 30)')
for _ax in fig.axes:
    style_ax(_ax)
fig.subplots_adjust(**MARGINS)
plt.savefig(f'{dirs["10_12_Optimal_Batch"]}/10_SHAP_Optimal_Batch.png'); plt.close()

df_opt_shap = X.iloc[opt_idx].copy().reset_index(drop=True)
for fi, f in enumerate(features):
    df_opt_shap[f'SHAP_{f}'] = shap_values[opt_idx, fi]
df_opt_shap[target] = y.iloc[opt_idx].values
df_opt_shap.to_csv(f'{csv_base}/10_SHAP_Optimal_Batch.csv', index=False, encoding='utf-8-sig')


print("Step: 7. Rendering the low-Au/Cu ternary map.")


# import ternary 

df_fix = df_space[(df_space['Au'] == 0.05) & (df_space['Cu'] == 0.05)].copy()

if ternary is None:
    print("    Skipped: python-ternary is not installed; skipping ternary plot.")
elif len(df_fix) > 0:

    sum_pgm = df_fix['Pd'] + df_fix['Pt'] + df_fix['Ir']


    inv_pd = (0.35 - df_fix['Pd']) / 0.15
    inv_pt = (0.35 - df_fix['Pt']) / 0.15
    inv_ir = (0.35 - df_fix['Ir']) / 0.15
    points = np.column_stack((inv_pt, inv_ir, inv_pd))
    
    fig, ax = plt.subplots(figsize=(8, 7))
    figure, tax = ternary.figure(ax=ax, scale=1.0)
    

    tax.boundary(linewidth=1.5)
    tax.gridlines(multiple=0.2, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
    
    tax.get_axes().axis('off')
    tax.clear_matplotlib_ticks()
    

    custom_labels = ['35', '32', '29', '26', '23', '20']
    custom_locs = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    tax.ticks(axis='lbr', linewidth=1, multiple=0.2, ticks=custom_labels, locations=custom_locs, offset=0.02, fontsize=12)
    

    tax.bottom_axis_label("Pt Content (%)", fontsize=14, offset=0.08)
    tax.right_axis_label("Ir Content (%)", fontsize=14, offset=0.15)
    tax.left_axis_label("Pd Content (%)", fontsize=14, offset=0.15)
    
    fontsize_corner = 14
    # tax.right_corner_label("Pt=20%", fontsize=fontsize_corner, offset=0.05)
    # tax.top_corner_label("Ir=20%", fontsize=fontsize_corner, offset=0.12)
    # tax.left_corner_label("Pd=20%", fontsize=fontsize_corner, offset=0.05)
    

    tax.scatter(points, c=df_fix['Pred_OP'], cmap='viridis', 
                vmin=df_fix['Pred_OP'].min(), vmax=df_fix['Pred_OP'].max(),
                s=400, marker='h', edgecolors='white', linewidths=0.4, alpha=1.0)
    

    mappable = ax.collections[-1]
    cbar = plt.colorbar(mappable, ax=ax, shrink=0.85, pad=0.1)
    cbar.set_label(r'Predicted $\eta$ (mV)', fontsize=14)
    
    ax.set_aspect('equal')
    plt.title('(h) Pd/Pt/Ir Subspace Zoom-in Plot\n', fontsize=16, pad=10)
    plt.savefig(f'{dirs["11_Ternary_Analysis"]}/11_Ternary_Plot.png', bbox_inches='tight', dpi=300)
    plt.close()

    df_fix[['Pd', 'Pt', 'Ir', 'Pred_OP']].to_csv(f'{csv_base}/11A_Ternary_Plot_Data.csv', index=False, encoding='utf-8-sig')
    

    sp_pd = spearmanr(df_fix['Pd'], df_fix['Pred_OP'])[0]
    sp_pt = spearmanr(df_fix['Pt'], df_fix['Pred_OP'])[0]
    sp_ir = spearmanr(df_fix['Ir'], df_fix['Pred_OP'])[0]
    fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
    style_ax(ax)
    sns.barplot(x=['Pd', 'Pt', 'Ir'], y=[sp_pd, sp_pt, sp_ir], palette="coolwarm", ax=ax)
    ax.axhline(0, color='k')
    ax.set_ylabel('Spearman Correlation Coefficient')
    ax.set_title('Spearman Correlation in PGM Subspace')
    fig.subplots_adjust(**MARGINS)
    plt.savefig(f'{dirs["11_Ternary_Analysis"]}/11_Spearman_Ternary.png', bbox_inches='tight', dpi=300)
    plt.close()

    pd.DataFrame({'Element': ['Pd', 'Pt', 'Ir'], 'Spearman_Corr': [sp_pd, sp_pt, sp_ir]}).to_csv(
        f'{csv_base}/11B_Spearman_Ternary.csv', index=False, encoding='utf-8-sig')


print("Step: 8. Exporting density-based validation plots for top-performing samples.")
exp_opt = df_exp[df_exp[target] < 30]
pred_opt = df_space[df_space['Pred_OP'] < 30]

exp_opt[features + [target]].to_csv(f'{csv_base}/12A1_Exp_Optimal_RawData.csv', index=False, encoding='utf-8-sig')

pred_opt[features + ['Pred_OP']].to_csv(f'{csv_base}/12A2_PredSpace_Optimal_RawData.csv', index=False, encoding='utf-8-sig')

for feat in features:

    fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
    style_ax(ax)
    sns.histplot(exp_opt[feat], kde=True, stat="density", color='royalblue', bins=10, ax=ax)
    ax.set_xlabel(f'{feat} Content'); ax.set_ylabel('Density'); ax.set_title(f'Exp Optimal Dist (OP<50): {feat}')
    fig.subplots_adjust(**MARGINS)
    plt.savefig(f'{dirs["10_12_Optimal_Batch"]}/12_Exp_KDE_{feat}.png'); plt.close()
    

    fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
    style_ax(ax)
    sns.histplot(pred_opt[feat], kde=True, stat="count", color='darkorange', bins=15, ax=ax)
    ax.set_xlabel(f'{feat} Content'); ax.set_ylabel('Number of Samples'); ax.set_title(f'Pred Space Optimal Dist (OP<50): {feat}')
    fig.subplots_adjust(**MARGINS)
    plt.savefig(f'{dirs["10_12_Optimal_Batch"]}/12_PredSpace_KDE_{feat}.png'); plt.close()


fig, ax = plt.subplots(figsize=UNIFIED_FIGSIZE)
style_ax(ax)
opt_spearman = [spearmanr(exp_opt[f], exp_opt[target])[0] for f in features]
opt_spearman_p = [spearmanr(exp_opt[f], exp_opt[target])[1] for f in features]
sns.barplot(x=features, y=opt_spearman, palette="coolwarm", ax=ax)
ax.axhline(0, color='k')
ax.set_ylabel('Spearman Correlation Coefficient')
ax.set_title('Spearman Correlation within Top Tier (Exp OP < 30)')
fig.subplots_adjust(**MARGINS)
plt.savefig(f'{dirs["10_12_Optimal_Batch"]}/12_Spearman_Optimal_Batch.png'); plt.close()

pd.DataFrame({'Element': features, 'Spearman_Corr': opt_spearman, 'P_Value': opt_spearman_p}).to_csv(
    f'{csv_base}/12B_Spearman_Optimal_Batch.csv', index=False, encoding='utf-8-sig')

print("Step: 9. Generating optimized-sample versus equiatomic-sample comparison plots...")


from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import TwoSlopeNorm

dir_compare = f"{base_dir}/13_Optimal_vs_Equal"
dir_csv = f"{base_dir}/13_Optimal_vs_Equal/CSV_Data"
os.makedirs(dir_compare, exist_ok=True)
os.makedirs(dir_csv, exist_ok=True)


equal_comp = np.array([0.2] * 5)
opt_samples = df_exp[df_exp[target] < 30]
non_opt_samples = df_exp[df_exp[target] >= 30]
opt_mean = opt_samples[features].mean().values
opt_std = opt_samples[features].std().values
non_opt_mean = non_opt_samples[features].mean().values
non_opt_std = non_opt_samples[features].std().values


equal_df = pd.DataFrame([equal_comp], columns=features)
equal_pred = best_model.predict(equal_df)[0]
equal_shap_obj = explainer(equal_df)


c_optimal = '#00B4D8'
c_equal   = '#E63946'
c_nonopt  = '#A8A8A8'
c_accent  = '#FFB703'


print("       Plotting the composition radar chart.")
angles = np.linspace(0, 2 * np.pi, len(features), endpoint=False).tolist()
angles += angles[:1]

opt_vals = (opt_mean * 100).tolist(); opt_vals += opt_vals[:1]
eq_vals  = (equal_comp * 100).tolist(); eq_vals += eq_vals[:1]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
ax.set_facecolor('#F8F9FA')
fig.patch.set_facecolor('white')


ax.fill(angles, opt_vals, alpha=0.20, color=c_optimal, linewidth=0)
ax.fill(angles, eq_vals,  alpha=0.15, color=c_equal, linewidth=0)

ax.plot(angles, opt_vals, 'o-', color=c_optimal, linewidth=2.5, markersize=9, label='Optimal Samples (OP<30 mV)', zorder=5)
ax.plot(angles, eq_vals,  's--', color=c_equal,   linewidth=2.5, markersize=9, label='Equal-ratio (20% each)', zorder=5)


feat_labels = [f + ' (%)' for f in features]
for i, (ov, ev) in enumerate(zip(opt_vals[:-1], eq_vals[:-1])):
    ax.annotate(f'{ov:.1f}', xy=(angles[i], ov), fontsize=11, fontweight='bold',
                color=c_optimal, ha='center', va='bottom')
    ax.annotate(f'{ev:.1f}', xy=(angles[i], ev), fontsize=11, fontweight='bold',
                color=c_equal, ha='center', va='top')

ax.set_xticks(angles[:-1])
ax.set_xticklabels(feat_labels, fontsize=13, fontweight='bold')
ax.set_ylim(0, 40)
ax.set_yticks([5, 10, 15, 20, 25, 30, 35])
ax.set_yticklabels(['5', '10', '15', '20', '25', '30', '35'], fontsize=10, color='#555555')
ax.spines['polar'].set_color('#CCCCCC')
ax.grid(color='#DDDDDD', linewidth=0.8, linestyle='-')
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.12), fontsize=12,
          frameon=True, fancybox=True, shadow=True, framealpha=0.95)
plt.title('(a) Composition Radar: Optimal vs Equal-ratio', fontsize=15, fontweight='bold', pad=25)
plt.savefig(f'{dir_compare}/13A_Radar_Composition.png', bbox_inches='tight', dpi=300)
plt.close()

df_radar = pd.DataFrame({'Element': features, 'Optimal_Mean_pct': opt_mean * 100, 'Equal_Ratio_pct': equal_comp * 100, 'Difference_pct': (opt_mean - equal_comp) * 100})
df_radar.to_csv(f'{dir_csv}/13A_Radar_Data.csv', index=False, encoding='utf-8-sig')
print("    Completed: Composition radar chart and CSV file saved.")


print("       Plotting grouped bar charts.")
x_pos = np.arange(len(features))
bar_w = 0.25

fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor('white')
ax.set_facecolor('#FAFAFA')

bars1 = ax.bar(x_pos - bar_w, opt_mean * 100, bar_w, yerr=opt_std * 100,
               color=c_optimal, edgecolor='white', linewidth=1.2,
               capsize=4, error_kw={'linewidth': 1.5, 'color': '#333'}, label='Optimal (OP<30 mV)', zorder=3)
bars2 = ax.bar(x_pos, equal_comp * 100, bar_w,
               color=c_equal, edgecolor='white', linewidth=1.2,
               label='Equal-ratio (20%)', zorder=3)
bars3 = ax.bar(x_pos + bar_w, non_opt_mean * 100, bar_w, yerr=non_opt_std * 100,
               color=c_nonopt, edgecolor='white', linewidth=1.2,
               capsize=4, error_kw={'linewidth': 1.5, 'color': '#333'}, label='Non-optimal (OP≥30 mV)', zorder=3)


for bar_group in [bars1, bars2, bars3]:
    for bar in bar_group:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 1.5, f'{h:.1f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold', color='#333')

ax.set_xticks(x_pos)
ax.set_xticklabels(features, fontsize=14, fontweight='bold')
ax.set_ylabel('Element Content (%)', fontsize=13)
ax.set_ylim(0, 45)
ax.axhline(y=20, color='#999', linestyle=':', linewidth=1, alpha=0.7, label='_nolegend_')
ax.legend(fontsize=11, loc='upper left', frameon=True, fancybox=True, shadow=True)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.title('(b) Element Content: Optimal vs Equal-ratio vs Non-optimal', fontsize=14, fontweight='bold')
plt.savefig(f'{dir_compare}/13B_Grouped_Bar.png', bbox_inches='tight', dpi=300)
plt.close()

df_bar = pd.DataFrame({
    'Element': features,
    'Optimal_Mean_pct': opt_mean * 100, 'Optimal_Std_pct': opt_std * 100,
    'Equal_Ratio_pct': equal_comp * 100,
    'NonOptimal_Mean_pct': non_opt_mean * 100, 'NonOptimal_Std_pct': non_opt_std * 100
})
df_bar.to_csv(f'{dir_csv}/13B_Grouped_Bar_Data.csv', index=False, encoding='utf-8-sig')
print("    Completed: Grouped bar charts and CSV file saved.")


print("       Plotting SHAP waterfall comparison plots.")


fig = plt.figure(figsize=(10, 5))
shap.plots.waterfall(equal_shap_obj[0], show=False, max_display=5)
plt.title('(c1) SHAP Waterfall: Equal-ratio Sample\n'
          f'Predicted η = {equal_pred:.1f} mV', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{dir_compare}/13C1_Waterfall_Equal.png', bbox_inches='tight', dpi=300)
plt.close()


best_idx = opt_samples[target].idxmin()
best_sample_shap = explainer(X.iloc[[best_idx]])
best_sample_pred = best_model.predict(X.iloc[[best_idx]])[0]
fig = plt.figure(figsize=(10, 5))
shap.plots.waterfall(best_sample_shap[0], show=False, max_display=5)
plt.title('(c2) SHAP Waterfall: Best Optimal Sample\n'
          f'Predicted η = {best_sample_pred:.1f} mV', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{dir_compare}/13C2_Waterfall_Optimal.png', bbox_inches='tight', dpi=300)
plt.close()

df_wf_eq = pd.DataFrame({'Feature': features, 'Feature_Value': equal_comp,
                         'SHAP_Value': equal_shap_obj.values[0]})
df_wf_eq['Base_Value'] = float(explainer.expected_value[0])
df_wf_eq['Predicted_OP_mV'] = equal_pred
df_wf_eq.to_csv(f'{dir_csv}/13C1_Waterfall_Equal_Data.csv', index=False, encoding='utf-8-sig')
df_wf_opt = pd.DataFrame({'Feature': features, 'Feature_Value': X.iloc[best_idx].values,
                          'SHAP_Value': best_sample_shap.values[0]})
df_wf_opt['Base_Value'] = float(explainer.expected_value[0])
df_wf_opt['Predicted_OP_mV'] = best_sample_pred
df_wf_opt.to_csv(f'{dir_csv}/13C2_Waterfall_Optimal_Data.csv', index=False, encoding='utf-8-sig')
print("    Completed: SHAP waterfall comparison plots and CSV file saved.")


print("       Plotting composition box plots.")

fig, axes = plt.subplots(1, 5, figsize=(16, 5), sharey=True)
fig.patch.set_facecolor('white')

palette_box = {'Optimal': c_optimal, 'Non-optimal': c_nonopt}

for i, feat in enumerate(features):
    ax = axes[i]
    ax.set_facecolor('#FAFAFA')
    data_box = pd.DataFrame({
        'Optimal': opt_samples[feat].values,
    })

    bp1 = ax.boxplot([opt_samples[feat].values], positions=[0], widths=0.35, patch_artist=True,
                     boxprops=dict(facecolor=c_optimal, alpha=0.7, edgecolor=c_optimal),
                     whiskerprops=dict(color=c_optimal), capprops=dict(color=c_optimal),
                     medianprops=dict(color='white', linewidth=2),
                     flierprops=dict(marker='o', markerfacecolor=c_optimal, markersize=4, alpha=0.5))
    bp2 = ax.boxplot([non_opt_samples[feat].values], positions=[1], widths=0.35, patch_artist=True,
                     boxprops=dict(facecolor=c_nonopt, alpha=0.7, edgecolor=c_nonopt),
                     whiskerprops=dict(color=c_nonopt), capprops=dict(color=c_nonopt),
                     medianprops=dict(color='white', linewidth=2),
                     flierprops=dict(marker='o', markerfacecolor=c_nonopt, markersize=4, alpha=0.5))

    ax.axhline(y=0.2, color=c_equal, linestyle='--', linewidth=2, alpha=0.8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Opt', 'Non-opt'], fontsize=10)
    ax.set_title(feat, fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

axes[0].set_ylabel('Element Content (fraction)', fontsize=12)

from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker='s', color='w', markerfacecolor=c_optimal, markersize=12, label='Optimal (OP<30)'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor=c_nonopt, markersize=12, label='Non-optimal'),
    Line2D([0], [0], color=c_equal, linestyle='--', linewidth=2, label='Equal-ratio (0.2)')
]
fig.legend(handles=legend_elements, loc='upper center', ncol=3, fontsize=11,
           bbox_to_anchor=(0.5, 1.02), frameon=True, fancybox=True, shadow=True)
plt.suptitle('(d) Composition Distribution: Optimal vs Non-optimal', fontsize=14, fontweight='bold', y=1.08)
plt.tight_layout()
plt.savefig(f'{dir_compare}/13D_Boxplot_Compare.png', bbox_inches='tight', dpi=300)
plt.close()

df_box_opt = opt_samples[features + [target]].copy()
df_box_opt.insert(0, 'Group', 'Optimal')
df_box_nonopt = non_opt_samples[features + [target]].copy()
df_box_nonopt.insert(0, 'Group', 'Non-optimal')
pd.concat([df_box_opt, df_box_nonopt], ignore_index=True).to_csv(
    f'{dir_csv}/13D_Boxplot_RawData.csv', index=False, encoding='utf-8-sig')

box_stats = []
for grp_name, grp_df in [('Optimal', opt_samples), ('Non-optimal', non_opt_samples)]:
    for feat in features:
        s = grp_df[feat]
        box_stats.append({'Group': grp_name, 'Element': feat, 'Min': s.min(), 'Q1': s.quantile(0.25),
                          'Median': s.median(), 'Q3': s.quantile(0.75), 'Max': s.max(),
                          'Mean': s.mean(), 'Std': s.std(), 'Equal_Ratio': 0.2})
pd.DataFrame(box_stats).to_csv(f'{dir_csv}/13D_Boxplot_Stats.csv', index=False, encoding='utf-8-sig')
print("    Completed: Composition box plots and CSV file saved.")


print("       Plotting SHAP force plots.")


try:

    fig = plt.figure(figsize=(14, 3))
    shap.force_plot(explainer.expected_value, equal_shap_obj.values[0], equal_df.iloc[0],
                    matplotlib=True, show=False)
    plt.title('(e1) SHAP Force: Equal-ratio', fontsize=12, fontweight='bold', pad=40)
    plt.savefig(f'{dir_compare}/13E1_Force_Equal.png', bbox_inches='tight', dpi=300)
    plt.close()


    fig = plt.figure(figsize=(14, 3))
    shap.force_plot(explainer.expected_value, explainer.shap_values(X.iloc[[best_idx]])[0],
                    X.iloc[best_idx], matplotlib=True, show=False)
    plt.title('(e2) SHAP Force: Best Optimal', fontsize=12, fontweight='bold', pad=40)
    plt.savefig(f'{dir_compare}/13E2_Force_Optimal.png', bbox_inches='tight', dpi=300)
    plt.close()

    df_force_eq = pd.DataFrame({'Feature': features, 'Feature_Value': equal_comp,
                                'SHAP_Value': equal_shap_obj.values[0]})
    df_force_eq['Base_Value'] = float(explainer.expected_value[0])
    df_force_eq.to_csv(f'{dir_csv}/13E1_Force_Equal_Data.csv', index=False, encoding='utf-8-sig')
    best_shap_vals = explainer.shap_values(X.iloc[[best_idx]])[0]
    df_force_opt = pd.DataFrame({'Feature': features, 'Feature_Value': X.iloc[best_idx].values,
                                 'SHAP_Value': best_shap_vals})
    df_force_opt['Base_Value'] = float(explainer.expected_value[0])
    df_force_opt.to_csv(f'{dir_csv}/13E2_Force_Optimal_Data.csv', index=False, encoding='utf-8-sig')
    print("    Completed: SHAP force plots and CSV file saved.")
except Exception as e:
    print(f"    Note: SHAP force plot generation was skipped: {e}")


print("       Plotting composition-deviation heatmap.")


deviation = (opt_samples[features].values - 0.2) * 100
dev_df = pd.DataFrame(deviation, columns=features,
                      index=[f'S{i+1}' for i in range(len(opt_samples))])


dev_df['OP'] = opt_samples[target].values
dev_df = dev_df.sort_values('OP')
op_labels = [f'{v:.1f}' for v in dev_df['OP'].values]
dev_df = dev_df.drop('OP', axis=1)

fig, ax = plt.subplots(figsize=(8, 10))
fig.patch.set_facecolor('white')


vmax = max(abs(dev_df.values.min()), abs(dev_df.values.max()))
norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

im = ax.imshow(dev_df.values, cmap='RdBu_r', norm=norm, aspect='auto')


for i in range(dev_df.shape[0]):
    for j in range(dev_df.shape[1]):
        val = dev_df.values[i, j]
        color = 'white' if abs(val) > vmax * 0.6 else 'black'
        ax.text(j, i, f'{val:+.1f}', ha='center', va='center', fontsize=9, fontweight='bold', color=color)

ax.set_xticks(range(len(features)))
ax.set_xticklabels(features, fontsize=13, fontweight='bold')
ax.set_yticks(range(len(op_labels)))
ax.set_yticklabels([f'η={op}' for op in op_labels], fontsize=9)
ax.set_ylabel('Optimal Samples (sorted by η)', fontsize=12)

cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
cbar.set_label('Deviation from Equal-ratio (% points)', fontsize=11)

plt.title('(f) Element Deviation from Equal-ratio (20%)\nin Optimal Samples',
          fontsize=14, fontweight='bold', pad=10)
plt.savefig(f'{dir_compare}/13F_Deviation_Heatmap.png', bbox_inches='tight', dpi=300)
plt.close()

dev_csv = dev_df.copy()
dev_csv.insert(0, 'OP_mV', [float(op) for op in op_labels])
dev_csv.to_csv(f'{dir_csv}/13F_Deviation_Heatmap_Data.csv', index=True, encoding='utf-8-sig')
print("    Completed: Analysis step completed.")

print(f"\nAll figures and CSV files have been saved to {dir_compare}.")
print(f"   CSV data files are located in: {dir_csv}")
