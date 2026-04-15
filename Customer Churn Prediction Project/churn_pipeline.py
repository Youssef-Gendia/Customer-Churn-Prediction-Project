import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, classification_report
)
from xgboost import XGBClassifier


PLOT_STYLE = {
    'figure.facecolor': '#0d1117',
    'axes.facecolor': '#161b22',
    'axes.edgecolor': '#30363d',
    'axes.labelcolor': '#c9d1d9',
    'text.color': '#c9d1d9',
    'xtick.color': '#8b949e',
    'ytick.color': '#8b949e',
    'grid.color': '#21262d',
    'grid.alpha': 0.5,
}


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(r"C:\Users\mosta\OneDrive\Desktop\Data Science Projects\Customer Churn Prediction Project\WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    df['totalcharges'] = pd.to_numeric(df['totalcharges'], errors='coerce')
    df['totalcharges'].fillna(df['totalcharges'].median(), inplace=True)
    df.drop(columns=['customerid'], errors='ignore', inplace=True)
    df['churn'] = df['churn'].map({'Yes': 1, 'No': 0})
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    bins = [0, 12, 24, 36, 48, 60, 72, np.inf]
    labels = ['0-12', '12-24', '24-36', '36-48', '48-60', '60-72', '72+']
    df['tenure_group'] = pd.cut(df['tenure'], bins=bins, labels=labels, right=False)

    service_cols = [
        'phoneservice', 'multiplelines', 'internetservice',
        'onlinesecurity', 'onlinebackup', 'deviceprotection',
        'techsupport', 'streamingtv', 'streamingmovies'
    ]
    df['total_services'] = df[service_cols].apply(
        lambda row: sum(1 for v in row if v not in ['No', 'No phone service', 'No internet service', 0, '0']),
        axis=1
    )

    df['avg_monthly_value'] = np.where(
        df['tenure'] > 0,
        df['totalcharges'] / df['tenure'],
        df['monthlycharges']
    )
    return df


def eda_plots(df: pd.DataFrame, output_dir: str = '.'):
    plt.rcParams.update(PLOT_STYLE)
    gold = '#FFD700'
    blue = '#1f6feb'
    red = '#f85149'

    fig, ax = plt.subplots(figsize=(8, 5))
    counts = df['churn'].value_counts()
    bars = ax.bar(['No Churn', 'Churn'], counts.values, color=[blue, red], width=0.5, edgecolor='none')
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30, str(val),
                ha='center', va='bottom', color=gold, fontsize=13, fontweight='bold')
    ax.set_title('Churn Distribution', fontsize=16, color=gold, pad=15)
    ax.set_ylabel('Count', fontsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/churn_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 5))
    ct = pd.crosstab(df['contract'], df['churn'], normalize='index') * 100
    ct.columns = ['No Churn', 'Churn']
    ct.plot(kind='bar', ax=ax, color=[blue, red], edgecolor='none', width=0.6)
    ax.set_title('Churn Rate by Contract Type', fontsize=16, color=gold, pad=15)
    ax.set_xlabel('Contract Type', fontsize=12)
    ax.set_ylabel('Percentage (%)', fontsize=12)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20)
    ax.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#c9d1d9')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/churn_vs_contract.png', dpi=150, bbox_inches='tight')
    plt.close()

    fig, ax = plt.subplots(figsize=(9, 5))
    df.groupby('churn')['monthlycharges'].plot(
        kind='kde', ax=ax,
        color=[blue, red],
        linewidth=2.5
        # Removed: label=['No Churn', 'Churn']
    )
    # Assign labels to the lines after they are created
    ax.lines[0].set_label('No Churn')
    ax.lines[1].set_label('Churn')

    ax.fill_between(
        ax.lines[0].get_xdata(), ax.lines[0].get_ydata(), alpha=0.15, color=blue
    )
    ax.fill_between(
        ax.lines[1].get_xdata(), ax.lines[1].get_ydata(), alpha=0.15, color=red
    )
    ax.set_title('Monthly Charges Distribution by Churn', fontsize=16, color=gold, pad=15)
    ax.set_xlabel('Monthly Charges ($)', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#c9d1d9')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/churn_vs_monthlycharges.png', dpi=150, bbox_inches='tight')
    plt.close()

    num_df = df.select_dtypes(include=[np.number]).drop(columns=['churn'], errors='ignore')
    corr = num_df.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, ax=ax,
        cmap='RdYlBu_r', center=0,
        annot=True, fmt='.2f', annot_kws={'size': 9},
        linewidths=0.5, linecolor='#0d1117',
        cbar_kws={'shrink': 0.8}
    )
    ax.set_title('Feature Correlation Heatmap', fontsize=16, color=gold, pad=15)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/correlation_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()

    print('[EDA] All plots saved.')


def build_preprocessor(X: pd.DataFrame):
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    preprocessor = ColumnTransformer(transformers=[
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ])
    return preprocessor


def train_models(X_train, y_train, preprocessor):
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
        'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced', n_jobs=-1),
        'XGBoost': XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=6,
                                  scale_pos_weight=3, random_state=42, eval_metric='logloss', verbosity=0)
    }
    fitted = {}
    for name, clf in models.items():
        pipe = Pipeline([('preprocessor', preprocessor), ('classifier', clf)])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        print(f'[TRAIN] {name} — done.')
    return fitted


def evaluate_models(fitted_models: dict, X_test, y_test, output_dir: str = '.'):
    plt.rcParams.update(PLOT_STYLE)
    gold = '#FFD700'

    results = {}
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ['#1f6feb', '#3fb950', '#f85149']

    for (name, pipe), color in zip(fitted_models.items(), colors):
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1': f1_score(y_test, y_pred),
            'ROC-AUC': roc_auc_score(y_test, y_prob)
        }
        results[name] = metrics
        print(f'\n{"="*50}')
        print(f'  {name}')
        print(f'{"="*50}')
        for k, v in metrics.items():
            print(f'  {k:<12}: {v:.4f}')
        print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        ax.plot(fpr, tpr, color=color, lw=2.5, label=f'{name} (AUC={metrics["ROC-AUC"]:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    ax.set_title('ROC Curves — Model Comparison', fontsize=16, color=gold, pad=15)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#c9d1d9', fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/roc_curves.png', dpi=150, bbox_inches='tight')
    plt.close()

    return results


def plot_feature_importance(pipe, model_name: str, output_dir: str = '.'):
    plt.rcParams.update(PLOT_STYLE)
    gold = '#FFD700'
    clf = pipe.named_steps['classifier']
    preprocessor = pipe.named_steps['preprocessor']

    if not hasattr(clf, 'feature_importances_'):
        return

    cat_encoder = preprocessor.named_transformers_['cat'].named_steps['encoder']
    num_cols = preprocessor.transformers_[0][2]
    cat_feature_names = cat_encoder.get_feature_names_out(preprocessor.transformers_[1][2]).tolist()
    feature_names = list(num_cols) + cat_feature_names

    importances = clf.feature_importances_
    indices = np.argsort(importances)[::-1][:20]

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.YlOrRd(np.linspace(0.4, 0.9, len(indices)))
    ax.barh(
        [feature_names[i] for i in indices[::-1]],
        importances[indices[::-1]],
        color=colors, edgecolor='none'
    )
    ax.set_title(f'Top 20 Feature Importances — {model_name}', fontsize=16, color=gold, pad=15)
    ax.set_xlabel('Importance', fontsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/feature_importance_{model_name.replace(" ", "_").lower()}.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print(f'[PLOT] Feature importance saved for {model_name}.')


def select_and_save(fitted_models: dict, results: dict, output_dir: str = '.'):
    best_name = max(results, key=lambda n: results[n]['ROC-AUC'])
    best_pipe = fitted_models[best_name]
    print(f'\n[WINNER] Best model: {best_name} | ROC-AUC: {results[best_name]["ROC-AUC"]:.4f}')

    with open(f'{output_dir}/best_model.pkl', 'wb') as f:
        pickle.dump({'model': best_pipe, 'model_name': best_name}, f)

    preprocessor_obj = best_pipe.named_steps['preprocessor']
    with open(f'{output_dir}/preprocessor.pkl', 'wb') as f:
        pickle.dump(preprocessor_obj, f)

    print('[SAVED] best_model.pkl and preprocessor.pkl written.')
    return best_name, best_pipe


def main():
    DATA_PATH = 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
    OUTPUT_DIR = '.'

    df = load_and_clean(DATA_PATH)
    df = feature_engineering(df)

    eda_plots(df, output_dir=OUTPUT_DIR)

    X = df.drop(columns=['churn'])
    y = df['churn']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(X_train)
    fitted_models = train_models(X_train, y_train, preprocessor)
    results = evaluate_models(fitted_models, X_test, y_test, output_dir=OUTPUT_DIR)
    best_name, best_pipe = select_and_save(fitted_models, results, output_dir=OUTPUT_DIR)

    for name, pipe in fitted_models.items():
        plot_feature_importance(pipe, name, output_dir=OUTPUT_DIR)

    print('\n[DONE] Pipeline complete.')


if __name__ == '__main__':
    main()