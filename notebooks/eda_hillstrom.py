# EDA: Hillstrom Email Marketing Dataset
# Этап 3 — Исследование датасета

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklift.datasets import fetch_hillstrom

# ── 1. Загрузка данных ──────────────────────────────────────────────

dataset = fetch_hillstrom(target_col='conversion', return_X_y_t=True)
X, y, t = dataset

df = X.copy()
df['conversion'] = y
df['treatment'] = t

print(f"Shape: {df.shape}")
print(f"\nTarget variable distribution (conversion):\n{y.value_counts(normalize=True).to_string()}")
print(f"\nTreatment distribution:\n{t.value_counts(normalize=True).to_string()}")

# ── 2. Первичный обзор ──────────────────────────────────────────────

print("\n\n=== First 5 rows ===")
print(df.head())

print("\n\n=== Data types ===")
print(df.dtypes)

print("\n\n=== Describe ===")
print(df.describe())

# ── 3. Пропуски и дубликаты ─────────────────────────────────────────

print(f"\n\nMissing values:\n{df.isnull().sum()}")
print(f"\nDuplicate rows: {df.duplicated().sum()}")

# ── 4. Конверсия по группам treatment ───────────────────────────────

print("\n\n=== Conversion rate by treatment group ===")
conversion_by_treatment = df.groupby('treatment')['conversion'].agg(['mean', 'count'])
print(conversion_by_treatment)

# ── 5. Анализ числовых признаков ──────────────────────────────────

num_cols = df.select_dtypes(include=[np.number]).columns
print(f"\n\nNumeric columns: {num_cols.tolist()}")

# Распределение числовых признаков
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()
for i, col in enumerate(num_cols[:6]):
    sns.histplot(df[col], bins=50, ax=axes[i])
    axes[i].set_title(f'Distribution: {col}')
plt.tight_layout()
plt.savefig('outputs/reports/eda_numeric_distributions.png', dpi=100)
plt.close()

# ── 6. Выбросы (boxplot) ─────────────────────────────────────────

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()
for i, col in enumerate(num_cols[:6]):
    sns.boxplot(x=df[col], ax=axes[i])
    axes[i].set_title(f'Boxplot: {col}')
plt.tight_layout()
plt.savefig('outputs/reports/eda_boxplots.png', dpi=100)
plt.close()

# ── 7. Конверсия по категориальным признакам ─────────────────────

cat_cols = df.select_dtypes(include=['object', 'category']).columns
print(f"\nCategorical features: {cat_cols.tolist()}")

for col in cat_cols:
    print(f"\n--- {col} ---")
    print(df[col].value_counts())
    cross = pd.crosstab(df[col], df['conversion'], normalize='index')
    print(f"Conversion rate by {col}:")
    print(cross)

# ── 8. Корреляционная матрица ─────────────────────────────────────

plt.figure(figsize=(12, 10))
corr = df.select_dtypes(include=[np.number]).corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu', center=0)
plt.title('Correlation Matrix')
plt.tight_layout()
plt.savefig('outputs/reports/eda_correlation_matrix.png', dpi=100)
plt.close()

# ── 9. Выводы ──────────────────────────────────────────────────────

print("\n\n" + "="*60)
print("ВЫВОДЫ ПО РЕЗУЛЬТАТАМ ИССЛЕДОВАНИЯ")
print("="*60)

treatment_dist = t.value_counts(normalize=True)
print(f"""
1. Размер датасета: {df.shape[0]} строк, {df.shape[1]} колонок
2. Конверсия в среднем: {y.mean():.4f} ({y.mean()*100:.2f}%)
3. Пропуски: {df.isnull().sum().sum()}
4. Дубликаты: {df.duplicated().sum()}
5. Категориальных признаков: {len(cat_cols)}
6. Числовых признаков: {len(num_cols)}
7. Treatment (3 группы):
   - Mens E-Mail:   {treatment_dist.get('Mens E-Mail', 0)*100:.1f}%
   - Womens E-Mail: {treatment_dist.get('Womens E-Mail', 0)*100:.1f}%
   - No E-Mail:     {treatment_dist.get('No E-Mail', 0)*100:.1f}%
8. Конверсия по группам:
   - Mens E-Mail:   {conversion_by_treatment.loc['Mens E-Mail', 'mean']*100:.2f}%
   - Womens E-Mail: {conversion_by_treatment.loc['Womens E-Mail', 'mean']*100:.2f}%
   - No E-Mail:     {conversion_by_treatment.loc['No E-Mail', 'mean']*100:.2f}%
""")
