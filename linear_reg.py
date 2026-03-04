import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


# ─── Загрузка и первичный осмотр данных ──────────────────────────────────────

df = pd.read_csv("house_price_regression_dataset.csv", sep=',')

df = df.rename(columns={
    'Square_Footage':       'Площадь футы',
    'Num_Bedrooms':         'Кол-во спален',
    'Num_Bathrooms':        'Кол-во ванных',
    'Year_Built':           'Год постройки',
    'Lot_Size':             'Размер участка',
    'Garage_Size':          'Размер гаража',
    'Neighborhood_Quality': 'Качество района',
    'House_Price':          'Цена дома',
})

print("=== Структура датасета ===")
print(df.shape)
print(df.dtypes)

print("\n=== Статистика по признакам ===")
print(df.describe())

print("\n=== Проверка пропущенных значений ===")
print(df.isnull().sum())


# ─── Корреляционный анализ ───────────────────────────────────────────────────
# Коэффициент корреляции Пирсона показывает линейную связь между признаком
# и целевой переменной. Диапазон: [-1, 1].
# |r| > 0.7 — сильная связь, 0.3–0.7 — умеренная, < 0.3 — слабая.

print("\n=== Корреляция признаков с ценой дома ===")
print(df.corr(numeric_only=True)['Цена дома'].sort_values(ascending=False))


# ─── Подготовка данных ───────────────────────────────────────────────────────

features = [
    'Площадь футы', 'Кол-во спален', 'Кол-во ванных',
    'Год постройки', 'Размер участка', 'Качество района'
]

X = df[features]
y = df['Цена дома']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nТренировочная выборка: {X_train.shape[0]} записей")
print(f"Тестовая выборка:      {X_test.shape[0]} записей")


# ─── Обучение модели ─────────────────────────────────────────────────────────
# Множественная линейная регрессия:
# Цена = w0 + w1*Площадь + w2*Спальни + ... + w6*Качество_района
# Коэффициенты w находятся методом наименьших квадратов (МНК):
# W = (X^T * X)^-1 * X^T * y

model = LinearRegression()
model.fit(X_train, y_train)

print("\n=== Коэффициенты модели ===")
for name, coef in zip(features, model.coef_):
    print(f"  {name:25s}: {coef:+.2f}")
print(f"  {'Свободный член (w0)':25s}: {model.intercept_:+.2f}")

y_pred = model.predict(X_test)


# ─── Метрики качества ────────────────────────────────────────────────────────
# R² между y_test и y_pred показывает, какую долю дисперсии реальных значений
# объясняет модель. R²=1 — идеал, R²=0 — модель не лучше предсказания среднего.

mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)

print("\n=== Метрики на тестовой выборке ===")
print(f"  R²   (коэф. детерминации): {r2:.4f}")
print(f"  MSE  (среднекв. ошибка):   {mse:,.2f}")
print(f"  RMSE (корень из MSE):       {rmse:,.2f}")
print(f"  MAE  (средн. абс. ошибка): {mae:,.2f}")


# ─── Визуализация ────────────────────────────────────────────────────────────

plt.figure(figsize=(8, 6))
sns.regplot(
    data=df,
    x='Площадь футы',
    y='Цена дома',
    scatter_kws={'alpha': 0.5, 's': 40},
    line_kws={'color': 'red', 'linewidth': 2}
)
plt.title('Зависимость цены дома от площади', fontsize=14)
plt.xlabel('Площадь (кв. футы)', fontsize=11)
plt.ylabel('Цена дома ($)', fontsize=11)
plt.tight_layout()
plt.show()
