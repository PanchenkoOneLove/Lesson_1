import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


# ─── Загрузка и первичный осмотр данных ──────────────────────────────────────

data = pd.read_excel("Polynomial Regression.xlsx")

print("=== Статистика по датасету ===")
print(data.describe())

X = data[['x']]
y = data['y']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ─── Линейная регрессия ───────────────────────────────────

lin_model = LinearRegression()
lin_model.fit(X_train, y_train)
y_lin_pred = lin_model.predict(X_test)

lin_r2   = r2_score(y_test, y_lin_pred)
lin_rmse = np.sqrt(mean_squared_error(y_test, y_lin_pred))
lin_mae  = mean_absolute_error(y_test, y_lin_pred)

print("\n=== Линейная регрессия ===")
print(f"  R²   : {lin_r2:.4f}")
print(f"  RMSE : {lin_rmse:.4f}")
print(f"  MAE  : {lin_mae:.4f}")

plt.figure(figsize=(8, 5))
plt.scatter(X, y, color='steelblue', alpha=0.6, label='Данные')
plt.plot(X.sort_values('x'), lin_model.predict(X.sort_values('x')),
         color='red', linewidth=2, label='Линейная регрессия')
plt.title('Линейная регрессия', fontsize=14)
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.tight_layout()
plt.show()


# ─── Полиномиальная регрессия ─────────────────────────────────────────────────
# Идея: расширяем признаки x -> [x, x², x³, ...], затем обучаем линейную
# модель на новом пространстве признаков. Сама модель остаётся линейной
# по коэффициентам, но нелинейной по исходному признаку x.

degree = 2
poly_model = make_pipeline(
    PolynomialFeatures(degree, include_bias=False),
    LinearRegression()
)

poly_model.fit(X_train, y_train)
y_poly_pred = poly_model.predict(X_test)

poly_r2   = r2_score(y_test, y_poly_pred)
poly_rmse = np.sqrt(mean_squared_error(y_test, y_poly_pred))
poly_mae  = mean_absolute_error(y_test, y_poly_pred)

print(f"\n=== Полиномиальная регрессия (степень={degree}) ===")
print(f"  R²   : {poly_r2:.4f}")
print(f"  RMSE : {poly_rmse:.4f}")
print(f"  MAE  : {poly_mae:.4f}")

# Для гладкой кривой на графике — сортируем X
X_plot = np.linspace(X['x'].min(), X['x'].max(), 300).reshape(-1, 1)
X_plot_df = pd.DataFrame(X_plot, columns=['x'])
y_poly_plot = poly_model.predict(X_plot_df)

plt.figure(figsize=(8, 5))
plt.scatter(X, y, color='steelblue', alpha=0.6, label='Данные')
plt.plot(X_plot, y_poly_plot, color='red', linewidth=2,
         label=f'Полином степени {degree}')
plt.title(f'Полиномиальная регрессия (степень {degree})', fontsize=14)
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.tight_layout()
plt.show()


# ─── Сравнение моделей ───────────────────────────────────────────────────────

print("\n=== Сравнение моделей ===")
print(f"{'Модель':<30} {'R²':>8} {'RMSE':>10} {'MAE':>10}")
print("-" * 60)
print(f"{'Линейная регрессия':<30} {lin_r2:>8.4f} {lin_rmse:>10.4f} {lin_mae:>10.4f}")
print(f"{'Полиномиальная (deg=2)':<30} {poly_r2:>8.4f} {poly_rmse:>10.4f} {poly_mae:>10.4f}")
