import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# 1. Вхідні дані (Варіант 10)
x1 = np.array([3, 4, 6, 8, 7, 10, 14, 18, 21, 23, 18, 20, 15, 13, 16, 18, 33, 35, 36, 40])
x2 = np.array([1, 6, 8, 5, 10, 11, 15, 18, 19, 19, 15, 19, 17, 20, 22, 23, 33, 36, 37, 38])
x3 = np.array([5, 8, 10, 9, 8, 12, 14, 16, 22, 24, 16, 17, 21, 25, 27, 28, 26, 28, 29, 33])
y = np.array([45, 260, 420, 364, 507, 919, 1629, 2648, 3266, 3598, 2231, 3080, 2205, 2240, 2957, 3435, 8808, 10000, 10764, 12400])

n = len(y)
m = 3 # кількість факторів (x1, x2, x3)
alpha = 0.05

print("--- ЗАВДАННЯ 1: АЛГОРИТМ ФАРРАРА-ГЛОБЕРА ---")
# Стандартизація даних 
X_raw = np.stack([x1, x2, x3], axis=1)
X_mean = np.mean(X_raw, axis=0)
X_std = np.sqrt(np.sum((X_raw - X_mean)**2, axis=0)) # n * sigma^2
X_star = (X_raw - X_mean) / X_std

# Кореляційна матриця 
r = X_star.T @ X_star
det_r = np.linalg.det(r)
print(f"Визначник кореляційної матриці: {det_r:.4f}")

# Критерій Пірсона (Chi-square) 
chi_obs = -(n - 1 - (2*m + 5)/6) * np.log(det_r)
chi_crit = stats.chi2.ppf(1 - alpha, m*(m-1)/2)
print(f"Хі-квадрат спостережуване: {chi_obs:.2f}")
print(f"Хі-квадрат критичне: {chi_crit:.2f}")
print("Висновок: Мультиколінеарність " + ("присутня" if chi_obs > chi_crit else "відсутня"))

# F-критерії для кожного регресора
C = np.linalg.inv(r)
F_obs = (np.diag(C) - 1) * (n - m) / (m - 1)
F_crit = stats.f.ppf(1 - alpha, m - 1, n - m)
print(f"\nF-критерії для змінних x1, x2, x3: {F_obs}")
print(f"F-критичне: {F_crit:.2f}")

print("\n--- ЗАВДАННЯ 2-4: МНК ТА ПАРАМЕТРИ МОДЕЛІ ---")
# Формування матриці планування X для функції: y = b0 + b1(x1+x2) + b2(x1+x2)^2 + b3*x3 
X_model = np.stack([
    np.ones(n),           # для b0
    (x1 + x2),            # для b1
    (x1 + x2)**2,         # для b2
    x3                    # для b3
], axis=1)

# Розрахунок параметрів b за МНК: b = (X^T * X)^-1 * X^T * y 
XTX_inv = np.linalg.inv(X_model.T @ X_model)
b = XTX_inv @ X_model.T @ y

print(f"Оцінені параметри: b0={b[0]:.3f}, b1={b[1]:.3f}, b2={b[2]:.3f}, b3={b[3]:.3f}")

# Розрахунок відгуку моделі (y_hat)
y_hat = X_model @ b

# Критерій найменших квадратів (Phi)
phi = np.sum((y - y_hat)**2)
print(f"Значення критерію МНК: {phi:.2f}")

print("\n--- ЗАВДАННЯ 3: ТАБЛИЦЯ РЕЗУЛЬТАТІВ ---")
print(f"{'№':<3} | {'y (факт)':<10} | {'y (модель)':<10} | {'Помилка':<10}")
for i in range(n):
    print(f"{i+1:<3} | {y[i]:<10.2f} | {y_hat[i]:<10.2f} | {y[i]-y_hat[i]:<10.2f}")

print("\n--- ЗАВДАННЯ 6: КОРЕЛЯЦІЙНО-РЕГРЕСІЙНИЙ АНАЛІЗ ---")
# Індекс детермінації R^2 
y_mean = np.mean(y)
R2 = 1 - (np.sum((y - y_hat)**2) / np.sum((y - y_mean)**2))
r_corr = np.sqrt(R2)
print(f"Коефіцієнт детермінації R^2: {R2:.4f}")
print(f"Індекс кореляції r: {r_corr:.4f}")

# Оцінка адекватності за Фішером 
F_reg = (R2 / m) / ((1 - R2) / (n - m - 1))
F_reg_crit = stats.f.ppf(1 - alpha, m, n - m - 1)
print(f"F-статистика моделі: {F_reg:.2f}, F-критичне: {F_reg_crit:.2f}")
print("Модель " + ("адекватна" if F_reg > F_reg_crit else "неадекватна"))

# Статистична значимість коефіцієнтів (Стьюдент) 
s2_resid = phi / (n - m - 1)
standard_errors = np.sqrt(s2_resid * np.diag(XTX_inv))
t_obs = np.abs(b / standard_errors)
t_crit = stats.t.ppf(1 - alpha/2, n - m - 1)
print(f"\nt-спостережуване для b0-b3: {t_obs}")
print(f"t-критичне: {t_crit:.2f}")

# ЗАВДАННЯ 5: ГРАФІК
plt.figure(figsize=(10, 6))
plt.scatter(range(1, n+1), y, color='red', label='Спостереження (y)', zorder=5)
plt.plot(range(1, n+1), y_hat, color='blue', linestyle='--', marker='^', label='Модель (y_hat)')
plt.title('Порівняння спостережуваних та розрахованих даних')
plt.xlabel('Номер спостереження')
plt.ylabel('Значення Y')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()