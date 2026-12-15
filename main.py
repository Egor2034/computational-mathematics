from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

print('=' * 60)
print('ЛАБОРАТОРНАЯ РАБОТА №7. ВАРИАНТ 14')
print('=' * 60)

# ЗАДАНИЕ 1: Метод Эйлера
# y' = 2y + x, y(0) = 0; точное решение: y = (e^(2x) - 2x - 1) / 4
def f(x, y):
    return 2 * y + x


def exact_solution(x):
    return (np.exp(2 * x) - 2 * x - 1) / 4


def euler(f, x0, y0, x_end, h):
    n = round((x_end - x0) / h)
    x = np.zeros(n + 1)
    y = np.zeros(n + 1)
    x[0] = x0
    y[0] = y0
    for i in range(n):
        x[i + 1] = x[i] + h
        y[i + 1] = y[i] + h * f(x[i], y[i])
    return x, y


x0 = 0.0
y0 = 0.0
x_end = 1.0
h = 0.1

x_euler, y_euler = euler(f, x0, y0, x_end, h)
x_exact = np.linspace(x0, x_end, 100)
y_exact = exact_solution(x_exact)

print('\n--- Задание 1: Метод Эйлера ---')
print(f'h = {h}')
print(f"{'x':<10} {'Эйлер':<15} {'Точное':<15} {'Ошибка':<15}")
print('-' * 55)
for i in range(len(x_euler)):
    err = abs(y_euler[i] - exact_solution(x_euler[i]))
    print(f'{x_euler[i]:<10.4f} {y_euler[i]:<15.8f} {exact_solution(x_euler[i]):<15.8f} {err:<15.8f}')

# ЗАДАНИЕ 2: Метод Рунге-Кутты 4-го порядка
def rk4(f, x0, y0, x_end, h):
    n = round((x_end - x0) / h)
    x = np.zeros(n + 1)
    y = np.zeros(n + 1)
    x[0] = x0
    y[0] = y0
    for i in range(n):
        x[i + 1] = x[i] + h
        k1 = f(x[i], y[i])
        k2 = f(x[i] + h / 2, y[i] + h / 2 * k1)
        k3 = f(x[i] + h / 2, y[i] + h / 2 * k2)
        k4 = f(x[i] + h, y[i] + h * k3)
        y[i + 1] = y[i] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x, y


x_rk4, y_rk4 = rk4(f, x0, y0, x_end, h)
print('\n--- Задание 2: Метод Рунге-Кутты 4-го порядка ---')
print(f'h = {h}')
print(f"{'x':<10} {'Рунге-Кутта':<15} {'Точное':<15} {'Ошибка':<15}")
print('-' * 55)
for i in range(len(x_rk4)):
    err = abs(y_rk4[i] - exact_solution(x_rk4[i]))
    print(f'{x_rk4[i]:<10.4f} {y_rk4[i]:<15.8f} {exact_solution(x_rk4[i]):<15.8f} {err:<15.8f}')

# ЗАДАНИЕ 3: Сравнение методов
print('\n--- Задание 3: Сравнение методов ---')
print(f"{'h':<10} {'Ошибка Эйлера':<18} {'Ошибка РК4':<18} {'Отношение Эйлер/РК4':<18}")
print('-' * 70)
h_values = [0.1, 0.05, 0.025, 0.01, 0.005]
errors_euler = []
errors_rk4 = []
for h in h_values:
    x_e, y_e = euler(f, x0, y0, x_end, h)
    x_r, y_r = rk4(f, x0, y0, x_end, h)
    err_e = abs(y_e[-1] - exact_solution(x_end))
    err_r = abs(y_r[-1] - exact_solution(x_end))
    errors_euler.append(err_e)
    errors_rk4.append(err_r)
    print(f'{h:<10.3f} {err_e:<18.8e} {err_r:<18.8e} {err_e / err_r:<18.2f}')

# ЗАДАНИЕ 4: Визуализация
print('\n--- Задание 4: Графики ---')
output_dir = Path(__file__).resolve().parent
plt.figure(figsize=(8, 5))
x_fine = np.linspace(x0, x_end, 200)
y_fine = exact_solution(x_fine)
plt.plot(x_fine, y_fine, 'k-', linewidth=2, label='Точное решение')
plt.plot(x_euler, y_euler, 'ro-', linewidth=1, markersize=4, label='Метод Эйлера')
plt.plot(x_rk4, y_rk4, 'bs-', linewidth=1, markersize=4, label='Рунге-Кутта 4')
plt.title('Сравнение методов решения ОДУ')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.grid(True)
plt.savefig(output_dir / 'lab7_solutions.png', dpi=200, bbox_inches='tight')

plt.figure(figsize=(8, 5))
plt.loglog(h_values, errors_euler, 'o-', label='Метод Эйлера', linewidth=2)
plt.loglog(h_values, errors_rk4, 's-', label='Рунге-Кутта 4', linewidth=2)
plt.title('Зависимость ошибки от шага')
plt.xlabel('Шаг h')
plt.ylabel('Ошибка в конечной точке')
plt.legend()
plt.grid(True, which='both', linestyle='--', alpha=0.7)
plt.savefig(output_dir / 'lab7_errors.png', dpi=200, bbox_inches='tight')
print(f'Графики сохранены в папке: {output_dir}')
plt.show()

# ЗАДАНИЕ 5: Исследование порядка точности
print('\n--- Задание 5: Исследование порядка точности ---')
# Общая формула подходит и для шагов 0.025 и 0.01.
for i in range(len(h_values) - 1):
    denominator = np.log(h_values[i] / h_values[i + 1])
    p_euler = np.log(errors_euler[i] / errors_euler[i + 1]) / denominator
    p_rk4 = np.log(errors_rk4[i] / errors_rk4[i + 1]) / denominator
    print(f'h: {h_values[i]:.3f} -> {h_values[i + 1]:.3f}: '
          f'p_Эйлер = {p_euler:.2f}, p_РК4 = {p_rk4:.2f}')

print('\n' + '=' * 60)
print('ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ')
print('=' * 60)
