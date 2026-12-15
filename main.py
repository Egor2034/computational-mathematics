import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

print('=' * 60)
print('ЛАБОРАТОРНАЯ РАБОТА №8. ВАРИАНТ 14')
print('=' * 60)

# ЗАДАНИЕ 1: Классический метод Грама — Шмидта
def gram_schmidt_classical(A):
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = np.dot(Q[:, i], A[:, j])
            v = v - R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        if R[j, j] < 1e-15:
            raise ValueError(f'Столбец {j} линейно зависим')
        Q[:, j] = v / R[j, j]
    return Q, R


# ЗАДАНИЕ 2: Модифицированный метод Грама — Шмидта
def gram_schmidt_modified(A):
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    V = A.astype(float).copy()
    for i in range(n):
        R[i, i] = np.linalg.norm(V[:, i])
        if R[i, i] < 1e-15:
            raise ValueError(f'Столбец {i} линейно зависим')
        Q[:, i] = V[:, i] / R[i, i]
        for j in range(i + 1, n):
            R[i, j] = np.dot(Q[:, i], V[:, j])
            V[:, j] = V[:, j] - R[i, j] * Q[:, i]
    return Q, R


# ЗАДАНИЕ 3: Метод отражений Хаусхолдера
def householder(A):
    m, n = A.shape
    R = A.astype(float).copy()
    Q = np.eye(m)
    for k in range(n):
        x = R[k:, k].copy()
        if np.linalg.norm(x) < 1e-15:
            continue
        v = x.copy()
        # При нулевом первом элементе выбираем знак +1.
        sign = 1.0 if v[0] >= 0 else -1.0
        v[0] = v[0] + sign * np.linalg.norm(x)
        v = v / np.linalg.norm(v)
        R[k:, k:] = R[k:, k:] - 2 * np.outer(v, np.dot(v, R[k:, k:]))
        H = np.eye(m)
        H[k:, k:] = H[k:, k:] - 2 * np.outer(v, v)
        Q = Q @ H
    return Q[:, :n], R[:n, :n]


# ЗАДАНИЕ 4: Метод вращений Гивенса
def givens(A):
    m, n = A.shape
    R = A.astype(float).copy()
    Q = np.eye(m)
    for j in range(n):
        for i in range(m - 1, j, -1):
            a = R[i - 1, j]
            b = R[i, j]
            if abs(b) < 1e-15:
                continue
            r = np.hypot(a, b)
            c = a / r
            s = -b / r
            G = np.eye(m)
            G[i - 1, i - 1] = c
            G[i, i] = c
            G[i - 1, i] = -s
            G[i, i - 1] = s
            R = G @ R
            Q = Q @ G.T
    return Q[:, :n], R[:n, :n]


# Матрица и вектор варианта 14
A = np.array([[2, 1, 0, 0],
              [1, 2, 1, 0],
              [0, 1, 2, 1],
              [0, 0, 1, 2]], dtype=float)
b = np.array([1, 1, 0, 0], dtype=float)
methods = [
    ('Классич. Г-Ш', gram_schmidt_classical),
    ('Модифиц. Г-Ш', gram_schmidt_modified),
    ('Хаусхолдер', householder),
    ('Гивенс', givens),
]
np.set_printoptions(precision=8, suppress=True)
print('\nМатрица A:')
print(A)
print('Вектор b:', b)

# ЗАДАНИЯ 1–4: QR-разложение четырьмя методами
results = []
for number, (name, method) in enumerate(methods, start=1):
    print(f'\n--- Задание {number}: {name} ---')
    start = time.perf_counter()
    Q, R = method(A)
    elapsed = (time.perf_counter() - start) * 1000
    orth_err = np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]), ord='fro')
    qr_err = np.linalg.norm(A - Q @ R, ord='fro')
    results.append((name, orth_err, qr_err, elapsed))
    print('Матрица Q:')
    print(Q)
    print('Матрица R:')
    print(R)
    print(f'Ошибка ортогональности ||Q^T Q - I||_F = {orth_err:.6e}')
    print(f'Ошибка разложения ||A - QR||_F = {qr_err:.6e}')

# ЗАДАНИЕ 5: Сравнение методов
print('\n--- Задание 5: Сравнение методов ---')
print(f"{'Метод':<18} {'||Q^T Q - I||':<20} {'||A - QR||':<20} {'Время (мс)':<12}")
print('-' * 75)
for name, orth_err, qr_err, elapsed in results:
    print(f'{name:<18} {orth_err:<20.6e} {qr_err:<20.6e} {elapsed:<12.4f}')

# ЗАДАНИЕ 6: Решение СЛАУ через QR-разложение
print('\n--- Задание 6: Решение СЛАУ Ax = b ---')
Q, R = householder(A)
qtb = Q.T @ b
n = len(b)
x = np.zeros(n)
for i in range(n - 1, -1, -1):
    x[i] = (qtb[i] - np.dot(R[i, i + 1:], x[i + 1:])) / R[i, i]
x_np = np.linalg.solve(A, b)
print(f'Решение QR-методом: {x}')
print(f'Решение numpy.linalg.solve: {x_np}')
print(f'Разница решений: {np.linalg.norm(x - x_np):.6e}')
print(f'Невязка ||Ax - b||: {np.linalg.norm(A @ x - b):.6e}')

# ЗАДАНИЕ 7: Исследование устойчивости на матрицах Гильберта
def hilbert(n):
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            H[i, j] = 1.0 / (i + j + 1)
    return H


print('\n--- Задание 7: Исследование устойчивости ---')
sizes = [3, 4, 5, 6, 7, 8]
errors = {name: [] for name, _ in methods}
print(f"{'n':<5}" + ''.join(f'{name:<20}' for name, _ in methods))
print('-' * 85)
for n in sizes:
    H = hilbert(n)
    for name, method in methods:
        try:
            Q, R = method(H)
            orth_err = np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]), ord='fro')
            errors[name].append(orth_err)
        except ValueError:
            errors[name].append(np.nan)
    print(f'{n:<5}' + ''.join(f'{errors[name][-1]:<20.6e}' for name, _ in methods))

plt.figure(figsize=(8, 5))
for name in errors:
    if not np.isnan(errors[name]).all():
        plt.semilogy(sizes, errors[name], 'o-', label=name)
plt.title('Ошибка ортогональности Q для матрицы Гильберта')
plt.xlabel('Размер матрицы n')
plt.ylabel('||Q^T Q - I||_F')
plt.xticks(sizes)
plt.legend()
plt.grid(True, which='both', linestyle='--', alpha=0.7)
output_path = Path(__file__).resolve().parent / 'lab8_hilbert.png'
plt.savefig(output_path, dpi=200, bbox_inches='tight')
print(f'График сохранён: {output_path}')
plt.show()

print('\n' + '=' * 60)
print('ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ')
print('=' * 60)