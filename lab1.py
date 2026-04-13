import random
import time
import copy

def generate_matrix(n):
    A = []
    for i in range(n):
        row = []
        for j in range(n):
            row.append(random.uniform(-1, 1))
        A.append(row)
    return A

def generate_vector(n):
    b = []
    for i in range(n):
        b.append(random.uniform(-1, 1))
    return b

def hilbert_matrix(n):
    H = []
    for i in range(n):
        row = []
        for j in range(n):
            row.append(1/(i+j+1))
        H.append(row)
    return H

def copy_matrix(A):
    return copy.deepcopy(A)

def gauss(A, b):
    A = copy_matrix(A)
    b = b.copy()
    n = len(A)

    for k in range(n):
        pivot = A[k][k]
        for j in range(k, n):
            A[k][j] = A[k][j] / pivot
        b[k] = b[k] / pivot
        for i in range(k+1, n):
            factor = A[i][k]
            for j in range(k, n):
                A[i][j] = A[i][j] - factor * A[k][j]
            b[i] = b[i] - factor * b[k]
    x = [0] * n
    for i in range(n-1, -1, -1):
        x[i] = b[i]
        for j in range(i+1, n):
            x[i] = x[i] - A[i][j] * x[j]

    return x

def gauss_pivot(A,b):
    A = copy_matrix(A)
    b = b.copy()
    n = len(A)
    for k in range(n):
        max_row = k
        max_val = abs(A[k][k])
        for i in range(k+1,n):
            if abs(A[i][k]) > max_val:
                max_val = abs(A[i][k])
                max_row = i
        if max_row != k:
            A[k], A[max_row] = A[max_row], A[k]
            b[k], b[max_row] = b[max_row], b[k]
        pivot = A[k][k]

        for j in range(k, n):
            A[k][j] = A[k][j] / pivot
        b[k] = b[k] / pivot
        for i in range(k + 1, n):
            factor = A[i][k]
            for j in range(k, n):
                A[i][j] = A[i][j] - factor * A[k][j]
            b[i] = b[i] - factor * b[k]
    x = [0] * n
    for i in range(n - 1, -1, -1):
        x[i] = b[i]
        for j in range(i + 1, n):
            x[i] = x[i] - A[i][j] * x[j]

    return x

def lu_decomposition(A):
    # размер матрицы
    n = len(A)

    # создаём матрицы L и U из нулей
    L = [[0]*n for _ in range(n)]
    U = [[0]*n for _ in range(n)]

    # делаем L единичной матрицей (1 на диагонали)
    for i in range(n):
        L[i][i] = 1

    # главный цикл LU-разложения
    for k in range(n):

        # ----------- считаем строку U -----------
        # заполняем k-ю строку матрицы U
        for j in range(k, n):
            s = 0
            # считаем сумму L[k][p] * U[p][j]
            for p in range(k):
                s += L[k][p] * U[p][j]

            # формула U[k][j]
            U[k][j] = A[k][j] - s

        # ----------- считаем столбец L -----------
        # заполняем k-й столбец матрицы L
        for i in range(k+1, n):
            s = 0
            # считаем сумму L[i][p] * U[p][k]
            for p in range(k):
                s += L[i][p] * U[p][k]

            # формула L[i][k]
            L[i][k] = (A[i][k] - s) / U[k][k]

    return L, U
def forward_substitution(L, b):
    n = len(L)
    y = [0] * n

    for i in range(n):
        y[i] = b[i]
        for j in range(i):
            y[i] -= L[i][j] * y[j]

    return y


def back_substitution(U, y):
    n = len(U)
    x = [0] * n

    for i in range(n-1, -1, -1):
        x[i] = y[i]
        for j in range(i+1, n):
            x[i] -= U[i][j] * x[j]
        x[i] = x[i] / U[i][i]

    return x


def solve_lu(A, b):
    L, U = lu_decomposition(A)
    y = forward_substitution(L, b)
    x = back_substitution(U, y)
    return x

def mat_vec_mult(A, x):
    n = len(A)
    b = [0] * n
    for i in range(n):
        for j in range(n):
            b[i] += A[i][j] * x[j]
    return b

def residual(A, x, b):
    n = len(A)
    r = 0
    for i in range(n):
        s = 0
        for j in range(n):
            s += A[i][j] * x[j]
        r += (s - b[i]) ** 2
    return r ** 0.5

def measure_time(func, A, b):
    start = time.time()
    func(A, b)
    end = time.time()
    return end - start






def experiment1():
    sizes = [50, 100, 200]

    for n in sizes:
        A = generate_matrix(n)
        b = generate_vector(n)

        t1 = measure_time(gauss, A, b)
        t2 = measure_time(gauss_pivot, A, b)
        t3 = measure_time(solve_lu, A, b)

        print("n =", n)
        print("Gauss:", t1)
        print("Gauss pivot:", t2)
        print("LU:", t3)
        print()


def experiment2():
    n = 100
    A = generate_matrix(n)

    start = time.time()
    L, U = lu_decomposition(A)
    lu_time = time.time() - start

    for k in [1, 5, 10]:
        start = time.time()
        for _ in range(k):
            b = generate_vector(n)
            gauss_pivot(A, b)
        gauss_time = time.time() - start

        start = time.time()
        for _ in range(k):
            b = generate_vector(n)
            y = forward_substitution(L, b)
            back_substitution(U, y)
        lu_solve_time = time.time() - start

        print("k =", k)
        print("Gauss total:", gauss_time)
        print("LU total:", lu_time + lu_solve_time)
        print()


def experiment3():
    for n in [5, 8, 10]:
        H = hilbert_matrix(n)
        x_true = [1] * n
        b = mat_vec_mult(H, x_true)

        x1 = gauss(H, b)
        x2 = gauss_pivot(H, b)
        x3 = solve_lu(H, b)

        print("n =", n)
        print("Residual Gauss:", residual(H, x1, b))
        print("Residual Pivot:", residual(H, x2, b))
        print("Residual LU:", residual(H, x3, b))
        print()

if __name__ == "__main__":
    print("Experiment 1")
    experiment1()

    print("Experiment 2")
    experiment2()

    print("Experiment 3")
    experiment3()