import numpy as np
import pandas as pd

import Math.Vector as v
import Math.TridiagonalMatrix as tm


class DataGenerator:

    def __init__(self, low: float = -1.0, high: float = 1.0, size: int = 5, condition_type: str = 'random'):
        # Создаём пустую трёхдиагональ нужного размера и заполняем
        self.matrix = tm.TridiagonalMatrix(size=size)
        # Передаём condition_type прямо в метод заполнения матрицы
        self.matrix.fill_random(low=low, high=high, condition_type=condition_type)

        # Генерируем случайный вектор точного решения
        self.vector = v.Vector(size=size)
        self.vector.fill_random(low=low, high=high)

    def get_data(self):
        """
        Возвращает кортеж (matrix, exact_x).
        """
        return self.matrix, self.vector

    def __str__(self):
        # Удобный вывод для отладки — печать матрицы и вектора
        print(self.matrix)
        print(self.vector)


class ExperimentUtils:

    @staticmethod
    def progonka(matrix, exact_x):
        """
        Метод прогонки (алгоритм Томаса) для трёхдиагональной матрицы.

        Алгоритм:
        - Прямой ход: вычисляем коэффициенты L и M (здесь l и m сдвинуты на единицу,
          поэтому используются вектор размера n+1 и индексы 2..n+1).
        - Обратный ход: восстанавливаем x с конца к началу.
        Возвращает вектор approximate_x (размер n).
        """
        # Формируем правую часть d = A * exact_x
        d = matrix @ exact_x

        # l и m — вспомогательные коэффициенты; используем size+1 чтобы удобно работать с 1-based индексами и сдвигами
        l = v.Vector(np.zeros(matrix.size + 1))
        m = v.Vector(np.zeros(matrix.size + 1))

        # Прямой ход: начало
        # Предполагается, что matrix.b[1] != 0 (иначе деление на ноль)
        l[2] = matrix.c[1] / matrix.b[1]
        m[2] = d[1] / matrix.b[1]

        for i in range(2, matrix.size + 1):
            denom = matrix.b[i] - matrix.a[i] * l[i]
            # Защита от деления на ноль: бросаем понятную ошибку
            if abs(denom) < np.finfo(float).eps:
                raise ZeroDivisionError(f"Denominator too small at i={i}: b[i] - a[i]*l[i] ≈ 0")
            l[i + 1] = matrix.c[i] / denom
            m[i + 1] = (d[i] - matrix.a[i] * m[i]) / denom

        # Обратный ход: восстанавливаем x
        approximate_x = v.Vector(np.zeros(matrix.size))
        # Последняя компонента (учёт сдвига в m)
        approximate_x[matrix.size] = m[matrix.size + 1]
        for i in range(matrix.size - 1, 0, -1):
            approximate_x[i] = m[i + 1] - l[i + 1] * approximate_x[i + 1]

        return approximate_x

    @staticmethod
    def unstable(matrix, exact_x):
        """
        Альтернативная схема (названная `unstable` в проекте).

        Описание метода:
        - Строит вспомогательные последовательности y и z (размер n+1, 1-based).
        - На основе линейной комбинации y + k*z получает решение; k вычисляется из граничного уравнения.
        - Метод чувствителен к малым значениям c[i] (деление на c[i]) и может быть численно неустойчив.
        """
        d = matrix @ exact_x  # правая часть
        n = matrix.size
        y = v.Vector(np.zeros(n + 1))
        z = v.Vector(np.zeros(n + 1))

        # Инициализация первых двух элементов (встроенные деления на c[1] -> убедитесь, что c[1] != 0)
        if abs(matrix.c[1]) < np.finfo(float).eps:
            raise ZeroDivisionError("c[1] is zero or too small for unstable method initialization")
        y[1] = 0.0
        y[2] = d[1] / matrix.c[1]

        z[1] = 1.0
        z[2] = -matrix.b[1] / matrix.c[1]

        # Прямой рекурент (до n-1) — требует c[i] != 0 в каждом шаге
        for i in range(2, n):
            if abs(matrix.c[i]) < np.finfo(float).eps:
                raise ZeroDivisionError(f"c[{i}] is zero or too small during unstable method")
            y[i + 1] = (d[i] - matrix.a[i] * y[i - 1] - matrix.b[i] * y[i]) / matrix.c[i]
            z[i + 1] = -(matrix.a[i] * z[i - 1] + matrix.b[i] * z[i]) / matrix.c[i]

        # На последнем шаге решаем за k по граничному условию (используется a[n], b[n])
        denom_k = matrix.a[n] * z[n - 1] + matrix.b[n] * z[n]
        if abs(denom_k) < np.finfo(float).eps:
            raise ZeroDivisionError("Denominator for computing const_k is zero or too small")
        const_k = (d[n] - matrix.a[n] * y[n - 1] - matrix.b[n] * y[n]) / denom_k

        approximate_x = v.Vector(np.zeros(matrix.size))
        for i in range(1, n + 1):
            approximate_x[i] = y[i] + const_k * z[i]

        return approximate_x

    @staticmethod
    def calculate_error(exact_x, approximate_x):
        """
        Вычисляет абсолютную и относительную погрешности по бесконечной норме:
        - absolute_error = max_i |exact_x[i] - approximate_x[i]|
        - relative_error = max_i (|exact_x[i] - approximate_x[i]| / |exact_x[i]|), защищаясь от деления на ноль

        Возвращает кортеж (absolute_error, relative_error).
        """
        absolute_errors = v.Vector(size=exact_x.size)
        relative_errors = v.Vector(size=exact_x.size)

        for i in range(1, exact_x.size + 1):
            abs_err = abs(exact_x[i] - approximate_x[i])
            absolute_errors[i] = abs_err

            # Защита от деления на ноль: если точное значение близко к нулю — берём абсолютную погрешность
            if abs(exact_x[i]) > np.finfo(float).eps:
                relative_errors[i] = abs_err / abs(exact_x[i])
            else:
                relative_errors[i] = abs_err

        absolute_error = absolute_errors.norm()
        relative_error = relative_errors.norm()

        return absolute_error, relative_error


def main_experiment(exp_count: int, low: float = -1.0, high: float = 1.0, condition_type: str = 'random'):
    """
    Запускает серию экспериментов для разных размеров систем (logspace по основанию 2, от 2^1 до 2^6).
    Для каждого размера запускается exp_count независимых прогонов, собираются средние значения погрешностей.

    Возвращает pandas.DataFrame с колонками:
    - 'system size', 'filling range', 'absolute error (A)', 'relative error (A)', 'absolute error (B)', 'relative error (B)'
    """
    data_dict = {
        'system size': [],
        'filling range': [],
        'absolute error (A)': [],
        'relative error (A)': [],
        'absolute error (B)': [],
        'relative error (B)': [],
    }

    for size in np.logspace(1, 6, 6, base=2).astype(int):
        for _ in range(exp_count):
            data = DataGenerator(low, high, size, condition_type=condition_type)
            matrix, exact_x = data.get_data()

            # Выполняем оба метода
            approx_x_a = ExperimentUtils.progonka(matrix, exact_x)
            approx_x_b = ExperimentUtils.unstable(matrix, exact_x)

            # Оцениваем погрешности
            absolute_error_a, relative_error_a = ExperimentUtils.calculate_error(exact_x, approx_x_a)
            absolute_error_b, relative_error_b = ExperimentUtils.calculate_error(exact_x, approx_x_b)

            # Записываем результаты
            data_dict['system size'].append(size)
            data_dict['filling range'].append([low, high])
            data_dict['absolute error (A)'].append(absolute_error_a)
            data_dict['relative error (A)'].append(relative_error_a)
            data_dict['absolute error (B)'].append(absolute_error_b)
            data_dict['relative error (B)'].append(relative_error_b)

    return pd.DataFrame(data_dict)


def print_test():
    """
    Быстрая проверка корректности реализации на фиксированном примере.
    Формирует матрицу и точный вектор, решает двумя методами и печатает ошибки.
    """
    matrix = tm.TridiagonalMatrix(
        np.array([0.0, 2.0, 5.0, 2.0, 5.0]),
        np.array([4.0, 6.0, 5.0, 11.0, 8.0]),
        np.array([2.0, 1.0, 2.0, 2.0, 0.0]),
        size=5
    )
