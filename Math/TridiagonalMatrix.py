import random
import numpy as np
import Math.Vector as v


class TridiagonalMatrix:

    def __init__(self, a=None, b=None, c=None, size=0):
        """
        Конструктор.

        Варианты:
        - Передать a, b, c (итерабельные) — создаст соответствующие Vector'ы и установит size.
        - Передать size — создаст нулевые векторы нужной длины.

        После инициализации устанавливаются граничные условия:
        a[1] = 0.0, c[n] = 0.0 (если размер > 0).
        """
        if a is not None and b is not None and c is not None:
            self.a = v.Vector(a)
            self.b = v.Vector(b)
            self.c = v.Vector(c)
            self.size = len(self.b)

            # Проверяем граничные элементы — информируем, если данные неконсистентны
            if abs(self.a[1]) > 1e-12:
                print("Warning: a[1] should be 0")
            if abs(self.c[self.size]) > 1e-12:
                print("Warning: c[n] should be 0")
        else:
            # Инициализация нулевой матрицы размера size
            self.size = size
            self.a = v.Vector(size=size)
            self.b = v.Vector(size=size)
            self.c = v.Vector(size=size)

            if size > 0:
                # Устанавливаем явно граничные нули
                self.a[1] = 0.0
                self.c[size] = 0.0

    def __add__(self, other: "TridiagonalMatrix") -> "TridiagonalMatrix":
        """
        Поэлементное сложение двух трёхдиагоналей. Возвращает новый TridiagonalMatrix.
        Проверяет совпадение размеров.
        """
        if self.size != other.size:
            raise ValueError("Matrix sizes don't match for addition")

        result = TridiagonalMatrix(size=self.size)
        for i in range(1, self.size + 1):
            result.a[i] = self.a[i] + other.a[i]
            result.b[i] = self.b[i] + other.b[i]
            result.c[i] = self.c[i] + other.c[i]

        return result

    def __sub__(self, other: "TridiagonalMatrix") -> "TridiagonalMatrix":
        """
        Поэлементное вычитание двух трёхдиагоналей. Возвращает новый TridiagonalMatrix.
        """
        if self.size != other.size:
            raise ValueError("Matrix sizes don't match for subtraction")

        result = TridiagonalMatrix(size=self.size)
        for i in range(1, self.size + 1):
            result.a[i] = self.a[i] - other.a[i]
            result.b[i] = self.b[i] - other.b[i]
            result.c[i] = self.c[i] - other.c[i]

        return result

    def multiply_vector(self, vector: v.Vector) -> v.Vector:
        """
        Умножение трёхдиагональной матрицы на вектор `vector` (Vector или объект с len & 1-based доступом).

        Возвращает новый Vector (размер n).
        """
        if self.size != len(vector):
            raise ValueError("Matrix and vector sizes don't match")

        result = v.Vector(size=self.size)

        if self.size == 0:
            return result

        # Первый элемент (граничный)
        if self.size >= 1:
            # если size == 1, то vector[2] не существует, но c[1] должен быть 0 по контракту,
            # так что умножение корректно: c[1]*vector[2] добавит 0.
            result[1] = self.b[1] * vector[1] + (self.c[1] * vector[2] if self.size >= 2 else 0.0)

        # Последний элемент (граничный)
        if self.size >= 2:
            result[self.size] = self.a[self.size] * vector[self.size - 1] + self.b[self.size] * vector[self.size]

        # Средние элементы
        for i in range(2, self.size):
            result[i] = (self.a[i] * vector[i - 1] +
                         self.b[i] * vector[i] +
                         self.c[i] * vector[i + 1])

        return result

    def __matmul__(self, other: v.Vector) -> v.Vector:
        """
        Оператор `@` (матрица @ вектор) — alias для multiply_vector.
        """
        return self.multiply_vector(other)

    def fill_random(self, low: float = -5.0, high: float = 5.0, condition_type: str = 'random') -> "TridiagonalMatrix":
        """
        Заполнить матрицу случайными числами в диапазоне [low, high].

        Параметр condition_type:
        - 'random' (по умолчанию) — обычная равномерная генерация главной и двух соседних диагоналей
        - 'dominant' — диагонально доминирующая матрица: b[i] выбирается достаточно большим,
                         чтобы |b[i]| > |a[i]| + |c[i]|, что повышает устойчивость прямых методов
        - 'ill' — специально формируется приблизительно плохо обусловленная трёхдиагональ:
                  b[i] близки к сумме соседних модулей (уменьшает диагональную доминацию)

        Возвращает self.
        """
        if condition_type == 'dominant':
            self._fill_random_diagonally_dominant(low, high)
        elif condition_type == 'ill':
            self._fill_random_ill_conditioned(low, high)
        else:
            self._fill_random_regular(low, high)

        if self.size > 0:
            # Возвращаем гарантию контракта
            self.a[1] = 0.0
            self.c[self.size] = 0.0

        return self

    def _fill_random_regular(self, low: float, high: float) -> None:
        """
        Простая равномерная генерация диагоналей.
        a[2..n], b[1..n], c[1..n-1] заполняются равномерно в [low, high].
        """
        for i in range(1, self.size + 1):
            self.b[i] = random.uniform(low, high)
        for i in range(2, self.size + 1):
            self.a[i] = random.uniform(low, high)
        for i in range(1, self.size):
            self.c[i] = random.uniform(low, high)

    def _fill_random_diagonally_dominant(self, low: float, high: float) -> None:
        """
        Генерация диагонально доминирующей трёхдиагонали:
        - Сначала выбираем b[i] больших по модулю (из положительного диапазона),
        - затем добавляем к b[i] суммы модулей соседних элементов, чтобы обеспечить диагональную доминацию.
        Это повышает числовую устойчивость прямых методов (например, прогонки).
        """
        for i in range(1, self.size + 1):
            # задаём главную диагональ положительными большими числами для стабильности
            self.b[i] = random.uniform(abs(high), 2 * abs(high))

        for i in range(2, self.size + 1):
            self.a[i] = random.uniform(low, high)

        for i in range(1, self.size):
            self.c[i] = random.uniform(low, high)

        # Усиливаем диагональную доминацию по краям и в середине
        if self.size >= 1:
            self.b[1] = abs(self.b[1]) + abs(self.c[1])
        if self.size >= 2:
            self.b[self.size] = abs(self.b[self.size]) + abs(self.a[self.size])
        for i in range(2, self.size):
            self.b[i] = abs(self.b[i]) + abs(self.a[i]) + abs(self.c[i])

    def _fill_random_ill_conditioned(self, low: float, high: float) -> None:
        """
        Генерация матрицы, близкой к плохо обусловленной:
        - a и c заполняются равномерно,
        - b устанавливается так, чтобы быть близким по модулю к сумме соседних элементов
          (т.е. диагональная доминация нарушена — матрица плохо обусловлена).
        Это полезно для тестирования чувствительности численных методов к обусловленности.
        """
        eps = 1e-3

        for i in range(2, self.size + 1):
            self.a[i] = random.uniform(low, high)
        for i in range(1, self.size):
            self.c[i] = random.uniform(low, high)

        for i in range(1, self.size + 1):
            left = abs(self.a[i]) if i > 1 else 0.0
            right = abs(self.c[i]) if i < self.size else 0.0
            base = left + right
            if base == 0:
                # Если обе соседние диагонали нулевые — даём малое случайное значение
                self.b[i] = random.uniform(-eps, eps)
            else:
                # b[i] = sign * base * (1 - delta), где delta случайно в [0.001, 0.1]
                # знак выбирается случайно, чтобы можно было получить отрицательные и положительные варианты
                delta = random.uniform(0.001, 0.1)
                sign = 1 if random.random() > 0.5 else -1
                self.b[i] = sign * base * (1 - delta)

    def read_from_console(self) -> "TridiagonalMatrix":
        """
        Считать элементы матрицы из консоли в формате построчно:
        Запрашивает a[i] (если i>1), b[i], c[i] (если i < size).
        Устанавливает граничные элементы a[1]=0 и c[n]=0.
        """
        print(f"Enter elements of tridiagonal matrix {self.size}x{self.size}:")
        for i in range(1, self.size + 1):
            if i > 1:
                self.a[i] = float(input(f"a[{i}] (element [{i},{i - 1}]): "))
            self.b[i] = float(input(f"b[{i}] (element [{i},{i}]): "))
            if i < self.size:
                self.c[i] = float(input(f"c[{i}] (element [{i},{i + 1}]): "))

        self.a[1] = 0.0
        self.c[self.size] = 0.0
        return self

    def read_from_file(self, filename: str) -> "TridiagonalMatrix":
        """
        Прочитать трёхдиагональную матрицу из файла.
        Ожидается формат: каждая непустая некомментарная строка содержит как минимум 3 числа:
            a_i b_i c_i
        - В случае отсутствия строк с числами функция сообщает и возвращает None.
        - После чтения устанавливаются граничные элементы a[1]=0 и c[n]=0.
        """
        try:
            with open(filename, 'r') as f:
                lines = f.readlines()

                a_data = []
                b_data = []
                c_data = []

                for line in lines:
                    line = line.strip()
                    if line and not line.startswith('#'):
                        parts = line.split()
                        if len(parts) >= 3:
                            a_data.append(float(parts[0]))
                            b_data.append(float(parts[1]))
                            c_data.append(float(parts[2]))

                if len(b_data) == 0:
                    print("File contains no data")
                    return None

                self.size = len(b_data)
                self.a = v.Vector(a_data)
                self.b = v.Vector(b_data)
                self.c = v.Vector(c_data)

                # Boundary conditions
                self.a[1] = 0.0
                self.c[self.size] = 0.0

                return self

        except FileNotFoundError:
            print(f"File {filename} not found")
            return None

    def write_to_console(self) -> "TridiagonalMatrix":
        """
        Вывести в консоль компактное представление трёхдиагонали:
        Таблица индекса i и соответствующих a[i], b[i], c[i].
        """
        print(f"Tridiagonal matrix {self.size}x{self.size}:")
        print(f"|{'i':^3}|{'a':^12}|{'b':^12}|{'c':^12}|")

        for i in range(1, self.size + 1):
            a_val = self.a[i] if i > 1 else 0.0
            c_val = self.c[i] if i < self.size else 0.0
            print(f"|{i:^3}|{a_val:^12.6f}|{self.b[i]:^12.6f}|{c_val:^12.6f}|")

        return self

    def write_to_file(self, filename: str) -> "TridiagonalMatrix":
        """
        Записать трёхдиагональ в текстовый файл в виде строк `a[i] b[i] c[i]`.
        В файл добавляются поясняющие комментарии вверху.
        """
        with open(filename, 'w') as f:
            f.write("# Tridiagonal matrix\n")
            f.write("# Format: a[i] b[i] c[i]\n")
            f.write("# a[1] = 0, c[n] = 0\n")

            for i in range(1, self.size + 1):
                f.write(f"{self.a[i]:.6f} {self.b[i]:.6f} {self.c[i]:.6f}\n")

        return self

    def to_full_matrix(self) -> np.ndarray:
        """
        Построить полную (n x n) numpy-матрицу из трёхдиагонали и вернуть её.
        Это удобно для диагностики (например, вычисления обусловленности).
        Внутренние индексы при копировании переводятся из 1-based в 0-based.
        Сложность: O(n^2) по памяти и времени для заполнения numpy-матрицы.
        """
        full_matrix = np.zeros((self.size, self.size), dtype=float)

        for i in range(1, self.size + 1):
            if i > 1:
                full_matrix[i - 1, i - 2] = self.a[i]  # a[i] -> (i, i-1)
            full_matrix[i - 1, i - 1] = self.b[i]  # b[i] -> (i, i)
            if i < self.size:
                full_matrix[i - 1, i] = self.c[i]  # c[i] -> (i, i+1)

        return full_matrix

    def get_cond(self) -> float:
        """
        Вернуть числовую обусловленность полной матрицы (2-норма по умолчанию),
        вычисляемую с помощью numpy.linalg.cond.

        Замечание: обусловленность может быть бесконечной или очень большой для сингулярных/плохо обусловленных матриц.
        """
        full_matrix = self.to_full_matrix()
        return float(np.linalg.cond(full_matrix))

    def __str__(self) -> str:
        """
        По одной строке на i с a[i], b[i], c[i].
        Значения форматируются с 6 знаками после запятой в столбцах фиксированной ширины.
        """
        result = ""
        for i in range(1, self.size + 1):
            a_val = self.a[i] if i > 1 else 0.0
            c_val = self.c[i] if i < self.size else 0.0
            result += f"{a_val:10.6f} {self.b[i]:10.6f} {c_val:10.6f}\n"
        return result
