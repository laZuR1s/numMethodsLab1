
from typing import Optional
import numpy as np


class Vector:

    def __init__(self, data: Optional[object] = None, size: int = 0):
        """
        Конструктор Vector.

        Аргументы:
        - data: если передан (iterable чисел), создаётся вектор из этих значений.
                Если None, создаётся нулевой вектор длины `size`.
        - size: длина вектора, используется только если data is None.
        """
        if data is not None:
            # Преобразуем входные данные в numpy массив float64.
            self.data = np.array(data, dtype=float)
            self.size = len(self.data)
        else:
            # Инициализация нулевого вектора требуемой длины.
            self.data = np.zeros(size, dtype=float)
            self.size = size

    def __add__(self, other: "Vector") -> "Vector":
        """
        Поэлементное сложение двух векторов. Возвращает новый Vector.
        Поддерживает только векторы одинаковой длины.
        """
        if self.size != other.size:
            raise ValueError("Vector sizes don't match for addition")
        return Vector(self.data + other.data)

    def __sub__(self, other: "Vector") -> "Vector":
        """
        Поэлементное вычитание. Возвращает новый Vector.
        """
        if self.size != other.size:
            raise ValueError("Vector sizes don't match for subtraction")
        return Vector(self.data - other.data)

    def dot(self, other: "Vector") -> float:
        """
        Скалярное (dot) произведение двух векторов.
        """
        if self.size != other.size:
            raise ValueError("Vector sizes don't match for dot product")
        return float(np.dot(self.data, other.data))

    def norm(self) -> float:
        """
        Бесконечная норма (максимум абсолютных значений).
        Это удобно при оценке погрешностей по элементам.
        """
        return float(np.max(np.abs(self.data)))

    def fill_random(self, low: float = -5.0, high: float = 5.0) -> "Vector":
        """
        Заполнить вектор равномерно распределёнными случайными числами в диапазоне [low, high].
        Возвращает self (удобно для цепочек).
        """
        self.data = np.random.uniform(low, high, self.size)
        return self

    def read_from_console(self) -> "Vector":
        """
        Считать элементы вектора из консоли (попросит `size` значений).
        Использует 1-based нумерацию в подсказках для пользователя.
        """
        print(f"Enter {self.size} vector elements:")
        for i in range(self.size):
            # Просим элемент i+1, но храним в data[i]
            self.data[i] = float(input(f"Element {i + 1}: "))
        return self

    def read_from_file(self, filename: str) -> Optional["Vector"]:
        """
        Прочитать вектор из текстового файла.
        Формат: числа, разделённые пробелами/новыми строками; строки, начинающиеся с `#`, игнорируются.
        Возвращает self при успехе, None при ошибке (файл не найден).
        """
        try:
            with open(filename, 'r') as f:
                lines = f.readlines()
                data_list = []
                for line in lines:
                    line = line.strip()
                    if line and not line.startswith('#'):
                        # Добавляем все числа из строки
                        data_list.extend(map(float, line.split()))
                self.data = np.array(data_list, dtype=float)
                self.size = len(self.data)
                return self
        except FileNotFoundError:
            print(f"File {filename} not found")
            return None

    def write_to_file(self, filename: str) -> "Vector":
        """
        Записать вектор в файл в текстовом виде:
        Первая строка — комментарий, затем значения через пробел и перевод строки.
        Возвращает self.
        """
        with open(filename, 'w') as f:
            f.write("# Vector\n")
            for i, val in enumerate(self.data):
                f.write(f"{val:.6f}")
                if i < self.size - 1:
                    f.write(" ")
            f.write("\n")
        return self

    def __str__(self) -> str:
        """
        Все элементы через пробел,
        с высокой точностью (15 знаков) — удобно для отладки и печати чисел с плавающей точкой.
        """
        res = ''
        for val in self.data:
            res += f"{val:.15f} "
        return res

    def __getitem__(self, index: int) -> float:
        """
        1-based доступ к элементу: v[1] возвращает первый элемент.
        Выбрасывает IndexError, если индекс вне диапазона [1, size].
        """
        if index < 1 or index > self.size:
            raise IndexError("Index out of range")
        return float(self.data[index - 1])

    def __setitem__(self, index: int, value: float) -> None:
        """
        1-based присвоение: v[1] = x присваивает первый элемент.
        """
        if index < 1 or index > self.size:
            raise IndexError("Index out of range")
        self.data[index - 1] = float(value)

    def __len__(self) -> int:
        """
        Длина вектора. Позволяет использовать len(v) в коде.
        """
        return self.size
