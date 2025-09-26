def f1(x):
    """
    f1(x) = sum_{i=1}^n x_i^2

    Аргументы:
        x : list[float] или np.ndarray
            Вектор параметров игрока (например, длины 30)

    Возвращает:
        float : значение функции
    """
    s = 0.0
    for xi in x:
        s += xi * xi
    return s

print(f1([i for i in range(0, 31)]))