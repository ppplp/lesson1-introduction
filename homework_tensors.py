import torch


def task_1_1():
     #тензоры
    torch.manual_seed(42)
    random_tensor = torch.rand(3, 4)
    zeros_tensor = torch.zeros(2, 3, 4)
    ones_tensor = torch.ones(5, 5)
    sequence_tensor = torch.arange(16).reshape(4, 4)

    print("1.1 Создание тензоров")
    print("Случайный тензор 3x4:\n", random_tensor)
    print("Нули 2x3x4:\n", zeros_tensor)
    print("Единицы 5x5:\n", ones_tensor)
    print("Числа 0..15, форма 4x4:\n", sequence_tensor)
    return random_tensor, zeros_tensor, ones_tensor, sequence_tensor


def task_1_2():
    #транспонирование и арифметические операции
    a = torch.arange(1, 13, dtype=torch.float32).reshape(3, 4)
    b = torch.arange(1, 13, dtype=torch.float32).reshape(4, 3)

    transposed_a = a.T
    matrix_product = torch.matmul(a, b)
    element_product = a * b.T
    total = a.sum()

    print("\n1.2 Операции с тензорами")
    print("A:\n", a)
    print("B:\n", b)
    print("A.T:\n", transposed_a)
    print("A @ B:\n", matrix_product)
    print("A * B.T:\n", element_product)
    print("Сумма элементов A:", total.item())
    return transposed_a, matrix_product, element_product, total


def task_1_3():
    # индексация и срезы трехмерного тензора
    tensor = torch.arange(125).reshape(5, 5, 5)
    first_row = tensor[0, 0, :]
    last_column = tensor[:, :, -1]
    center_slice = tensor[1:3, 1:3, 2]
    even_indices = tensor[::2, ::2, ::2]

    print("\n1.3 Индексация и срезы")
    print("Первая строка:", first_row)
    print("Последний столбец:\n", last_column)
    print("Центральная подматрица 2x2:\n", center_slice)
    print("Элементы с четными индексами:\n", even_indices)
    return first_row, last_column, center_slice, even_indices


def task_1_4():
    #преобразование тензора из 24 элементов в заданные формы
    tensor = torch.arange(24)
    shapes = ((2, 12), (3, 8), (4, 6), (2, 3, 4), (2, 2, 2, 3))
    reshaped = [tensor.reshape(shape) for shape in shapes]

    print("\n1.4 Изменение формы")
    for shape, result in zip(shapes, reshaped):
        print(f"Форма {shape}:\n{result}")
    return reshaped


def main():
    #пункты задания 1
    task_1_1()
    task_1_2()
    task_1_3()
    task_1_4()


if __name__ == "__main__":
    main()
