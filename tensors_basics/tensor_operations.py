import torch


def main():
    torch.manual_seed(42)

    vector = torch.tensor([1.0, 2.0, 3.0])
    matrix = torch.arange(1, 13, dtype=torch.float32).reshape(3, 4)
    zeros = torch.zeros((2, 3))
    random_tensor = torch.rand((2, 2))

    print("Вектор:", vector)
    print("\nМатрица 3x4:\n", matrix)
    print("\nНулевой тензор:\n", zeros)
    print("\nСлучайный тензор:\n", random_tensor)
    print("\nТранспонированная матрица:\n", matrix.T)
    print("\nСумма элементов матрицы:", matrix.sum().item())
    print("\nУмножение матрицы на 2:\n", matrix * 2)


if __name__ == "__main__":
    main()
