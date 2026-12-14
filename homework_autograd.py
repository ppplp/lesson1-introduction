import torch


def task_2_1():
    #подсчет градиентов и сверка с формулами
    x = torch.tensor(2.0, dtype=torch.float32, requires_grad=True)
    y = torch.tensor(3.0, dtype=torch.float32, requires_grad=True)
    z = torch.tensor(4.0, dtype=torch.float32, requires_grad=True)

    function = x ** 2 + y ** 2 + z ** 2 + 2 * x * y * z
    function.backward()

    analytical = (2 * x.detach() + 2 * y.detach() * z.detach(),
                  2 * y.detach() + 2 * x.detach() * z.detach(),
                  2 * z.detach() + 2 * x.detach() * y.detach())
    calculated = (x.grad, y.grad, z.grad)

    print("2.1 Простые градиенты")
    print("f =", function.item())
    print("Autograd:", tuple(value.item() for value in calculated))
    print("Аналитически:", tuple(value.item() for value in analytical))
    assert all(torch.allclose(a, b) for a, b in zip(calculated, analytical))


def task_2_2():
    #вычисление MSE и градиенты параметров линейной модели
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    y_true = torch.tensor([3.0, 5.0, 7.0, 9.0])
    w = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)

    y_pred = w * x + b
    mse = ((y_pred - y_true) ** 2).mean()
    mse.backward()

    print("\n2.2 Градиент MSE")
    print("MSE =", mse.item())
    print("w.grad =", w.grad.item())
    print("b.grad =", b.grad.item())
    return mse, w.grad, b.grad


def task_2_3():
    # проверка производной sin(x^2+1) двумя средствами autograd
    x = torch.tensor([0.5, 1.0, 2.0], requires_grad=True)
    result = torch.sin(x ** 2 + 1)
    grad_backward = torch.autograd.grad(result.sum(), x)[0]

    x_check = x.detach().clone().requires_grad_(True)
    result_check = torch.sin(x_check ** 2 + 1)
    grad_autograd = torch.autograd.grad(result_check.sum(), x_check)[0]
    analytical = 2 * x.detach() * torch.cos(x.detach() ** 2 + 1)

    print("\n2.3 Цепное правило")
    print("f(x) =", result.detach())
    print("Градиент autograd:", grad_backward)
    print("Градиент torch.autograd.grad:", grad_autograd)
    print("Аналитическая производная:", analytical)
    assert torch.allclose(grad_backward, analytical, atol=1e-6)
    assert torch.allclose(grad_autograd, analytical, atol=1e-6)
    return grad_backward


def main():
    #пункты задания 2
    task_2_1()
    task_2_2()
    task_2_3()


if __name__ == "__main__":
    main()
