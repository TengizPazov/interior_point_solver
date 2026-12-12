import numpy as np


x0 = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
w = np.array([8, 6, 5, 4, 3, 2])


def f(x):
    return -(w.T @ np.log(1 + x))



def grad_f(x):
    return -w / (1 + x)


#Гессиан
def hess_f(x):
    return np.diag(w / (1 + x) ** 2)
#матрица ограничений
A = np.array([[-1, 0, 0, 0, 0, 0],
              [0, -1, 0, 0, 0, 0],
              [0, 0, -1, 0, 0, 0],
              [0, 0, 0, -1, 0, 0],
              [0, 0, 0, 0, -1, 0],
              [0, 0, 0, 0, 0, -1],
              [1, 1, 1, 1, 1, 1],
              [1, 1, 0, 0, 0, 0],
              [0, 0, 1, 1, 1, 0],
              ])
b = np.array([0, 0, 0, 0, 0, 0, 9, 3, 4])


def interior_point(f, x0, A, b, grad_f, hess_f, mu0=1.0, theta=0.2, tol=1e-5, inner_tol=1e-8, max_outer=100):
    x = np.array(x0, dtype=float)
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)

    m = b.size
    mu = mu0
    history = []

    for i in range(max_outer):
        iteration = 0
        while True:
            slack = b - A @ x
            phi = f(x) - mu * np.sum(np.log(slack))

            scaled_A = A / slack[:, None]
            grad = grad_f(x) + A.T @ (mu / slack)
            H = hess_f(x) + mu * (scaled_A.T @ scaled_A)
            #шаг Ньютона
            d = np.linalg.solve(H, -grad)

            #Ньютон
            step = 1.0
            for _ in range(50):
                trial = x + step * d
                trial_slack = b - A @ trial
                if np.all(trial_slack > 0): #проверка точки на строгую допустимость
                    trial_phi = f(trial) - mu * np.sum(np.log(trial_slack))
                    if trial_phi <= phi + 1e-4 * step * (grad @ d):
                        break
                step *= 0.5
            else:
                return None, history

            decrease = phi - trial_phi
            x = trial
            iteration += 1
            if 0 <= decrease <= inner_tol:
                break

        history.append((mu, f(x), np.min(trial_slack), iteration, decrease))

        # аналогично при следующем мю
        if m * mu <= tol:
            return x, history
        mu *= theta

    return None, history


if __name__ == "__main__":
    x, history = interior_point(f, x0, A=A, b=b, grad_f=grad_f, hess_f=hess_f)

    row_format = "{:>12}  {:>15}  {:>14}  {:>5}  {:>16}"
    header = row_format.format("mu", "f(x)", "мин. запас", "шагов", "уменьшение phi") #числа шагов == число принятых во внутреннем цикле
    print(header)
    total_steps = 0
    for mu, fx, min_slack, steps, decrease in history:
        print(row_format.format(
            round(mu, 10), round(fx, 10), round(min_slack, 11),
            steps, round(decrease, 18),
        ))
        total_steps += steps

    print()
    if x is None:
        print("не сошелся")
    else:
        print("Всего принятых шагов Ньютона:", total_steps)
        print("x:", x)
        print("f:", f(x))
