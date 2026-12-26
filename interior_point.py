import numpy as np


w = np.array([8, 6, 5, 4, 3, 2])
A = np.vstack((
    -np.eye(6),
    [1, 1, 1, 1, 1, 1],
    [1, 1, 0, 0, 0, 0],
    [0, 0, 1, 1, 1, 0],
))
b = np.array([0, 0, 0, 0, 0, 0, 9, 3, 4])


def f(x):
    return -(w @ np.log(1 + x))


def grad_f(x):
    return -w / (1 + x)


def hess_f(x):
    return np.diag(w / (1 + x)**2)


def count_steps(history):
    return sum(row[3] for row in history)


def interior_point(f, x0, A, b, grad_f, hess_f, mu0=1.0, theta=0.2,
                   tol=1e-5, inner_tol=1e-8, max_outer=100):
    x = np.array(x0, dtype=float)
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    mu = mu0
    history = []

    for _ in range(max_outer):
        steps = 0
        while True:
            slack = b - A @ x
            phi = f(x) - mu * np.log(slack).sum()
            scaled_A = A / slack[:, None]
            grad = grad_f(x) + A.T @ (mu / slack)
            H = hess_f(x) + mu * (scaled_A.T @ scaled_A)
            try:
                d = np.linalg.solve(H, -grad)
            except np.linalg.LinAlgError:
                if steps:
                    history.append((mu, f(x), slack.min(), steps, decrease))
                return None, history

            step = 1.0
            for _ in range(50):
                trial = x + step * d
                trial_slack = b - A @ trial
                if np.all(trial_slack > 0):
                    trial_phi = f(trial) - mu * np.log(trial_slack).sum()
                    if trial_phi <= phi + 1e-4 * step * (grad @ d):
                        break
                step *= 0.5
            else:
                if steps:
                    history.append((mu, f(x), slack.min(), steps, decrease))
                return None, history

            x = trial
            steps += 1
            decrease = phi - trial_phi
            if 0 <= decrease <= inner_tol:
                break

        history.append((mu, f(x), trial_slack.min(), steps, decrease))
        if b.size * mu <= tol:
            return x, history
        mu *= theta

    return None, history


def f_aux(y):
    return y[-1]


def grad_aux(y):
    grad = np.zeros(y.size)
    grad[-1] = 1
    return grad


def hess_aux(y):
    return np.zeros((y.size, y.size))


def find_start(A, b, bounded=False):
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    C, rhs = A, b
    if not bounded:
        # x = u/v, где |u_i| < 1 и 0 < v < 1.
        n = A.shape[1]
        unit = np.eye(n + 1)
        C = np.vstack((np.c_[A, -b], -unit[-1], unit, -unit[:-1]))
        rhs = np.r_[np.zeros(b.size + 1), np.ones(2*n + 1)]

    # Минимизируем t при C @ z - t <= rhs.
    A_aux = np.c_[C, -np.ones(rhs.size)]
    y0 = np.r_[np.zeros(C.shape[1]), 1 - rhs.min()]
    y, history = interior_point(f_aux, y0, A_aux, rhs, grad_aux, hess_aux)
    if y is None:
        raise RuntimeError("Не удалось решить вспомогательную задачу")

    x, t = y[:-1], y[-1]
    if not bounded:
        if x[-1] <= 0:
            return None, t, history
        x = x[:-1] / x[-1]

    scale = abs(b) + abs(A) @ abs(x)
    roundoff = (x.size + 2) * np.finfo(float).eps * scale
    if not np.all(b - A @ x > roundoff):
        return None, t, history
    return x, t, history


def example1(q):
    A1 = np.vstack((A, [-1, 0, -1, 0, 0, 0], [0, -1, 0, -1, 0, 0]))
    b1 = np.r_[b, -q, -q]
    start, _, history = find_start(A1, b1, bounded=True)
    if start is None:
        status = "допустима без строгого старта" if 2*q <= 7 else "недопустима"
        print(f"q = {q:.2f}  {status}, шагов поиска: {count_steps(history)}")
        return

    print(f"q = {q:.2f}  строго допустима, шагов поиска: {count_steps(history)}")
    x, history = interior_point(f, start, A1, b1, grad_f, hess_f)
    print("x0 =", start)
    print("Шагов оптимизации:", count_steps(history))
    if x is None:
        print("Не сошёлся")
        return
    print("x =", x)
    print(f"f(x) = {f(x):.10f}")
    return start, x, history


def f2(x):
    return (x[0] - 1.5)**2 + (x[1] - 1)**2


def grad_f2(x):
    return 2 * (x - np.array([1.5, 1.0]))


def hess_f2(x):
    return 2 * np.eye(2)


def example2():
    print("\nПример 2")
    eps = 1e-9
    start = np.ones(2)
    A2 = np.array([[-1, 0], [0, -1], [1, 1], [-1, -1]])
    b2 = np.array([0, 0, 2 + eps, -2 + eps])
    x, history = interior_point(f2, start, A2, b2, grad_f2, hess_f2)
    status = "не сошёлся" if x is None else "сошёлся"
    cond = (3 + 4/eps**2) / 3
    print(f"До замены: {status}, шагов: {count_steps(history)}, cond(H) = {cond:.3e}")

    # x1 + x2 - 2 = eps * v, поэтому |v| <= 1.
    D = np.array([[1, eps/2], [-1, eps/2]])
    B = np.vstack((-D, [0, 1], [0, -1]))

    def F(y):
        return f2(start + D @ y)

    def grad_F(y):
        return D.T @ grad_f2(start + D @ y)

    def hess_F(y):
        return 2 * (D.T @ D)

    y0 = np.zeros(2)
    cond = np.linalg.cond(hess_F(y0) + B.T @ B)
    y, history = interior_point(F, y0, B, np.ones(4), grad_F, hess_F)
    status = "не сошёлся" if y is None else "сошёлся"
    print(f"После замены: {status}, шагов: {count_steps(history)}, cond(H) = {cond:g}")
    if y is None:
        return

    x = start + D @ y
    print("x =", x)
    print(f"f(x) = {f2(x):.16f}")
    slack = min(x.min(), eps * (1 - abs(y[1])))
    print(f"Минимальный запас: {slack:.6e}")
    print(f"Уменьшение φ на последнем шаге: {history[-1][-1]:.6e}")
    return x, history


if __name__ == "__main__":
    np.set_printoptions(precision=8, linewidth=110)
    print("Пример 1")
    for q in (3.25, 3.50, 3.60):
        example1(q)
    np.set_printoptions(precision=16)
    example2()