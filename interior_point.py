import numpy as np

'''
начальная точка обязательно должна быть из допустимой области!
а x0 - именно массив R чисел, не одно число
'''
x0 = [0.5, 1.5]


def f(x):
    return (x[0] - 2) ** 2 + x[1] ** 2
def g(x):
    return [x[0] - 1]


def h(x):
    return [x[0] + x[1] - 2]


def values(func, x):
    if func is None:
        return np.empty(0)
    return np.asarray(func(x), dtype=float).reshape(-1)


def jacobian(func, x):
    step = 1e-5
    J = np.empty((values(func, x).size, x.size))

    for i in range(x.size):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[i] += step
        x_minus[i] -= step
        J[:, i] = (values(func, x_plus) - values(func, x_minus)) / (2 * step)

    return J


def max_residual(residual):
    return np.max(np.abs(residual), initial=0.0)


def restore_equalities(x, h, tol):
    if h is None:
        return x

    for _ in range(25):
        residual = values(h, x)
        error = max_residual(residual)
        if error <= tol:
            return x
        if not np.isfinite(error):
            return None

        J = jacobian(h, x)

        dx = np.linalg.lstsq(J, -residual, rcond=None)[0]
        step = 1.0
        for _ in range(50):
            trial = x + step * dx
            if max_residual(values(h, trial)) < error:
                x = trial
                break
            step *= 0.5
        else:
            return None

    if max_residual(values(h, x)) <= tol:
        return x
    return None


def interior_point(
    f, x0, *, g=None, h=None, mu0=1.0, theta=0.5, tol=1e-5,
    grad_tol=2e-5, eq_tol=1e-12, max_outer=60, max_inner=500_000,
):
    x = np.array(x0, dtype=float)

    gx = values(g, x)
    hx = values(h, x)
    eq_error = max_residual(hx)


    if not (np.all(gx < 0) and eq_error <= eq_tol):
        raise ValueError("начальная точка должна быть в допустимой области")
    
    m = gx.size
    mu = mu0 if m else 0.0

    for i in range(max_outer):
        step = 1.0
        for iteration in range(max_inner + 1):
            fx = float(f(x))
            grad = jacobian(f, x)[0]
            slack = -values(g, x)
            if m:
                grad += jacobian(g, x).T @ (mu / slack)

            if hx.size:
                J = jacobian(h, x)

                nu = np.linalg.lstsq(J.T, -grad, rcond=None)[0]
                grad += J.T @ nu

            if max_residual(grad) <= grad_tol:
                break
            if iteration == max_inner:
                return None

            log_slack = np.log(slack)
            for _ in range(50):
                trial = restore_equalities(x - step * grad, h, eq_tol)

                if trial is not None:
                    trial_slack = -values(g, trial)
                    if not np.all(np.isfinite(trial_slack) & (trial_slack > 0)):
                        step *= 0.5
                        continue

                    change = float(f(trial)) - fx
                    change -= mu * np.sum(np.log(trial_slack) - log_slack)

                    if change < 0:
                        x = trial
                        step = min(1.0, 2.0 * step)
                        break

                step *= 0.5

            else:
                return None

        # аналогично при следующем мю
        if m * mu <= tol:
            return x
        mu *= theta

    return None


if __name__ == "__main__":
    x = interior_point(f, x0, g=g, h=h)
    if x is None:
        print("не сошелся")
    else:
        print("x:", x)
        print("f:", f(x))
