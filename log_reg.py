import numpy as np

def new_sigmoid(x):
    return 1 / (1 + np.exp(-x))

def pred(X, theta):
    theta = np.array(theta)
    z = np.dot(X, theta)
    value = new_sigmoid(z)
    return value

def new_cost_function(X, y, theta, reg_param):
    m = len(y)
    iteration = 0
    prev_cost = float('inf')

    while iteration < 1000:
        h = pred(X, theta)
        regularization_term = (reg_param / (2 * m)) * np.sum(theta[1:]**2)
        neg_log_likelihood = -1 / m * np.sum(y * np.log(h) + (1 - y) * np.log(1 - h))
        current_cost = neg_log_likelihood + regularization_term

        if abs(prev_cost - current_cost) < 1e-4:
            print(f"Converged after {iteration + 1} iterations.")
            break

        prev_cost = current_cost
        iteration += 1

    return current_cost

def grad_des(X, y, theta, alpha, reg_param, iterations, threshold=1e-10):
    m = len(y)
    prev_cost = new_cost_function(X, y, theta, reg_param)
    iteration = 0

    while iteration < iterations:
        h = pred(X, theta)
        gradient = (1 / m) * X.T @ (h - y)
        regularization_term = (reg_param / m) * np.concatenate(([0], theta[1:]))
        theta = theta - alpha * (gradient + regularization_term)

        current_cost = new_cost_function(X, y, theta, reg_param)

        if abs(prev_cost - current_cost) < threshold:
            print(f"Converged after {iteration + 1} iterations.")
            break

        prev_cost = current_cost
        iteration += 1

    return theta
