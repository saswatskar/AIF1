import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def forward(input, weights, biases):
    a1 = sigmoid(weights[0] @ input + biases[0])
    a2 = sigmoid(weights[1] @ a1 + biases[1])

    return a1, a2


def calculate_cost(output, target):
    return np.sum((output - target)**2)


def backpropagate(input, target, weights, biases):

    # Forward propagation
    a1, a2 = forward(input, weights, biases)

    # Output layer gradients
    delta2 = 2 * (a2 - target) * a2 * (1 - a2)

    dW2 = np.outer(delta2, a1)
    db2 = delta2

    # Hidden layer gradients
    delta1 = (weights[1].T @ delta2) * a1 * (1 - a1)

    dW1 = np.outer(delta1, input)
    db1 = delta1

    return [dW1, dW2], [db1, db2]



def train_one(input, target, weights, biases):
    a1, output = forward(input, weights, biases)
    cost = calculate_cost(output, target)
    gradients = backpropagate(input, target, weights, biases)

    return cost, gradients

weights = [
    np.random.randn(3, 2),
    np.random.randn(2, 3)
]

biases = [
    np.random.randn(3),
    np.random.randn(2)
]
training_data = [
    (np.array([0, 0]), np.array([1, 0])),
    (np.array([0, 1]), np.array([0, 1])),
    (np.array([1, 1]), np.array([1, 0])),
    (np.array([1, 0]), np.array([0, 1]))
]

np.random.shuffle(training_data)
learning_rate = 0.05


for epoch in range(25000):
    np.random.shuffle(training_data)

    total_cost = 0

    for input, target in training_data:
        cost, gradients = train_one(input, target, weights, biases)

        total_cost += cost

        dW, db = gradients

        for i in range(len(weights)):
            weights[i] -= learning_rate * dW[i]
            biases[i] -= learning_rate * db[i]

    if epoch % 1000 == 0:
        print(epoch, total_cost / len(training_data))


print(forward(np.array([0,0]), weights, biases)[1])