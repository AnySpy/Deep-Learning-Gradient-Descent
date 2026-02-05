"""
Gwyn Young's Solution

This script is called with a seed, number of training samples, and a number of
    testing samples. From that, it generates the data with added noise and then
    uses the gradient descent function to discover the weights.

To control what tests run, flip the bools in the if __name__ == "__main__" sections at the bottom.

Formatted and Linted with Ruff: https://docs.astral.sh/ruff/
Documented using numpydoc's style guide: https://numpydoc.readthedocs.io/en/latest/format.html
Seeded with int 220082 (editable at bottom of code)
"""

import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt


def DataGeneration(
    true_weights: NDArray[np.float64], dimensions: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Generates the data (with noise) for our model to train and test off of.

    Generated from the normal distribution: `x ~ N(0,1)`

    Parameters
    ----------
    true_weights : NDArray[np.float64]
        The weights that our model is trying to "find" from this data
    dimensions : int
        The number of subjects to generate

    Returns
    ----------
    design_matrix : NDArray[np.float64]
        A matrix that contains each subject as the rows and each feature as the columns
    target_vector : NDArray[np.float64]
        A vector that is the dot product of our true weights and the design matrix with some noise added.
    """
    design_matrix = np.random.normal(0, 1, (dimensions, len(true_weights)))
    noise_vector = np.random.normal(0, 1, dimensions)
    target_vector = np.matmul(design_matrix, true_weights) + noise_vector

    return design_matrix, target_vector


def GradientDescent(
    samples: int,
    X: NDArray[np.float64],
    y: NDArray[np.float64],
    testing_X: NDArray[np.float64],
    testing_y: NDArray[np.float64],
    w_init: NDArray[np.float64],
    lr=0.05,
    batch_size=64,
    weight_decay=0.0,
    max_iters=3000,
    tol=1e-6,
    shuffle=True,
) -> tuple[NDArray[np.float64], list[float], list[float], list[float]]:
    """
    Our gradient descent algorithm

    Parameters
    ----------
    samples : int
        The number of samples in our training set
    X : NDArray[np.float64]
        Our training set's design matrix
    y : NDArray[np.float64]
        Our training set's target vector
    testing_X : NDArray[np.float64]
        Our testing set's design matrix
    testing_y : NDArray[np.float64]
        Our testing set's target vector
    w_init : NDArray[np.float64]
        The initial value of our w vector to train
    lr : float, default: 0.05
        The learning rate of our model
    batch_size : int, default: 64
        The size of each batch (`x` = 1 for stochastic, 1 < `x` < `samples` for mini-batch, and `x` = `samples` for batch)
    weight_decay : float, default: 0.0
        L2 weight decay
    max_iters : int, default: 3000
        The maximum number of iterations to run the training for if it does not hit tol by then
    tol : float, default: 1e-6
        The tolerance this implementation has, once below this threshold, training will halt
    shuffle : bool, default: True
        Whether the simulation should shuffle the data set before training or not

    Returns
    ---------
    w : NDArray[np.float64]
        The weights this model has found
    training_loss_history : list[float]
        The history of our training set's loss over every iteration
    testing_loss_history : list[float]
        The history of our testing set's loss over every iteration
    w_mag_history : list[float]
        The history of our weight's magnitude
    """
    indices = np.arange(samples)
    iteration = 0
    pointer = 0
    w = w_init
    training_loss_history = []
    testing_loss_history = []
    w_mag_history = []
    if shuffle:
        np.random.shuffle(indices)

    while iteration < max_iters:
        if pointer + batch_size > samples:
            if shuffle:
                np.random.shuffle(indices)
            pointer = 0

        batch_indices = indices[pointer : pointer + batch_size]
        X_batch = X[batch_indices]
        y_batch = y[batch_indices]

        prediction_batch = np.matmul(X_batch, w)

        # Gradient Translation calculations
        error = prediction_batch - y_batch
        gradient_translation = (np.matmul(X_batch.T, error)) / batch_size + (
            2 * weight_decay * w
        )

        # Updating weights
        w_new = w - (lr * gradient_translation)

        # Calculating training loss
        train_pred = np.matmul(X, w)
        train_err = train_pred - y
        t_loss = (np.linalg.norm(train_err) ** 2 / (2 * len(y))) + (
            weight_decay * np.linalg.norm(w) ** 2
        )
        training_loss_history.append(t_loss)

        # Calculating testing loss
        test_pred = np.matmul(testing_X, w)
        test_err = test_pred - testing_y
        v_loss = (np.linalg.norm(test_err) ** 2 / (2 * len(testing_y))) + (
            weight_decay * np.linalg.norm(w) ** 2
        )
        testing_loss_history.append(v_loss)

        # Recording the magnitude
        w_mag_history.append(np.linalg.norm(w))

        # Check for convergence
        if np.linalg.norm(w_new - w) < tol:
            break

        w = w_new
        iteration += 1
        pointer += batch_size

    return w, training_loss_history, testing_loss_history, w_mag_history


def experiment_1(
    training_design_matrix: NDArray[np.float64], 
    training_target_vector: NDArray[np.float64], 
    testing_design_matrix: NDArray[np.float64], 
    testing_target_vector: NDArray[np.float64], 
):
    """
    Performs experiment 1 and displays the graphs in the order of:
    1. Zeros
    2. N(0, 0.01)
    3. U(-0.1, 0.1)
    
    Parameters
    ----------
    training_design_matrix : NDArray[np.float64]
        Our training set's design matrix
    training_target_vector : NDArray[np.float64]
        Our training set's target vector
    testing_design_matrix : NDArray[np.float64]
        Our testing set's design matrix
    testing_target_vector : NDArray[np.float64]
        Our testing set's target vector

    Returns
    ---------
    None
    """
    # The w_inits that we're testing
    tests = [np.zeros(5), np.random.normal(0, 0.01, 5), np.random.uniform(-0.1, 0.1, 5)]

    for test in tests:
        w_init = test
    
        weights, training_loss_history, testing_loss_history, w_mag_history = (
            GradientDescent(
                TRAINING_SAMPLES,
                training_design_matrix,
                training_target_vector,
                testing_design_matrix,
                testing_target_vector,
                w_init,
            )
        )

        plt.figure(figsize=(10, 6))
        plt.plot(training_loss_history, label='Training MSE', color='blue', linewidth=2)
        plt.plot(testing_loss_history, label='Testing MSE', color='orange', linestyle='--', linewidth=2)
        plt.title('Training and Testing MSE vs. Iterations', fontsize=14)
        plt.xlabel('Iteration Number', fontsize=12)
        plt.ylabel('Mean Squared Error (MSE)', fontsize=12)
        plt.grid(True, which='both', linestyle='--', alpha=0.5)
        plt.legend()
        plt.show()

def experiment_2(
    training_design_matrix: NDArray[np.float64], 
    training_target_vector: NDArray[np.float64], 
    testing_design_matrix: NDArray[np.float64], 
    testing_target_vector: NDArray[np.float64],
    w_init: NDArray[np.float64],
):    
    """
    Performs experiment 2 and displays the graphs in the order of:
    1. 0.01
    2. 0.05
    3. 0.1
    4. 0.2
    
    Parameters
    ----------
    training_design_matrix : NDArray[np.float64]
        Our training set's design matrix
    training_target_vector : NDArray[np.float64]
        Our training set's target vector
    testing_design_matrix : NDArray[np.float64]
        Our testing set's design matrix
    testing_target_vector : NDArray[np.float64]
        Our testing set's target vector
    w_init : NDArray[np.float64]
        The initialization of our weights

    Returns
    ---------
    None
    """
    # The learning rates we're testing
    tests = [0.01, 0.05, 0.1, 0.2]
    for test in tests:
        weights, training_loss_history, testing_loss_history, w_mag_history = (
            GradientDescent(
                TRAINING_SAMPLES,
                training_design_matrix,
                training_target_vector,
                testing_design_matrix,
                testing_target_vector,
                w_init,
                lr=test,
            )
        )

        plt.figure(figsize=(10, 6))

        plt.plot(training_loss_history, color='tab:blue', linewidth=2, label='Training Loss')

        plt.title('Training Loss vs. Iterations (Experiment 2)', fontsize=14)
        plt.xlabel('Iteration Number', fontsize=12)
        plt.ylabel('Loss (Mean Squared Error)', fontsize=12)

        plt.grid(True, linestyle=':', alpha=0.6)
        plt.legend()

        final_loss = training_loss_history[-1]
        plt.annotate(f'Final Loss: {final_loss:.4f}', 
                    xy=(len(training_loss_history), final_loss), 
                    xytext=(0.8, 0.5), textcoords='axes fraction',
                    arrowprops=dict(facecolor='black', shrink=0.05),
                    fontsize=10)

        plt.show()


def experiment_3(
    training_design_matrix: NDArray[np.float64], 
    training_target_vector: NDArray[np.float64], 
    testing_design_matrix: NDArray[np.float64], 
    testing_target_vector: NDArray[np.float64],
    w_init: NDArray[np.float64],
):    
    """
    Performs experiment 2 and displays the graphs in the order of:
    1. 1
    2. 16
    3. 64
    4. 256
    5. 1024
    
    Parameters
    ----------
    training_design_matrix : NDArray[np.float64]
        Our training set's design matrix
    training_target_vector : NDArray[np.float64]
        Our training set's target vector
    testing_design_matrix : NDArray[np.float64]
        Our testing set's design matrix
    testing_target_vector : NDArray[np.float64]
        Our testing set's target vector
    w_init : NDArray[np.float64]
        The initialization of our weights

    Returns
    ---------
    None
    """
    # The learning rates we're testing
    tests = [1, 16, 64, 256, 1024]
    for test in tests:
        weights, training_loss_history, testing_loss_history, w_mag_history = (
            GradientDescent(
                TRAINING_SAMPLES,
                training_design_matrix,
                training_target_vector,
                testing_design_matrix,
                testing_target_vector,
                w_init,
                batch_size=test,
            )
        )

        plt.figure(figsize=(10, 6))

        plt.plot(training_loss_history, color='tab:blue', linewidth=2, label='Training Loss')

        plt.title('Training Loss vs. Iterations (Experiment 3)', fontsize=14)
        plt.xlabel('Iteration Number', fontsize=12)
        plt.ylabel('Loss (Mean Squared Error)', fontsize=12)

        plt.grid(True, linestyle=':', alpha=0.6)
        plt.legend()

        final_loss = training_loss_history[-1]
        plt.annotate(f'Final Loss: {final_loss:.4f}', 
                    xy=(len(training_loss_history), final_loss), 
                    xytext=(0.8, 0.5), textcoords='axes fraction',
                    arrowprops=dict(facecolor='black', shrink=0.05),
                    fontsize=10)

        plt.show()

def experiment_4(
    training_design_matrix: NDArray[np.float64], 
    training_target_vector: NDArray[np.float64], 
    testing_design_matrix: NDArray[np.float64], 
    testing_target_vector: NDArray[np.float64],
    w_init: NDArray[np.float64],
):    
    """
    Performs experiment 2 and displays the graphs in the order of:
    1. l2 = 0
    2. l2 = 10^-3
    
    Parameters
    ----------
    training_design_matrix : NDArray[np.float64]
        Our training set's design matrix
    training_target_vector : NDArray[np.float64]
        Our training set's target vector
    testing_design_matrix : NDArray[np.float64]
        Our testing set's design matrix
    testing_target_vector : NDArray[np.float64]
        Our testing set's target vector
    w_init : NDArray[np.float64]
        The initialization of our weights

    Returns
    ---------
    None
    """
    # The learning rates we're testing
    # 1e-1 was included because I was scared I didn't implement weight decay properly. It's included in the report as well.
    tests = [0, 1e-3, 1e-1]
    for test in tests:
        weights, training_loss_history, testing_loss_history, w_mag_history = (
            GradientDescent(
                TRAINING_SAMPLES,
                training_design_matrix,
                training_target_vector,
                testing_design_matrix,
                testing_target_vector,
                w_init,
                weight_decay=test,
            )
        )

        fig, ax = plt.subplots(1, 2, figsize=(15, 6))

        # Graph 1: Training vs Testing MSE
        ax[0].plot(training_loss_history, label='Training MSE', color='blue')
        ax[0].plot(testing_loss_history, label='Testing MSE', color='orange', linestyle='--')
        ax[0].set_title('Training vs. Testing MSE')
        ax[0].set_xlabel('Iterations')
        ax[0].set_ylabel('Mean Squared Error')
        ax[0].legend()
        ax[0].grid(True, alpha=0.3)

        # Graph 2: Squared Weight Magnitude ||w||^2 vs Iterations
        # We square the magnitude history to get the squared L2 norm
        w_squared_mag = [m**2 for m in w_mag_history]

        ax[1].plot(w_squared_mag, color='green')
        ax[1].set_title('Squared Weight Magnitude ($||w||^2$) vs. Iterations')
        ax[1].set_xlabel('Iterations')
        ax[1].set_ylabel('Magnitude Squared')
        ax[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


def main() -> int:
    np.random.seed(SEED)

    # I am using NDArrays rather than lists since they're, supposedly, slightly more efficient when doing matmul with NumPy
    true_weights = np.array([4, -3, 2.5, -1, 0.5], dtype="float64")

    training_design_matrix, training_target_vector = DataGeneration(
        true_weights, TRAINING_SAMPLES
    )
    testing_design_matrix, testing_target_vector = DataGeneration(
        true_weights, TESTING_SAMPLES
    )

    w_init = np.zeros(5)

    if TEST_1:
        experiment_1(
            training_design_matrix, 
            training_target_vector, 
            testing_design_matrix, 
            testing_target_vector,
        )

    if TEST_2:
        experiment_2(
            training_design_matrix,
            training_target_vector,
            testing_design_matrix,
            testing_target_vector,
            w_init
        )

    if TEST_3:
        experiment_3(
            training_design_matrix,
            training_target_vector,
            testing_design_matrix,
            testing_target_vector,
            w_init
        )

    if TEST_4:
        experiment_4(
            training_design_matrix,
            training_target_vector,
            testing_design_matrix,
            testing_target_vector,
            w_init
        )

    return 0


if __name__ == "__main__":
    SEED = 220082
    TRAINING_SAMPLES = 6000
    TESTING_SAMPLES = 2000

    TEST_1 = True
    TEST_2 = True
    TEST_3 = True
    TEST_4 = True

    main()