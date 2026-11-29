"""Step 4. Use the Hessian to choose and compensate each OBQ rounding step."""

import numpy as np

from step1 import quantize


def quantize_obq(
    original_weights: np.ndarray, inputs: np.ndarray, grid_step: float
) -> np.ndarray:
    """Quantize one weight vector using inputs with linearly independent columns."""
    if original_weights.ndim != 1 or inputs.ndim != 2:
        raise ValueError("Expected a weight vector and a matrix of input samples")
    if 0 in inputs.shape or inputs.shape[1] != original_weights.size:
        raise ValueError("Expected a nonempty input matrix with one column per weight")

    input_matrix = inputs.astype(float, copy=False)
    if np.linalg.matrix_rank(input_matrix) < original_weights.size:
        raise ValueError("The input columns must be linearly independent")

    weights = original_weights.astype(float, copy=True)
    original_outputs = input_matrix @ weights
    sample_count = input_matrix.shape[0]
    print(f"Original outputs = {original_outputs}")

    # 1. Rows of X are input examples. H is for the sum of squared output errors.
    input_products = input_matrix.T @ input_matrix
    hessian = 2.0 * input_products
    print("\n1. Compute the Hessian")
    print(f"X.T @ X =\n{input_products}")
    print(f"H = 2 * (X.T @ X) =\n{hessian}")

    free_indices = list(range(weights.size))
    for iteration in range(1, weights.size + 1):
        free_names = ", ".join(f"w{index + 1}" for index in free_indices)
        print(f"\nIteration {iteration} (free weights: {free_names})")

        # 2. Keep the rows and columns of the weights that can still move.
        free_hessian = hessian[np.ix_(free_indices, free_indices)]
        inverse_hessian = np.linalg.inv(free_hessian)
        inverse_diagonal = np.diag(inverse_hessian)
        print("2. Invert the Hessian for the free weights")
        print(f"H_free =\n{free_hessian}")
        print(f"H_free_inv = inverse(H_free) =\n{np.array2string(inverse_hessian, precision=5)}")

        free_weights = weights[free_indices]
        rounded = np.array(
            [quantize(float(weight), grid_step) for weight in free_weights]
        )
        rounding_changes = rounded - free_weights

        # Each score includes the best possible adjustment to the other free weights.
        squared_error_increases = 0.5 * rounding_changes**2 / inverse_diagonal
        mse_increases = squared_error_increases / sample_count
        selected_position = int(np.argmin(mse_increases))
        weight_index = free_indices[selected_position]

        print("\nChoose the weight with the smallest MSE increase after compensation")
        print("MSE increase = 0.5 * shift^2 / H_free_inv[q, q] / number of inputs")
        print(
            f"{'Weight':>6} {'Current':>9} {'Grid point':>11} "
            f"{'Shift':>9} {'MSE increase':>14}"
        )
        for position, index in enumerate(free_indices):
            weight_name = f"w{index + 1}"
            print(
                f"{weight_name:>6} {free_weights[position]:9.4f} "
                f"{rounded[position]:11.4f} {rounding_changes[position]:+9.4f} "
                f"{mse_increases[position]:14.5f}"
            )
        print(f"Selected w{weight_index + 1}")

        # 3. Only the chosen weight q has a gradient change. The other free weights
        # are adjusted to minimize the error once q is fixed.
        rounding_change = rounding_changes[selected_position]
        inverse_entry = inverse_diagonal[selected_position]
        unit_vector = np.zeros(free_weights.size, dtype=int)
        unit_vector[selected_position] = 1
        # Multiplying by e_q places the scalar at q and leaves all other entries zero.
        gradient_change = np.zeros_like(free_weights)
        gradient_change[selected_position] = rounding_change / inverse_entry
        print("\n3. Build the gradient change g")
        print(f"e_q = {unit_vector} (1 at the position of w{weight_index + 1})")
        print(
            "g = (grid point - current weight) / H_free_inv[q, q] * e_q\n"
            f"  = ({rounding_change:.5f} / {inverse_entry:.5f}) * {unit_vector}"
            f" = {np.array2string(gradient_change, precision=5)}"
        )

        # 4. Convert the gradient change into a weight change. At q this is
        # exactly the rounding change. The other entries are the compensation.
        delta_weights = inverse_hessian @ gradient_change
        delta_display = np.array2string(delta_weights, precision=5)
        print("\n4. Compute the weight changes")
        print(f"delta_w = H_free_inv @ g = {delta_display}")

        # 5. Update the free weights and store the exact grid point for q.
        updated_free_weights = free_weights + delta_weights
        updated_free_weights[selected_position] = rounded[selected_position]
        weights[free_indices] = updated_free_weights
        print("\n5. Update the weights")
        print(f"w_free_new = w_free + delta_w = {free_weights} + {delta_display}")
        print(f"           = {np.array2string(updated_free_weights, precision=5)}")
        print(f"Fix w{weight_index + 1} at {weights[weight_index]:.4f}")
        free_indices.pop(selected_position)

        output_error = input_matrix @ weights - original_outputs
        print(f"Mean squared output error: {np.mean(output_error**2):.5f}")

    return weights


def main() -> None:
    weights = np.array([0.40, 0.45])
    grid_step = 1.0
    print(f"Original weights: {weights.tolist()}")
    print(f"Grid step: {grid_step:g}")

    for run_number, first_input in enumerate(((1, 1), (1, -1)), start=1):
        inputs = np.array([first_input, (1, 0), (0, 1)])
        print(f"\nRun {run_number}, inputs: {inputs.tolist()}")
        quantized = quantize_obq(weights, inputs, grid_step)
        print(f"Final weights: {quantized.tolist()}")


if __name__ == "__main__":
    main()
