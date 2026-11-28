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
    print(f'DBG: original_outputs = {original_outputs}')

    # Rows are input examples. This is the Hessian of the mean squared output error.
    hessian = (2.0 / input_matrix.shape[0]) * (input_matrix.T @ input_matrix)
    print("Hessian of the mean squared output error:")
    print(np.array2string(hessian, precision=3))

    free_indices = list(range(weights.size))
    for iteration in range(1, weights.size + 1):
        # Fixed weights can no longer move. Invert only the free part of H.
        free_hessian = hessian[np.ix_(free_indices, free_indices)]
        inverse_hessian = np.linalg.inv(free_hessian)
        inverse_diagonal = np.diag(inverse_hessian)
        print(f'DBG{iteration}: free_hessian={free_hessian}, inverse_hessian={inverse_hessian}, inverse_diagonal={inverse_diagonal}')

        free_weights = weights[free_indices]
        rounded = np.array(
            [quantize(float(weight), grid_step) for weight in free_weights]
        )
        rounding_changes = rounded - free_weights
        print(f'DBG{iteration}: free_weights={free_weights}, rounded={rounded}, rounding_changes={rounding_changes}')

        # Each score includes the best possible adjustment to the other free weights.
        error_increases = 0.5 * rounding_changes**2 / inverse_diagonal
        selected_position = int(np.argmin(error_increases))
        weight_index = free_indices[selected_position]

        print(f"\nIteration {iteration}")
        print(f"{'Weight':>6} {'Current':>9} {'Grid point':>11} {'MSE increase':>14}")
        for position, index in enumerate(free_indices):
            weight_name = f"w{index + 1}"
            print(
                f"{weight_name:>6} {free_weights[position]:9.4f} "
                f"{rounded[position]:11.4f} {error_increases[position]:14.5f}"
            )

        # Scale the selected column so the chosen weight lands on its grid point.
        scale = rounding_changes[selected_position] / inverse_diagonal[selected_position]
        adjustments = scale * inverse_hessian[:, selected_position]
        weights[free_indices] += adjustments
        weights[weight_index] = rounded[selected_position]

        print(f"Fix w{weight_index + 1} at {weights[weight_index]:.4f}")
        for index, adjustment in zip(free_indices, adjustments, strict=True):
            print(f"  w{index + 1}: {adjustment:+.4f} -> {weights[index]:.4f}")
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
