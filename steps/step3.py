"""Step 3. See how the inputs affect compensation after rounding a weight."""

from step1 import quantize
from step2 import mean_squared_error, predict


def reconstruction_error(
    weights: tuple[float, float],
    inputs: list[tuple[int, int]],
    original_outputs: list[float],
) -> float:
    outputs = [predict(weights, sample) for sample in inputs]
    return mean_squared_error(original_outputs, outputs)


def demonstrate_compensation(
    weights: tuple[float, float], inputs: list[tuple[int, int]], grid_step: float
) -> None:
    original_outputs = [predict(weights, sample) for sample in inputs]
    print(f"Inputs: {inputs}")
    print("Original outputs: " + ", ".join(f"{output:.2f}" for output in original_outputs))

    # Fix the first weight and leave the second weight free to move.
    rounded_first = quantize(weights[0], grid_step)
    initial_error = reconstruction_error(
        (rounded_first, weights[1]), inputs, original_outputs
    )
    print(f"Fix w1: {weights[0]:.2f} -> {rounded_first:.2f}")
    print(f"Mean squared output error with w2 unchanged: {initial_error:.4f}")

    print("\nTry several values for w2:")
    print(f"{'w2':>6} {'Mean squared output error':>25}")
    trials = []
    for hundredths in range(20, 71, 5):
        candidate = hundredths / 100
        error = reconstruction_error((rounded_first, candidate), inputs, original_outputs)
        trials.append((candidate, error))
        print(f"{candidate:6.2f} {error:25.4f}")
    best_candidate, best_error = min(trials, key=lambda trial: trial[1])
    print(f"Best trial: w2 = {best_candidate:.2f}, error = {best_error:.4f}")
    print(f"Adjustment to w2: {best_candidate - weights[1]:+.2f}")

    rounded_second = quantize(best_candidate, grid_step)
    final_weights = (rounded_first, rounded_second)
    final_error = reconstruction_error(final_weights, inputs, original_outputs)
    print(f"Round w2: {best_candidate:.2f} -> {rounded_second:.2f}")
    print(f"Final weights: {final_weights}")
    print(f"Final mean squared output error: {final_error:.4f}")


def main() -> None:
    weights = (0.40, 0.45)
    grid_step = 1.0
    print(f"Original weights: {weights}")
    print(f"Grid step: {grid_step:g}")

    print("\nRun 1")
    demonstrate_compensation(weights, [(1, 1), (1, 0), (0, 1)], grid_step)

    # Flip the sign of the second feature in the first input.
    print("\nRun 2")
    demonstrate_compensation(weights, [(1, -1), (1, 0), (0, 1)], grid_step)


if __name__ == "__main__":
    main()
