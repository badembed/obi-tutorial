"""Step 2. Measure how rounding changes a linear neuron's output."""

from step1 import quantize


def predict(weights: tuple[float, ...], inputs: tuple[float, ...]) -> float:
    """Multiply each input by its weight and add the products."""
    return sum(weight * value for weight, value in zip(weights, inputs, strict=True))


def mean_squared_error(original: list[float], changed: list[float]) -> float:
    """Average the squared differences over the input examples."""
    squared_errors = [
        (after - before) ** 2
        for before, after in zip(original, changed, strict=True)
    ]
    return sum(squared_errors) / len(squared_errors)


def main() -> None:
    weights = (0.40, 0.45)
    grid_step = 1.0
    inputs = [(1, 1), (1, 0), (0, 1)]

    rounded_weights = tuple(quantize(weight, grid_step) for weight in weights)
    # Pick another pair from the same grid for comparison.
    alternative_weights = (0.0, 1.0)

    original_outputs = [predict(weights, sample) for sample in inputs]
    rounded_outputs = [predict(rounded_weights, sample) for sample in inputs]
    alternative_outputs = [predict(alternative_weights, sample) for sample in inputs]

    print(f"Grid step = {grid_step:g}")
    print(f"Original weights:    {weights}")
    print(f"Rounded weights:     {rounded_weights}")
    print(f"Alternative weights: {alternative_weights}")
    print()
    print(f"{'Input':>10} {'Original':>10} {'Rounded':>10} {'Alternative':>12}")
    for sample, original, rounded, alternative in zip(
        inputs, original_outputs, rounded_outputs, alternative_outputs, strict=True
    ):
        print(f"{str(sample):>10} {original:10.2f} {rounded:10.2f} {alternative:12.2f}")

    rounded_error = mean_squared_error(original_outputs, rounded_outputs)
    alternative_error = mean_squared_error(original_outputs, alternative_outputs)
    print()
    print(f"Mean squared output error after rounding: {rounded_error:.3f}")
    print(f"Mean squared output error for alternative: {alternative_error:.3f}")


if __name__ == "__main__":
    main()
