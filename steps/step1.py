"""Step 1. Round weights to the nearest points on a uniform grid."""


def quantize(value: float, step: float) -> float:
    """Return the nearest multiple of the positive step to value."""
    if step <= 0:
        raise ValueError("The grid step must be positive")

    # Dividing by the step expresses the weight in grid units.
    # Halfway between two indices, round picks the even index.
    grid_index = round(value / step)
    res = grid_index * step
    #print(f'\n DBG: grid_index={grid_index}, res={res}, value={value}, step={step}\n')
    return res


def main() -> None:
    weights = [-0.70, 0.40, 0.45, 1.65]

    for step in (1.0, 0.25):
        print(f"Grid step = {step:g}")
        print(f"{'Weight':>8} {'Rounded weight':>17} {'Error (rounded - original)':>27}")
        for weight in weights:
            rounded_weight = quantize(weight, step)
            error = rounded_weight - weight
            print(f"{weight:8.2f} {rounded_weight:17.2f} {error:+27.2f}")
        print()


if __name__ == "__main__":
    main()
