import random

import matplotlib.pyplot as plt


def reorder_likely_first(
    observation_values: list,
    observation_probabilities: list,
    num_starting_observations: int,
) -> None:
    """
    Reorders and revalues the input lists according to observation. Ensures that
    the more likely observation value and probability comes before the less
    likely observation value and probability in both input lists.

    Parameters:
        observation_values: values corresponding to the outcomes of the process.
        observation_probabilities: values indicating the probability of each
            outcome being observed.
        num_starting_observations: the number of observations used to determine
            which outcome the process is biased towards.

    Returns:
        None, arguments are modified.
    """
    # Determine the observed percentage that the value at index 0 occurs.
    prob_index_0 = (
        sum(
            observation_values[0] == val
            for val in random.choices(
                observation_values,
                weights=observation_probabilities,
                k=num_starting_observations,
            )
        )
        / num_starting_observations
    )

    # Reorder values if necessary.
    observation_values = (
        observation_values if prob_index_0 >= 0.5 else observation_values[::-1]
    )

    observation_probabilities = (
        observation_probabilities
        if prob_index_0 >= 0.5
        else observation_probabilities[::-1]
    )


def get_debiased_outcomes(
    observation_values: list,
    observation_probabilities: list,
    num_debiased_observations: int,
    num_observations_per_debiasing: int,
) -> list:
    """
    Randomly samples using the observation probabilities and counts the number
    of times the more likely outcome is observed. If the number of likely
    outcomes observed matches the evenness of the number of observations per
    debiasing, then we return the more likely outcome. Otherwise we return
    the less likely outcome. This method preserves a small advantage for the
    more likely outcome.

    Paramters:
        observation_values: values corresponding to the outcomes of the process.
        observation_probabilities: values indicating the probability of each
            outcome being observed.
        num_debiased_observations: the number of desired observations to return
            that have been debiased.
        num_observations_per_debiasing: the number of observations to use for
            each debiasing.
    """
    return [
        observation_values[0]
        if sum(
            random.choices(
                [1, 0],
                weights=observation_probabilities,
                k=num_observations_per_debiasing,
            )
        )
        % 2
        == num_observations_per_debiasing % 2
        else observation_values[1]
        for _ in range(num_debiased_observations)
    ]


def run_bias_dampener(
    observation_values: list = [0, 1],
    observation_probabilities: list = [0.5, 0.5],
    num_debiased_observations: int = 1_000_000,
    num_starting_observations: int = 1_000_000,
    min_num_observations_per_debiasing: int = 2,
) -> list:
    """
    Reduces the bias in a two outcome process.

    Parameters:
        observation_values: values corresponding to the outcomes of the process.
        observation_probabilities: values indicating the probability of each
            outcome being observed.
        num_debiased_observations: the number of desired observations to return
            that have been debiased.
        num_starting_observations: the number of observations used to determine
            which outcome the process is biased towards.
        min_num_observations_per_debiasing: the minimum number of observations
            to use for each debiasing.

    Returns:
        num_debiased_observations debiased observations.
    """
    # Validate arguments
    if len(observation_values) != 2:
        raise ValueError("Length of observation_values array must be 2.")

    if len(observation_probabilities) != 2:
        raise ValueError("Length of observation_probabilities array must be 2.")

    if not all(isinstance(prob, float) for prob in observation_probabilities):
        raise TypeError("observation_probabilities must be floats.")

    if num_debiased_observations < 1:
        raise ValueError("num_debiased_observations < 1.")

    if num_starting_observations < 1:
        raise ValueError("num_starting_observations < 1.")

    if min_num_observations_per_debiasing < 2:
        raise ValueError("min_num_observations_per_debiasing < 2.")

    num_observations_per_debiasing = min_num_observations_per_debiasing

    # Re-order the values to have the most probable come first
    reorder_likely_first(
        observation_values,
        observation_probabilities,
        num_starting_observations,
    )

    # Keep increasing the number of observations per debiasing until ~equality.
    prob_index_0 = 1.0
    while round(prob_index_0, 2) > 0.5:
        outcomes = get_debiased_outcomes(
            observation_values,
            observation_probabilities,
            num_debiased_observations,
            num_observations_per_debiasing,
        )
        prob_index_0 = (
            sum(observation_values[0] == val for val in outcomes)
            / num_debiased_observations
        )

        print("Number of observations per debiased outcome:")
        print(f"\t{num_observations_per_debiasing}")
        print("Observed Debiased Probability Distribution:")
        print(f"\t{prob_index_0}")

        num_observations_per_debiasing += 1

    return get_debiased_outcomes(
        observation_values,
        observation_probabilities,
        num_debiased_observations,
        num_observations_per_debiasing - 1,
    )


if __name__ == "__main__":
    # Test to visualize the random bias dampening.
    likely_probs = [val / 100 for val in range(55, 100, 5)]
    observation_values = [1, 0]
    num_debiased_observations = 100_000

    for likely_prob in likely_probs:
        observation_probabilities = [likely_prob, 1 - likely_prob]
        num_observations_per_debiasing = 2

        prob_index_0 = 1.0
        while round(prob_index_0, 2) > 0.5:
            outcomes = get_debiased_outcomes(
                observation_values,
                observation_probabilities,
                num_debiased_observations,
                num_observations_per_debiasing,
            )
            prob_index_0 = (
                sum(observation_values[0] == val for val in outcomes)
                / num_debiased_observations
            )

            num_observations_per_debiasing += 1

        plt.scatter(num_observations_per_debiasing - 1, likely_prob, c="b")

    plt.xlabel("Number of Observations per Debiasing to Reach Equality")
    plt.ylabel("Bias Towards Likely Outcome")
    plt.savefig("random_bias_dampening.png")
    plt.close()
