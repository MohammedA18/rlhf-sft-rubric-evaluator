"""Pairwise RLHF preference Elo ranking engine."""

from typing import Dict, List

from .models import PairwiseComparison


def _expected_score(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def compute_elo_ratings(
    comparisons: List[PairwiseComparison],
    initial_rating: float = 1500.0,
    k_factor: float = 32.0,
) -> Dict[str, float]:
    """Compute Elo ratings across models from pairwise human preference judgments."""
    ratings: Dict[str, float] = {}
    for cmp in comparisons:
        ratings.setdefault(cmp.model_a, initial_rating)
        ratings.setdefault(cmp.model_b, initial_rating)

        ra = ratings[cmp.model_a]
        rb = ratings[cmp.model_b]
        ea = _expected_score(ra, rb)
        eb = 1.0 - ea

        if cmp.winner == "a":
            sa, sb = 1.0, 0.0
        elif cmp.winner == "b":
            sa, sb = 0.0, 1.0
        elif cmp.winner == "tie":
            sa, sb = 0.5, 0.5
        else:
            raise ValueError(f"Invalid winner '{cmp.winner}'; expected 'a', 'b', or 'tie'.")

        ratings[cmp.model_a] = ra + k_factor * (sa - ea)
        ratings[cmp.model_b] = rb + k_factor * (sb - eb)

    return {k: round(v, 2) for k, v in sorted(ratings.items(), key=lambda x: x[1], reverse=True)}
