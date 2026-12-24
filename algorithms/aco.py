
from __future__ import annotations

import random
from collections import defaultdict
from math import sqrt
from typing import Mapping, Optional


Vector3 = tuple[float, float, float]


class AdaptiveACO:
    """
    Adaptive Ant Colony Optimization for 3D exploration.

    Agents using the same instance share pheromone and visit information.
    The algorithm selects among legal candidate positions; it does not
    directly move agents or bypass the simulation's safety checks.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 2.0,
        evaporation_rate: float = 0.15,
        initial_pheromone: float = 1.0,
        min_pheromone: float = 0.05,
        max_pheromone: float = 10.0,
        risk_weight: float = 2.0,
        seed: Optional[int] = None,
    ):
        if alpha < 0 or beta < 0:
            raise ValueError("alpha and beta cannot be negative.")
        if not 0 < evaporation_rate < 1:
            raise ValueError("evaporation_rate must be between 0 and 1.")
        if initial_pheromone <= 0 or min_pheromone <= 0:
            raise ValueError("Pheromone values must be positive.")
        if max_pheromone < initial_pheromone:
            raise ValueError("max_pheromone must be >= initial_pheromone.")
        if risk_weight < 0:
            raise ValueError("risk_weight cannot be negative.")

        self.alpha = float(alpha)
        self.beta = float(beta)
        self.evaporation_rate = float(evaporation_rate)
        self.initial_pheromone = float(initial_pheromone)
        self.min_pheromone = float(min_pheromone)
        self.max_pheromone = float(max_pheromone)
        self.risk_weight = float(risk_weight)

        self.rng = random.Random(seed)

        # Shared route memory.
        self.pheromone: dict[tuple[Vector3, Vector3], float] = {}
        self.visited_counts: dict[Vector3, int] = defaultdict(int)
        self.successful_routes: int = 0
        self.failed_routes: int = 0
        self.selection_count: int = 0

    @staticmethod
    def _position_key(position) -> Vector3:
        if len(position) != 3:
            raise ValueError("Every position must contain exactly 3 coordinates.")

        return tuple(round(float(value), 2) for value in position)

    @staticmethod
    def _distance(a: Vector3, b: Vector3) -> float:
        return sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))

    def _edge_key(self, current: Vector3, destination: Vector3):
        return (self._position_key(current), self._position_key(destination))

    def get_pheromone(self, current_position, destination) -> float:
        edge = self._edge_key(current_position, destination)
        return self.pheromone.get(edge, self.initial_pheromone)

    def choose_next_position(
        self,
        current_position,
        candidates,
        target_strengths: Optional[Mapping] = None,
        risk_scores: Optional[Mapping] = None,
        agent_id: Optional[str] = None,
    ) -> Optional[Vector3]:
        """
        Select one candidate using pheromone and heuristic desirability.

        target_strengths:
            Mapping from candidate position to sensor signal strength (0 to 1).

        risk_scores:
            Mapping from candidate position to risk (0 = safe, 1 = very risky).

        Returns:
            Selected 3D position, or None if there are no candidates.
        """
        if not candidates:
            return None

        current = self._position_key(current_position)
        valid_candidates = []

        for candidate in candidates:
            try:
                point = self._position_key(candidate)
            except (TypeError, ValueError):
                continue

            if point != current and point not in valid_candidates:
                valid_candidates.append(point)

        if not valid_candidates:
            return None

        target_strengths = target_strengths or {}
        risk_scores = risk_scores or {}

        weights = []

        for candidate in valid_candidates:
            pheromone = self.get_pheromone(current, candidate)

            target_strength = max(
                0.0,
                min(1.0, float(target_strengths.get(candidate, 0.0))),
            )

            risk = max(
                0.0,
                min(1.0, float(risk_scores.get(candidate, 0.0))),
            )

            # Prefer unexplored destinations.
            visit_count = self.visited_counts.get(candidate, 0)
            exploration_bonus = 1.0 / (1.0 + visit_count)

            # Sensor evidence increases the desirability of a destination.
            target_bonus = 1.0 + (2.0 * target_strength)

            # Risk reduces desirability.
            safety_factor = 1.0 / (1.0 + self.risk_weight * risk)

            # Closer candidates are slightly preferred.
            distance = max(self._distance(current, candidate), 0.1)
            distance_factor = 1.0 / distance

            heuristic = (
                (0.25 + exploration_bonus)
                * target_bonus
                * safety_factor
                * distance_factor
            )

            weight = (pheromone ** self.alpha) * (heuristic ** self.beta)
            weights.append(max(weight, 0.000001))

        total_weight = sum(weights)

        if total_weight <= 0:
            selected = self.rng.choice(valid_candidates)
        else:
            # Roulette-wheel selection.
            pick = self.rng.random() * total_weight
            cumulative = 0.0
            selected = valid_candidates[-1]

            for candidate, weight in zip(valid_candidates, weights):
                cumulative += weight
                if pick <= cumulative:
                    selected = candidate
                    break

        self.selection_count += 1
        self.visited_counts[selected] += 1

        return selected

    def reinforce_route(
        self,
        current_position,
        destination,
        quality: float = 1.0,
    ) -> float:
        """
        Increase pheromone on a route after a successful movement.

        quality must be positive. Higher quality gives stronger reinforcement.
        """
        quality = float(quality)
        if quality <= 0:
            raise ValueError("quality must be greater than zero.")

        edge = self._edge_key(current_position, destination)

        current_level = self.pheromone.get(
            edge,
            self.initial_pheromone,
        )

        updated = min(
            self.max_pheromone,
            current_level + quality,
        )

        self.pheromone[edge] = updated
        self.successful_routes += 1

        return updated

    def penalize_route(
        self,
        current_position,
        destination,
        penalty: float = 1.0,
    ) -> float:
        """Reduce pheromone on a route after a failed or unsafe movement."""
        penalty = float(penalty)
        if penalty <= 0:
            raise ValueError("penalty must be greater than zero.")

        edge = self._edge_key(current_position, destination)

        current_level = self.pheromone.get(
            edge,
            self.initial_pheromone,
        )

        updated = max(
            self.min_pheromone,
            current_level - penalty,
        )

        self.pheromone[edge] = updated
        self.failed_routes += 1

        return updated

    def evaporate(self, rate: Optional[float] = None) -> None:
        """
        Reduce old pheromone values.

        Evaporation allows the algorithm to adapt instead of relying
        permanently on routes that may no longer be safe or useful.
        """
        rate = self.evaporation_rate if rate is None else float(rate)

        if not 0 < rate < 1:
            raise ValueError("Evaporation rate must be between 0 and 1.")

        for edge in list(self.pheromone):
            updated = self.pheromone[edge] * (1.0 - rate)

            self.pheromone[edge] = max(
                self.min_pheromone,
                updated,
            )

    def record_visit(self, position) -> None:
        """Record a visited position in shared exploration memory."""
        point = self._position_key(position)
        self.visited_counts[point] += 1

    def get_summary(self) -> dict:
        return {
            "known_routes": len(self.pheromone),
            "visited_positions": len(self.visited_counts),
            "successful_routes": self.successful_routes,
            "failed_routes": self.failed_routes,
            "selection_count": self.selection_count,
            "average_pheromone": round(
                sum(self.pheromone.values()) / len(self.pheromone),
                3,
            ) if self.pheromone else 0.0,
        }

    def reset(self) -> None:
        """Clear learned route information."""
        self.pheromone.clear()
        self.visited_counts.clear()
        self.successful_routes = 0
        self.failed_routes = 0
        self.selection_count = 0
