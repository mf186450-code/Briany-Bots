import argparse
import time
from dataclasses import asdict, replace

from abdullah_unknown_world import (
    Action,
    DemoOracle,
    OracleClient,
    OracleError,
)
from abdullah_unknown_world.config import load_config

from agents.agent_manager import AgentManager
from agents.coordination import MultiAgentCoordinator
from evaluation.metrics import ExplorationMetrics


AGENT_COUNT = 3
MIN_DISCOVERY_CONFIDENCE = 0.70
MIN_DISTINCT_DISCOVERY_TIMESTAMPS = 2


def _active_positions(observations):
    """Return the latest positions of surviving agents."""
    return {
        agent_id: observation.own_position
        for agent_id, observation in observations.items()
        if not observation.agent_destroyed
    }


def _build_actions(manager, agents, observations):
    """Plan all moves, resolve conflicts, then create the action batch."""
    current_positions = _active_positions(observations)
    reserved_positions = dict(current_positions)
    proposed_positions = {}
    active_observations = {}

    # Ingest the complete observation batch first. All agents then plan from
    # the same shared KnowledgeBase snapshot, including teammates' latest
    # sensor readings, obstacles, hazards, and target estimates.
    for observation in observations.values():
        manager.observe(observation)

    # Generate proposals while reserving earlier destinations. This preserves
    # the existing AgentManager safety, ACO, and battery-reserve decisions.
    for agent in agents:
        observation = observations.get(agent.agent_id)
        if observation is None:
            continue
        if observation.agent_destroyed:
            continue

        other_reserved_positions = {
            other_id: position
            for other_id, position in reserved_positions.items()
            if other_id != agent.agent_id
        }

        next_position = manager.choose_next_position(
            observation,
            active_agent_positions=other_reserved_positions,
            observation_processed=True,
        )
        if next_position is None:
            continue

        proposed_positions[agent.agent_id] = tuple(next_position)
        reserved_positions[agent.agent_id] = tuple(next_position)
        active_observations[agent.agent_id] = observation

    # Validate the entire round as a group before sending any action to Oracle.
    resolved_positions = MultiAgentCoordinator.resolve_simultaneous_movements(
        current_positions,
        proposed_positions,
        min_separation=0.5,
    )


    actions = []
    for agent_id, observation in active_observations.items():
        actions.append(
            Action(
                agent_id=agent_id,
                position=resolved_positions[agent_id],
                timestamp=observation.timestamp + 1,
            )
        )

    return actions


def _collect_scans(oracle, observations):
    """Collect official sensor scans for surviving agents."""
    updated_observations = {}

    for agent_id, observation in observations.items():
        if observation.agent_destroyed:
            updated_observations[agent_id] = observation
            continue

        scan = oracle.scan_result(agent_id)

        updated_observations[agent_id] = replace(
            observation,
            sensor_readings=(
                observation.sensor_readings + scan.readings
            ),
            threat_signals=(
                observation.threat_signals + scan.threat_signals
            ),
            agent_destroyed=(
                observation.agent_destroyed or scan.agent_destroyed
            ),
        )

    return updated_observations


def _share_observations(oracle, observations):
    """Send current exploration information through the official API."""
    for observation in observations.values():
        if observation.agent_destroyed:
            continue

        payload = {
            "type": "exploration_update",
            "timestamp": observation.timestamp,
            "position": list(observation.own_position),
            "battery": observation.battery,
            "nearby_obstacles": list(observation.nearby_obstacles),
            "sensor_readings": [
                asdict(reading)
                for reading in observation.sensor_readings
            ],
            "threat_signals": [
                asdict(signal)
                for signal in observation.threat_signals
            ],
        }

        oracle.communicate(
            sender_id=observation.agent_id,
            payload=payload,
        )


def _report_discoveries(
    oracle,
    manager,
    observations,
    reported_track_ids,
    metrics=None,
):
    """
    Submit sufficiently reliable target estimates once per track.

    A track must meet the confidence threshold and have observations
    from at least two distinct timestamps. If its original observing
    agent is no longer active, the nearest surviving agent reports it.
    """
    active_agents = {
        agent_id: observation
        for agent_id, observation in observations.items()
        if not observation.agent_destroyed
    }

    if not active_agents:
        return

    tracks = manager.knowledge.get_target_estimates()

    for track in tracks:
        track_id = track.get("track_id")
        if track_id is None or track_id in reported_track_ids:
            continue

        confidence = float(track.get("confidence", 0.0))
        if confidence < MIN_DISCOVERY_CONFIDENCE:
            continue

        history = track.get("history", ())
        distinct_timestamps = {
            item[1]
            for item in history
            if isinstance(item, (tuple, list)) and len(item) >= 2
        }

        if (
            len(distinct_timestamps)
            < MIN_DISTINCT_DISCOVERY_TIMESTAMPS
        ):
            continue

        position = track.get("position")
        if position is None or len(position) != 3:
            continue

        original_agent_id = track.get("agent_id")

        if original_agent_id in active_agents:
            reporter_id = original_agent_id
        else:
            reporter_id = min(
                active_agents,
                key=lambda agent_id: sum(
                    (
                        active_agents[agent_id].own_position[index]
                        - position[index]
                    ) ** 2
                    for index in range(3)
                ),
            )

        # Only mark the track after the SDK call returns without error.
        oracle.report_discovery(
            agent_id=reporter_id,
            estimate=list(position),
        )
        reported_track_ids.add(track_id)
        if metrics is not None:
            metrics.record_discovery(track_id, position)
        print(
            f"Discovery estimate submitted for {track_id} "
            f"by {reporter_id} (confidence {confidence:.2f})."
        )


def _print_progress(timestamp, observations, manager):
    """Display current exploration progress."""
    summary = manager.get_exploration_summary()

    active = sum(
        not observation.agent_destroyed
        for observation in observations.values()
    )

    destroyed = sum(
        observation.agent_destroyed
        for observation in observations.values()
    )

    signals = sum(
        len(observation.sensor_readings)
        for observation in observations.values()
    )

    print(
        f"Step {timestamp:02d} | "
        f"active {active} | "
        f"destroyed {destroyed} | "
        f"sensor signals {signals} | "
        f"visited cells {summary['visited_cells']} | "
        f"known threats {summary['known_threats']}"
    )


def _record_initial_metrics(metrics, observations):
    """Set initial position and battery baselines without counting a step."""
    for observation in observations.values():
        metrics.record_position(
            observation.agent_id,
            observation.own_position,
        )
        metrics.record_battery_level(
            observation.agent_id,
            observation.battery,
        )
        if observation.agent_destroyed:
            metrics.record_agent_destroyed(observation.agent_id)


def _record_completed_step(
    metrics,
    manager,
    previous_positions,
    actions,
    observations,
):
    """Record only movement outcomes confirmed by the simulator/Oracle."""
    metrics.record_step()
    observation_by_id = {
        observation.agent_id: observation
        for observation in observations
    }

    for action in actions:
        observation = observation_by_id.get(action.agent_id)
        start = previous_positions.get(action.agent_id)
        if observation is None or start is None:
            continue

        before = manager.estimated_energy_by_agent.get(
            action.agent_id,
            0.0,
        )
        manager.record_movement_outcome(
            agent_id=action.agent_id,
            start_position=start,
            intended_position=action.position,
            actual_position=observation.own_position,
            agent_destroyed=observation.agent_destroyed,
        )
        after = manager.estimated_energy_by_agent.get(
            action.agent_id,
            before,
        )
        energy_delta = max(0.0, after - before)
        if energy_delta:
            metrics.record_estimated_energy(
                action.agent_id,
                energy_delta,
            )

    for observation in observations:
        metrics.record_position(
            observation.agent_id,
            observation.own_position,
        )
        metrics.record_battery_level(
            observation.agent_id,
            observation.battery,
        )
        if observation.agent_destroyed:
            metrics.record_agent_destroyed(observation.agent_id)

    # Evaporate pheromones once per successfully completed simulation round.
    manager.complete_round()


def _record_oracle_resource_summary(metrics, oracle_summary):
    """Import resource counters reported by the simulator/Oracle, if present."""
    metrics.record_resources(
        api_requests=int(oracle_summary.get("api_requests", 0) or 0),
        sensor_requests=int(oracle_summary.get("sensor_requests", 0) or 0),
        communication_messages=int(
            oracle_summary.get("communication_messages", 0) or 0
        ),
    )

def _print_campaign_metrics(metrics):
    """Print the measured campaign metrics in one final report."""
    print("\nFinal exploration metrics:")
    print(metrics.get_summary())


def run_demo(steps, no_browser):
    """Run the local practice simulation."""
    manager = AgentManager()
    metrics = ExplorationMetrics()

    with DemoOracle(max_steps=steps) as oracle:
        episode = oracle.reset()

        viewer_url = oracle.start_viewer(
            open_browser=not no_browser
        )

        print(
            "LOCAL PRACTICE MODE — "
            "no Oracle server or credentials used."
        )

        print(
            f"Practice episode: {episode['episode_id']} "
            f"· {episode['difficulty']}"
        )

        print(f"Interactive 3D view: {viewer_url}")

        agents = oracle.register_agents(AGENT_COUNT)
        agent_ids = [agent.agent_id for agent in agents]

        observations = {
            observation.agent_id: observation
            for observation in oracle.step(
                observe_agent_ids=agent_ids
            ).observations
        }
        _record_initial_metrics(metrics, observations)

        for _ in range(steps):
            previous_positions = _active_positions(observations)
            actions = _build_actions(
                manager,
                agents,
                observations,
            )

            if not actions:
                print(
                    "No surviving agents can continue exploration."
                )
                break

            result = oracle.step(
                actions,
                observe_agent_ids=[
                    action.agent_id for action in actions
                ],
            )

            observations.update(
                (observation.agent_id, observation)
                for observation in result.observations
            )
            _record_completed_step(
                metrics,
                manager,
                previous_positions,
                actions,
                result.observations,
            )

            status = oracle.status()

            _print_progress(
                status["timestamp"],
                observations,
                manager,
            )

            if status["episode_done"]:
                break

            if not no_browser:
                time.sleep(0.45)

        print("\nACO exploration summary:")
        print(manager.get_exploration_summary())

        print("\nAgent exploration assignments:")

        world_dimensions = next(
            iter(observations.values())
        ).world_dimensions

        print(
            manager.get_agent_assignments(world_dimensions)
        )

        print("\nRecorded agent paths:")

        for agent_id, path in manager.get_agent_paths().items():
            print(
                f"{agent_id}: {len(path)} recorded positions"
            )

        practice_summary = oracle.finish()
        _record_oracle_resource_summary(metrics, practice_summary)
        print("\nPractice summary:", practice_summary)
        _print_campaign_metrics(metrics)

        print(
            "Use --mode oracle when official credentials are available."
        )

        if not no_browser:
            print("Close the 3D browser tab to end this demo.")
            oracle.wait_for_viewer_close()


def run_oracle(steps):
    """Run the official Oracle campaign."""
    config = load_config("config.yaml")

    if any(
        not value or value.startswith("replace-with")
        for value in (
            config.base_url,
            config.team_id,
            config.api_key,
        )
    ):
        raise ValueError(
            "Fill in config.yaml with the Oracle URL, team ID, "
            "and API key provided by your instructor."
        )

    with OracleClient(
        config.base_url,
        config.team_id,
        config.api_key,
        config.timeout,
    ) as oracle:
        while True:
            manager = AgentManager()
            metrics = ExplorationMetrics()
            reported_track_ids = set()
            episode = oracle.reset()

            print(
                f"\nOFFICIAL RUN "
                f"{episode['stage_number']}/{episode['stage_count']} "
                f"· {episode['difficulty']} "
                f"· {episode['episode_id']}"
            )

            agents = oracle.register_agents(AGENT_COUNT)
            agent_ids = [agent.agent_id for agent in agents]

            observations = {
                observation.agent_id: observation
                for observation in oracle.step(
                    observe_agent_ids=agent_ids
                ).observations
            }
            _record_initial_metrics(metrics, observations)

            for _ in range(steps):
                observations = _collect_scans(
                    oracle,
                    observations,
                )

                _share_observations(
                    oracle,
                    observations,
                )

                previous_positions = _active_positions(observations)
                actions = _build_actions(
                    manager,
                    agents,
                    observations,
                )

                _report_discoveries(
                    oracle,
                    manager,
                    observations,
                    reported_track_ids,
                    metrics=metrics,
                )

                if not actions:
                    print(
                        "No surviving agents can continue exploration."
                    )
                    break

                result = oracle.step(
                    actions,
                    observe_agent_ids=[
                        action.agent_id for action in actions
                    ],
                )

                observations.update(
                    (observation.agent_id, observation)
                    for observation in result.observations
                )
                _record_completed_step(
                    metrics,
                    manager,
                    previous_positions,
                    actions,
                    result.observations,
                )

                timestamp = (
                    result.observations[0].timestamp
                    if result.observations
                    else 0
                )

                _print_progress(
                    timestamp,
                    observations,
                    manager,
                )

                if any(
                    observation.episode_done
                    for observation in result.observations
                ):
                    break

            print("\nACO exploration summary:")
            print(manager.get_exploration_summary())

            summary = oracle.finish()
            _record_oracle_resource_summary(metrics, summary)
            print("Official run summary:", summary)
            _print_campaign_metrics(metrics)

            if summary["campaign_complete"]:
                break


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Unknown World — Adaptive ACO multi-agent exploration"
        )
    )

    parser.add_argument(
        "--mode",
        choices=("demo", "oracle"),
        default="demo",
        help="Run local practice or the official Oracle campaign.",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=30,
        help="Maximum number of simulation steps.",
    )

    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open the local 3D viewer.",
    )

    args = parser.parse_args()

    if args.steps < 1:
        parser.error("--steps must be positive.")

    try:
        if args.mode == "demo":
            run_demo(args.steps, args.no_browser)
        else:
            run_oracle(args.steps)

    except (OSError, ValueError, OracleError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
