# Technical Report – Briany Bots

## 1. Introduction

Briany Bots is a multi-agent exploration system developed for the Unknown World assignment.

The project aims to explore an unknown 3D environment using autonomous agents. The agents are designed to investigate different areas, process sensor observations, identify potential targets, avoid dangerous locations and manage exploration resources.

The system uses Adaptive Ant Colony Optimization (ACO) as its primary exploration strategy.

## 2. System Architecture

The project is organized into the following modules:

- **Agents:** Manage autonomous agent behavior and decisions.
- **Algorithms:** Implement the exploration strategy.
- **Core:** Handle knowledge management and sensor processing.
- **Navigation:** Manage movement safety and obstacle avoidance.
- **Simulation:** Connect agents with the simulation environment.
- **Evaluation:** Calculate exploration and resource metrics.
- **Tests:** Verify individual system components.

The main execution file is `main.py`.

## 3. Algorithm Selection

We selected Adaptive Ant Colony Optimization (ACO) for exploration.

ACO is inspired by the behavior of ants, which use pheromone trails to identify useful routes.

In Briany Bots, the algorithm uses route history and pheromone values to guide exploration decisions.

The implementation includes:

- Pheromone reinforcement for successful routes.
- Pheromone evaporation.
- Penalties for repeated exploration.
- Route selection based on exploration information.
- Tracking of successful and failed route decisions.

## 4. Multi-Agent Coordination

The system supports multiple autonomous agents operating in the same environment.

The coordination implementation includes:

- Tracking visited locations.
- Assigning exploration sectors.
- Checking destination conflicts.
- Checking potential path intersections.
- Preventing conflicting movement decisions.
- Reassigning exploration sectors when an agent is destroyed.

Although coordination mechanisms are implemented, successful inter-agent communication was not demonstrated in the recorded practice results.

## 5. Navigation and Safety

The navigation module implements checks intended to reduce unsafe movement.

These include:

- Static and moving obstacle checks.
- Potential collision detection.
- Restricted-zone checks.
- Hazard and threat assessment.
- Battery reserve checks before movement.
- Rejection of unsafe movement candidates.

The local practice run completed without agent destruction. This does not establish that all safety mechanisms work under every environment condition.

## 6. Sensor and Oracle Integration

The project integrates with the Unknown World SDK and supports two execution modes:

- Local practice mode.
- Official Oracle mode.

The integration supports agent registration, simulation interaction, observation processing and target estimate reporting.

The local practice environment successfully executed a 30-step simulation.

Official Oracle integration was also attempted, but the observed official results did not demonstrate successful exploration or confirmed beacon discovery.

## 7. Resource Management

The system includes resource-management mechanisms that consider estimated movement energy and battery reserves.

The evaluation module records:

- Movement decisions.
- Estimated energy consumption.
- Observed energy consumption.
- Distance travelled.
- Visited locations.
- Agent destruction.
- Discovery results.

These metrics help evaluate exploration behavior and resource usage.

## 8. Testing and Results

### 8.1 Local Practice Results

The local practice simulation completed 30 steps.

| Metric | Result |
|---|---:|
| Registered agents | 3 |
| Active agents at completion | 3 |
| Destroyed agents | 0 |
| Unique cells visited | 54 |
| Total cell visits | 93 |
| Repeated cell visits | 39 |
| Total distance | 155.0 |
| ACO selection count | 62 |
| Successful routes recorded | 50 |
| Failed routes recorded | 0 |
| Pheromone trails | 50 |
| Confirmed discoveries | 0 |
| Communication messages | 0 |

The local practice results demonstrate agent movement and ACO route-selection activity. However, no hidden objects were confirmed as discovered.

### 8.2 Automated Testing

The project was reported to pass 43 automated tests covering:

- ACO route selection.
- Navigation safety.
- Agent coordination.
- Resource management.
- Target tracking.
- Discovery reporting.
- Performance metrics.

### 8.3 Official Oracle Results

Official Oracle execution was attempted using the provided environment.

The first two completed episodes showed:

| Metric | First episode | Second episode |
|---|---