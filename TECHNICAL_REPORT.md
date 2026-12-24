# Technical Report – Briany Bots

## 1. Introduction

Briany Bots is a multi-agent exploration system developed for the Unknown World assignment.

The main objective is to explore an unknown 3D environment using autonomous agents. These agents detect objects, explore different areas, avoid dangerous locations and share useful information.

## 2. System Architecture

The project is divided into different modules:

- **Agents:** Control the behavior and decisions of exploration agents.
- **Algorithms:** Implement the exploration strategy.
- **Core:** Contains important system components.
- **Navigation:** Handles movement, path safety and obstacle avoidance.
- **Simulation:** Connects the agents with the simulation environment.
- **Evaluation:** Measures exploration performance.
- **Tests:** Check whether different system components work correctly.

The main program is `main.py`.

## 3. Algorithm Selection

We selected Adaptive Ant Colony Optimization (ACO) for exploration.

ACO is inspired by the way ants find paths using pheromones. In our system, agents use shared route information to help select exploration directions.

The adaptive approach allows route information to change based on exploration results.

This helps agents:
- Use previously explored route information.
- Avoid repeatedly selecting unsuccessful routes.
- Share useful exploration knowledge.
- Improve route selection over time.

## 4. Agent Coordination

Multiple agents explore the environment together.

The system shares exploration information between agents to reduce repeated work.

Coordination includes:
- Sharing observations.
- Tracking visited locations.
- Detecting destination conflicts.
- Preventing unsafe movement between agents.
- Reassigning exploration areas when an agent is destroyed.

## 5. Navigation and Safety

Safety is an important part of the system.

The navigation module checks:
- Static and moving obstacles.
- Potential collisions.
- Restricted zones.
- Environmental hazards.
- Route threat levels.
- Battery reserve before movement.

Unsafe movement candidates are rejected before the agent makes a movement decision.

## 6. Sensor and Oracle Integration

Agents use the observations provided by the simulation environment to understand nearby objects and possible threats.

The Oracle integration allows the project to interact with the official Unknown World environment.

The system supports:
- Local practice mode.
- Official Oracle mode.
- Agent registration and simulation actions.
- Observation processing.
- Discovery reporting.

## 7. Resource Management

The system considers battery consumption during movement.

It checks whether an agent has enough energy to move while maintaining a safety reserve.

The evaluation module records movement, distance, discoveries, battery levels and other performance information.

## 8. Testing and Debugging

The project was tested using local simulation and automated tests.

Testing focused on:
- Navigation safety.
- Obstacle avoidance.
- Restricted-zone rejection.
- Agent coordination.
- Battery management.
- ACO route selection.
- Performance metrics.

The reported local automated test result was 43 passing tests. Official Oracle testing is still being verified.

## 9. Challenges

Some of the main challenges were:

- Coordinating multiple agents.
- Preventing agents from selecting conflicting destinations.
- Avoiding moving obstacles and dangerous areas.
- Managing battery resources.
- Connecting the project to the official Oracle server.
- Testing algorithm behavior under different conditions.

## 10. Limitations and Future Improvements

Possible improvements include:

- Improving exploration efficiency.
- Testing more complex environments.
- Improving communication between agents.
- Comparing ACO with other exploration algorithms.
- Improving decision-making under changing environmental conditions.

## 11. Conclusion

Briany Bots combines multi-agent exploration, Adaptive ACO, navigation safety and resource management.

The project aims to make exploration more organized by allowing agents to share information, select routes and avoid dangerous movement.

Further official testing and performance evaluation will help identify areas for improvement.