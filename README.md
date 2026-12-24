# Briany Bots – Unknown World

## Project Overview

Briany Bots is a multi-agent exploration system developed for the Unknown World assignment.

The system uses multiple autonomous agents to explore a 3D environment, detect objects, avoid obstacles and share exploration information.

Our main algorithm is **Adaptive Ant Colony Optimization (ACO)**, which helps agents select exploration routes using shared information and route feedback.

## Main Features

- Multiple autonomous exploration agents.
- Adaptive Ant Colony Optimization (ACO).
- Shared exploration knowledge between agents.
- Obstacle and hazard avoidance.
- Restricted-zone detection.
- Agent coordination and collision prevention.
- Battery and resource management.
- Exploration and performance metrics.
- Oracle API integration.

## Project Structure

- `agents/` – Agent behavior and coordination.
- `algorithms/` – Exploration algorithms, including Adaptive ACO.
- `core/` – Core system components.
- `evaluation/` – Performance metrics.
- `navigation/` – Navigation and safety checks.
- `simulation/` – Simulation-related components.
- `tests/` – Automated tests.
- `main.py` – Main program.

## Requirements

- Python 3.13
- Internet connection for official Oracle execution.
- Required Python packages listed in `requirements.txt`.

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Briany-Bots
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Local Practice Mode

Run the local simulation:

```bash
python main.py
```

This mode is used to test the project without Oracle credentials.

## Official Oracle Mode

1. Create a local `config.yaml` file using `config.example.yaml` as a template.
2. Enter the Oracle URL, team ID and API key provided by the instructor.
3. Run:

```bash
python main.py --mode oracle --steps 10
```

Keep your actual API key private. Never upload `config.yaml` to GitHub.

## Algorithms and Techniques

The project uses Adaptive Ant Colony Optimization to guide exploration.

Agents use shared exploration information, route feedback and safety checks to make movement decisions.

## Testing

Automated tests are available in the `tests/` directory.

Run them using:

```bash
python -m pytest tests -v
```

## Project Team

**Team Name:** Briany Bots

**Course Project:** Unknown World – Group Assignment

## Project Status

Implementation and local testing have been carried out. Official Oracle verification and final submission documentation are in progress.