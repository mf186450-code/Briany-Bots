# Briany Bots – Unknown World

## Project Overview

Briany Bots is a multi-agent exploration system developed for the Unknown World assignment.

The project uses autonomous agents to explore a 3D environment, process sensor observations, assess potential threats and select exploration routes.

The primary exploration algorithm is Adaptive Ant Colony Optimization (ACO).

## Main Features

- Multiple autonomous exploration agents.
- Adaptive Ant Colony Optimization.
- Pheromone-based route selection.
- Exploration history and route feedback.
- Obstacle and hazard safety checks.
- Restricted-zone checks.
- Agent coordination mechanisms.
- Battery and resource management.
- Exploration performance metrics.
- Integration with the Unknown World Oracle SDK.
- Local practice and official execution modes.

**Note:** Implemented features do not necessarily indicate successful operation in every environment. See the technical report for actual test results and limitations.

## Project Structure

```text
Briany-Bots/
│
├── agents/
├── algorithms/
├── core/
├── evaluation/
├── navigation/
├── simulation/
├── tests/
│
├── main.py
├── requirements.txt
├── config.example.yaml
├── README.md
├── TECHNICAL_REPORT.md
└── AI_DISCLOSURE.md
```

## Requirements

- Python 3.13
- Internet connection for official Oracle execution.
- Python dependencies listed in `requirements.txt`.

## Installation

Clone the repository:

```bash
git clone https://github.com/mf186450-code/Briany-Bots.git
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

The local practice mode runs without official Oracle credentials and provides a simulation viewer and exploration metrics.

## Official Oracle Mode

1. Copy `config.example.yaml` to a new file named `config.yaml`.
2. Open `config.yaml`.
3. Enter the Oracle URL, team ID and API key provided by the instructor.
4. Save the configuration file.
5. Run:

```bash
python main.py --mode oracle --steps 10
```

**Security:** Keep `config.yaml` private. It is excluded from Git using `.gitignore`. Never publish your API key or other credentials.

## Testing

Run the automated tests:

```bash
python -m pytest tests -v
```

## Algorithms and Techniques

The project uses Adaptive Ant Colony Optimization to guide exploration decisions.

The implementation includes pheromone reinforcement, evaporation, route feedback and exploration history.

Additional mechanisms support navigation safety, resource management and multi-agent movement decisions.

## Testing Status

Local practice testing demonstrated agent movement and ACO route-selection activity.

Official Oracle testing was attempted, but confirmed object discovery and successful official exploration remain unverified.

Refer to `TECHNICAL_REPORT.md` for detailed metrics, test results and limitations.

## Project Information

**Team Name:** Briany Bots

**Assignment:** Unknown World – Group Assignment

**Repository:** https://github.com/mf186450-code/Briany-Bots

