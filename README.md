# Reservoir Modeling & Simulation — Homeworks

Homework solutions from the *Reservoir Modeling & Simulation* course at **Amirkabir University of Technology** (Petroleum Engineering, MSc) — combining numerical methods, reservoir engineering, and scripting.

| Folder | Topic | Tools |
|---|---|---|
| `hw1/` | Reservoir geometry/property exercises (part 6) with figures and report | Wolfram Mathematica (`.nb`), Python |
| `hw2/` | **Pressure distribution** in a reservoir: analytical/numerical solutions and sensitivity of results to formation volume factor | Python (NumPy, SciPy, Matplotlib) — animated pressure profiles |
| `hw3/` | **ECLIPSE** deck construction and base-case run on a provided dataset, plotted results | ECLIPSE, Excel |
| `hw4/` | ECLIPSE sensitivity runs (deck variants, parameter changes) with plotted comparisons | ECLIPSE, Excel |
| `hw5/` | **Numerical simulation of two-phase (water–oil) flow in porous media** — solver implementation and final notebooks for the pressure and saturation equations | Python (NumPy, Matplotlib) — Google Colab |

## Highlights

- `hw5/hw5_two_phase_flow_pressure.ipynb` and `hw5_two_phase_flow_saturation.ipynb` contain the final solver notebooks (with outputs); `colab_notebook_links.txt` links the Colab versions and the version history.
- `hw2/hw2_solution.py` solves the diffusivity-based pressure equation and animates profiles (`pressure_sensitivity_bvo.png` shows sensitivity to Bo).

Each homework folder includes its assignment statement and the report (`*_report.pdf`) where available.

![Pressure distribution sensitivity to formation volume factor](hw2/pressure_sensitivity_bvo.png)

*HW2 — reservoir pressure distribution: sensitivity to formation volume factor.*
