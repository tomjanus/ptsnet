# Repository guidance

## Project layout

- `ptsnet/` is the Python package. `ptsnet.simulation.sim.PTSNETSimulation` is the simulation API/orchestrator; it wires network initialization, workers in `ptsnet/parallel/`, and persistence in `ptsnet/results/`.
- EPANET example inputs are in `ptsnet/examples/`; tests are in `tests/`.

## Setup and verification

- The package supports Python 3.10 and newer; the documented Conda environment uses Python 3.12 and MPI-enabled dependencies. Create it with `conda env create -f environment.yml` and activate it with `conda activate ptsnet`. Conda is recommended for MPI and parallel HDF5 dependencies.
- Run the suite with `pytest` (CI uses this command). For a focused check: `pytest tests/test_interior_results.py` or `pytest tests/test_interior_results.py::test_fractional_pipe_output_resolves_adjacent_mesh_points`.
- `test_live_simulation_captures_fraction_and_mesh_index` may skip when the bundled EPANET shared library cannot be loaded.
- MPI simulations are launched with `mpiexec -n <N> python <script.py>` on Linux/macOS; running the script directly is the serial path.

## Agent skills

### Issue tracker

Issues are tracked in this repo's GitHub Issues via `gh`. See `docs/agents/issue-tracker.md`.

### Domain docs

Single-context domain docs (`GLOSSARY.md` and `docs/adr/`). See `docs/agents/domain.md`.
