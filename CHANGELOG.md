# Changelog

All notable deviations from the original documentation are recorded here.

## [0.1.0] - 2026-02-08

### Initial Scaffold

- Project structure follows PRD `src/` layout (not flat layout from README)
- Script names use PRD-style numeric prefixes (`01_generate_demos.py`, etc.)
- Policy module at `src/policies/` (PRD), not `rl/` (README)
- World model uses MSE loss initially; Gaussian NLL deferred to Phase 2
- Safety gating module (`src/world_model/safety.py`) deferred to Phase 2
- Notebooks directory deferred to Phase 2
- Documentation directory deferred to Phase 2
