"""Deterministic, pure duel core: step(state, actions) -> (state, events).

Rules (see docs/DESIGN.md §2):
- integers only; 1 step = 100 units; division only via core.intmath;
- no wall-clock time, no global `random`, no rendering — the seeded RNG
  lives in the game state.
"""