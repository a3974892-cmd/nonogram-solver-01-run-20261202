# nonogram-solver-01-run-20261202

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/a3974892-cmd/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/a3974892-cmd/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

**A deterministic nonogram solver** — an exact line solver, propagation to a fixed point, single-cell probing at every search node, and depth-first search that branches on whole line placements (or single cells when a line has too many placements to enumerate). No randomness, no clock reads, no network: the same run always writes the same answers, and the work is budgeted by counted line solves so it fits the 60-second wall for the whole 10-puzzle set.

## Run it

```sh
node main.ts
```

Reads `/input/<id>/puzzle.txt` for each instance and writes `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row). For a local run against the practice set:

```sh
MAKEFUN_INPUT_DIR=path/to/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## How it works

- **Line solver** (`solveLine`): two dynamic-programming tables over (blocks placed, cells used) decide, for every cell of a row or column, whether it can be filled and whether it can be empty in some placement of the clue's blocks. Cells where only one value survives are forced; a line with no placement at all is a contradiction.
- **Propagation** (`propagate`): line solving to a fixed point with dirty-line tracking, so a trial that changes one cell re-solves just its row and column first and lets changes cascade from there.
- **Probing** (`probe`, `settle`): every unknown cell is tried filled and empty on copies; a value that contradicts is ruled out, and cells both trials agree on are kept. Probing runs at the root and at every search node — it is what cracks the puzzles line solving alone cannot finish.
- **Search** (`search`): depth-first over whole line placements, branching on the row or column with the fewest consistent placements (at most 64, enumerated exactly — a capped list would silently drop branches, so larger lines fall back to branching on one cell of the most constrained line, filled first). An explicit stack keeps deep trees off the call stack, and the work budget is counted in line solves, never wall time, so the search cut-off is identical on every run.

## Files

- `main.ts` — the whole solver (TypeScript with erasable syntax, Node built-ins only)
- `LICENSE` — MIT
- `.makefun/owner.json` — the entry's payout wallet claim
