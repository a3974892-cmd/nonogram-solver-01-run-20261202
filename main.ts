// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026".
//
// Original work: an exact line solver (dynamic programming over block
// placements), propagation to a fixed point, single-cell probing, and a
// depth-first search that branches on whole line placements. Deterministic:
// every decision is ordered, work is budgeted by counted line solves, never
// by the wall clock; no randomness, no network, no clock reads.
//
// Usage: node /bot/main.ts  (reads /input/<id>/puzzle.txt, writes
// /output/<id>/solution.txt). MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
// override the directories for local runs.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const head = lines[0]!.trim().split(/\s+/).map(Number);
  const width = head[0]!;
  const height = head[1]!;
  const clueOf = (s: string | undefined): Clue => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let y = 0; y < height; y++) rows.push(clueOf(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clueOf(lines[1 + height + x]));
  return { width, height, rows, cols };
}

/** A search branch: a whole line's placements, or one cell tried two ways. */
type Branch =
  | { kind: 'line'; isRow: boolean; idx: number; placements: number[][][] }
  | { kind: 'cell'; cell: number };

/**
 * One puzzle's solver. Holds the grid, a work counter (line solves) that
 * budgets the search deterministically, and reusable scratch buffers so the
 * hot line-solve loop allocates nothing.
 */
class Solver {
  readonly w: number;
  readonly h: number;
  readonly rows: Clue[];
  readonly cols: Clue[];
  grid: Int8Array;
  work = 0;
  budget: number;
  aborted = false;
  probeWork = 0;
  searchWork = 0;
  searchNodes = 0;
  // Probing allowance for one search node, in counted line solves, and
  // how many cells one node's probe may try (the most constrained first).
  // The root gets half the puzzle budget; nodes share this per-node allowance.
  nodeProbeAllowance = 15000;
  nodeProbeMaxCells = 300;

  // Scratch, sized for the longest line and the longest clue list.
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private cnt: Uint32Array;
  private emptyPref: Int32Array;
  private filledPref: Int32Array;
  private fillMark: Int32Array;
  private canEmpty: Uint8Array;
  private forced: Int8Array;
  private rowBuf: Int8Array;
  private colBuf: Int8Array;
  private rowOut: Int8Array;
  private colOut: Int8Array;

  constructor(puzzle: Puzzle, budget: number) {
    this.w = puzzle.width;
    this.h = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    this.grid = new Int8Array(this.w * this.h);
    this.budget = budget;
    const maxL = Math.max(this.w, this.h);
    let maxK = 0;
    for (const c of [...this.rows, ...this.cols]) if (c.length > maxK) maxK = c.length;
    const stride = maxL + 2;
    this.fwd = new Uint8Array((maxK + 1) * stride);
    this.bwd = new Uint8Array((maxK + 1) * stride);
    this.cnt = new Uint32Array((maxK + 1) * stride);
    this.emptyPref = new Int32Array(maxL + 1);
    this.filledPref = new Int32Array(maxL + 1);
    this.fillMark = new Int32Array(maxL + 1);
    this.canEmpty = new Uint8Array(maxL);
    this.forced = new Int8Array(maxL);
    this.rowBuf = new Int8Array(this.w);
    this.colBuf = new Int8Array(this.h);
    this.rowOut = new Int8Array(this.w);
    this.colOut = new Int8Array(this.h);
  }

  /**
   * Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY per cell,
   * `clue` its block lengths. Writes the forced value of every cell into
   * `out` (UNKNOWN where both values stay possible) and returns false when
   * no placement of the blocks fits the line at all.
   *
   * Method: two dynamic-programming tables over (blocks placed, cells used).
   * fwd[j][i] says the first j blocks fit inside the first i cells;
   * bwd[j][i] says blocks j..k-1 fit inside cells i..end. A cell can be
   * empty when some split of the blocks leaves it out, and filled when some
   * block covers it with both sides feasible. Cells where only one value
   * survives are forced.
   */
  solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    this.work++;
    if (this.work > this.budget) this.aborted = true;
    const W = L + 2; // stride for both tables
    const fwd = this.fwd;
    const bwd = this.bwd;
    const emptyPref = this.emptyPref;
    const filledPref = this.filledPref;

    emptyPref[0] = 0;
    filledPref[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyPref[b] - emptyPref[a] === 0;
    const noFilled = (a: number, b: number): boolean => filledPref[b] - filledPref[a] === 0;

    // fwd[0][i]: no filled cell among the first i cells.
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W;
      const prev = (j - 1) * W;
      fwd[base] = 0;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (line[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
        else {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (j === 1) {
              if (fwd[s]) ok = 1;
            } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) {
              ok = 1;
            }
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (!fwd[k * W + L]) return false;

    // bwd[k][i]: no filled cell from i to the end.
    const blast = k * W;
    for (let i = 0; i <= L; i++) bwd[blast + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W;
      const next = (j + 1) * W;
      bwd[base + L] = 0;
      bwd[base + L + 1] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
        else {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (j === k - 1) {
              if (bwd[blast + e]) ok = 1;
            } else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) {
              ok = 1;
            }
          }
        }
        bwd[base + i] = ok;
      }
    }

    // Which cells may be empty: some split of the blocks skips them.
    for (let c = 0; c < L; c++) {
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + c] && bwd[j * W + c + 1]) {
          e = 1;
          break;
        }
      }
      this.canEmpty[c] = e;
    }
    // Which cells may be filled: some block covers them with both sides feasible.
    this.fillMark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left =
          j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[blast + e] === 1
            : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
        if (!right) continue;
        this.fillMark[s]++;
        this.fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      // A known cell keeps its value: only unknown cells are decided here.
      if (line[c] === FILLED) {
        out[c] = FILLED;
        run += this.fillMark[c];
        continue;
      }
      if (line[c] === EMPTY) {
        out[c] = EMPTY;
        run += this.fillMark[c];
        continue;
      }
      run += this.fillMark[c];
      const f = run > 0;
      const e = this.canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /** Count the placements of one line's blocks, capped at `cap`. */
  countPlacements(line: Int8Array, clue: number[], cap: number): number {
    this.work++;
    if (this.work > this.budget) this.aborted = true;
    const L = line.length;
    const k = clue.length;
    const W = L + 2;
    const cnt = this.cnt;
    const emptyPref = this.emptyPref;
    const filledPref = this.filledPref;
    emptyPref[0] = 0;
    filledPref[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyPref[b] - emptyPref[a] === 0;
    const noFilled = (a: number, b: number): boolean => filledPref[b] - filledPref[a] === 0;
    for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W;
      const prev = (j - 1) * W;
      cnt[base] = 0;
      for (let i = 1; i <= L; i++) {
        let n = 0;
        if (line[i - 1] !== FILLED) n += cnt[base + i - 1];
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) n += cnt[s];
          else if (s >= 1 && line[s - 1] !== FILLED) n += cnt[prev + s - 1];
        }
        cnt[base + i] = n >= cap ? cap : n;
      }
    }
    return cnt[k * W + L];
  }

  /**
   * Enumerate every placement of one line's blocks consistent with the
   * line's known cells, using the fwd/bwd tables solveLine just built for
   * that line. Each placement is a list of [start, length] block spans.
   * Stops after `cap` placements and reports whether it stopped early.
   */
  enumeratePlacements(
    line: Int8Array,
    clue: number[],
    cap: number,
  ): { placements: number[][][]; capped: boolean } {
    const L = line.length;
    const k = clue.length;
    const W = L + 2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const emptyPref = this.emptyPref;
    emptyPref[0] = 0;
    for (let i = 0; i < L; i++) emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    const noEmpty = (a: number, b: number): boolean => emptyPref[b] - emptyPref[a] === 0;
    const placements: number[][][] = [];
    let capped = false;
    const cur: number[][] = [];
    const emit = (j: number, i: number): void => {
      if (capped) return;
      if (j === k) {
        if (bwd[k * W + i]) {
          placements.push(cur.map((p) => [p[0], p[1]]));
          if (placements.length >= cap) capped = true;
        }
        return;
      }
      if (i >= L) return;
      // Leave cell i empty.
      if (line[i] !== FILLED && bwd[j * W + i + 1]) emit(j, i + 1);
      if (capped) return;
      // Start block j at i.
      const len = clue[j]!;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) {
          if (bwd[k * W + e]) {
            cur.push([i, len]);
            placements.push(cur.map((p) => [p[0], p[1]]));
            if (placements.length >= cap) capped = true;
            cur.pop();
          }
        } else if (e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1]) {
          cur.push([i, len]);
          emit(j + 1, e + 1);
          cur.pop();
        }
      }
    };
    // fwd is not needed by emit (bwd alone prunes), but solveLine must have
    // run first so bwd holds this line's tables; feasibility was checked there.
    void fwd;
    emit(0, 0);
    return { placements, capped };
  }

  /**
   * Line solving to a fixed point on `grid` (changed in place). When
   * `seedRow`/`seedCol` name one line each, only those start dirty: a trial
   * that changed one cell re-solves just its row and column first and lets
   * the changes cascade from there, which makes probing trials cheap.
   */
  propagate(grid: Int8Array, seedRow = -1, seedCol = -1): 'solved' | 'stuck' | 'contradiction' {
    const W = this.w;
    const H = this.h;
    const rowDirty = new Uint8Array(H);
    const colDirty = new Uint8Array(W);
    if (seedRow < 0) {
      rowDirty.fill(1);
      colDirty.fill(1);
    } else {
      rowDirty[seedRow] = 1;
      colDirty[seedCol] = 1;
    }
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        for (let x = 0; x < W; x++) this.rowBuf[x] = grid[y * W + x];
        if (!this.solveLine(this.rowBuf, this.rows[y]!, this.rowOut)) {
          return 'contradiction';
        }
        if (this.aborted) return 'stuck';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + x];
        if (!this.solveLine(this.colBuf, this.cols[x]!, this.colOut)) {
          return 'contradiction';
        }
        if (this.aborted) return 'stuck';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  /** Whether a fully known grid satisfies every clue. */
  verify(grid: Int8Array): boolean {
    const W = this.w;
    const H = this.h;
    const same = (a: number[], b: Clue): boolean =>
      a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      const run: number[] = [];
      let n = 0;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === FILLED) n++;
        else if (n > 0) {
          run.push(n);
          n = 0;
        }
      }
      if (n > 0) run.push(n);
      if (!same(run, this.rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      const run: number[] = [];
      let n = 0;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === FILLED) n++;
        else if (n > 0) {
          run.push(n);
          n = 0;
        }
      }
      if (n > 0) run.push(n);
      if (!same(run, this.cols[x]!)) return false;
    }
    return true;
  }

  /** Count the unknown cells of a grid. */
  unknownCount(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  /**
   * Probing: for one unknown cell, try it filled and empty on copies; a
   * value that contradicts is ruled out, cells both trials agree on are
   * kept. Runs over the unknown cells of the most constrained lines first
   * and stops when its work allowance runs out or `maxCells` cells have
   * been tried. Returns the propagated grid status afterwards.
   */
  probe(grid: Int8Array, trialBudget: number, maxCells = Infinity): 'solved' | 'stuck' | 'contradiction' {
    const W = this.w;
    const H = this.h;
    const startWork = this.work;
    // Order the unknown cells: lines with the fewest unknowns first.
    const cells: number[] = [];
    const seen = new Uint8Array(grid.length);
    const lineOrder: { isRow: boolean; idx: number; n: number }[] = [];
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) lineOrder.push({ isRow: true, idx: y, n });
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) lineOrder.push({ isRow: false, idx: x, n });
    }
    lineOrder.sort((a, b) => a.n - b.n || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
    for (const ln of lineOrder) {
      if (ln.isRow) {
        for (let x = 0; x < W; x++) {
          const c = ln.idx * W + x;
          if (grid[c] === UNKNOWN && !seen[c]) {
            seen[c] = 1;
            cells.push(c);
          }
        }
      } else {
        for (let y = 0; y < H; y++) {
          const c = y * W + ln.idx;
          if (grid[c] === UNKNOWN && !seen[c]) {
            seen[c] = 1;
            cells.push(c);
          }
        }
      }
    }
    let tried = 0;
    for (const cell of cells) {
      if (tried >= maxCells) break;
      if (grid[cell] !== UNKNOWN) continue;
      tried++;
      if (this.work - startWork > trialBudget) break;
      if (this.aborted) break;
      const row = (cell / W) | 0;
      const col = cell % W;
      const trialA = grid.slice();
      trialA[cell] = FILLED;
      const sa = this.propagate(trialA, row, col);
      if (this.aborted) break;
      if (sa === 'solved') {
        grid.set(trialA);
        return 'solved';
      }
      const trialB = grid.slice();
      trialB[cell] = EMPTY;
      const sb = this.propagate(trialB, row, col);
      if (this.aborted) break;
      if (sb === 'solved' && sa === 'contradiction') {
        grid.set(trialB);
        return 'solved';
      }
      if (sa === 'contradiction' && sb === 'contradiction') return 'contradiction';
      if (sa === 'contradiction') {
        grid.set(trialB);
      } else if (sb === 'contradiction') {
        grid.set(trialA);
      } else {
        // Keep the cells both trials agree on.
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && trialA[i] !== UNKNOWN && trialA[i] === trialB[i]) {
            grid[i] = trialA[i];
            changed = true;
          }
        }
        if (changed) {
          const s = this.propagate(grid);
          if (s !== 'stuck') return s;
          if (this.aborted) break;
        }
      }
    }
    const s = this.propagate(grid);
    return s;
  }

  /**
   * Settle a grid: line solving, then probing passes until a pass moves
   * nothing. Probing at every search node is what cracks the hard puzzles:
   * each trial is a seeded propagation, so a trial that proves nothing
   * costs only its own row and column.
   */
  settle(
    grid: Int8Array,
    probeAllowance: number,
    maxCells = Infinity,
  ): 'solved' | 'stuck' | 'contradiction' {
    let s = this.propagate(grid);
    if (s !== 'stuck') return s;
    const startWork = this.work;
    for (let round = 0; round < 4; round++) {
      const before = this.unknownCount(grid);
      s = this.probe(grid, probeAllowance, maxCells);
      if (s !== 'stuck') return s;
      if (this.aborted || this.work - startWork > probeAllowance) break;
      if (this.unknownCount(grid) === before) break;
    }
    return 'stuck';
  }

  /**
   * Pick the branching move. When some row or column has few consistent
   * placements (at most LINE_BRANCH_MAX), branch on the whole line: trying
   * each of its placements at once. Otherwise branch on a single cell of
   * the most constrained line, filled first then empty. A placement list
   * cut short by a cap would silently drop branches, so line branching is
   * only used when the count is known exactly and small.
   */
  pickBranch(grid: Int8Array): Branch | null {
    const W = this.w;
    const H = this.h;
    const LINE_BRANCH_MAX = 64;
    let best: { isRow: boolean; idx: number; count: number } | null = null;
    let tight: { isRow: boolean; idx: number; unk: number; first: number } | null = null;
    for (let y = 0; y < H; y++) {
      let unk = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        this.rowBuf[x] = grid[y * W + x];
        if (this.rowBuf[x] === UNKNOWN) {
          unk++;
          if (first < 0) first = y * W + x;
        }
      }
      if (unk === 0) continue;
      if (!tight || unk < tight.unk) tight = { isRow: true, idx: y, unk, first };
      const c = this.countPlacements(this.rowBuf, this.rows[y]!, LINE_BRANCH_MAX + 1);
      if (c < 2 || c > LINE_BRANCH_MAX) continue;
      if (!best || c < best.count) best = { isRow: true, idx: y, count: c };
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        this.colBuf[y] = grid[y * W + x];
        if (this.colBuf[y] === UNKNOWN) {
          unk++;
          if (first < 0) first = y * W + x;
        }
      }
      if (unk === 0) continue;
      if (!tight || unk < tight.unk) tight = { isRow: false, idx: x, unk, first };
      const c = this.countPlacements(this.colBuf, this.cols[x]!, LINE_BRANCH_MAX + 1);
      if (c < 2 || c > LINE_BRANCH_MAX) continue;
      if (!best || c < best.count) best = { isRow: false, idx: x, count: c };
    }
    if (best) {
      // Rebuild this line's DP tables, then enumerate its placements.
      if (best.isRow) {
        for (let x = 0; x < W; x++) this.rowBuf[x] = grid[best.idx * W + x];
        if (!this.solveLine(this.rowBuf, this.rows[best.idx]!, this.rowOut)) return null;
        const { placements, capped } = this.enumeratePlacements(
          this.rowBuf,
          this.rows[best.idx]!,
          LINE_BRANCH_MAX + 1,
        );
        if (capped) return null;
        return { kind: 'line', isRow: true, idx: best.idx, placements };
      }
      for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + best.idx];
      if (!this.solveLine(this.colBuf, this.cols[best.idx]!, this.colOut)) return null;
      const { placements, capped } = this.enumeratePlacements(
        this.colBuf,
        this.cols[best.idx]!,
        LINE_BRANCH_MAX + 1,
      );
      if (capped) return null;
      return { kind: 'line', isRow: false, idx: best.idx, placements };
    }
    if (!tight) return null;
    return { kind: 'cell', cell: tight.first };
  }

  /** Apply one line placement to a grid copy: blocks filled, the rest empty. */
  applyPlacement(grid: Int8Array, isRow: boolean, idx: number, placement: number[][]): void {
    const W = this.w;
    if (isRow) {
      for (let x = 0; x < W; x++) grid[idx * W + x] = EMPTY;
      for (const [s, len] of placement) {
        for (let x = s; x < s + len; x++) grid[idx * W + x] = FILLED;
      }
    } else {
      const H = this.h;
      for (let y = 0; y < H; y++) grid[y * W + idx] = EMPTY;
      for (const [s, len] of placement) {
        for (let y = s; y < s + len; y++) grid[y * W + idx] = FILLED;
      }
    }
  }

  /**
   * Depth-first search, with an explicit stack so deep trees cannot
   * overflow the call stack. Returns a solved grid, or null when the
   * search tree is exhausted or the work budget runs out.
   */
  search(root: Int8Array): Int8Array | null {
    interface Frame {
      grid: Int8Array;
      branch: Branch;
      next: number;
    }
    const first = this.pickBranch(root);
    if (!first) return null;
    const stack: Frame[] = [{ grid: root, branch: first, next: 0 }];
    while (stack.length > 0) {
      const frame = stack[stack.length - 1]!;
      const moves =
        frame.branch.kind === 'line' ? frame.branch.placements.length : 2;
      if (frame.next >= moves || this.aborted) {
        stack.pop();
        continue;
      }
      const move = frame.next++;
      this.searchNodes++;
      const child = frame.grid.slice();
      if (frame.branch.kind === 'line') {
        this.applyPlacement(child, frame.branch.isRow, frame.branch.idx, frame.branch.placements[move]!);
      } else {
        child[frame.branch.cell] = move === 0 ? FILLED : EMPTY;
      }
      // Settle the child with probing, the same way as the root: probing
      // at every node is what keeps the search tree small.
      const status = this.settle(child, this.nodeProbeAllowance, this.nodeProbeMaxCells);
      if (this.aborted) return null;
      if (status === 'solved') return child;
      if (status === 'contradiction') continue;
      const next = this.pickBranch(child);
      if (!next) continue;
      stack.push({ grid: child, branch: next, next: 0 });
    }
    return null;
  }

  /** Solve one puzzle; returns the grid (unknown cells left as UNKNOWN). */
  solve(): Int8Array {
    const grid = this.grid;
    // Settle the root: line solving, then probing passes. The root gets
    // most of the puzzle budget; whatever it does not use stays for search.
    const rootAllowance = Math.floor(this.budget * 0.85);
    const probeStart = this.work;
    const settled = this.settle(grid, rootAllowance);
    this.probeWork = this.work - probeStart;
    if (settled !== 'stuck') return grid;
    if (this.aborted) return grid;
    const searchStart = this.work;
    const solved = this.search(grid);
    this.searchWork = this.work - searchStart;
    if (solved) return solved;
    return grid;
  }
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// One work budget for the whole set, counted in line solves and shared
// across puzzles in order: the small and medium puzzles solve on a little,
// and the large ones get what is left rather than eating the 60 s wall.
// A puzzle's own slice scales with its area, so a harder draw of a small
// tier still gets room. Deterministic: it depends only on counted work.
let remainingWork = 600000;
for (const id of readdirSync(INPUT).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const slice = Math.min(25000 + 30 * puzzle.width * puzzle.height, remainingWork);
  const solver = new Solver(puzzle, Math.max(slice, 0));
  const grid = solver.solve();
  remainingWork -= solver.work;
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, grid));
}
