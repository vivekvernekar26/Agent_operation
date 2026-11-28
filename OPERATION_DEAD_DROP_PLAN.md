# Operation Dead Drop: Implementation Plan (Team of 4)

Written 28 Nov 2026, 10:08. Code freeze and zip due **12:40**.

---

## 1. The problem

Build an agent that explores an 8×8 minefield it cannot see, finds one classified file, and carries it back to the Mission Point (MP) at (1,1).

After every action the agent senses only two things from its own cell:

| Percept | Meaning |
|---|---|
| `tremor = true` | A mine is in at least one of the 4 neighbouring cells |
| `signal = STRONG` | File is exactly 1 cell away (Manhattan) |
| `signal = WEAK` | File is exactly 2 cells away |
| `signal = NONE` | File is 3+ cells away, or already carried |

Also given: a noisy pre-mission intel pack that is often wrong.

**Facts**
- 3 to 5 mines and 1 file, never on the same cell. MP, (1,2) and (2,1) are always clear.
- 100 actions in total. A refused move (off the grid) still costs one.
- Stepping on a mine ends the mission. The file is picked up by stepping on its cell, then carried to MP and `("EXTRACT",)` is sent.
- Three hidden scoring maps. At least one has no provably safe move, so the agent must take a calculated risk.

**Rules (README)**
- Knowledge base and inference must be your own code. No z3, pysat, sympy.logic or pyDatalog.
- scikit-learn is allowed for ML.
- No LLM or AI service called inside the agent.
- No hard-coding of map A or B.
- 30 seconds per map. Train models beforehand and ship them in the zip.

**Golden rule:** move on what you can prove, and be able to show the proof.

### Scoring (100, bonus capped)

| Points | Block | Owner |
|---|---|---|
| 40 | Mission performance: file extracted 25, alive 8, efficiency 7 x actions_left / 100 | Phases 1 and 4 |
| 25 | KB and inference: propositional 10, first-order 10, proof trace 5 | Phases 1 and 2 |
| 20 | Intel and ML: classifier + ROC/AUC 8, cost-based threshold 6, clustering or regression 6 | Phases 3 and 4 |
| 15 | Engineering and viva: clean checkout 5, README 4, demo and viva 6 | Phase 4 + everyone |
| +10 | Bonus: belief map, MLP comparison | Only if time remains |

---

## 2. What the drive data tells us

- **Practice maps contain their own truth.** `map_A.json` and `map_B.json` list mines and file. Use them only in test scripts, never inside the agent.
  - Map A: file at (1,8).
  - Map B: file at (8,1).
- **Intel traps.** On both maps, several CLEAR reports sit exactly on mines (Map A: CLEAR for (7,3), (8,4), (7,8) are all wrong). Never step on a cell just because intel says CLEAR. Use intel to order risk, not to grant permission.
- **Pings point at the file.** Map A: about 28 of 42 SIGINT pings pile up at columns 7 to 8.5, rows 0.5 to 3. The file is at (1,8). The rest are decoys.
- **Regression checks out.** Listening post L5 at (3,7) reads -43.1 dBm with low foliage, which the calibration data maps to about 2.2 cells. (1,8) is sqrt(5) = 2.24 away. The calibration distances look Euclidean (for example 2.23 is about sqrt(5)); verify when you fit.
- **Map B is the hard route.** The file is at (8,1) and the straight path up column 1 passes next to a mine at (5,2). It needs several tremor readings combined, which is why it is the trace map.
- **Benchmarks.** Map A should take about 15 to 20 actions with zero risky moves. Map B should end alive with the file.

---

## 3. Architecture and contracts

Agree these on the first call so nobody blocks anyone. Each owner pushes a stub (uniform values) within 15 minutes, then replaces it.

```
agent.py          run(sim): the loop                          (P1)
kb.py             propositional KB, TELL/ASK                  (P1)
planner.py        BFS, target choice, risk rule               (P1)
fol.py            unify, forward/backward chain, resolution   (P2)
rules_fol.py      Horn clauses                                (P2)
trace.py          writes trace.log                            (P2)
intel.py          classifier + intel priors                   (P3)
train_models.py   offline training -> models/*.joblib         (P3)
signals.py        clustering + regression -> file prior       (P4)
eval_all.py       test harness                                (P4)
README.md  ml_report.md  trace.log  models/
```

```python
# kb.py (P1)
class KB:
    tell(percept)
    safe_cells()      -> set          # proven safe
    mine_cells()      -> set          # proven mines
    file_candidates() -> set          # cells that can still hold the file
    mine_prob()       -> {cell: p}    # via model counting
    explain(cell)     -> [str]        # proof lines for the trace

# intel.py (P3)    intel_priors(sim) -> (mine_p, file_p)    # dicts over cells
# signals.py (P4)  file_prior(sim)   -> {cell: p}           # sums to 1
```

---

## 4. The four phases (one per member)

### Phase 1: Logic core and agent brain (Member 1, heaviest)

**10:10 to 11:15: `kb.py`**
- Symbols `Mine_r_c` and `File_r_c`.
- Initial facts: MP, (1,2), (2,1) safe; 3 to 5 mines total; exactly one file; no cell holds both.
- Percept rules: `Tremor_c <=> OR(Mine in neighbours)`. Signal rules are distance constraints on the file cell.
- Inference is your own model checking over the **frontier only** (unvisited cells next to visited ones). Enumerate every mine assignment that fits all tremor readings and the 3 to 5 count.
  - Proven safe: a mine in zero models.
  - Proven mine: a mine in all models.
  - `mine_prob`: weight each model by C(U, k - m), where U is the number of cells outside the frontier.
- Visiting a cell proves it is not a mine. If no FOUND_FILE came back, it also proves the cell is not the file.

**11:15 to 12:15: `planner.py` and `agent.py`**
- BFS over visited and proven-safe cells.
- Pick the safe unvisited target that rules out the most file-candidate prior mass per step.
- After pickup, walk home along visited cells and EXTRACT.
- Risk fallback (section 5).

**Done when:** Map A is solved with zero risky moves in about 15 to 20 actions, and Map B ends alive with the file.

---

### Phase 2: First-order logic and proof trace (Member 2)

**10:10 to 11:15: `fol.py`** (independent of the agent, start immediately)
- Terms and variables; `unify` with substitution; forward chaining to a fixpoint; backward chaining that returns a proof tree; one resolution refutation.
- Unit-test with the PDF's rules:
  - `Safe(x) <= Adjacent(x,y) AND Visited(y) AND NOT Tremor(y)`
  - `Eliminated(x) <= Visited(y) AND NoSignal(y) AND Within2(x,y)`

**11:15 to 12:15**
- `rules_fol.py`: Safe, Mine and Eliminated rules. Generate the Adjacent and Within2 facts for the 8×8 grid.
- Hook to live percepts and cross-check against Phase 1: safe sets must match on Map B.
- `trace.py` writes `trace.log` per step: percept, what was TOLD, what was ASKED, the proof, the action.
- One non-trivial resolution proof, for example pinning the file's cell from a STRONG plus a WEAK reading.
- README environment section (PEAS): partially observable, deterministic, static, discrete.

**Done when:** `Safe(3,4)?` and `Retrievable?` return proofs, and the Map B trace justifies every move.

---

### Phase 3: Intel classifier and trust (Member 3)

**10:10 to 11:20: `train_models.py`**
- Train on `intel_history.csv` (600 rows, label `accurate`). Features: claim, source (one-hot), age_hrs, corroborations, signal.
- Start with logistic regression, then try gradient boosting. Use cross-validation. Produce the confusion matrix, ROC curve and AUC.

**11:20 to 12:15: `intel.py`**
- **Cost-based threshold.** Acting on a wrong CLEAR or MINE report costs -50. Ignoring a right one costs about -1 in detours. Trust only when p is above 50/51, which is nearly never. For FILE reports a wrong one costs only a few wasted steps, so use a much lower threshold. Use separate thresholds per claim type and plot cost versus threshold.
- Save with joblib and ship it (30 s limit). If the file is missing, fall back to a quick logistic fit.
- `intel_priors(sim)` scores the 14 live reports from `sim.map_path("intel_live.csv")`, combines duplicates on the same cell, and returns mine and file priors. Priors only, never proofs.
- Evaluate on the 14 live reports using `intel_truth` from the practice JSON (tests only).

---

### Phase 4: Signals, integration and QA (Member 4)

**10:10 to 11:30: `signals.py`**
- **Clustering.** DBSCAN or KMeans on `sigint_pings.csv` (x is column, y is row). Take the densest cluster and spread a Gaussian over the grid.
- **Regression.** Fit `strength = a + b*log10(d) + c*foliage` on the 200 rows of `ping_calibration.csv`. Report R-squared and RMSE. Invert it for each of the 5 listening posts to estimate distance, then compute a likelihood ring over the cells.
- **Fuse.** `file_prior = normalize(cluster x regression x intel_file_prior)` with a small floor so ML never zeroes a cell. Only the knowledge base may eliminate a cell.

**11:30 to 12:40: `eval_all.py` and packaging**
- Run the agent on both practice maps plus about 200 random generated maps. Log survival, extraction and average actions.
- One-page `ml_report.md`: Phase 3 metrics plus clustering and regression results.
- Finish the README: roles and how to run.
- Clean-checkout test in a fresh folder or venv, then build the zip.
- Own the 3-minute demo script and viva prep.

---

## 5. Agent loop and risk rule

```
tell(start percept)
loop:
  if has_file: BFS home over visited cells; EXTRACT at MP
  if one candidate remains and it is proven safe: go to it
  target = reachable safe unvisited cell maximising
           (file-prior mass resolved by visiting it) / path length
  if no useful safe target: risk step
  log to trace; tell(new percept)
```

**Risk step:** pick the frontier cell with the lowest P(mine), break ties by file prior, and log the reasoning in the trace (worth 5 points).

Staying put keeps about 8 points (alive). A single risky step with survival chance q is worth about q x 35, so it pays off when q is above roughly 0.25. Chains of risky steps compound, so re-check after each one.

---

## 6. Timeline

| Time | Milestone |
|---|---|
| 10:05 to 10:25 | Everyone: sync, copy the kit, run `python run_practice.py map_A`, agree on contracts, push stubs |
| 11:15 | Checkpoint: agent solves Map A end to end (stub priors are fine) |
| 11:45 | Checkpoint: `trace.log` generated on Map B |
| 12:15 | Merge: plug intel, signals and FOL cross-check into the agent |
| 12:30 | Clean-checkout test |
| **12:40** | **Zip submitted (hard deadline)** |
| 12:40 to 1:05 | Hidden-map runs |
| 1:05 to 1:30 | 3-minute demos and viva |

---

## 7. Pitfalls checklist

- [ ] After pickup the signal always reads NONE. Do not TELL it, or it eliminates every cell.
- [ ] A refused move still costs an action. The planner stays in-grid.
- [ ] Never read `sim._mines` or `sim._file`. No hard-coded coordinates (both practice maps have a mine at (8,4); do not be tempted).
- [ ] Never step on a cell because intel says CLEAR.
- [ ] No z3, pysat, sympy.logic or pyDatalog. No LLM calls in the agent.
- [ ] Train models offline and ship them. Runtime limit is 30 s per map.
- [ ] Wrap intel loading and the decision step in try/except. On any error, fall back to safe behaviour and, if carrying the file, head home along visited cells.
- [ ] Keep `run(sim)` exactly as specified.

---

## 8. Submission checklist (zip by 12:40)

- [ ] `agent.py` with `run(sim)`, plus `kb.py`, `planner.py`, `fol.py`, `rules_fol.py`, `trace.py`, `intel.py`, `signals.py`
- [ ] `models/` with saved classifier
- [ ] `trace.log` from a Map B run (percept, TELL, ASK, proof, action)
- [ ] `ml_report.md`: confusion matrix, ROC curve, AUC, chosen threshold, clustering or regression result
- [ ] `README.md`: PEAS and environment description, team roles, how to run
- [ ] Verified from a clean checkout
