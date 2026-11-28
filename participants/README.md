# Operation Dead Drop — Project README

## PEAS Description (Environment)

| Element | Description |
|---|---|
| **Performance measure** | File extracted (+25), agent alive (+8), efficiency bonus × (actions_left/100 × 7) |
| **Environment** | 8×8 grid, 3–5 hidden mines, 1 hidden classified file, Mission Point at (1,1) |
| **Actuators** | MOVE N/E/S/W, EXTRACT |
| **Sensors** | `tremor` (mine in an adjacent cell), `signal` STRONG/WEAK/NONE (file distance) |

**Environment properties:** Partially observable · Deterministic · Static · Discrete · Single-agent

---

## Team Roles

| Member | Phase | Files |
|---|---|---|
| P1 | Logic core + agent brain | `kb.py`, `planner.py`, `agent.py` |
| P2 | First-order logic + proof trace | `fol.py`, `rules_fol.py`, `trace.py` |
| P3 | Intel classifier + trust threshold | `intel.py`, `train_models.py` |
| P4 | Signals, integration, QA | `signals.py`, `eval_all.py`, `ml_report.md` |

---

## File Index

| File | Purpose |
|---|---|
| `agent.py` | Main `run(sim)` loop — coordinates all modules |
| `kb.py` | Propositional KB: `tell`, `safe_cells`, `mine_cells`, `file_candidates`, `mine_prob`, `explain` |
| `planner.py` | BFS path-finding, target selection, risk fallback |
| `fol.py` | FOL engine: unification, forward/backward chain, resolution refutation |
| `rules_fol.py` | Horn clauses, 8×8 structural facts, live percept hook, cross-check |
| `trace.py` | Writes `trace.log` per step (percept → TOLD → ASKED → PROOF → ACTION) |
| `intel.py` | Loads trained classifier, scores live intel, returns `mine_prior` and `file_prior` |
| `train_models.py` | Offline training on `intel_history.csv` → `models/intel_clf.joblib` |
| `signals.py` | DBSCAN clustering + log-distance regression → fused `file_prior` |
| `eval_all.py` | Test harness: practice maps + 200 random maps |
| `sim.py` | Battlefield simulator — do not edit |
| `run_practice.py` | Visualiser helper |

---

## How to Run

### Prerequisites
```bash
pip install numpy pandas scikit-learn matplotlib joblib
```

### Train models (once, offline)
```bash
python3 train_models.py
```
Saves `models/intel_clf.joblib` and `models/intel_threshold.joblib`.

### Run on practice maps
```bash
python3 run_practice.py map_A
python3 run_practice.py map_B --trace
```

### Run the full evaluation harness
```bash
python3 eval_all.py
```

### Manual agent test
```python
from sim import Sim
import agent
sim = Sim.practice('map_A')
agent.run(sim)
print(sim.summary())
```

---

## Knowledge Base Design

### Propositional KB (`kb.py`)

**Symbols:** `Mine_r_c` and `File_r_c` for each cell (r, c).

**Initial facts:**
- MP `(1,1)`, `(1,2)`, `(2,1)` are always safe (problem rules)
- 3–5 mines total, exactly 1 file, no cell holds both

**Percept rules:**
- `Tremor(v) ⟺ ∃n ∈ Neighbours(v): Mine(n)`
- `Signal=STRONG(v) ⟺ Manhattan(v, file) = 1`
- `Signal=WEAK(v) ⟺ Manhattan(v, file) = 2`
- `Signal=NONE(v) ⟺ Manhattan(v, file) ≥ 3` (or file carried)

**Inference:** Model enumeration over the **frontier only** (unvisited cells adjacent to visited ones).  
Each model assigns mines to frontier cells. Models are **weighted** by `C(U, k−m)` where:
- `U` = unvisited non-frontier cells  
- `k` = total mines (3–5), `m` = mines in model + proven mines

**Proven safe:** mine probability = 0 across all consistent models.  
**Proven mine:** mine probability = 1 across all consistent models.

### First-Order Logic KB (`fol.py`, `rules_fol.py`)

Horn clauses:
```prolog
Safe(X) :- Adjacent(X, Y), Visited(Y), NoTremor(Y)
Eliminated(X) :- Visited(Y), NoSignal(Y), Within2(X, Y)
MineNeighbour(X) :- Tremor(Y), Adjacent(X, Y)
```

Pre-generated structural facts: `Adjacent(a,b)` (Manhattan = 1), `Within2(a,b)` (Manhattan ≤ 2) for all 8×8 pairs.

Forward chaining runs incrementally (semi-naive) each step. Backward chaining with cycle detection (depth ≤ 15) answers `Safe(cell)?` queries and produces proof trees.

**Cross-check:** FOL safe set vs propositional safe set verified on Map B (must match).

---

## Agent Loop

```
tell(start percept)
loop:
  if has_file → BFS home over visited cells → EXTRACT at MP
  if safe unvisited targets exist → pick target maximising file_prior/path_length
  else → RISK STEP: lowest P(mine) frontier cell, tie-break by file_prior
  log to trace.log; execute action; tell(new percept)
```

**Risk rule:** A risky step with survival probability `q` yields expected value `q × 35` vs. staying put at ~8 points. It is taken when `q > 0.25` and logged in the trace.

---

## Intel & ML Pipeline

1. **Classifier** (`train_models.py`): Logistic Regression on `intel_history.csv`.  
   Features: claim type, source (one-hot), age_hrs, corroborations, signal strength.

2. **Cost-based thresholds** (`intel.py`):  
   Wrong MINE/CLEAR action costs −50; ignoring correct costs ~−1.  
   Threshold MINE/CLEAR ≈ 0.95, FILE ≈ 0.84.

3. **Signals** (`signals.py`):  
   - DBSCAN clustering of SIGINT pings → Gaussian blob over grid  
   - Log-distance regression: `strength = a + b·log₁₀(d) + c·foliage`  
   - Fused prior: `normalize(cluster × regression × intel_file_prior)`

---

## Pitfall Notes

- Signal always reads NONE after pickup → KB is not told signal when `has_file=True`
- Refused moves still cost 1 action → planner stays in-grid
- Intel CLEAR reports are never used as proof of safety, only as soft priors
- No `sim._mines` or `sim._file` access; no hard-coded coordinates
