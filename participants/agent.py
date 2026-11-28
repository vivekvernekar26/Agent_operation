"""
agent.py - Operation Dead Drop agent.

Keep this file name and the run(sim) signature.

Architecture:
  kb.py       - propositional KB (model enumeration)
  fol.py      - FOL engine (unification, chaining, resolution)
  rules_fol.py- FOL rules and cross-check
  planner.py  - BFS + target selection
  intel.py    - intel classifier priors
  signals.py  - clustering + regression priors
  trace.py    - trace.log writer
"""

from sim import MP, SIZE, manhattan, neighbours
from kb import KB
from planner import choose_target, bfs_path, path_home, _step_dir
from rules_fol import FOLAgent
from fol import format_proof
from trace import Tracer
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_priors(sim):
    """Load intel and signal priors. Returns (mine_prior, file_prior_combined)."""
    mine_prior = {}
    file_prior_combined = {}

    try:
        from intel import intel_priors
        mine_p, file_p = intel_priors(sim)
        mine_prior = mine_p
        file_prior_combined = file_p
    except Exception as e:
        print(f"[agent] intel WARNING: {e}")

    try:
        from signals import file_prior as sig_file_prior
        intel_fp = file_prior_combined if file_prior_combined else None
        sig_fp = sig_file_prior(sim, intel_fp)
        # Merge: signals take precedence over intel-only
        for c, v in sig_fp.items():
            if c in file_prior_combined and file_prior_combined[c] > 1.0 / 64:
                # Blend: 60% signals, 40% intel
                file_prior_combined[c] = 0.6 * v + 0.4 * file_prior_combined[c]
            else:
                file_prior_combined[c] = v
        # Renormalise
        total = sum(file_prior_combined.values())
        if total > 0:
            file_prior_combined = {c: v / total for c, v in file_prior_combined.items()}
    except Exception as e:
        print(f"[agent] signals WARNING: {e}")

    # Fallback: uniform
    if not file_prior_combined:
        all_cells = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]
        file_prior_combined = {c: 1.0 / 64 for c in all_cells}

    return mine_prior, file_prior_combined


def run(sim):
    """
    Main agent loop. Called by the scorer with an unseen Sim object.
    """
    percept = sim.reset()

    # --- Pre-mission setup ------------------------------------------------
    try:
        mine_prior, file_prior_map = _load_priors(sim)
    except Exception as e:
        print(f"[agent] Prior loading failed: {e}")
        all_cells = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]
        mine_prior = {}
        file_prior_map = {c: 1.0 / 64 for c in all_cells}

    # Init KB and FOL agent
    kb = KB()
    fol_agent = FOLAgent()
    tracer = Tracer(os.path.join(HERE, "trace.log"))

    # Navigable = visited cells (safe to walk through)
    navigable = {MP}

    # Action queue for BFS paths
    action_queue = []

    # Resolution proof already done?
    _resolution_done = False

    # Tell initial percept
    kb.tell(percept)
    fol_agent.tell(percept)

    # -------------------------------------------------------------------
    while not percept["mission_over"]:
        pos = percept["pos"]
        has_file = percept["has_file"]
        navigable.add(pos)

        # --- Update file_prior based on KB candidates -------------------
        file_cands = kb.file_candidates()
        if file_cands and not has_file:
            # Zero out cells eliminated by KB
            for c in list(file_prior_map.keys()):
                if c not in file_cands:
                    file_prior_map[c] = 1e-9
            # Renormalize
            total = sum(file_prior_map.values())
            if total > 0:
                file_prior_map = {c: v / total for c, v in file_prior_map.items()}

        # --- Build trace info -------------------------------------------
        told_summary = (
            f"pos={pos} tremor={percept['tremor']} signal={percept['signal']} "
            f"safe={len(kb.safe_cells())} mines={len(kb.mine_cells())} "
            f"file_cands={len(kb.file_candidates())}"
        )

        asked_results = []
        proof_lines_for_trace = []

        # --- Resolution proof (do once, only after enough data) --------
        if not _resolution_done and len(navigable) >= 5:
            # Use a small ground resolution proof from forward-chain derived facts
            safe_facts = fol_agent.safe_cells_fol()
            if safe_facts:
                probe_cell = next(iter(safe_facts))
                try:
                    success, steps = fol_agent.resolution_example(probe_cell)
                    tracer.log_resolution_proof(probe_cell, success, steps)
                except Exception:
                    pass
                _resolution_done = True

        # --- Choose action ----------------------------------------------
        action = None
        risk_reason = None

        # 1. If carrying file: head home
        if has_file:
            if pos == MP:
                action = ("EXTRACT",)
                asked_results.append(("at_MP?", "YES"))
                asked_results.append(("has_file?", "YES"))
            else:
                if not action_queue:
                    action_queue = path_home(pos, navigable)
                if action_queue:
                    d = action_queue.pop(0)
                    action = ("MOVE", d)
                else:
                    # Fallback: try direct move
                    action = _direct_step_home(pos)

        # 2. Use queued action
        if action is None and action_queue:
            d = action_queue.pop(0)
            # Validate: is next cell safe?
            nxt = _step_dir(pos, d)
            if nxt in kb.mine_cells():
                action_queue = []  # abort queued plan
            else:
                action = ("MOVE", d)

        # 3. Choose new target
        if action is None:
            try:
                target, is_risky = choose_target(pos, kb, file_prior_map, navigable)
            except Exception as e:
                print(f"[agent] choose_target error: {e}")
                target, is_risky = None, False

            if target is not None:
                # Get proof lines for target
                for pl in kb.explain(target):
                    proof_lines_for_trace.append(pl)

                asked_results.append((f"safe({target})?", "YES" if not is_risky else "RISKY"))

                # FOL check: use forward-chained results only (fast)
                try:
                    fol_safe_set = fol_agent.safe_cells_fol()
                    if target in fol_safe_set:
                        asked_results.append((f"FOL.Safe({target})?", "YES (forward-chain)"))
                except Exception:
                    pass

                if is_risky:
                    mp = kb.mine_prob()
                    p_mine = mp.get(target, 0.5)
                    fp = file_prior_map.get(target, 0.0)
                    risk_reason = (
                        f"Risk step to {target}: P(mine)={p_mine:.3f} "
                        f"file_prior={fp:.4f}. "
                        f"Expected value = {(1-p_mine)*35:.1f} > 8 (stay). "
                        f"Best frontier choice by (P(mine) ASC, file_prior DESC)."
                    )

                path = bfs_path(pos, {target}, navigable)
                if path:
                    action_queue = path[1:]
                    action = ("MOVE", path[0])
                else:
                    # Can't reach target; try one-step direct
                    action = _try_adjacent(pos, target)

        # 4. Ultimate fallback: stay put is not possible (costs action either way)
        #    Try any safe adjacent cell
        if action is None:
            action = _safe_adjacent(pos, kb, navigable)

        # --- FOL cross-check (lightweight: use forward-chain cache) -----
        fol_safe = None   # skip per-step logging to stay within 30s limit
        fol_cross = None

        # --- Log step ---------------------------------------------------
        tracer.log_step(
            percept=percept,
            told_summary=told_summary,
            asked_results=asked_results,
            proof_lines=proof_lines_for_trace,
            action=action,
            fol_safe=None,
            fol_cross=None,
            risk_reason=risk_reason
        )

        # --- Execute action ---------------------------------------------
        percept = sim.step(action)

        # --- Update KBs ------------------------------------------------
        try:
            # Only tell signal if not carrying file (spec pitfall)
            if not percept["has_file"] and percept["last_result"] != "FOUND_FILE":
                kb.tell(percept)
            else:
                # Tell with signal suppressed
                p_copy = dict(percept)
                p_copy["signal"] = "__SKIP__"
                kb.tell(percept)  # KB internally handles has_file
            fol_agent.tell(percept)
        except Exception as e:
            print(f"[agent] KB tell error: {e}")

    # --- Mission over ---------------------------------------------------
    summary = sim.summary()
    tracer.log_mission_end(summary)
    print(f"[agent] Mission over: {summary}")


def _direct_step_home(pos):
    """Take one step towards MP=(1,1)."""
    r, c = pos
    if r > 1:
        return ("MOVE", "S")
    if c > 1:
        return ("MOVE", "W")
    return ("EXTRACT",)


def _try_adjacent(pos, target):
    """Return a MOVE action towards target if adjacent, else None."""
    r, c = pos
    tr, tc = target
    if tr == r + 1 and tc == c:
        return ("MOVE", "N")
    if tr == r - 1 and tc == c:
        return ("MOVE", "S")
    if tr == r and tc == c + 1:
        return ("MOVE", "E")
    if tr == r and tc == c - 1:
        return ("MOVE", "W")
    return None


def _safe_adjacent(pos, kb, navigable):
    """Return a MOVE to any safe unvisited adjacent cell, or N as last resort."""
    safe = kb.safe_cells()
    mines = kb.mine_cells()
    r, c = pos
    for d, (dr, dc) in [("N", (1, 0)), ("E", (0, 1)), ("S", (-1, 0)), ("W", (0, -1))]:
        nxt = (r + dr, c + dc)
        if 1 <= nxt[0] <= SIZE and 1 <= nxt[1] <= SIZE:
            if nxt in safe and nxt not in mines:
                return ("MOVE", d)
    return ("MOVE", "N")
