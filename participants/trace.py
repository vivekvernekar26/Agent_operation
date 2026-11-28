"""
trace.py - Writes trace.log for Operation Dead Drop.

Format per step:
  [Step N] pos=(...) actions_left=...
    PERCEPT: tremor=... signal=...
    TOLD:    <what KB was told>
    ASKED:   <queries and results>
    PROOF:   <proof lines>
    ACTION:  <chosen action>
    FOL:     <fol safe cells / cross-check>
"""

import os


class Tracer:
    def __init__(self, log_path=None):
        if log_path is None:
            # Default to same directory as this file
            here = os.path.dirname(os.path.abspath(__file__))
            log_path = os.path.join(here, "trace.log")
        self.log_path = log_path
        self._step = 0
        self._lines = []
        # Clear file
        with open(self.log_path, "w") as f:
            f.write("# Operation Dead Drop - Trace Log\n\n")

    def log_step(self, percept, told_summary, asked_results, proof_lines, action,
                 fol_safe=None, fol_cross=None, risk_reason=None):
        """
        Log a single agent step.

        Parameters
        ----------
        percept        : dict from sim.step()
        told_summary   : str - brief description of what was TOLD to the KB
        asked_results  : list of (query_str, result_str) pairs
        proof_lines    : list of str - proof lines for key cells
        action         : tuple - the action taken
        fol_safe       : set of cells proven safe by FOL (optional)
        fol_cross      : list of discrepancies from FOL cross-check (optional)
        risk_reason    : str - reasoning if this was a risky step (optional)
        """
        self._step += 1
        lines = []
        lines.append(f"[Step {self._step}] pos={percept['pos']}  actions_left={percept['actions_left']}")
        lines.append(f"  PERCEPT: tremor={percept['tremor']}  signal={percept['signal']}"
                     f"  has_file={percept['has_file']}  last={percept.get('last_result','')}")
        lines.append(f"  TOLD:    {told_summary}")

        if asked_results:
            for q, r in asked_results:
                lines.append(f"  ASKED:   {q} => {r}")

        if proof_lines:
            lines.append("  PROOF:")
            for pl in proof_lines:
                lines.append(f"    {pl}")

        if fol_safe is not None:
            lines.append(f"  FOL_SAFE: {sorted(fol_safe)}")
        if fol_cross:
            lines.append(f"  FOL_CROSS_CHECK: {fol_cross}")

        if risk_reason:
            lines.append(f"  RISK:    {risk_reason}")

        lines.append(f"  ACTION:  {action}")
        lines.append("")

        block = "\n".join(lines)
        self._lines.append(block)
        with open(self.log_path, "a") as f:
            f.write(block + "\n")

    def log_resolution_proof(self, cell, success, steps):
        """Log a resolution refutation for a cell."""
        lines = [f"[RESOLUTION PROOF for Safe({cell})]  success={success}"]
        for s in steps:
            lines.append(f"  {s}")
        lines.append("")
        block = "\n".join(lines)
        self._lines.append(block)
        with open(self.log_path, "a") as f:
            f.write(block + "\n")

    def log_mission_end(self, summary):
        """Log the final mission summary."""
        lines = ["[MISSION END]"]
        for k, v in summary.items():
            lines.append(f"  {k}: {v}")
        lines.append("")
        block = "\n".join(lines)
        with open(self.log_path, "a") as f:
            f.write(block + "\n")
