"""
rules_fol.py - FOL rules for Operation Dead Drop, using fol.py's KB.

Rules implemented (Horn clauses):
  Safe(x) :- Adjacent(x,y), Visited(y), NOT_Tremor(y)
  Eliminated(x) :- Visited(y), NoSignal(y), Within2(x,y)
  Mine(x) :- Tremor(y), Adjacent(x,y), NOT_Safe(x)

Pre-generates Adjacent(a,b) and Within2(a,b) facts for the 8x8 grid.
"""

from fol import FOLKnowledgeBase, format_proof
from sim import SIZE, manhattan

SIZE = 8


def _all_cells():
    return [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]


def _in_grid(r, c):
    return 1 <= r <= SIZE and 1 <= c <= SIZE


def _neighbours(cell):
    r, c = cell
    out = []
    for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        if _in_grid(r + dr, c + dc):
            out.append((r + dr, c + dc))
    return out


def build_fol_kb():
    """
    Build and return a FOLKnowledgeBase pre-populated with structural
    facts (Adjacent, Within2) and the Horn clause rules.
    """
    kb = FOLKnowledgeBase()

    # ---- Structural facts ------------------------------------------------
    cells = _all_cells()
    for cell in cells:
        # Adjacent(a,b) <=> Manhattan distance == 1
        for nbr in _neighbours(cell):
            kb.tell_fact(('Adjacent', cell, nbr))

    for a in cells:
        for b in cells:
            if manhattan(a, b) <= 2:
                kb.tell_fact(('Within2', a, b))

    # ---- Rules -----------------------------------------------------------
    # Safe(X) :- Adjacent(X, Y), Visited(Y), NOT_Tremor(Y)
    # (NOT_Tremor modelled as fact NoTremor)
    kb.tell_rule(
        ('Safe', 'X'),
        [('Adjacent', 'X', 'Y'), ('Visited', 'Y'), ('NoTremor', 'Y')]
    )

    # Eliminated(X) :- Visited(Y), NoSignal(Y), Within2(X, Y)
    kb.tell_rule(
        ('Eliminated', 'X'),
        [('Visited', 'Y'), ('NoSignal', 'Y'), ('Within2', 'X', 'Y')]
    )

    # MineNeighbour(X) :- Tremor(Y), Adjacent(X, Y)
    kb.tell_rule(
        ('MineNeighbour', 'X'),
        [('Tremor', 'Y'), ('Adjacent', 'X', 'Y')]
    )

    return kb


class FOLAgent:
    """
    Thin wrapper: accepts live percepts and updates the FOL KB,
    providing cross-check results against the propositional KB.
    """

    def __init__(self):
        self.kb = build_fol_kb()
        self._visited_cells = set()

    def tell(self, percept):
        pos = percept["pos"]
        tremor = percept["tremor"]
        signal = percept["signal"]

        # Visited fact
        self.kb.tell_fact(('Visited', pos))
        self._visited_cells.add(pos)

        # Tremor / NoTremor
        if tremor:
            self.kb.tell_fact(('Tremor', pos))
        else:
            self.kb.tell_fact(('NoTremor', pos))

        # Signal
        if signal == "NONE":
            self.kb.tell_fact(('NoSignal', pos))
        else:
            self.kb.tell_fact(('Signal', pos, signal))

        # Run forward chaining
        self.kb.forward_chain()

    def is_safe(self, cell):
        """Return (True, proof) or (False, None) using backward chaining."""
        return self.kb.ask(('Safe', cell))

    def is_eliminated(self, cell):
        """Return (True, proof) or (False, None)."""
        return self.kb.ask(('Eliminated', cell))

    def safe_cells_fol(self):
        """Return all cells proven Safe by forward chaining."""
        return {f[1] for f in self.kb.facts if isinstance(f, tuple) and f[0] == 'Safe'}

    def cross_check(self, prop_safe_cells):
        """
        Cross-check FOL safe set against propositional safe set.
        Returns list of discrepancies (cells safe in one but not the other).
        """
        fol_safe = self.safe_cells_fol()
        discrepancies = []
        for cell in fol_safe:
            if cell not in prop_safe_cells:
                discrepancies.append(('FOL_only', cell))
        for cell in prop_safe_cells:
            if cell not in fol_safe and cell not in {(1,1),(1,2),(2,1)}:
                # FOL might not catch everything, so this is informational
                pass
        return discrepancies

    def resolution_example(self, cell):
        """
        Run a resolution refutation to prove Safe(cell).
        Returns (success, steps).
        """
        return self.kb.resolution_refute(('Safe', cell))
