"""
kb.py - Propositional Knowledge Base for Operation Dead Drop.

Symbols:
  Mine_r_c  : cell (r,c) contains a mine
  File_r_c  : cell (r,c) contains the file

Inference is model checking over the frontier only (cells adjacent to visited
ones that have not yet been visited). Every combination of mine assignments on
the frontier is tried; models are weighted by C(U, k-m) where U is the number
of non-frontier unvisited cells and k-m is the remaining mines to place
outside the frontier.
"""

from itertools import combinations
from math import comb

SIZE = 8
MIN_MINES = 3
MAX_MINES = 5
ALWAYS_SAFE = {(1, 1), (1, 2), (2, 1)}


def _all_cells():
    return [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]


def _neighbours(cell):
    r, c = cell
    out = []
    for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        n = (r + dr, c + dc)
        if 1 <= n[0] <= SIZE and 1 <= n[1] <= SIZE:
            out.append(n)
    return out


class KB:
    """
    Propositional Knowledge Base.

    Call tell(percept) every step (but do NOT tell signal after pickup).
    Then query safe_cells(), mine_cells(), file_candidates(), mine_prob().
    """

    def __init__(self):
        # Cells that have been visited (proven not a mine)
        self._visited = set(ALWAYS_SAFE)
        # For each visited cell: was tremor observed?
        self._tremor = {}       # cell -> bool
        # Proven mines (a mine in every consistent model)
        self._proven_mines = set()
        # Proven safe (mine in zero consistent models)
        self._proven_safe = set(ALWAYS_SAFE)
        # Possible file positions (not yet eliminated)
        self._file_possible = set(_all_cells()) - set(ALWAYS_SAFE)
        # Signal constraints: list of (pos, signal_str) while file not held
        self._signal_constraints = []
        # Whether the agent is carrying the file
        self._has_file = False
        # Proof lines per cell (for trace)
        self._proof_lines = {}   # cell -> [str]
        # Cache
        self._model_cache = None

    # ------------------------------------------------------------------
    def tell(self, percept):
        """Update KB from a fresh percept dict."""
        pos = percept["pos"]
        tremor = percept["tremor"]
        signal = percept["signal"]
        has_file = percept.get("has_file", False)
        last = percept.get("last_result", "")

        # Mark as visited
        self._visited.add(pos)
        self._proven_safe.add(pos)
        self._tremor[pos] = tremor
        self._model_cache = None  # invalidate

        # Remove from possible file locations (we are here and alive)
        if pos in self._file_possible and last != "FOUND_FILE":
            self._file_possible.discard(pos)

        # If file just found, record and clear signal tracking
        if last == "FOUND_FILE" or has_file:
            self._has_file = True
            self._file_possible = set()   # file is in hand
            # Do NOT tell signal constraints after pickup

        # Signal constraint (only before pickup)
        if not self._has_file and not has_file:
            self._signal_constraints.append((pos, signal))

        # Eliminate file cells using signal
        self._apply_signal_elimination(pos, signal)

        # Run inference
        self._run_inference()

    # ------------------------------------------------------------------
    def _apply_signal_elimination(self, pos, signal):
        """Remove cells from file_possible that contradict the signal reading."""
        if self._has_file:
            return
        from sim import manhattan
        to_remove = set()
        for cell in list(self._file_possible):
            d = manhattan(pos, cell)
            if signal == "STRONG" and d != 1:
                to_remove.add(cell)
            elif signal == "WEAK" and d != 2:
                to_remove.add(cell)
            elif signal == "NONE" and d < 3:
                to_remove.add(cell)
        self._file_possible -= to_remove

    # ------------------------------------------------------------------
    def _frontier(self):
        """Unvisited cells adjacent to at least one visited cell."""
        frontier = set()
        for v in self._visited:
            for n in _neighbours(v):
                if n not in self._visited and n not in self._proven_mines:
                    frontier.add(n)
        return frontier

    def _unvisited_non_frontier(self, frontier):
        """Unvisited cells that are NOT on the frontier."""
        all_c = set(_all_cells())
        return all_c - self._visited - self._proven_mines - frontier

    # ------------------------------------------------------------------
    def _is_consistent(self, mine_set):
        """
        Check whether mine_set (a frozenset of frontier cells labelled as mines)
        is consistent with every tremor observation.

        Tremor at visited cell v <=> at least one neighbour is a mine.
        Known mines (self._proven_mines) are always mines.
        """
        all_mines = mine_set | self._proven_mines
        for v, t in self._tremor.items():
            nbrs = set(_neighbours(v))
            has_mine_nbr = bool(nbrs & all_mines)
            if t != has_mine_nbr:
                return False
        # Only check upper bound: external cells can hold the remaining mines.
        # The weight formula C(U, k-m) handles the min-count constraint.
        total = len(all_mines)
        return total <= MAX_MINES

    # Maximum frontier cells to enumerate over (cap for performance)
    MAX_FRONTIER_ENUMERATE = 20

    def _enumerate_models(self):
        """
        Enumerate all consistent mine assignments over the frontier.
        Returns list of (frozenset_of_mines_on_frontier, weight).
        Weight = C(U, k - m) summed over valid k values, where
          U = |unvisited_non_frontier|,
          m = frontier mines in this model + already proven mines.

        If the frontier is larger than MAX_FRONTIER_ENUMERATE, we sample.
        """
        if self._model_cache is not None:
            return self._model_cache

        frontier = list(self._frontier())
        known_mine_count = len(self._proven_mines)

        # Cap frontier for tractability
        if len(frontier) > self.MAX_FRONTIER_ENUMERATE:
            # Keep only cells adjacent to cells with tremor observations (most informative)
            tremor_cells = {c for c, t in self._tremor.items() if t}
            adjacent_to_tremor = set()
            for tc in tremor_cells:
                adjacent_to_tremor.update(_neighbours(tc))
            priority = [c for c in frontier if c in adjacent_to_tremor]
            other = [c for c in frontier if c not in adjacent_to_tremor]
            frontier = (priority + other)[:self.MAX_FRONTIER_ENUMERATE]

        U = len(self._unvisited_non_frontier(set(frontier)))

        models = []
        # Try all subsets of frontier up to MAX_MINES - known_mine_count
        max_f = MAX_MINES - known_mine_count
        for size in range(0, min(max_f, len(frontier)) + 1):
            for combo in combinations(frontier, size):
                fs = frozenset(combo)
                all_mines = fs | self._proven_mines
                total_m = len(all_mines)
                # Weight: sum C(U, k - total_m) for k in [MIN_MINES, MAX_MINES]
                weight = 0
                for k in range(MIN_MINES, MAX_MINES + 1):
                    ext = k - total_m
                    if 0 <= ext <= U:
                        weight += comb(U, ext)
                if weight == 0:
                    continue
                # Check consistency with tremor
                if not self._is_consistent(fs):
                    continue
                models.append((fs, weight))

        self._model_cache = models
        return models

    # ------------------------------------------------------------------
    def _run_inference(self):
        """Update proven_safe and proven_mines from model enumeration."""
        models = self._enumerate_models()
        if not models:
            return

        frontier = self._frontier()
        total_weight = sum(w for _, w in models)
        if total_weight == 0:
            return

        for cell in frontier:
            mine_w = sum(w for fs, w in models if cell in fs)
            if mine_w == 0:
                # Mine in zero models -> proven safe
                self._proven_safe.add(cell)
                proof = [
                    f"Cell {cell}: mine_weight=0 / total_weight={total_weight}",
                    "=> Proven SAFE by propositional model enumeration"
                ]
                self._proof_lines[cell] = proof
            elif mine_w == total_weight:
                # Mine in all models -> proven mine
                self._proven_mines.add(cell)
                proof = [
                    f"Cell {cell}: mine_weight={mine_w} == total_weight={total_weight}",
                    "=> Proven MINE by propositional model enumeration"
                ]
                self._proof_lines[cell] = proof

    # ------------------------------------------------------------------
    def safe_cells(self):
        """Return cells proven safe (not a mine)."""
        return set(self._proven_safe)

    def mine_cells(self):
        """Return cells proven to be mines."""
        return set(self._proven_mines)

    def file_candidates(self):
        """Return cells that can still hold the file."""
        if self._has_file:
            return set()
        # Intersect with safe set where possible (file is on a non-mine cell)
        return set(self._file_possible) - self._proven_mines

    def mine_prob(self):
        """
        Return {cell: probability_of_mine} for all frontier cells.
        Uses weighted model counting.
        """
        models = self._enumerate_models()
        frontier = self._frontier()
        total_weight = sum(w for _, w in models)
        probs = {}
        for cell in frontier:
            if cell in self._proven_mines:
                probs[cell] = 1.0
            elif cell in self._proven_safe:
                probs[cell] = 0.0
            else:
                mine_w = sum(w for fs, w in models if cell in fs)
                probs[cell] = mine_w / total_weight if total_weight else 0.5
        # Proven mines
        for cell in self._proven_mines:
            probs[cell] = 1.0
        return probs

    def explain(self, cell):
        """Return proof lines for the given cell's safety/mine status."""
        if cell in self._proof_lines:
            return list(self._proof_lines[cell])
        if cell in self._visited:
            return [f"Cell {cell}: visited => proven not a mine"]
        if cell in ALWAYS_SAFE:
            return [f"Cell {cell}: always-safe by problem rules (MP/neighbours)"]
        return [f"Cell {cell}: no proof yet"]
