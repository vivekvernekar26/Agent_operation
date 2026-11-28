"""
planner.py - BFS planner and target selection for Operation Dead Drop.

Public API:
    bfs_path(start, targets, navigable) -> list of directions or []
    choose_target(pos, kb, file_prior, navigable) -> (cell, is_risky)
"""

from collections import deque
from sim import SIZE, MP

DIRS = {"N": (1, 0), "S": (-1, 0), "E": (0, 1), "W": (0, -1)}
DIR_NAMES = {v: k for k, v in DIRS.items()}


def _in_grid(r, c):
    return 1 <= r <= SIZE and 1 <= c <= SIZE


def _step_dir(cell, d):
    dr, dc = DIRS[d]
    return (cell[0] + dr, cell[1] + dc)


def bfs_path(start, targets, navigable):
    """
    BFS from start to any cell in targets, moving only through navigable cells.
    Returns list of direction strings, or [] if no path found.

    navigable: set of cells that are safe to traverse.
    targets: set of destination cells (they don't need to be in navigable).
    """
    if not targets:
        return []
    if start in targets:
        return []

    queue = deque([(start, [])])
    visited = {start}

    while queue:
        pos, path = queue.popleft()
        for d in ["N", "E", "S", "W"]:
            nxt = _step_dir(pos, d)
            if not _in_grid(*nxt):
                continue
            if nxt in visited:
                continue
            new_path = path + [d]
            if nxt in targets:
                return new_path
            if nxt in navigable:
                visited.add(nxt)
                queue.append((nxt, new_path))

    return []


def choose_target(pos, kb, file_prior_map, navigable):
    """
    Choose the next unvisited safe target that maximises the ratio of
    file-candidate prior mass resolved per path step.

    Returns (target_cell, is_risky):
      is_risky=False if target is proven safe
      is_risky=True if no safe unvisited target exists (risk fallback)
    """
    safe = kb.safe_cells()
    visited = safe  # all visited cells are in proven_safe after tell()
    mine_prob = kb.mine_prob()
    file_cands = kb.file_candidates()

    # File prior mass a cell would resolve if visited
    def file_mass(cell):
        """Sum of prior over cells that visiting `cell` would confirm or rule out."""
        # If we visit cell and it's the file, we get it. Otherwise it's ruled out.
        return file_prior_map.get(cell, 0.0)

    # Candidates: safe, unvisited, reachable
    unvisited_safe = safe - navigable  # safe but not visited -> frontier safe
    # Actually: navigable = set of visited+proven-safe cells we walk through
    # We want cells that are safe but not yet visited
    # In KB: visited cells are those we've stepped on; proven_safe also includes visited
    # Unvisited safe = proven_safe - visited (we track navigable = visited set)
    unvisited_safe = kb.safe_cells() - navigable

    best_score = -1
    best_target = None

    for cell in unvisited_safe:
        path = bfs_path(pos, {cell}, navigable)
        if not path:
            continue
        plen = max(len(path), 1)
        score = file_mass(cell) / plen
        if score > best_score:
            best_score = score
            best_target = cell

    if best_target is not None:
        return best_target, False

    # Risk fallback: pick frontier cell with lowest mine probability
    # Frontier = unvisited cells adjacent to visited cells
    frontier = set()
    for v in navigable:
        for d in DIRS:
            nxt = _step_dir(v, d)
            if _in_grid(*nxt) and nxt not in navigable and nxt not in kb.mine_cells():
                frontier.add(nxt)

    if not frontier:
        return None, False

    # Sort by P(mine) ascending, break ties by file_prior descending
    ranked = sorted(
        frontier,
        key=lambda c: (mine_prob.get(c, 0.5), -file_prior_map.get(c, 0.0))
    )
    return ranked[0], True


def path_home(pos, navigable):
    """Return path of directions to MP=(1,1) through navigable cells."""
    return bfs_path(pos, {MP}, navigable)
