"""
fol.py - First-Order Logic engine for Operation Dead Drop.

Implements:
  - Terms and variables
  - Unification with substitution
  - Incremental forward chaining (semi-naive / index-based)
  - Backward chaining returning a proof tree
  - One resolution refutation example

Variables start with an uppercase letter (e.g. X, Y, Loc).
Constants start with lowercase or are tuples (e.g. 'safe', (3,4)).
"""

from collections import defaultdict


# ---------------------------------------------------------------------------
# Terms and substitutions
# ---------------------------------------------------------------------------

def is_var(term):
    """A term is a variable if it is a string starting with uppercase."""
    return isinstance(term, str) and term[0].isupper()


def subst(theta, term):
    """Apply substitution theta to term (recursively)."""
    if is_var(term):
        if term in theta:
            return subst(theta, theta[term])
        return term
    if isinstance(term, (list, tuple)):
        result = type(term)(subst(theta, t) for t in term)
        return result
    return term  # constant


def unify(x, y, theta=None):
    """
    Unify two terms. Returns extended substitution or None on failure.
    theta is the current substitution (dict), defaults to {}.
    """
    if theta is None:
        theta = {}
    if theta is None:
        return None
    x = subst(theta, x)
    y = subst(theta, y)
    if x == y:
        return theta
    if is_var(x):
        return _unify_var(x, y, theta)
    if is_var(y):
        return _unify_var(y, x, theta)
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        if len(x) != len(y):
            return None
        for xi, yi in zip(x, y):
            theta = unify(xi, yi, theta)
            if theta is None:
                return None
        return theta
    return None


def _unify_var(var, x, theta):
    """Bind var to x in theta, with occurs check."""
    if var in theta:
        return unify(theta[var], x, theta)
    if x in theta:
        return unify(var, theta[x], theta)
    if _occurs(var, x, theta):
        return None
    new_theta = dict(theta)
    new_theta[var] = x
    return new_theta


def _occurs(var, x, theta):
    """Occurs check: is var in x under theta?"""
    x = subst(theta, x)
    if var == x:
        return True
    if isinstance(x, (list, tuple)):
        return any(_occurs(var, xi, theta) for xi in x)
    return False


# ---------------------------------------------------------------------------
# Knowledge Base: Facts and Horn Clauses
# ---------------------------------------------------------------------------

class FOLKnowledgeBase:
    """
    A FOL KB of facts and Horn clauses with index-based forward chaining.

    Facts are ground atoms: ('Predicate', arg1, arg2, ...)
    Rules are Horn clauses: (head, [body_literal1, body_literal2, ...])
    """

    def __init__(self):
        self.facts = []
        self._fact_set = set()
        self.rules = []
        # Index: predicate -> list of facts with that predicate
        self._index = defaultdict(list)
        # Queue of new facts for incremental FC
        self._new_facts = []

    def tell_fact(self, fact):
        """Add a ground fact if not already known."""
        key = tuple(fact) if not isinstance(fact, tuple) else fact
        if key not in self._fact_set:
            self._fact_set.add(key)
            self.facts.append(key)
            self._index[key[0]].append(key)
            self._new_facts.append(key)

    def tell_rule(self, head, body):
        """Add a Horn clause."""
        self.rules.append((head, list(body)))

    def ask(self, query):
        """
        Backward-chain query. Returns (success, proof_tree) or (False, None).
        """
        success, proof, _theta = self._bc_ask(query, {}, set(), 0)
        return success, proof

    def _bc_ask(self, goal, theta, visited_goals, depth):
        """Backward chain, returns (success, proof_tree, substitution)."""
        if depth > 15:
            return False, None, theta

        g = subst(theta, tuple(goal) if not isinstance(goal, tuple) else goal)

        # Cycle detection
        g_key = str(g)
        if g_key in visited_goals:
            return False, None, theta
        new_visited = visited_goals | {g_key}

        # Try to match a fact using index
        pred = g[0] if isinstance(g, tuple) else None
        candidates = self._index.get(pred, []) if pred else self.facts
        for fact in candidates:
            theta2 = unify(g, fact, dict(theta))
            if theta2 is not None:
                return True, {'goal': g, 'by': 'FACT', 'fact': fact}, theta2

        # Try rules
        for head, body in self.rules:
            renamed_head, renamed_body = _rename_vars(head, body)
            theta2 = unify(g, renamed_head, dict(theta))
            if theta2 is None:
                continue
            success, sub_proofs, theta3 = self._bc_and(renamed_body, theta2, new_visited, depth + 1)
            if success:
                proof = {
                    'goal': g,
                    'by': 'RULE',
                    'head': renamed_head,
                    'body': renamed_body,
                    'subs': sub_proofs,
                    'theta': theta3
                }
                return True, proof, theta3

        return False, None, theta

    def _bc_and(self, goals, theta, visited_goals, depth):
        """Backward chain conjunction."""
        if not goals:
            return True, [], theta
        first, rest = goals[0], goals[1:]
        success, proof, theta2 = self._bc_ask(first, theta, visited_goals, depth)
        if not success:
            return False, None, theta
        success2, proofs2, theta3 = self._bc_and(rest, theta2, visited_goals, depth)
        if not success2:
            return False, None, theta
        return True, [proof] + proofs2, theta3

    # ------------------------------------------------------------------
    # Incremental forward chaining (semi-naive: triggered by new facts)
    # ------------------------------------------------------------------

    def forward_chain(self):
        """
        Incremental forward chaining: only process rules that touch new facts.
        Returns list of newly derived facts in this call.
        """
        derived = []
        while self._new_facts:
            trigger = self._new_facts.pop(0)
            trigger_pred = trigger[0]
            # Find rules that have this predicate in their body
            for head, body in self.rules:
                for i, body_lit in enumerate(body):
                    # Does this body literal match the trigger predicate?
                    lit_pred = body_lit[0] if isinstance(body_lit, tuple) else None
                    if lit_pred != trigger_pred:
                        continue
                    # Try to seed theta with trigger bound to body_lit[i]
                    renamed_head, renamed_body = _rename_vars(head, body)
                    theta = unify(renamed_body[i], trigger, {})
                    if theta is None:
                        continue
                    # Try to satisfy rest of body
                    for theta2 in self._ground_body(renamed_body, theta, skip=i):
                        g_head = subst(theta2, renamed_head)
                        g_head = tuple(g_head) if isinstance(g_head, (list, tuple)) else g_head
                        if g_head not in self._fact_set:
                            self.tell_fact(g_head)
                            derived.append(g_head)
        return derived

    def _ground_body(self, body, theta, skip=None):
        """Generate all substitutions that satisfy all body literals (except skip index)."""
        return self._ground_from(body, theta, 0, skip)

    def _ground_from(self, body, theta, idx, skip):
        if idx == len(body):
            yield theta
            return
        if idx == skip:
            yield from self._ground_from(body, theta, idx + 1, skip)
            return
        lit = subst(theta, body[idx])
        pred = lit[0] if isinstance(lit, tuple) else None
        candidates = self._index.get(pred, []) if pred else self.facts
        for fact in candidates:
            theta2 = unify(lit, fact, dict(theta))
            if theta2 is not None:
                yield from self._ground_from(body, theta2, idx + 1, skip)

    # ------------------------------------------------------------------
    def resolution_refute(self, query):
        """
        Simple unit resolution refutation (bounded to avoid timeouts).
        Returns (success, steps).
        """
        neg_query = ('NOT_' + query[0],) + query[1:]
        # Only use facts with the same predicate or related predicates for speed
        related_preds = {query[0], 'NOT_' + query[0], 'Adjacent', 'NoTremor', 'Visited', 'Safe'}
        relevant_facts = [f for f in self.facts if isinstance(f, tuple) and f[0] in related_preds][:50]
        clauses = [frozenset([neg_query])] + [frozenset([f]) for f in relevant_facts]

        steps = [f"Negated query: {neg_query}"]
        changed = True
        iterations = 0
        while changed and iterations < 10:
            changed = False
            iterations += 1
            new_clauses = []
            clist = list(clauses)
            for i in range(min(len(clist), 30)):
                for j in range(i + 1, min(len(clist), 30)):
                    resolvent = self._resolve(clist[i], clist[j])
                    if resolvent is not None:
                        if frozenset() == resolvent:
                            steps.append(
                                f"Resolved {set(clist[i])} with {set(clist[j])} => empty clause (contradiction)"
                            )
                            return True, steps
                        if resolvent not in clauses and resolvent not in new_clauses:
                            steps.append(
                                f"Resolved {set(clist[i])} with {set(clist[j])} => {set(resolvent)}"
                            )
                            new_clauses.append(resolvent)
                            changed = True
                if len(clauses) + len(new_clauses) > 100:
                    break
            clauses.extend(new_clauses)
        return False, steps

    def _resolve(self, c1, c2):
        for lit in c1:
            neg = self._negate_lit(lit)
            if neg in c2:
                resolvent = (c1 - {lit}) | (c2 - {neg})
                return frozenset(resolvent)
        return None

    def _negate_lit(self, lit):
        if isinstance(lit, tuple) and lit[0].startswith('NOT_'):
            return (lit[0][4:],) + lit[1:]
        if isinstance(lit, tuple):
            return ('NOT_' + lit[0],) + lit[1:]
        return lit


# ---------------------------------------------------------------------------
# Variable renaming
# ---------------------------------------------------------------------------
_rename_counter = [0]


def _rename_vars(head, body):
    _rename_counter[0] += 1
    suffix = f"_{_rename_counter[0]}"
    all_vars = set()
    _collect_vars(head, all_vars)
    for b in body:
        _collect_vars(b, all_vars)
    rmap = {v: v + suffix for v in all_vars}
    new_head = _apply_rename(head, rmap)
    new_body = [_apply_rename(b, rmap) for b in body]
    return new_head, new_body


def _collect_vars(term, var_set):
    if is_var(term):
        var_set.add(term)
    elif isinstance(term, (list, tuple)):
        for t in term:
            _collect_vars(t, var_set)


def _apply_rename(term, rmap):
    if is_var(term):
        return rmap.get(term, term)
    if isinstance(term, tuple):
        return tuple(_apply_rename(t, rmap) for t in term)
    if isinstance(term, list):
        return [_apply_rename(t, rmap) for t in term]
    return term


# ---------------------------------------------------------------------------
# Proof tree formatter
# ---------------------------------------------------------------------------

def format_proof(proof, indent=0):
    """Pretty-print a proof tree."""
    if proof is None:
        return "  " * indent + "PROOF: None"
    lines = []
    prefix = "  " * indent
    lines.append(f"{prefix}GOAL: {proof['goal']}")
    if proof['by'] == 'FACT':
        lines.append(f"{prefix}  by FACT: {proof['fact']}")
    else:
        lines.append(f"{prefix}  by RULE: {proof['head']} :- {proof['body']}")
        for sub in proof.get('subs', []):
            lines.extend(format_proof(sub, indent + 2).split('\n'))
    return '\n'.join(lines)
