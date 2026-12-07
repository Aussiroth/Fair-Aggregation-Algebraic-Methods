"""Algorithms 1--3: exact randomized top-k fair rank aggregation.

Inputs and outputs use zero-based item -> position dictionaries.
The output is always a full permutation.

The paper's coefficient oracle is implemented by exact evaluation/interpolation
of its determinant over F_p, using python-flint's compiled nmod_mat.det().
No floating-point determinants or symbolic expression expansion are used.
See README.md for the encoding, error bound, and practical running-time limits.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from math import ceil, log
from numbers import Integral
from time import perf_counter

import numpy as np

try:
    from flint import nmod_mat
except ImportError as exc:
    raise ImportError("Install dependencies: python -m pip install numpy python-flint") from exc

__all__ = [
    "TopKFairRankAggregator", "FairRankingResult", "RunStats", "WorkEstimate",
    "InfeasibleFairnessError", "RandomizedFailure", "WorkLimitExceeded",
    "build_placement_costs", "exact_fair_rank_aggregation",
]

# p - 1 = 15 * 2**27; 31 is a primitive root. Products of two residues
# fit in signed int64. Do not substitute an arbitrary larger prime here.
MODULUS = 2_013_265_921
PRIMITIVE_ROOT = 31
MAX_TRANSFORM_LENGTH = 1 << 27
DEFAULT_MAX_EVALUATIONS = 1 << 22


class InfeasibleFairnessError(ValueError):
    """The integer group quotas provably cannot be satisfied."""


class RandomizedFailure(RuntimeError):
    """Random evaluation/reconstruction failed; retry with a different seed."""


class WorkLimitExceeded(RuntimeError):
    """A determinant interpolation exceeds the configured work limit."""


@dataclass
class RunStats:
    """Cumulative work done by this solver, including explicit oracle calls."""

    coefficient_tests: int = 0
    deterministic_tests: int = 0
    polynomial_computations: int = 0
    determinant_evaluations: int = 0
    largest_transform_length: int = 0
    determinant_seconds: float = 0.0


@dataclass(frozen=True)
class WorkEstimate:
    """Initial determinant work, excluding repetitions and self-reduction."""

    matrix_size: int
    cost_offset: int
    cost_scale: int
    reduced_cost_bound: int
    tracked_groups: tuple[int, ...]
    coefficient_slots: int
    determinants_per_repetition: int


@dataclass(frozen=True)
class FairRankingResult:
    ranking: dict[int, int]
    order: list[int]
    objective: int
    group_counts: tuple[int, ...]
    failure_probability: float
    repetitions: int
    stats: RunStats


@dataclass
class _Encoding:
    exponents: np.ndarray
    allowed: np.ndarray
    offset: int
    scale: int
    cost_bound: int
    cost_base: int
    sizes: tuple[int, ...]
    top_slots: int
    fixed: dict[int, int]
    strides: dict[int, int]
    omitted: int | None
    slots: int
    length: int

def _validate_keys(mapping: Mapping[int, int], d: int, name: str) -> None:
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{name} must be an item -> integer dictionary")
    if (len(mapping) != d or any(
        isinstance(key, (bool, np.bool_)) or not isinstance(key, Integral)
        or not 0 <= int(key) < d for key in mapping
    )):
        raise ValueError(f"{name} must have exactly the item keys 0, ..., {d - 1}")

#Computes the cost contribution to spearman footrule of placing candidates at ranks
def build_placement_costs(rankings: Sequence[Mapping[int, int]]) -> np.ndarray:
    costs = np.zeros((len(rankings[0]), len(rankings[0])), dtype=np.int64)
    #Slower triple loop, but easier to understand and irrelevant given the later runtimes.
    for ranking in rankings:
        for item in ranking:
            for pos in range(len(ranking)):
                costs[item, pos] += abs(pos - ranking[item])
    return costs

def _repetitions(error: float, degree: int, calls: int = 1) -> int:
    # calls * (degree / p)**t <= error, computed without tiny divisions.
    return max(1, ceil((log(error) - log(calls)) / (log(degree) - log(MODULUS))))


def _powers(base: int, length: int) -> np.ndarray:
    result = np.empty(length, dtype=np.int64)
    value = 1
    for i in range(length):
        result[i] = value
        value = value * base % MODULUS
    return result


def _assignment_duals(costs: np.ndarray) -> tuple[list[int], list[int]]:
    """Exact integer Hungarian duals, in O(r**3) time.

    Return u,v with costs[i,j]-u[i]-v[j] >= 0 and sum(u)+sum(v)
    equal to the unconstrained minimum assignment cost. This inexpensive
    bound precedes thousands of field determinants, so integer Python
    arithmetic suffices and avoids a floating-point optimization dependency.
    """
    matrix = costs.tolist()
    n = len(matrix)
    u, v, matched_row = [0] * (n + 1), [0] * (n + 1), [0] * (n + 1)
    infinity = (n + 1) * int(costs.max()) + 1
    for row in range(1, n + 1):
        matched_row[0] = row
        column = 0
        best = [infinity] * (n + 1)
        used = [False] * (n + 1)
        previous = [0] * (n + 1)
        while True:
            used[column] = True
            active_row = matched_row[column]
            delta, next_column = infinity, 0
            for j in range(1, n + 1):
                if not used[j]:
                    reduced = matrix[active_row - 1][j - 1] - u[active_row] - v[j]
                    if reduced < best[j]:
                        best[j], previous[j] = reduced, column
                    if best[j] < delta:
                        delta, next_column = best[j], j
            for j in range(n + 1):
                if used[j]:
                    u[matched_row[j]] += delta
                    v[j] -= delta
                else:
                    best[j] -= delta
            column = next_column
            if not matched_row[column]:
                break
        while column:
            next_column = previous[column]
            matched_row[column] = matched_row[next_column]
            column = next_column
    return u[1:], v[1:]

def _inverse_ntt(values: np.ndarray) -> np.ndarray:
    """Exact inverse radix-2 number theoretic transform, using int64 safely."""
    n = len(values)
    if n == 1:
        return values.copy()
    result = values.copy()
    width = n
    while width > 1:
        half = width // 2
        blocks = result.reshape(-1, width)
        left = blocks[:, :half].copy()
        right = blocks[:, half:].copy()
        blocks[:, :half] = (left + right) % MODULUS
        inverse_root = pow(PRIMITIVE_ROOT, (MODULUS - 1) - (MODULUS - 1) // width, MODULUS)
        twiddles = _powers(inverse_root, half)
        blocks[:, half:] = ((left - right) % MODULUS * twiddles) % MODULUS
        width = half
    # Decimation in frequency leaves the result in bit-reversed order.
    indices = np.arange(n, dtype=np.uint32)
    indices = ((indices >> 1) & 0x55555555) | ((indices & 0x55555555) << 1)
    indices = ((indices >> 2) & 0x33333333) | ((indices & 0x33333333) << 2)
    indices = ((indices >> 4) & 0x0F0F0F0F) | ((indices & 0x0F0F0F0F) << 4)
    indices = ((indices >> 8) & 0x00FF00FF) | ((indices & 0x00FF00FF) << 8)
    indices = (indices >> 16) | (indices << 16)
    indices >>= 32 - (n.bit_length() - 1)
    return result[indices] * pow(n, -1, MODULUS) % MODULUS


class TopKFairRankAggregator:
    """Reusable placement costs and the three algorithms of the paper.

    alpha[q], beta[q] are proportions; quotas are floor(alpha[q]*k) and
    ceil(beta[q]*k), exactly as in Definition 2.1. Empty groups are allowed.
    progress=print enables per-interpolation work reports. max_evaluations
    limits determinants in ONE interpolation, not the total run; None removes
    this user limit (the finite field still imposes 2**27 evaluations).
    """

    def __init__(
        self,
        rankings: Sequence[Mapping[int, int]],
        k: int,
        alpha: Sequence[object],
        beta: Sequence[object],
        item_to_group: Mapping[int, int],
        *,
        seed: int | None = None,
        max_evaluations: int | None = DEFAULT_MAX_EVALUATIONS,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self.costs = build_placement_costs(rankings)
        self.costs.flags.writeable = False
        self.d = len(self.costs)
        self.k = int(k)
        self.g = len(alpha)
        _validate_keys(item_to_group, self.d, "item_to_group")
        groups = tuple(int(item_to_group[a]) for a in range(self.d))
        self.groups = np.array(groups, dtype=np.int64)

        self.lower = tuple(alpha)
        self.upper = tuple(beta)
        if max_evaluations is not None:
            max_evaluations = int(max_evaluations)
            if max_evaluations < 1:
                raise ValueError("max_evaluations must be positive or None")
        if self.d >= MODULUS:
            raise ValueError("The number of items must be less than the field modulus")
        self.max_evaluations = max_evaluations
        self.progress = progress
        self.rng = np.random.default_rng(seed)
        self.stats = RunStats()

    def _subsets(self, A: Sequence[int], J: Sequence[int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
        subsets = []
        for name, subset in (("A", A), ("J", J)):
            values = tuple(sorted(int(x) for x in subset))
            if len(set(values)) != len(values) or any(x < 0 or x >= self.d for x in values):
                raise ValueError(f"{name} must contain distinct indices from 0, ..., d-1")
            subsets.append(values)
        if len(subsets[0]) != len(subsets[1]):
            raise ValueError("A and J must have equal cardinality")
        return subsets[0], subsets[1]

    def _counts(self, m: Sequence[int]) -> tuple[int, ...]:
        if len(m) != self.g:
            raise ValueError("m must have one integer count per group")
        return tuple(int(x) for x in m)

    def _physical(self, A: tuple[int, ...], J: tuple[int, ...], m: tuple[int, ...]) -> bool:
        top = sum(j < self.k for j in J)
        if sum(m) != top:
            return False
        sizes = np.bincount(self.groups[list(A)], minlength=self.g)
        return all(max(0, top - (len(A) - int(sizes[q]))) <= m[q] <= min(top, int(sizes[q]))
                   for q in range(self.g))

    def _encoding(self, A: tuple[int, ...], J: tuple[int, ...],
                  target_cost: int | None = None) -> _Encoding | None:
        # Optimal assignment duals give the strongest possible offset among
        # nonnegative row/column cost reductions. Every perfect matching's
        # objective is shifted by the same sum(u)+sum(v).
        costs = self.costs[np.ix_(A, J)].copy()
        row_duals, col_duals = _assignment_duals(costs)
        costs -= np.array(row_duals, dtype=np.int64)[:, None]
        costs -= np.array(col_duals, dtype=np.int64)
        offset = sum(row_duals) + sum(col_duals)
        scale = int(np.gcd.reduce(costs.ravel())) or 1
        costs //= scale
        allowed = np.ones_like(costs, dtype=bool)
        if target_cost is not None:
            shifted = target_cost - offset
            if shifted < 0 or shifted % scale:
                return None
            # All reduced edge costs are nonnegative. An edge above the
            # target cannot occur in a target-cost matching and can be zeroed.
            # The remaining polynomial is still interpolated at its FULL
            # degree: truncating the interpolation grid would cause aliasing.
            allowed = costs <= shifted // scale
            costs[~allowed] = 0
        bound = min(sum(map(int, costs.max(axis=1))), sum(map(int, costs.max(axis=0))))
        if target_cost is not None and shifted // scale > bound:
            return None
        sizes = tuple(int(x) for x in np.bincount(self.groups[list(A)], minlength=self.g))
        top = sum(j < self.k for j in J)
        fixed, variable = {}, []
        for q, size in enumerate(sizes):
            lo, hi = max(0, top - (len(A) - size)), min(top, size)
            if lo == hi:
                fixed[q] = lo
            else:
                variable.append(q)
        # Counts sum to top. Setting the largest remaining y_q to 1 loses
        # no information and removes its entire interpolation dimension.
        omitted = max(variable, key=lambda q: min(top, sizes[q])) if variable else None
        strides = {}
        slots = bound + 1
        for q in variable:
            if q != omitted:
                strides[q] = slots
                slots *= min(top, sizes[q]) + 1
        if slots > MAX_TRANSFORM_LENGTH:
            raise WorkLimitExceeded(
                f"Encoding needs {slots:,} coefficient slots; the field supports at most "
                f"{MAX_TRANSFORM_LENGTH:,}. Reduce the instance size or use another backend."
            )
        exponents = costs.copy()
        for i, a in enumerate(A):
            stride = strides.get(int(self.groups[a]), 0)
            if stride:
                for h, j in enumerate(J):
                    if j < self.k:
                        exponents[i, h] += stride
        length = 1 << (slots - 1).bit_length()
        return _Encoding(exponents, allowed, offset, scale, bound, bound + 1,
                         sizes, top, fixed, strides, omitted, slots, length)

    def estimate_work(self) -> WorkEstimate:
        """Estimate the initial spectrum without evaluating any determinants."""
        e = self._encoding(tuple(range(self.d)), tuple(range(self.d)))
        assert e is not None
        return WorkEstimate(self.d, e.offset, e.scale, e.cost_bound,
                            tuple(e.strides), e.slots, e.length)

    def _evaluations(self, e: _Encoding) -> np.ndarray:
        n, length = len(e.exponents), e.length
        if self.max_evaluations is not None and length > self.max_evaluations:
            raise WorkLimitExceeded(
                f"A {n}x{n} interpolation needs {length:,} determinants per repetition "
                f"({e.slots:,} coefficient slots); max_evaluations={self.max_evaluations:,}. "
                "Increase max_evaluations, set it to None, or reduce the instance."
            )
        if self.progress is not None:
            self.progress(f"Interpolating {n}x{n} determinant: {length:,} field determinants")
        self.stats.polynomial_computations += 1
        self.stats.largest_transform_length = max(self.stats.largest_transform_length, length)
        root = pow(PRIMITIVE_ROOT, (MODULUS - 1) // length, MODULUS)
        steps = np.array([pow(root, int(x), MODULUS) for x in e.exponents.ravel()], dtype=np.int64)
        current = self.rng.integers(0, MODULUS, size=n * n, dtype=np.int64)
        current *= e.allowed.ravel()
        values = np.empty(length, dtype=np.int64)
        start = perf_counter()
        for t in range(length):
            values[t] = int(nmod_mat(n, n, current.tolist(), MODULUS).det())
            self.stats.determinant_evaluations += 1
            current = current * steps % MODULUS
        self.stats.determinant_seconds += perf_counter() - start
        return values

    def _test(self, A: tuple[int, ...], J: tuple[int, ...], C: int,
              m: tuple[int, ...], repetitions: int) -> bool:
        self.stats.coefficient_tests += 1
        if C < 0 or not self._physical(A, J, m):
            self.stats.deterministic_tests += 1
            return False
        if len(A) <= 1:
            self.stats.deterministic_tests += 1
            return C == (int(self.costs[A[0], J[0]]) if A else 0)
        e = self._encoding(A, J, target_cost=C)
        if e is None:
            self.stats.deterministic_tests += 1
            return False
        shifted = C - e.offset
        if shifted < 0 or shifted % e.scale or shifted // e.scale > e.cost_bound:
            self.stats.deterministic_tests += 1
            return False
        index = shifted // e.scale + sum(m[q] * stride for q, stride in e.strides.items())
        # A single inverse-DFT coefficient needs only a weighted sum; there
        # is no reason to recover every coefficient during self-reduction.
        root = pow(PRIMITIVE_ROOT, (MODULUS - 1) // e.length, MODULUS)
        weights = None
        for _ in range(repetitions):
            values = self._evaluations(e)
            if weights is None:
                weights = _powers(pow(root, -index, MODULUS), e.length)
            # At most 2**27 residues are added, so this sum also fits int64.
            total = int(np.sum(values * weights % MODULUS, dtype=np.int64)) % MODULUS
            if total:
                return True  # The omitted nonzero factor 1/length cannot affect zero testing.
        return False

    def coeff_test(self, A: Sequence[int], J: Sequence[int], C: int, m: Sequence[int],
                   delta_prime: float = 1e-6) -> bool:
        """Algorithm 1. Test a partial bijection's exact cost and group counts.

        A contains original item IDs and J contains ORIGINAL zero-based
        positions. In particular, top-k membership is always j < self.k;
        positions must not be renumbered after deleting a matched edge.
        False is a possible false negative, with probability <= delta_prime.
        True never certifies a nonexistent matching.
        """
        A, J = self._subsets(A, J)
        m, C = self._counts(m), int(C)
        error = delta_prime
        return self._test(A, J, C, m, _repetitions(error, self.d))

    #Decode exponent to retrieve the actual cost, as well as group counts
    def _decode(self, e: _Encoding, index: int) -> tuple[int, ...]:
        counts = [e.fixed.get(q, 0) for q in range(self.g)]
        for q, stride in e.strides.items():
            counts[q] = index // stride % (min(e.top_slots, e.sizes[q]) + 1)
        if e.omitted is not None:
            counts[e.omitted] = e.top_slots - sum(counts)
        return tuple(counts)

    def _best(self, e: _Encoding, coefficients: np.ndarray) -> tuple[int, tuple[int, ...]] | None:
        indices = np.flatnonzero(coefficients[:e.slots])
        valid = np.ones(len(indices), dtype=bool)
        remaining = np.full(len(indices), e.top_slots, dtype=np.int64)
        for q in range(self.g):
            if q == e.omitted:
                continue
            if q in e.fixed:
                count = e.fixed[q]
            else:
                count = indices // e.strides[q] % (min(e.top_slots, e.sizes[q]) + 1)
            valid &= (self.lower[q] <= count) & (count <= self.upper[q])
            remaining -= count
        if e.omitted is not None:
            q = e.omitted
            valid &= (max(0, self.lower[q]) <= remaining)
            valid &= (remaining <= min(e.sizes[q], self.upper[q]))
        indices = indices[valid]
        if not len(indices):
            return None
        index = int(indices[np.argmin(indices % e.cost_base)])
        return e.offset + e.scale * (index % e.cost_base), self._decode(e, index)

    def _reconstruct(self, C: int, m: tuple[int, ...], repetitions: int) -> dict[int, int]:
        A, J = tuple(range(self.d)), tuple(range(self.d))
        ranking = {}
        while A:
            a, rest = A[0], A[1:]
            for j in J:
                cost = int(self.costs[a, j])
                counts = list(m)
                if j < self.k:
                    counts[int(self.groups[a])] -= 1
                next_m = tuple(counts)
                next_J = tuple(h for h in J if h != j)
                if self._test(rest, next_J, C - cost, next_m, repetitions):
                    ranking[a] = j
                    A, J, C, m = rest, next_J, C - cost, next_m
                    break
            else:
                raise RandomizedFailure(
                    f"Algorithm 3 could not place item {a}. No ranking is returned; "
                    "retry with a different seed or a smaller delta."
                )
        if C != 0 or any(m):
            raise RuntimeError("Internal error: nonzero residual cost/counts")
        return ranking

    def compute_fair_ranking(self, C_star: int, m_star: Sequence[int],
                             delta_prime: float = 1e-9) -> dict[int, int]:
        """Algorithm 3. Reconstruct the full ranking for a known feasible target.

        delta_prime is the per-oracle error; the reconstruction failure bound
        is at most d*(d+1)/2 * delta_prime. solve() budgets this automatically.
        A mismatched/infeasible target can also cause RandomizedFailure.
        """
        C_star, m_star = int(C_star), self._counts(m_star)
        if any(not self.lower[q] <= m_star[q] <= self.upper[q] for q in range(self.g)):
            raise ValueError("m_star violates the fairness bounds")
        error = delta_prime
        return self._reconstruct(C_star, m_star, _repetitions(error, self.d))

    def solve(self, *, delta: float = 1e-6) -> FairRankingResult:
        """Algorithm 2, sharing one determinant spectrum across all (C,m).

        With probability >= 1-delta, return an optimal full fair ranking.
        Every returned ranking is fair and has its reported exact objective.
        A rare false negative can instead cause a suboptimal return or raise
        RandomizedFailure, as in the paper. InfeasibleFairnessError is reserved
        for deterministic, proven inconsistency of the group quotas.
        """
        sizes = np.bincount(self.groups, minlength=self.g)
        caps = tuple(min(self.k, self.upper[q], int(sizes[q])) for q in range(self.g))
        if any(self.lower[q] > caps[q] for q in range(self.g)) or not sum(self.lower) <= self.k <= sum(caps):
            raise InfeasibleFairnessError(
                f"Impossible quotas: lower={self.lower}, upper={self.upper}, "
                f"group_sizes={tuple(int(x) for x in sizes)}, k={self.k}"
            )
        # One fixed optimal coefficient in the initial spectrum and at most
        # d**2 adaptive oracle calls in Algorithm 3. Fresh random edge values
        # on each attempt make the same conditional bound valid at every step.
        repetitions = _repetitions(delta, self.d, 1 + self.d * self.d)
        A = tuple(range(self.d))
        e = self._encoding(A, A)
        assert e is not None
        best = None
        for _ in range(repetitions):
            candidate = self._best(e, _inverse_ntt(self._evaluations(e)))
            if candidate is not None and (best is None or candidate < best):
                best = candidate
        if best is None:
            raise RandomizedFailure(
                "No feasible coefficient survived random evaluation. The group quotas are "
                "feasible; retry with a different seed or a smaller delta."
            )
        objective, counts = best
        ranking = self._reconstruct(objective, counts, repetitions)
        order = sorted(ranking, key=ranking.__getitem__)
        actual_cost = sum(int(self.costs[a, ranking[a]]) for a in range(self.d))
        actual_counts = tuple(sum(int(self.groups[a]) == q for a in order[:self.k])
                              for q in range(self.g))
        if (actual_cost != objective or actual_counts != counts
            or sorted(ranking.values()) != list(range(self.d))
            or any(not self.lower[q] <= actual_counts[q] <= self.upper[q] for q in range(self.g))):
            raise RuntimeError("Internal error: reconstructed ranking failed exact verification")
        return FairRankingResult(ranking, order, objective, counts, delta,
                                 repetitions, replace(self.stats))


def exact_fair_rank_aggregation(
    rankings: Sequence[Mapping[int, int]],
    k: int,
    alpha: Sequence[object],
    beta: Sequence[object],
    item_to_group: Mapping[int, int],
    *,
    delta: float = 1e-6,
    seed: int | None = None,
    max_evaluations: int | None = DEFAULT_MAX_EVALUATIONS,
    progress: Callable[[str], None] | None = None,
) -> FairRankingResult:
    """Convenience entry point for a main file that has already parsed rankings."""
    solver = TopKFairRankAggregator(rankings, k, alpha, beta, item_to_group,
                                   seed=seed, max_evaluations=max_evaluations, progress=progress)
    return solver.solve(delta=delta)