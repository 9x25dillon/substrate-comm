"""
symbols.py — the unitless combinatorial symbol layer.

A message is a finite word over a finite alphabet, produced by iterating a
substitution rule. The word carries no physical units: it is a sequence of
distinctions. Because it has no units it cannot lose units under any
rendering — a renderer assigns units, a decoder strips them. Everything
downstream is a unit-carrying *shadow* of this layer.

Established results used here (all L0 unless tagged):
  - A substitution is characterised by its incidence (abelianisation) matrix
    M, M[i,j] = #occurrences of letter i in the image of letter j.
  - Perron-Frobenius: a primitive non-negative M has a simple real dominant
    eigenvalue λ > 0 whose eigenvector gives the limiting letter frequencies.
  - Fibonacci L->LS, S->L : M = [[1,1],[1,0]], chi = x^2-x-1 IRREDUCIBLE,
    leading eigenvalue tau is Pisot  ->  pure point diffraction. [L0]
  - Thue-Morse 0->01, 1->10 : M = [[1,1],[1,1]], chi = x(x-2) REDUCIBLE.
    Note lambda_2 = 0 (< 1) and lambda_1 = 2 IS a Pisot number, so an
    |lambda_2|<1 test wrongly passes it; the true disqualifier is
    reducibility (chi is not the minimal polynomial of a Pisot number), and
    the singular continuous diffraction is the classical Kakutani result,
    independent of eigenvalue magnitude. [L0]
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

TAU = (1.0 + 5.0 ** 0.5) / 2.0


@dataclass
class SubstitutionSystem:
    rules: dict[str, str]
    seed: str | None = None
    alphabet: list[str] = field(init=False)

    def __post_init__(self) -> None:
        self.alphabet = sorted(self.rules.keys())
        for a, image in self.rules.items():
            for c in image:
                if c not in self.rules:
                    raise ValueError(
                        f"image of {a!r} references undefined symbol {c!r}"
                    )
        if self.seed is None:
            self.seed = self.alphabet[0]

    # ---- generation -----------------------------------------------------
    def generate(self, depth: int) -> str:
        """The word obtained by applying the substitution `depth` times to
        the seed. Unitless — a string of symbols and nothing else."""
        s = self.seed
        for _ in range(depth):
            s = "".join(self.rules[c] for c in s)
        return s

    def to_bits(self, depth: int) -> np.ndarray:
        """Word rendered as an integer index sequence over the alphabet.
        Still unitless; just a change of names {A,B,...} -> {0,1,...}."""
        idx = {a: i for i, a in enumerate(self.alphabet)}
        return np.array([idx[c] for c in self.generate(depth)], dtype=int)

    # ---- linear algebra of the rule ------------------------------------
    def matrix(self) -> np.ndarray:
        A = self.alphabet
        idx = {a: i for i, a in enumerate(A)}
        M = np.zeros((len(A), len(A)), dtype=int)
        for j, a in enumerate(A):          # column: letter being substituted
            for c in self.rules[a]:
                M[idx[c], j] += 1          # row: letter produced
        return M

    def eigenvalues(self) -> np.ndarray:
        return np.linalg.eigvals(self.matrix().astype(float))

    def is_primitive(self) -> bool:
        """Primitive iff some power of M is entrywise positive. Uses Python
        big-ints (dtype=object) so growth never overflows."""
        M = self.matrix().astype(object)
        n = M.shape[0]
        acc = np.zeros((n, n), dtype=object)
        cur = np.eye(n, dtype=object)
        for _ in range((n - 1) * (n - 1) + 1):
            cur = cur @ M
            acc = acc + cur
            if np.all(acc > 0):
                return True
        return bool(np.all(acc > 0))

    def charpoly_irreducible(self) -> bool:
        """Is the incidence matrix's characteristic polynomial irreducible
        over the rationals?

        This is the predicate that actually gates the Pisot-substitution
        route to pure point diffraction — NOT the magnitude of the second
        eigenvalue. Thue-Morse M=[[1,1],[1,1]] has chi(x)=x(x-2): its second
        eigenvalue is 0 (< 1) and its leading eigenvalue 2 IS a Pisot number,
        so an |lambda_2|<1 test wrongly stamps it 'Pisot-type'. The real
        disqualifier is that chi factors (x·(x-2)), so it is not the minimal
        polynomial of a Pisot number and the irreducible-Pisot theorem does
        not apply; its singular continuous diffraction is the classical
        Kakutani result, independent of eigenvalue magnitude. (Correction
        contributed by a reviewer's verification pass.)"""
        from sympy import Matrix, Symbol
        x = Symbol("x")
        poly = Matrix(self.matrix().tolist()).charpoly(x).as_expr()
        from sympy import Poly
        return Poly(poly, x).is_irreducible

    # ---- Pisot / diffraction classification ----------------------------
    def pisot(self, tol: float = 1e-9) -> dict:
        ev = self.eigenvalues()
        order = np.argsort(-np.abs(ev))
        ev = ev[order]
        mods = np.abs(ev)
        lead = ev[0]
        lead_real = abs(lead.imag) < tol
        perron = float(lead.real)
        others_inside = bool(np.all(mods[1:] < 1.0 - tol)) if len(ev) > 1 else True
        irreducible = self.charpoly_irreducible()
        # A substitution is 'Pisot-type' (the irreducible-Pisot criterion) only
        # when the leading eigenvalue is a Pisot number AND the characteristic
        # polynomial is irreducible. The eigenvalue-magnitude test alone is
        # necessary, not sufficient (Thue-Morse passes it but is reducible).
        pisot_leading = (lead_real and perron > 1.0 + tol
                         and others_inside and irreducible)
        det = int(round(float(np.linalg.det(self.matrix().astype(float)))))
        return {
            "eigenvalues": ev,
            "perron": perron,
            "pisot_leading": bool(pisot_leading),
            "irreducible": irreducible,
            "unimodular": abs(det) == 1,
            "det": det,
            "primitive": self.is_primitive(),
            "constant_length": len({len(v) for v in self.rules.values()}) == 1,
        }

    def coincidence(self, max_level: int = 12) -> tuple[bool, int, int | None]:
        """Dekking's coincidence test for a *constant-length* substitution
        (Dekking 1978). Returns (found, level_checked, position). A constant-
        length substitution has PURE POINT diffraction iff a coincidence
        exists: some level k and column i where the i-th letter of sigma^k(a)
        is identical for every letter a. This is the correct discriminator —
        eigenvalues alone cannot see it (period-doubling and Thue-Morse both
        have a modulus-<=1 second eigenvalue, yet only period-doubling has a
        coincidence and hence pure point diffraction)."""
        q = len(next(iter(self.rules.values())))
        level = 0
        images = {a: self.rules[a] for a in self.alphabet}
        while q ** (level + 1) <= 4096 and level < max_level:
            level += 1
            length = len(next(iter(images.values())))
            for i in range(length):
                col = {images[a][i] for a in self.alphabet}
                if len(col) == 1:
                    return True, level, i
            images = {a: "".join(self.rules[c] for c in images[a])
                      for a in self.alphabet}
        return False, level, None

    def diffraction_character(self) -> tuple[str, str]:
        """(character, justification-with-confidence-tag).

        Constant-length substitutions are classified by Dekking's coincidence
        criterion (exact, L0). Non-constant-length substitutions are
        classified by the Pisot condition (exact for Fibonacci L0; a defensible
        sufficient condition otherwise, L1)."""
        p = self.pisot()
        if p["constant_length"]:
            found, level, pos = self.coincidence()
            if found:
                return (
                    "pure point (Bragg delta-peaks)",
                    f"constant length {len(self.rules[self.alphabet[0]])}; Dekking "
                    f"coincidence at level {level}, column {pos} -> pure point "
                    f"diffraction (limit-periodic). [L0]",
                )
            return (
                "singular continuous (Bragg only the trivial peak at k=0)",
                f"constant length; no Dekking coincidence up to level {level} "
                f"-> not pure point; singular continuous component "
                f"(Thue-Morse is the canonical case). [L0 for Thue-Morse; "
                f"L1 that none exists at higher levels for a novel rule]",
            )
        if p["pisot_leading"] and p["unimodular"] and p["primitive"]:
            return (
                "pure point (Bragg delta-peaks)",
                f"non-constant length; leading eigenvalue {p['perron']:.6f} is "
                f"Pisot, characteristic polynomial IRREDUCIBLE, matrix "
                f"unimodular and primitive -> pure point diffraction; Bragg "
                f"positions in the Z-module generated by 1/lambda. [L0 for "
                f"Fibonacci; L1 general irreducible-Pisot-unimodular]",
            )
        return (
            "not pure point (singular- or absolutely-continuous component present)",
            f"non-constant length; leading eigenvalue {p['perron']:.4f}, "
            f"unimodular={p['unimodular']}, Pisot_leading={p['pisot_leading']} "
            f"-> the Pisot substitution conjecture's sufficient condition for "
            f"pure point diffraction is not met. [L1]",
        )

    # ---- letter frequencies --------------------------------------------
    def limit_frequencies(self) -> dict[str, float]:
        """Limiting letter frequencies = normalised Perron right eigenvector."""
        M = self.matrix().astype(float)
        w, V = np.linalg.eig(M)
        i = int(np.argmax(w.real))
        v = np.abs(V[:, i].real)
        v = v / v.sum()
        return dict(zip(self.alphabet, v))

    def empirical_frequencies(self, depth: int) -> dict[str, float]:
        s = self.generate(depth)
        c = Counter(s)
        n = len(s)
        return {a: c.get(a, 0) / n for a in self.alphabet}

    def frequency_ratio(self, depth: int) -> tuple[float, float]:
        """(empirical ratio A/B at this depth, limiting ratio). Two-letter
        alphabets only."""
        if len(self.alphabet) != 2:
            raise ValueError("frequency_ratio is defined for 2-letter alphabets")
        a, b = self.alphabet
        emp = self.empirical_frequencies(depth)
        lim = self.limit_frequencies()
        e = emp[a] / emp[b] if emp[b] else float("inf")
        l = lim[a] / lim[b] if lim[b] else float("inf")
        return e, l


# canonical systems -------------------------------------------------------
FIBONACCI = SubstitutionSystem({"L": "LS", "S": "L"}, seed="L")
THUE_MORSE = SubstitutionSystem({"0": "01", "1": "10"}, seed="0")
PERIOD_DOUBLING = SubstitutionSystem({"a": "ab", "b": "aa"}, seed="a")


def report(sys: SubstitutionSystem, depth: int = 12) -> str:
    p = sys.pisot()
    char, why = sys.diffraction_character()
    lines = [
        f"rules            : {sys.rules}   seed={sys.seed!r}",
        f"word depth {depth:<3}  : len={len(sys.generate(depth))}, "
        f"prefix={sys.generate(depth)[:32]}...",
        f"matrix           : {sys.matrix().tolist()}",
        f"eigenvalues      : {np.round(p['eigenvalues'], 6).tolist()}",
        f"perron/det/uni   : lambda={p['perron']:.6f}  det={p['det']}  "
        f"unimodular={p['unimodular']}  primitive={p['primitive']}  "
        f"irreducible={p['irreducible']}",
        f"diffraction      : {char}",
        f"   because        {why}",
    ]
    if len(sys.alphabet) == 2:
        e, l = sys.frequency_ratio(depth)
        lines.append(
            f"freq ratio {sys.alphabet[0]}/{sys.alphabet[1]}   : "
            f"empirical={e:.6f}  limit={l:.6f}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    for s in (FIBONACCI, THUE_MORSE, PERIOD_DOUBLING):
        print(report(s))
        print("-" * 72)


# ---------------------------------------------------------------------------
# Word-complexity verification (added: Sturmian factor complexity)
# ---------------------------------------------------------------------------
def factor_complexity(word: str, n: int) -> int:
    """p(n) — the number of distinct factors (substrings) of length n.

    For a Sturmian word p(n) = n + 1 exactly, for every n >= 1; the Fibonacci
    word is the canonical Sturmian example. This is the sharpest cheap test
    that a decoded string is the intended message rather than plausible
    noise: a random binary string of the same length has p(n) approaching
    min(2^n, len - n + 1), so the two separate immediately. [L0]
    """
    if n <= 0 or n > len(word):
        return 0
    return len({word[i:i + n] for i in range(len(word) - n + 1)})


def sturmian_defect(word: str, nmax: int = 6) -> float:
    """Mean absolute deviation of p(n) from the Sturmian law p(n) = n + 1.

    Zero iff the word's complexity profile is Sturmian over 1..nmax. Used as
    the grammar verifier in the surrogate and adversarial controls: unlike a
    spectral statistic it is theorem-backed, so a phase-randomised surrogate
    cannot reproduce it by construction. [L0]
    """
    if len(word) < nmax + 2:
        return float(nmax)   # too short to be evidence either way
    return sum(abs(factor_complexity(word, n) - (n + 1))
               for n in range(1, nmax + 1)) / nmax
