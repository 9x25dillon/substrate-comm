"""
bootstrap.py — a code that teaches its own grammar.

Three nested layers, each verifiable from the one below:
  L1 ALPHABET — establish that there are exactly k symbol classes, by counting.
                Framed by a prime-cardinality preamble (Arecibo's trick: a
                prime count cannot be mistaken for a raster/rhythm artefact).
  L2 SYNTAX   — demonstrate the substitution rule by exhibiting one inflation
                step per letter (seed -> sigma(seed) -> sigma^2(seed)); the
                receiver infers the rule by aligning consecutive rows.
  L3 PAYLOAD  — the depth-n word. It is *self-verifying*: the receiver
                regenerates it from the rule inferred in L2 and checks
                equality. A payload that does not regenerate is rejected.

Only three serious prior attempts exist (Pioneer plaque, Arecibo 1974,
Lincos), all pre-1975 and none tested on a naive subject; the human trial
protocol below is specified so that gap can be closed. [protocol is L2]
"""
from __future__ import annotations

from dataclasses import dataclass

from .symbols import SubstitutionSystem


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


@dataclass
class BootstrapCode:
    system: SubstitutionSystem
    depth: int = 8
    preamble_prime: int = 5      # a prime count of framing ticks

    def layer1_alphabet(self) -> list[str]:
        """Each symbol shown in isolation, `preamble_prime` times, so the
        receiver counts k distinct classes. Returns one block per symbol."""
        assert _is_prime(self.preamble_prime)
        return [sym * self.preamble_prime for sym in self.system.alphabet]

    def layer2_syntax(self) -> list[str]:
        """One inflation ladder per seed letter: [a, sigma(a), sigma^2(a)].
        Aligning the rows reveals the rule (each letter -> its image)."""
        ladders = []
        for a in self.system.alphabet:
            row = a
            rung = [row]
            for _ in range(2):
                row = "".join(self.system.rules[c] for c in row)
                rung.append(row)
            ladders.append(rung)
        return ["|".join(r) for r in ladders]

    def layer3_payload(self) -> str:
        return self.system.generate(self.depth)

    # ---- receiver side: infer the rule, then verify the payload --------
    @staticmethod
    def infer_rule(layer2: list[str]) -> dict[str, str]:
        """Recover sigma from the ladders: the first rung is the letter, the
        second rung is its image."""
        rules = {}
        for ladder in layer2:
            rungs = ladder.split("|")
            rules[rungs[0]] = rungs[1]
        return rules

    def self_check(self) -> dict:
        """Prove each layer is verifiable from the one below."""
        l1 = self.layer1_alphabet()
        l2 = self.layer2_syntax()
        l3 = self.layer3_payload()

        # L1 -> alphabet cardinality by counting distinct blocks
        k_seen = len({block[0] for block in l1})
        alphabet_ok = k_seen == len(self.system.alphabet)

        # L2 -> rule; L3 must regenerate from it
        inferred = self.infer_rule(l2)
        seed = self.system.seed
        regen = seed
        for _ in range(self.depth):
            regen = "".join(inferred[c] for c in regen)
        payload_ok = regen == l3

        return {
            "layer1_blocks": l1,
            "layer1_alphabet_recovered": sorted({b[0] for b in l1}),
            "layer1_ok": alphabet_ok,
            "layer2_ladders": l2,
            "inferred_rule": inferred,
            "rule_matches": inferred == self.system.rules,
            "layer3_len": len(l3),
            "payload_regenerates_from_inferred_rule": payload_ok,
            "all_layers_verified": alphabet_ok and payload_ok,
        }


HUMAN_TRIAL_PROTOCOL = """\
HUMAN TRIAL PROTOCOL  [status: L2, unrun — specified, not demonstrated]

Objective: measure whether a naive subject can decode the grammar from the
signal alone, and how long it takes. Primary endpoint: time-to-first-correct
continuation of the sequence (subject predicts the next 8 symbols with 100%
accuracy). Secondary: rule stated in words.

Subjects: N = 20, naive (no crystallography / no formal-language background),
pre-screened out if they recognise the Fibonacci word by sight.

Materials: the three layers rendered in ONE medium the subject has never been
told the meaning of (default: acoustic — two tones, gap-framed). No legend,
no natural-language instruction beyond "find the rule and continue it."

Procedure:
  1. Present L1 (alphabet) on a loop for up to 5 min. Record when the subject
     reports "two kinds of things."
  2. Present L2 (three inflation ladders). Record when the subject can state
     or demonstrate the mapping A->image for every letter.
  3. Present L3 (payload). Ask for the next 8 symbols. Score against ground
     truth.

Metrics: t1 (alphabet), t2 (syntax), t3 (first correct continuation);
per-subject success flag; inter-subject variance.

Controls:
  - Scrambled arm: 1 in 4 subjects receives a length- and frequency-matched
    RANDOM sequence (same symbol statistics, no substitution structure).
    Success in the scrambled arm above chance would indicate the experimenter
    is cueing, not the code teaching.
  - Chance baseline for "next 8 symbols" at the empirical letter frequency is
    p ~= max(f_L, f_S)^8; for Fibonacci ~0.618^8 ~= 0.021, so a single correct
    8-symbol continuation is already p < 0.05 per subject.

Falsifier for the bootstrap claim: if median t2 is not finite (subjects cannot
infer the rule from L2 within the session) across the cohort, the code does
NOT teach its own grammar and the self-bootstrapping claim is rejected.
"""


if __name__ == "__main__":
    from .symbols import FIBONACCI
    bc = BootstrapCode(FIBONACCI, depth=8)
    chk = bc.self_check()
    print("layer 1 blocks           :", chk["layer1_blocks"])
    print("alphabet recovered       :", chk["layer1_alphabet_recovered"],
          "ok=", chk["layer1_ok"])
    print("layer 2 ladders          :", chk["layer2_ladders"])
    print("rule inferred from L2     :", chk["inferred_rule"],
          "matches=", chk["rule_matches"])
    print("payload regenerates       :", chk["payload_regenerates_from_inferred_rule"],
          f"(len {chk['layer3_len']})")
    print("ALL LAYERS VERIFIED       :", chk["all_layers_verified"])
