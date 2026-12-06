"""PCG32 (XSH-RR 64/32), stored in the game state.

Pure functional API: every draw returns (value, new_rng); the old Rng is
never mutated. Reference: https://www.pcg-random.org/ (pcg32_random_r,
pcg32_srandom_r, pcg32_boundedrand_r). Probabilities are integer ratios,
never floats.
"""

from dataclasses import dataclass

from duelab.core.intmath import U32_MASK, U64_MASK, mod

_MULT = 6364136223846793005


@dataclass(frozen=True, slots=True)
class Rng:
    state: int  # u64
    inc: int  # u64, always odd


def _advance(state: int, inc: int) -> int:
    return (state * _MULT + inc) & U64_MASK


def _output(state: int) -> int:
    xorshifted = (((state >> 18) ^ state) >> 27) & U32_MASK
    rot = state >> 59
    return ((xorshifted >> rot) | (xorshifted << ((-rot) & 31))) & U32_MASK


def seed(initstate: int, initseq: int = 54) -> Rng:
    """Same as pcg32_srandom_r(initstate, initseq)."""
    inc = ((initseq << 1) | 1) & U64_MASK
    state = _advance(0, inc)
    state = (state + initstate) & U64_MASK
    state = _advance(state, inc)
    return Rng(state, inc)


def next_u32(rng: Rng) -> tuple[int, Rng]:
    value = _output(rng.state)
    return value, Rng(_advance(rng.state, rng.inc), rng.inc)


def below(rng: Rng, n: int) -> tuple[int, Rng]:
    """Uniform int in [0, n) without modulo bias (pcg32_boundedrand_r)."""
    if not 0 < n <= U32_MASK + 1:
        raise ValueError(f"bound out of range: {n}")
    threshold = mod(U32_MASK + 1 - n, n)
    while True:
        r, rng = next_u32(rng)
        if r >= threshold:
            return mod(r, n), rng


def chance(rng: Rng, num: int, den: int) -> tuple[bool, Rng]:
    """True with probability num/den, e.g. chance(rng, 600, 1000) for 0.6."""
    if not 0 <= num <= den:
        raise ValueError(f"bad probability {num}/{den}")
    r, rng = below(rng, den)
    return r < num, rng