"""The only place in the core where integer division happens.

Semantics are fixed explicitly so the C# port can mirror them:
- divisor must be positive;
- `div` rounds toward negative infinity (Python `//`; C# needs a helper,
  its `/` truncates toward zero);
- `mod` result is always in [0, b) (Python `%`; C# `%` can be negative).
"""

U32_MASK = 0xFFFFFFFF
U64_MASK = 0xFFFFFFFFFFFFFFFF


def div(a: int, b: int) -> int:
    if b <= 0:
        raise ValueError(f"divisor must be positive, got {b}")
    return a // b


def mod(a: int, b: int) -> int:
    if b <= 0:
        raise ValueError(f"divisor must be positive, got {b}")
    return a % b


def clamp(x: int, lo: int, hi: int) -> int:
    if lo > hi:
        raise ValueError(f"empty range [{lo}, {hi}]")
    return lo if x < lo else hi if x > hi else x