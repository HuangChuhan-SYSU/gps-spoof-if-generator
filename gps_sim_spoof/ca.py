"""GPS L1 C/A codes, same shift-register convention as generateCAcode.m."""

import numpy as np

# G2 delay used by SoftGNSS generateCAcode.m (PRN 1..32).
G2_SHIFT = np.array(
    [
        5, 6, 7, 8, 17, 18, 139, 140, 141, 251,
        252, 254, 255, 256, 257, 258, 469, 470, 471, 472,
        473, 474, 509, 512, 513, 514, 515, 516, 859, 860,
        861, 862,
    ],
    dtype=int,
)


def _lfsr(taps):
    reg = -np.ones(10, dtype=int)
    out = np.empty(1023, dtype=int)
    for i in range(1023):
        out[i] = reg[9]
        save = 1
        for tap in taps:
            save *= reg[tap]
        reg[1:] = reg[:-1]
        reg[0] = save
    return out


def generate_ca_code(prn):
    """Return length-1023 chips in {+1, -1}, PRN numbered from 1."""
    if not 1 <= int(prn) <= 32:
        raise ValueError(f"PRN out of range: {prn}")
    g1 = _lfsr((2, 9))
    g2 = _lfsr((1, 2, 5, 7, 8, 9))
    shift = int(G2_SHIFT[int(prn) - 1])
    g2 = np.concatenate([g2[1023 - shift :], g2[: 1023 - shift]])
    return (-(g1 * g2)).astype(np.float64)


def sample_ca(code, chips):
    """Linear interpolation of a periodic C/A code. ``chips`` may be an array."""
    x = np.mod(chips, 1023.0)
    i0 = np.floor(x).astype(np.int32)
    frac = x - i0
    i1 = (i0 + 1) % 1023
    return code[i0] * (1.0 - frac) + code[i1] * frac
