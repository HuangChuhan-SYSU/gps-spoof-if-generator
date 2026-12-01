"""GPS L1 NAV bits shared by the authentic and spoof copies of one PRN."""

import numpy as np

from .constants import GPS_PI, NAV_BIT_S, SUBFRAME_S


def _quantize(value, scale, n_bits, signed):
    raw = int(np.round(float(value) / scale))
    if signed:
        limit = 1 << (n_bits - 1)
        raw = int(np.clip(raw, -limit, limit - 1))
        if raw < 0:
            raw += 1 << n_bits
    else:
        raw = int(np.clip(raw, 0, (1 << n_bits) - 1))
    return raw


def _bits(value, n_bits):
    return [((int(value) >> (n_bits - 1 - i)) & 1) for i in range(n_bits)]


def _join(groups):
    bits = []
    for value, width in groups:
        bits.extend(_bits(value, width))
    if len(bits) != 24:
        raise RuntimeError(f"导航字必须是 24 个数据位，实际 {len(bits)}")
    return bits


def _parity(data_bits, d29_star, d30_star):
    """IS-GPS-200 parity. Returns 30 transmitted bits and the new D29/D30.

    Parity is computed on the source bits. Transmission then inverts those
    24 bits when the previous D30 is 1. The parity bits themselves are not
    inverted. This matches the check that restores the data before testing.
    """

    def xor_idx(indices):
        value = 0
        for index in indices:
            value ^= data_bits[index - 1]
        return value

    d25 = d29_star ^ xor_idx((1, 2, 3, 5, 6, 10, 11, 12, 13, 14, 17, 18, 20, 23))
    d26 = d30_star ^ xor_idx((2, 3, 4, 6, 7, 11, 12, 13, 14, 15, 18, 19, 21, 24))
    d27 = d29_star ^ xor_idx((1, 3, 4, 5, 7, 8, 12, 13, 14, 15, 16, 19, 20, 22))
    d28 = d30_star ^ xor_idx((2, 4, 5, 6, 8, 9, 13, 14, 15, 16, 17, 20, 21, 23))
    d29 = d30_star ^ xor_idx((1, 3, 5, 6, 7, 9, 10, 14, 15, 16, 17, 18, 21, 22, 24))
    d30 = d29_star ^ xor_idx((3, 5, 6, 8, 9, 10, 11, 13, 15, 19, 22, 23, 24))
    transmitted = [bit ^ d30_star for bit in data_bits] + [d25, d26, d27, d28, d29, d30]
    return transmitted, d29, d30


def _word(data_bits, state):
    word, d29, d30 = _parity(data_bits, state[0], state[1])
    state[0], state[1] = d29, d30
    return word


def _how(tow_count, subframe_id, state):
    return _word(
        _join(
            (
                (tow_count, 17),
                (0, 1),
                (0, 1),
                (subframe_id, 3),
                (0, 2),
            )
        ),
        state,
    )


def _tlm(state):
    return _word(_join(((0b10001011, 8), (0, 14), (0, 1), (0, 1))), state)


def _subframe_words(eph, t_sf, subframe_id, state):
    tow_count = int(round((t_sf + SUBFRAME_S) / SUBFRAME_S)) & 0x1FFFF
    pi = GPS_PI
    words = [_tlm(state), _how(tow_count, subframe_id, state)]
    if subframe_id == 1:
        data = [
            _join(((int(eph["weekNumber"]) % 1024, 10), (0, 2), (int(eph["accuracy"]), 4), (int(eph["health"]), 6), ((int(eph["IODC"]) >> 8) & 0x3, 2))),
            _join(((0, 1), (0, 23))),
            _join(((0, 24),)),
            _join(((0, 24),)),
            _join(((0, 16), (_quantize(eph["T_GD"], 2.0 ** -31, 8, True), 8))),
            _join(((int(eph["IODC"]) & 0xFF, 8), (_quantize(eph["t_oc"], 2.0 ** 4, 16, False), 16))),
            _join(((_quantize(eph["a_f2"], 2.0 ** -55, 8, True), 8), (_quantize(eph["a_f1"], 2.0 ** -43, 16, True), 16))),
            _join(((_quantize(eph["a_f0"], 2.0 ** -31, 22, True), 22), (0, 2))),
        ]
    elif subframe_id == 2:
        m0 = _quantize(eph["M_0"], 2.0 ** -31 * pi, 32, True)
        ecc = _quantize(eph["e"], 2.0 ** -33, 32, False)
        sqrt_a = _quantize(eph["sqrtA"], 2.0 ** -19, 32, False)
        data = [
            _join(((_quantize(eph["IODE_sf2"], 1.0, 8, False), 8), (_quantize(eph["C_rs"], 2.0 ** -5, 16, True), 16))),
            _join(((_quantize(eph["deltan"], 2.0 ** -43 * pi, 16, True), 16), ((m0 >> 24) & 0xFF, 8))),
            _join(((m0 & 0xFFFFFF, 24),)),
            _join(((_quantize(eph["C_uc"], 2.0 ** -29, 16, True), 16), ((ecc >> 24) & 0xFF, 8))),
            _join(((ecc & 0xFFFFFF, 24),)),
            _join(((_quantize(eph["C_us"], 2.0 ** -29, 16, True), 16), ((sqrt_a >> 24) & 0xFF, 8))),
            _join(((sqrt_a & 0xFFFFFF, 24),)),
            _join(((_quantize(eph["t_oe"], 2.0 ** 4, 16, False), 16), (0, 8))),
        ]
    elif subframe_id == 3:
        omega0 = _quantize(eph["omega_0"], 2.0 ** -31 * pi, 32, True)
        inc = _quantize(eph["i_0"], 2.0 ** -31 * pi, 32, True)
        omega = _quantize(eph["omega"], 2.0 ** -31 * pi, 32, True)
        data = [
            _join(((_quantize(eph["C_ic"], 2.0 ** -29, 16, True), 16), ((omega0 >> 24) & 0xFF, 8))),
            _join(((omega0 & 0xFFFFFF, 24),)),
            _join(((_quantize(eph["C_is"], 2.0 ** -29, 16, True), 16), ((inc >> 24) & 0xFF, 8))),
            _join(((inc & 0xFFFFFF, 24),)),
            _join(((_quantize(eph["C_rc"], 2.0 ** -5, 16, True), 16), ((omega >> 24) & 0xFF, 8))),
            _join(((omega & 0xFFFFFF, 24),)),
            _join(((_quantize(eph["omegaDot"], 2.0 ** -43 * pi, 24, True), 24),)),
            _join(((_quantize(eph["IODE_sf3"], 1.0, 8, False), 8), (_quantize(eph["iDot"], 2.0 ** -43 * pi, 14, True), 14), (0, 2))),
        ]
    else:
        data = [_join(((0, 24),)) for _ in range(8)]
    for bits in data:
        words.append(_word(bits, state))
    return words


def build_nav_bits(eph, tow_start, tow_end):
    """Transmitted 0/1 bits from ``tow_start`` through ``tow_end``, 50 bps.

    Subframe edges sit on multiples of 6 s. The authentic and spoof copies of
    one PRN index this same array.
    """
    requested = int(np.floor(tow_start / NAV_BIT_S)) - 2
    first_sf = int(np.floor((requested * NAV_BIT_S) / SUBFRAME_S)) * int(SUBFRAME_S)
    # The array starts on a subframe whose preceding parity state is defined as 0.
    start_bit = int(round(first_sf / NAV_BIT_S))
    end_bit = int(np.ceil(tow_end / NAV_BIT_S)) + 2
    bits = np.zeros(end_bit - start_bit + 1, dtype=np.int8)
    state = [0, 0]
    t_sf = first_sf
    while t_sf <= (end_bit + 1) * NAV_BIT_S:
        subframe_id = int(t_sf / SUBFRAME_S) % 5 + 1
        words = _subframe_words(eph, t_sf, subframe_id, state)
        flat = [bit for word in words for bit in word]
        bit_index = int(round(t_sf / NAV_BIT_S))
        for offset, bit in enumerate(flat):
            slot = bit_index + offset - start_bit
            if 0 <= slot < bits.size:
                bits[slot] = bit
        t_sf += SUBFRAME_S
    return {"bits": bits, "start_bit": start_bit}


def nav_signs(nav, t_tx):
    """Map transmit time to +/-1 data. Bit 0 is +1."""
    index = np.floor(np.asarray(t_tx) / NAV_BIT_S).astype(np.int64) - nav["start_bit"]
    index = np.clip(index, 0, nav["bits"].size - 1)
    return 1.0 - 2.0 * nav["bits"][index]


def undo_d30(bits_300, d30_star):
    """Polarity correction used by ``checkPhase.m``, for encoder tests."""
    corrected = []
    previous = d30_star
    for word in range(10):
        chunk = list(bits_300[word * 30 : (word + 1) * 30])
        if previous:
            chunk[:24] = [bit ^ 1 for bit in chunk[:24]]
        corrected.extend(chunk)
        previous = chunk[29]
    return corrected


def bits_to_int(bits, signed=False):
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    if signed and bits and bits[0]:
        value -= 1 << len(bits)
    return value
