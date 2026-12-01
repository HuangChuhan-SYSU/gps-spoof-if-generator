"""Float I/Q to interleaved little-endian int16, with reserved peak headroom."""

import numpy as np

from .constants import DEFAULT_CLIP_LIMIT, DEFAULT_HEADROOM_DB, INT16_FULL_SCALE


def target_peak(headroom_db):
    return INT16_FULL_SCALE * 10.0 ** (-float(headroom_db) / 20.0)


def quantize_iq(samples, headroom_db=DEFAULT_HEADROOM_DB, clip_limit=DEFAULT_CLIP_LIMIT, gain=None):
    """Quantize complex samples to interleaved int16.

    With ``gain`` omitted, the larger of |I| and |Q| is placed ``headroom_db``
    below full scale. If the clipped-sample fraction exceeds ``clip_limit``,
    the gain is halved and quantization is repeated.
    """
    real = np.real(samples).astype(np.float64, copy=False)
    imag = np.imag(samples).astype(np.float64, copy=False)
    if gain is None:
        peak = 0.0
        if real.size:
            peak = max(float(np.max(np.abs(real))), float(np.max(np.abs(imag))))
        gain = 0.0 if peak == 0.0 else target_peak(headroom_db) / peak
    gain = float(gain)
    i16 = np.zeros(real.shape, dtype=np.int16)
    q16 = np.zeros(imag.shape, dtype=np.int16)
    clip_fraction = 0.0
    for _ in range(8):
        scaled_i = real * gain
        scaled_q = imag * gain
        clipped = (np.abs(scaled_i) > INT16_FULL_SCALE) | (np.abs(scaled_q) > INT16_FULL_SCALE)
        clip_fraction = float(np.mean(clipped)) if clipped.size else 0.0
        i16 = np.clip(np.rint(scaled_i), -32768, 32767).astype(np.int16)
        q16 = np.clip(np.rint(scaled_q), -32768, 32767).astype(np.int16)
        if clip_fraction <= clip_limit:
            break
        gain *= 0.5
    interleaved = np.empty(i16.size * 2, dtype="<i2")
    interleaved[0::2] = i16
    interleaved[1::2] = q16
    peak_out = 0.0
    if i16.size:
        peak_out = float(max(np.max(np.abs(i16.astype(np.int32))), np.max(np.abs(q16.astype(np.int32)))))
    headroom = 20.0 * np.log10(INT16_FULL_SCALE / peak_out) if peak_out > 0.0 else float("inf")
    return {
        "iq": interleaved,
        "gain": float(gain),
        "clip_fraction": clip_fraction,
        "peak_abs": peak_out,
        "headroom_db": headroom,
    }


def scale_block(samples, gain):
    """Quantize one block with a gain already chosen for the whole file."""
    real = np.real(samples)
    imag = np.imag(samples)
    scaled_i = np.asarray(real, dtype=np.float64) * gain
    scaled_q = np.asarray(imag, dtype=np.float64) * gain
    clipped = int(np.count_nonzero((np.abs(scaled_i) > INT16_FULL_SCALE) | (np.abs(scaled_q) > INT16_FULL_SCALE)))
    interleaved = np.empty(scaled_i.size * 2, dtype="<i2")
    interleaved[0::2] = np.clip(np.rint(scaled_i), -32768, 32767).astype(np.int16)
    interleaved[1::2] = np.clip(np.rint(scaled_q), -32768, 32767).astype(np.int16)
    return interleaved, clipped
