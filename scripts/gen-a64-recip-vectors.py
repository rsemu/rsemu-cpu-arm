#!/usr/bin/env python3
"""Reference vectors for the A64 reciprocal family and FCVTXN.

A transliteration of the Arm ARM (DDI 0487) shared pseudocode into exact
rational arithmetic: FPUnpack, FPRound (FPRoundBase, with round-to-odd),
FPProcessNaN(s), RecipEstimate, RecipSqrtEstimate, FPRecipEstimate,
FPRSqrtEstimate, FPRecpX, FPRecipStepFused, FPRSqrtStepFused and FPConvert
with FPRounding_ODD. FEAT_AFP and FEAT_RPRES are absent (FPCR.AH = 0), and no
floating-point exception is trapped.

It shares no code and no method with the core: the steps there are a fused
multiply-add in software IEEE-754, here they are fractions rounded once by
FPRound.

Usage: gen-a64-recip-vectors.py [--full] > vectors.txt

Each line is `kind prec fpcr a b result fpsr`, all hexadecimal:
  kind  0 FRECPE, 1 FRSQRTE, 2 FRECPX, 3 FRECPS, 4 FRSQRTS, 5 FCVTXN
  prec  1 half, 2 single, 3 double (FCVTXN: the source, 3)
  fpsr  the cumulative bits the operation sets
Without --full it prints the subset `src/a64/tests/recip.rs` carries; with it,
the corpus that file's ignored test reads from RSEMU_A64_RECIP_VECTORS.
"""

import random
import sys
from fractions import Fraction

IOC, DZC, OFC, UFC, IXC, IDC = 1, 2, 4, 8, 0x10, 0x80
RMODE_SHIFT, FZ, DN, FZ16 = 22, 1 << 24, 1 << 25, 1 << 19
TIEEVEN, POSINF, NEGINF, ZERO, ODD = range(5)
RMODES = [TIEEVEN, POSINF, NEGINF, ZERO]  # FPCR.RMode order

FMT = {1: (16, 5, 10), 2: (32, 8, 23), 3: (64, 11, 52)}  # N, E, F


class Fp:
    def __init__(self, fpcr):
        self.fpcr = fpcr
        self.fpsr = 0

    def fz(self, prec):
        return bool(self.fpcr & (FZ16 if prec == 1 else FZ))

    def rounding(self):
        return RMODES[(self.fpcr >> RMODE_SHIFT) & 3]

    def dn(self):
        return bool(self.fpcr & DN)

    # FPUnpack: (type, sign, value)
    def unpack(self, prec, bits):
        n, e, f = FMT[prec]
        sign = bits >> (n - 1)
        exp = (bits >> f) & ((1 << e) - 1)
        frac = bits & ((1 << f) - 1)
        bias = (1 << (e - 1)) - 1
        if exp == 0:
            if frac == 0:
                return "zero", sign, Fraction(0)
            if self.fz(prec):
                if prec != 1:
                    self.fpsr |= IDC
                return "zero", sign, Fraction(0)
            value = Fraction(frac, 1 << f) * Fraction(2) ** (1 - bias)
            kind = "denormal"
        elif exp == (1 << e) - 1:
            if frac == 0:
                return "inf", sign, None
            return ("qnan" if frac >> (f - 1) else "snan"), sign, None
        else:
            value = (1 + Fraction(frac, 1 << f)) * Fraction(2) ** (exp - bias)
            kind = "nonzero"
        return kind, sign, -value if sign else value

    def default_nan(self, prec):
        n, e, f = FMT[prec]
        return (((1 << e) - 1) << f) | (1 << (f - 1))

    def process_nan(self, prec, kind, bits):
        n, e, f = FMT[prec]
        if kind == "snan":
            self.fpsr |= IOC
            bits |= 1 << (f - 1)
        if self.dn():
            return self.default_nan(prec)
        return bits

    def process_nans(self, prec, k1, k2, op1, op2):
        for want in ("snan", "qnan"):
            for kind, bits in ((k1, op1), (k2, op2)):
                if kind == want:
                    return self.process_nan(prec, kind, bits)
        return None

    def inf(self, prec, sign):
        n, e, f = FMT[prec]
        return (sign << (n - 1)) | (((1 << e) - 1) << f)

    def zero(self, prec, sign):
        return sign << (FMT[prec][0] - 1)

    def max_normal(self, prec, sign):
        return self.inf(prec, sign) - 1

    # FPRoundBase
    def round(self, prec, op, rounding):
        n, e, f = FMT[prec]
        assert op != 0
        minimum_exp = 2 - (1 << (e - 1))
        sign = 1 if op < 0 else 0
        mantissa = abs(op)
        exponent = 0
        while mantissa < 1:
            mantissa *= 2
            exponent -= 1
        while mantissa >= 2:
            mantissa /= 2
            exponent += 1
        if self.fz(prec) and exponent < minimum_exp:
            self.fpsr |= UFC
            return self.zero(prec, sign)
        biased_exp = max(exponent - minimum_exp + 1, 0)
        if biased_exp == 0:
            mantissa = mantissa / Fraction(2) ** (minimum_exp - exponent)
        scaled = mantissa * (1 << f)
        int_mant = scaled.numerator // scaled.denominator
        error = scaled - int_mant
        if biased_exp == 0 and error != 0:
            self.fpsr |= UFC
        half = Fraction(1, 2)
        if rounding == TIEEVEN:
            round_up = error > half or (error == half and int_mant & 1)
            overflow_to_inf = True
        elif rounding == POSINF:
            round_up = error != 0 and sign == 0
            overflow_to_inf = sign == 0
        elif rounding == NEGINF:
            round_up = error != 0 and sign == 1
            overflow_to_inf = sign == 1
        else:
            round_up = False
            overflow_to_inf = False
        if round_up:
            int_mant += 1
            if int_mant == 1 << f:
                biased_exp = 1
            if int_mant == 1 << (f + 1):
                biased_exp += 1
                int_mant //= 2
        if error != 0 and rounding == ODD:
            int_mant |= 1
        if biased_exp >= (1 << e) - 1:
            result = self.inf(prec, sign) if overflow_to_inf else self.max_normal(prec, sign)
            self.fpsr |= OFC
            error = 1
        else:
            result = (sign << (n - 1)) | (biased_exp << f) | (int_mant & ((1 << f) - 1))
        if error != 0:
            self.fpsr |= IXC
        return result


def recip_estimate_int(a):
    a = a * 2 + 1
    b = (1 << 19) // a
    return (b + 1) // 2


def rsqrt_estimate_int(a):
    if a < 256:
        a = a * 2 + 1
    else:
        a = (a >> 1) << 1
        a = (a + 1) * 2
    b = 512
    while a * (b + 1) * (b + 1) < (1 << 28):
        b += 1
    return (b + 1) // 2


def frecpe(fp, prec, op):
    n, e, f = FMT[prec]
    kind, sign, value = fp.unpack(prec, op)
    bias = (1 << (e - 1)) - 1
    if kind in ("snan", "qnan"):
        return fp.process_nan(prec, kind, op)
    if kind == "inf":
        return fp.zero(prec, sign)
    if kind == "zero":
        fp.fpsr |= DZC
        return fp.inf(prec, sign)
    if abs(value) < Fraction(2) ** -(bias + 1):
        rm = fp.rounding()
        to_inf = {TIEEVEN: True, POSINF: sign == 0, NEGINF: sign == 1, ZERO: False}[rm]
        fp.fpsr |= OFC | IXC
        return fp.inf(prec, sign) if to_inf else fp.max_normal(prec, sign)
    if fp.fz(prec) and abs(value) >= Fraction(2) ** (bias - 1):
        fp.fpsr |= UFC
        return fp.zero(prec, sign)
    fraction = (op & ((1 << f) - 1)) << (52 - f)
    exp = (op >> f) & ((1 << e) - 1)
    m52 = (1 << 52) - 1
    if exp == 0:
        if fraction >> 51 == 0:
            exp = -1
            fraction = (fraction << 2) & m52
        else:
            fraction = (fraction << 1) & m52
    scaled = (1 << 8) | (fraction >> 44)
    result_exp = 2 * bias - 1 - exp
    estimate = recip_estimate_int(scaled)
    fraction = (estimate & 0xFF) << 44
    if result_exp == 0:
        fraction = (1 << 51) | (fraction >> 1)
    elif result_exp == -1:
        fraction = (1 << 50) | (fraction >> 2)
        result_exp = 0
    return (sign << (n - 1)) | (result_exp << f) | (fraction >> (52 - f))


def frsqrte(fp, prec, op):
    n, e, f = FMT[prec]
    kind, sign, value = fp.unpack(prec, op)
    bias = (1 << (e - 1)) - 1
    if kind in ("snan", "qnan"):
        return fp.process_nan(prec, kind, op)
    if kind == "zero":
        fp.fpsr |= DZC
        return fp.inf(prec, sign)
    if sign == 1:
        fp.fpsr |= IOC
        return fp.default_nan(prec)
    if kind == "inf":
        return fp.zero(prec, 0)
    fraction = (op & ((1 << f) - 1)) << (52 - f)
    exp = (op >> f) & ((1 << e) - 1)
    m52 = (1 << 52) - 1
    if exp == 0:
        while fraction >> 51 == 0:
            fraction = (fraction << 1) & m52
            exp -= 1
        fraction = (fraction << 1) & m52
    if exp & 1 == 0:
        scaled = (1 << 8) | (fraction >> 44)
    else:
        scaled = (1 << 7) | (fraction >> 45)
    result_exp = (3 * bias - 1 - exp) // 2
    estimate = rsqrt_estimate_int(scaled)
    return (result_exp << f) | ((estimate & 0xFF) << (f - 8))


def frecpx(fp, prec, op):
    n, e, f = FMT[prec]
    kind, sign, value = fp.unpack(prec, op)
    if kind in ("snan", "qnan"):
        return fp.process_nan(prec, kind, op)
    exp = (op >> f) & ((1 << e) - 1)
    out = (1 << e) - 2 if exp == 0 else ~exp & ((1 << e) - 1)
    return (sign << (n - 1)) | (out << f)


def step(fp, prec, op1, op2, rsqrt):
    n, e, f = FMT[prec]
    op1 ^= 1 << (n - 1)
    k1, s1, v1 = fp.unpack(prec, op1)
    k2, s2, v2 = fp.unpack(prec, op2)
    nan = fp.process_nans(prec, k1, k2, op1, op2)
    if nan is not None:
        return nan
    bias = (1 << (e - 1)) - 1
    inf1, inf2 = k1 == "inf", k2 == "inf"
    zero1, zero2 = k1 == "zero", k2 == "zero"
    if (inf1 and zero2) or (zero1 and inf2):
        # FPOnePointFive('0') or FPTwo('0')
        if rsqrt:
            return (bias << f) | (1 << (f - 1))
        return (bias + 1) << f
    if inf1 or inf2:
        return fp.inf(prec, s1 ^ s2)
    value = (3 + v1 * v2) / 2 if rsqrt else 2 + v1 * v2
    if value == 0:
        return fp.zero(prec, 1 if fp.rounding() == NEGINF else 0)
    return fp.round(prec, value, fp.rounding())


def fcvtxn(fp, op):
    kind, sign, value = fp.unpack(3, op)
    if kind in ("snan", "qnan"):
        if kind == "snan":
            fp.fpsr |= IOC
        if fp.dn():
            return fp.default_nan(2)
        # FPConvertNaN: the sign, a quiet single, the top fraction bits.
        return (sign << 31) | 0x7FC00000 | ((op >> 29) & 0x3FFFFF)
    if kind == "inf":
        return fp.inf(2, sign)
    if kind == "zero":
        return fp.zero(2, sign)
    return fp.round(2, value, ODD)


def check_estimates():
    """The integer rules against real arithmetic: within one unit of the
    last of the nine bits, over the whole domain."""
    for a in range(256, 512):
        est = recip_estimate_int(a)
        assert 256 <= est < 512
        exact = Fraction(512 * 256 * 2, 2 * a + 1)  # 1/x scaled by 256
        assert abs(est - exact) <= 1, (a, est)
    for a in range(128, 512):
        est = rsqrt_estimate_int(a)
        assert 256 <= est < 512
        # est/256 ~ 1/sqrt(x), x the interval a names: est^2 * x within 2%.
        x = Fraction(2 * a + 1, 1024) if a < 256 else Fraction((a | 1) * 2 + 0, 1024)
        sq = Fraction(est * est, 65536) * x
        assert Fraction(97, 100) < sq < Fraction(103, 100), (a, est, float(sq))


def edges(prec):
    n, e, f = FMT[prec]
    top = (1 << e) - 1
    sign = 1 << (n - 1)
    frac_max = (1 << f) - 1
    out = [
        0,  # zero
        1,  # least subnormal
        2,
        (1 << (f - 2)) - 1,  # just below the FRECPE overflow boundary
        1 << (f - 2),  # on it
        (1 << (f - 2)) + 1,
        (1 << (f - 1)) - 1,
        1 << (f - 1),  # top fraction bit set
        frac_max,  # largest subnormal
        1 << f,  # least normal
        (1 << f) + 1,
        (2 << f),
        (2 << f) | frac_max,
        ((top >> 1) - 1) << f,  # 0.5
        (top >> 1) << f,  # 1.0
        ((top >> 1) << f) | (1 << (f - 1)),  # 1.5
        ((top >> 1) << f) | frac_max,
        ((top >> 1) + 1) << f,  # 2.0
        (((top >> 1) + 1) << f) | (1 << (f - 1)),  # 3.0
        ((top >> 1) + 2) << f,  # 4.0
        (top - 3) << f,  # 2^(bias-2)
        ((top - 3) << f) | frac_max,
        (top - 2) << f,  # 2^(bias-1): the FZ underflow boundary
        ((top - 2) << f) | 1,
        (top - 1) << f,  # 2^bias
        ((top - 1) << f) | frac_max,  # largest normal
        top << f,  # infinity
        (top << f) | 1,  # signalling NaN
        (top << f) | (1 << (f - 2)) | 5,
        (top << f) | (1 << (f - 1)),  # default NaN
        (top << f) | (1 << (f - 1)) | 0x2A,  # quiet NaN with a payload
    ]
    # Every estimate-table boundary: the top eight fraction bits, at both
    # exponent parities, with the bits below all clear and all set.
    for parity in (0, 1):
        exp = (top >> 1) + parity
        for idx in (0, 1, 0x7F, 0x80, 0xFE, 0xFF):
            base = (exp << f) | (idx << (f - 8))
            out += [base, base | ((1 << (f - 8)) - 1)]
    return out + [v | sign for v in out]


def rand_bits(rng, prec):
    n, e, f = FMT[prec]
    top = (1 << e) - 1
    choice = rng.randrange(8)
    if choice == 0:
        exp = 0
    elif choice == 1:
        exp = rng.choice([1, 2, top - 1, top - 2, top - 3])
    elif choice == 2:
        exp = (top >> 1) + rng.randrange(-3, 4)
    else:
        exp = rng.randrange(top + 1 if choice == 3 else top)
    frac = rng.getrandbits(f)
    if rng.randrange(4) == 0:
        frac &= rng.getrandbits(f)
    if rng.randrange(8) == 0:
        frac = rng.choice([0, 1, (1 << f) - 1, 1 << (f - 1)])
    return (rng.getrandbits(1) << (n - 1)) | (exp << f) | frac


def fpcrs(full):
    out = []
    for rm in range(4):
        for fz in (0, FZ | FZ16):
            for dn in (0, DN):
                out.append((rm << RMODE_SHIFT) | fz | dn)
    if full:
        return out
    # Nearest, plain and flushing; each directed mode with one of the other
    # two controls or both.
    return [out[0], out[2], out[4 + 1], out[8 + 2], out[12 + 3]]


def main():
    full = "--full" in sys.argv
    check_estimates()
    rng = random.Random(0x5EED_A64)
    lines = []

    def emit(kind, prec, fpcr, a, b):
        fp = Fp(fpcr)
        if kind == 0:
            r = frecpe(fp, prec, a)
        elif kind == 1:
            r = frsqrte(fp, prec, a)
        elif kind == 2:
            r = frecpx(fp, prec, a)
        elif kind in (3, 4):
            r = step(fp, prec, a, b, kind == 4)
        else:
            r = fcvtxn(fp, a)
        lines.append(f"{kind:x} {prec:x} {fpcr:x} {a:x} {b:x} {r:x} {fp.fpsr:x}")

    for prec in (1, 2, 3):
        ed = edges(prec)
        n_rand = 4000 if full else 3
        for fpcr in fpcrs(full):
            unary = ed if full else rng.sample(ed, 6)
            for kind in (0, 1, 2):
                for a in unary:
                    emit(kind, prec, fpcr, a, 0)
                for _ in range(n_rand):
                    emit(kind, prec, fpcr, rand_bits(rng, prec), 0)
            pairs = [(a, b) for a in ed for b in ed] if full else []
            pairs += [(rng.choice(ed), rng.choice(ed)) for _ in range(5)]
            for kind in (3, 4):
                for a, b in pairs:
                    emit(kind, prec, fpcr, a, b)
                for i in range(n_rand):
                    a = rand_bits(rng, prec)
                    b = rand_bits(rng, prec)
                    if i % 3 == 0:
                        # A product near the constant, so the sum cancels:
                        # b ~ c / a for c in {2, 3}, which is where the one
                        # rounding (and FRSQRTS's halving) is decided.
                        k1, s1, v1 = Fp(0).unpack(prec, a)
                        if k1 in ("nonzero", "denormal"):
                            target = Fraction(3 if kind == 4 else 2) / v1
                            b = Fp(0).round(prec, target, rng.choice(RMODES))
                            b ^= rng.getrandbits(2) & rng.getrandbits(2)
                    emit(kind, prec, fpcr, a, b)
    # FCVTXN: doubles around every single-precision boundary.
    d = edges(3)
    for exp in (1023 - 150, 1023 - 149, 1023 - 127, 1023 - 126, 1023, 1023 + 127, 1023 + 128):
        for frac in (0, 1, 1 << 28, 1 << 29, (1 << 29) - 1, (1 << 29) + 1, (1 << 52) - 1,
                     ((1 << 23) - 1) << 29, (((1 << 23) - 1) << 29) | 1):
            d += [(exp << 52) | frac, (1 << 63) | (exp << 52) | frac]
    for fpcr in fpcrs(full):
        for a in (d if full else rng.sample(d, 12)):
            emit(5, 3, fpcr, a, 0)
        for _ in range(4000 if full else 4):
            a = rand_bits(rng, 3)
            if rng.randrange(2):
                # Inside single precision's exponent range.
                exp = 1023 + rng.randrange(-155, 130)
                a = (a & ~(0x7FF << 52)) | (exp << 52)
            emit(5, 3, fpcr, a, 0)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
