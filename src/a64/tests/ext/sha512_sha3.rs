//! SHA-512 and SHA-3 run whole through `FEAT_SHA512` and `FEAT_SHA3`.

use super::*;

/// FIPS 180-4 4.2.3's SHA-512 constants: the first 64 bits of the
/// fractional parts of the cube roots of the first eighty primes. Computed
/// rather than typed in, so the test does not rest on eighty transcribed
/// constants; the first and last are checked against the standard's table.
fn k512() -> Vec<u64> {
    /// The cube of a value below 2^70, as four little-endian limbs.
    fn cube(x: u128) -> [u64; 4] {
        fn mul(a: &[u64], b: &[u64]) -> Vec<u64> {
            let mut out = alloc::vec![0u64; a.len() + b.len()];
            for (i, &ai) in a.iter().enumerate() {
                let mut carry = 0u128;
                for (j, &bj) in b.iter().enumerate() {
                    let t = u128::from(ai) * u128::from(bj) + u128::from(out[i + j]) + carry;
                    out[i + j] = t as u64;
                    carry = t >> 64;
                }
                out[i + b.len()] = carry as u64;
            }
            out
        }
        let limbs = [x as u64, (x >> 64) as u64];
        let c = mul(&mul(&limbs, &limbs), &limbs);
        [c[0], c[1], c[2], c[3]]
    }
    fn le(a: [u64; 4], b: [u64; 4]) -> bool {
        for i in (0..4).rev() {
            if a[i] != b[i] {
                return a[i] < b[i];
            }
        }
        true
    }
    let mut primes = Vec::new();
    let mut n = 2u64;
    while primes.len() < 80 {
        if (2..n)
            .take_while(|d| d * d <= n)
            .all(|d| !n.is_multiple_of(d))
        {
            primes.push(n);
        }
        n += 1;
    }
    primes
        .iter()
        .map(|&p| {
            // The largest x with x^3 <= p * 2^192 is floor(cbrt(p) * 2^64),
            // whose low 64 bits are the fractional part's.
            let target = [0, 0, 0, p];
            let (mut lo, mut hi) = (0u128, 1u128 << 70);
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if le(cube(mid), target) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo as u64
        })
        .collect()
}

fn pair(lo: u64, hi: u64) -> u128 {
    u128::from(lo) | (u128::from(hi) << 64)
}

/// FIPS 180-4 appendix C.1's SHA-512 of `"abc"`, one whole compression
/// through the instructions.
///
/// The register layout is worked out from the instructions' pseudocode
/// (DDI 0487 C7.2 "SHA512H", "SHA512H2"): `SHA512H Qt, Q[fg], V[de].2D`
/// with `Vt = [g + K1 + W1, h + K0 + W0]` (low half first) gives the two
/// rounds' `T1`, the first round's in the high half; `[c, d] + T1` is the
/// two new `e`s; and `SHA512H2 Qt, Q[cd], V[ab].2D` the two new `a`s. So the
/// state is four pairs `[a, b]`, `[c, d]`, `[e, f]`, `[g, h]` that move one
/// place every two rounds. The schedule is a ring of eight pairs, each new
/// one `SHA512SU1(SHA512SU0(M[j-8], M[j-7]), M[j-1], [W(2j-7), W(2j-6)])`.
#[test]
fn sha512_compresses_fips_180_4s_abc_through_the_instructions() {
    const KW: u32 = 20;
    const DE: u32 = 21;
    const FG: u32 = 22;
    const SCRATCH: u32 = 23;
    const KREG: u32 = 24;
    let ring = |j: u32| 8 + (j % 8);
    let k = k512();
    assert_eq!(k[0], 0x428a_2f98_d728_ae22, "FIPS 180-4 4.2.3's first K");
    assert_eq!(k[79], 0x6c44_198c_4a47_5817, "and its last");

    let init: [u64; 8] = [
        0x6a09_e667_f3bc_c908,
        0xbb67_ae85_84ca_a73b,
        0x3c6e_f372_fe94_f82b,
        0xa54f_f53a_5f1d_36f1,
        0x510e_527f_ade6_82d1,
        0x9b05_688c_2b3e_6c1f,
        0x1f83_d9ab_fb41_bd6b,
        0x5be0_cd19_137e_2179,
    ];
    let h = fp_core(Config::max(), &[]);
    let mut w = [0u64; 16];
    w[0] = 0x6162_6380_0000_0000;
    w[15] = 0x18;
    for j in 0..8u32 {
        let i = 2 * j as usize;
        h.cpu.set_v(ring(j), pair(w[i], w[i + 1]));
    }
    let (mut ab, mut cd, mut ef, mut gh) = (0u32, 1u32, 2u32, 3u32);
    let mut free = [4u32, 5u32];
    h.cpu.set_v(ab, pair(init[0], init[1]));
    h.cpu.set_v(cd, pair(init[2], init[3]));
    h.cpu.set_v(ef, pair(init[4], init[5]));
    h.cpu.set_v(gh, pair(init[6], init[7]));

    let mut pc = 0u64;
    for j in 0..40u32 {
        let mut code = Vec::new();
        if j >= 8 {
            let m = ring(j);
            code.push(sha512su0(m, ring(j + 1))); // M[j-8] in place, M[j-7]
            code.push(ext16(SCRATCH, ring(j + 4), ring(j + 5), 8)); // [W(2j-7), W(2j-6)]
            code.push(sha512_3(2, m, ring(j + 7), SCRATCH)); // SHA512SU1 with M[j-1]
        }
        let [t, e] = free;
        code.extend([
            add2d(KW, ring(j), KREG),
            ext16(t, KW, KW, 8),
            add2d(t, t, gh),
            ext16(DE, cd, ef, 8),
            ext16(FG, ef, gh, 8),
            sha512_3(0, t, FG, DE), // SHA512H
            add2d(e, cd, t),        // the two new e
            sha512_3(1, t, cd, ab), // SHA512H2
        ]);
        let i = 2 * j as usize;
        h.cpu.set_v(KREG, pair(k[i], k[i + 1]));
        run_at(&h, pc, &code);
        pc += 4 * code.len() as u64;
        free = [cd, gh];
        (ab, cd, ef, gh) = (t, ab, e, ef);
    }
    let mut digest = Vec::new();
    for reg in [ab, cd, ef, gh] {
        let v = h.cpu.v(reg);
        digest.push(v as u64);
        digest.push((v >> 64) as u64);
    }
    for (d, i) in digest.iter_mut().zip(init) {
        *d = d.wrapping_add(i);
    }
    assert_eq!(
        digest,
        [
            0xddaf_35a1_9361_7aba,
            0xcc41_7349_ae20_4131,
            0x12e6_fa4e_89a9_7ea2,
            0x0a9e_eee6_4b55_d39a,
            0x2192_992a_274f_c1a8,
            0x36ba_3c23_a3fe_ebbd,
            0x454d_4423_643c_e80e,
            0x2a9a_c94f_a54c_a49f,
        ]
    );
}

/// FIPS 202's SHA3-256 of `"abc"`, with every step of Keccak-f[1600] that
/// FEAT_SHA3 has an instruction for done by that instruction: θ's column
/// parities by `EOR3`, its `D` by `RAX1`, θ's application together with ρ's
/// rotation by `XAR`, χ by `BCAX`, ι by `EOR`; π is register numbering. The
/// test moves lanes between registers between steps, because the 1600-bit
/// state does not fit beside its temporaries in thirty-two registers one
/// lane wide; every bit of the arithmetic is the core's.
#[test]
fn sha3_256_hashes_fips_202s_abc_through_the_instructions() {
    // FIPS 202 algorithm 5 for the round constants, and 3.2.2 for the ρ
    // offsets, rather than two typed-in tables.
    let rc_bit = |t: u32| {
        if t.is_multiple_of(255) {
            return 1u64;
        }
        let mut r = 1u16;
        for _ in 0..(t % 255) {
            r <<= 1;
            let b8 = (r >> 8) & 1;
            r ^= b8 | (b8 << 4) | (b8 << 5) | (b8 << 6);
            r &= 0xff;
        }
        u64::from(r & 1)
    };
    let rc: Vec<u64> = (0..24)
        .map(|ir| (0..7).fold(0, |acc, j| acc | (rc_bit(j + 7 * ir) << ((1u32 << j) - 1))))
        .collect();
    assert_eq!(rc[0], 1);
    assert_eq!(rc[23], 0x8000_0000_8000_8008);
    let mut rho = [0u32; 25];
    let (mut x, mut y) = (1usize, 0usize);
    for t in 0..24u32 {
        rho[x + 5 * y] = ((t + 1) * (t + 2) / 2) % 64;
        (x, y) = (y, (2 * x + 3 * y) % 5);
    }

    // "abc" with SHA-3's domain bits and padding, in the 136-byte rate.
    let mut lanes = [0u64; 25];
    let mut bytes = [0u8; 136];
    bytes[..3].copy_from_slice(b"abc");
    bytes[3] = 0x06;
    bytes[135] |= 0x80;
    for (i, lane) in lanes.iter_mut().take(17).enumerate() {
        *lane = u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().expect("eight"));
    }

    let h = fp_core(Config::max(), &[]);
    let set = |regs: &[(u32, u64)]| {
        for &(r, v) in regs {
            h.cpu.set_v(r, u128::from(v));
        }
    };
    let get = |r: u32| h.cpu.v(r) as u64;
    for round in rc {
        // θ: C[x] = A[x,0] ^ .. ^ A[x,4], two EOR3s each, into V25+x.
        let all: Vec<(u32, u64)> = (0..25).map(|i| (i, lanes[i as usize])).collect();
        set(&all);
        let mut code = Vec::new();
        for x in 0..5 {
            code.push(four(false, 25 + x, x, x + 5, x + 10));
            code.push(four(false, 25 + x, 25 + x, x + 15, x + 20));
        }
        run_at(&h, 0x1000, &code);
        let c: Vec<(u32, u64)> = (0..5).map(|x| (x, get(25 + x))).collect();
        // D[x] = C[x-1] ^ ROL(C[x+1], 1), by RAX1 into V5+x.
        set(&c);
        let code: Vec<u32> = (0..5)
            .map(|x| sha512_3(3, 5 + x, (x + 4) % 5, (x + 1) % 5))
            .collect();
        run_at(&h, 0x2000, &code);
        let d: Vec<u64> = (0..5).map(|x| get(5 + x)).collect();
        // θ applied and ρ in one: B[y, 2x+3y] = ROL(A[x,y] ^ D[x], r[x,y]),
        // which is XAR's rotate right by 64 - r.
        let mut b = [0u64; 25];
        for (i, &lane) in lanes.iter().enumerate() {
            let (x, y) = (i % 5, i / 5);
            set(&[(2, lane), (3, d[x])]);
            run_at(&h, 0x3000, &[xar(1, 2, 3, (64 - rho[i]) % 64)]);
            b[y + 5 * ((2 * x + 3 * y) % 5)] = get(1);
        }
        // χ: A[x,y] = B[x,y] ^ (!B[x+1,y] & B[x+2,y]), which is
        // BCAX(Vn = B[x], Vm = B[x+2], Va = B[x+1]).
        let all: Vec<(u32, u64)> = (0..25).map(|i| (i, b[i as usize])).collect();
        set(&all);
        for y in 0..5u32 {
            let code: Vec<u32> = (0..5)
                .map(|x| {
                    four(
                        true,
                        25 + x,
                        x + 5 * y,
                        (x + 2) % 5 + 5 * y,
                        (x + 1) % 5 + 5 * y,
                    )
                })
                .collect();
            run_at(&h, 0x4000, &code);
            for x in 0..5 {
                lanes[(x + 5 * y) as usize] = get(25 + x);
            }
        }
        // ι.
        set(&[(0, lanes[0]), (31, round)]);
        run_at(&h, 0x5000, &[eor16(0, 0, 31)]);
        lanes[0] = get(0);
    }
    let digest: Vec<u8> = lanes[..4].iter().flat_map(|l| l.to_le_bytes()).collect();
    let mut want = block("3a985da74fe225b2045c172d6bd390bd")
        .to_le_bytes()
        .to_vec();
    want.extend(block("855f086e3e9d525b46bfe24511431532").to_le_bytes());
    assert_eq!(digest, want);
}

/// Both lanes, against the pseudocode, where the hash tests above use one.
#[test]
fn the_sha3_helpers_work_on_both_lanes() {
    let n = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128;
    let m = 0x8000_0000_0000_0001_7fff_ffff_ffff_fffeu128;
    let a = 0xffff_0000_ffff_0000_0f0f_0f0f_f0f0_f0f0u128;
    let h = fp_core(
        Config::max(),
        &[
            four(false, 3, 0, 1, 2),
            four(true, 4, 0, 1, 2),
            sha512_3(3, 5, 0, 1),
            xar(6, 0, 1, 63),
        ],
    );
    h.cpu.set_v(0, n);
    h.cpu.set_v(1, m);
    h.cpu.set_v(2, a);
    h.steps(4);
    assert_eq!(h.cpu.v(3), n ^ m ^ a);
    assert_eq!(h.cpu.v(4), n ^ (m & !a));
    // Each doubleword of m rotated left by one: the top bit wraps alone.
    assert_eq!(
        h.cpu.v(5),
        n ^ 0x0000_0000_0000_0003_ffff_ffff_ffff_fffcu128
    );
    let x = n ^ m;
    let want = pair(
        (x as u64).rotate_right(63),
        ((x >> 64) as u64).rotate_right(63),
    );
    assert_eq!(h.cpu.v(6), want);
}
