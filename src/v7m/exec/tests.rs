use super::super::Arch;
use super::*;

/// The memo answers what the decoder answers, for every sixteen-bit
/// encoding and a spread of thirty-two-bit ones, on a miss, on a hit and
/// after the slot has been taken by something else and taken back.
#[test]
fn the_decode_memo_returns_what_the_decoder_returns() {
    let archs = [
        Arch::V7m,
        #[cfg(feature = "cpu-arm-v8m")]
        Arch::V8mMainline,
        #[cfg(feature = "cpu-arm-v6m")]
        Arch::V6m,
    ];
    for arch in archs {
        let mut memo = Decoded::new();
        let mut keys: Vec<(u16, u16)> = Vec::new();
        for first in 0..=u16::MAX {
            if is_32bit(first) {
                // Every prefix, with second halfwords that walk all
                // sixteen bits over the run.
                for k in 0..4u16 {
                    let second = first
                        .wrapping_mul(0x9e37)
                        .wrapping_add(k.wrapping_mul(0x4f1b));
                    keys.push((first, second));
                }
            } else {
                keys.push((first, 0));
            }
        }
        // Far more keys than slots, so the later passes are mostly
        // evictions and the back-to-back repeat is always a hit.
        for pass in 0..3 {
            for &(first, second) in &keys {
                let want = decode_for(arch, first, second);
                assert_eq!(
                    memo.decode(arch, first, second),
                    want,
                    "{arch:?} {first:04x} {second:04x} pass {pass}"
                );
                assert_eq!(
                    memo.decode(arch, first, second),
                    want,
                    "{arch:?} {first:04x} {second:04x} pass {pass}, the hit"
                );
            }
        }
    }
}
