use super::*;

const fn op(kind: ParKind, shape: ParShape) -> ParOp {
    ParOp { kind, shape }
}

#[test]
fn signed_halfword_add_sets_ge_on_non_negative_lanes() {
    // 0x7fff + 1 wraps to 0x8000 but the true result is positive; -2 + 1
    // is negative.
    let (r, ge) = parallel(op(ParKind::S, ParShape::Add16), 0xfffe_7fff, 0x0001_0001);
    assert_eq!(r, 0xffff_8000);
    assert_eq!(ge, Some(0b0011));
}

#[test]
fn unsigned_byte_add_reports_carries() {
    let (r, ge) = parallel(op(ParKind::U, ParShape::Add8), 0xff80_0102, 0x0180_0101);
    assert_eq!(r, 0x0000_0203);
    assert_eq!(ge, Some(0b1100));
}

#[test]
fn unsigned_subtract_ge_means_no_borrow() {
    let (r, ge) = parallel(op(ParKind::U, ParShape::Sub8), 0x0102_0304, 0x0201_0304);
    assert_eq!(r, 0xff01_0000);
    assert_eq!(ge, Some(0b0111));
}

#[test]
fn exchanging_forms_cross_the_halves() {
    // SASX: hi = a.hi + b.lo, lo = a.lo - b.hi.
    let (r, ge) = parallel(op(ParKind::S, ParShape::Asx), 0x0010_0020, 0x0005_0003);
    assert_eq!(r, 0x0013_001b);
    assert_eq!(ge, Some(0b1111));
    // SSAX: hi = a.hi - b.lo, lo = a.lo + b.hi.
    let (r, _) = parallel(op(ParKind::S, ParShape::Sax), 0x0010_0020, 0x0005_0003);
    assert_eq!(r, 0x000d_0025);
}

#[test]
fn saturating_and_halving_forms_leave_ge_alone() {
    let (r, ge) = parallel(op(ParKind::Q, ParShape::Add16), 0x7fff_8000, 0x0001_ffff);
    assert_eq!(r, 0x7fff_8000);
    assert_eq!(ge, None);
    let (r, _) = parallel(op(ParKind::Uq, ParShape::Sub8), 0x0510_ff00, 0x0620_0001);
    assert_eq!(r, 0x0000_ff00);
    let (r, _) = parallel(op(ParKind::Sh, ParShape::Add8), 0x8080_0301, 0x8001_0101);
    assert_eq!(r, 0x80c0_0201);
    let (r, _) = parallel(op(ParKind::Uh, ParShape::Add16), 0xffff_0001, 0xffff_0002);
    assert_eq!(r, 0xffff_0001);
}

#[test]
fn select_picks_bytes_by_ge() {
    assert_eq!(select(0b0101, 0xaabb_ccdd, 0x1122_3344), 0x11bb_33dd);
}

#[test]
fn saturation_boundaries() {
    assert_eq!(signed_sat(127, 8), (127, false));
    assert_eq!(signed_sat(128, 8), (127, true));
    assert_eq!(signed_sat(-129, 8), (-128, true));
    assert_eq!(signed_sat(-1, 1), (-1, false));
    assert_eq!(signed_sat(1, 1), (0, true));
    assert_eq!(signed_sat(i64::from(i32::MIN), 32), (i32::MIN, false));
    assert_eq!(unsigned_sat(-1, 8), (0, true));
    assert_eq!(unsigned_sat(256, 8), (255, true));
    assert_eq!(unsigned_sat(5, 0), (0, true));
    assert_eq!(saturate16(0x8000_7fff, 8, false), (0xff80_007f, true));
    assert_eq!(saturate16(0xffff_0100, 8, true), (0x0000_00ff, true));
}

#[test]
fn extends_rotate_then_extend_then_add() {
    assert_eq!(
        extend(ExtendSize::Byte, true, 0, 0x0000_8000, 8),
        0xffff_ff80
    );
    assert_eq!(
        extend(ExtendSize::Half, false, 1, 0xffff_0000, 16),
        0x1_0000
    );
    assert_eq!(
        extend(ExtendSize::Byte16, true, 0x0001_0001, 0x0080_00ff, 0),
        0xff81_0000
    );
}

#[test]
fn reversals() {
    assert_eq!(RevOp::Rev.apply(0x1234_5678), 0x7856_3412);
    assert_eq!(RevOp::Rev16.apply(0x1234_5678), 0x3412_7856);
    assert_eq!(RevOp::Revsh.apply(0x0000_0080), 0xffff_8000);
    assert_eq!(RevOp::Rbit.apply(0x0000_0001), 0x8000_0000);
}

#[test]
fn packing() {
    assert_eq!(pack(false, 0x1111_2222, 0x3333_4444, 16), 0x4444_2222);
    assert_eq!(pack(true, 0x1111_2222, 0x8000_0000, 0), 0x1111_ffff);
    assert_eq!(pack(true, 0x1111_2222, 0x1234_0000, 16), 0x1111_1234);
}

#[test]
fn sum_of_absolute_differences() {
    assert_eq!(usad8(0x0010_ff00, 0x0100_00ff), 1 + 16 + 255 + 255);
}
