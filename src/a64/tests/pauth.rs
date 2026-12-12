//! Pointer authentication on the core: the instructions, the enables, the
//! keys as system registers and as snapshot state, FPAC's fault, and an
//! arm64e-shaped user-mode program.
//!
//! The cipher itself is pinned by `pac`'s own tests against the QARMA paper's
//! vector; these check that the interpreter feeds it the right operands and
//! does the right thing with the answer.

use super::*;
use crate::core::exec::{ExitMask, ExitReason, ExitingCore};

use super::super::pac::{self, Key, PacKey, PauthEnables, PauthKeys};

// -- encoders (DDI 0487 C6.2, the "Integer" and "System" classes) ------------

/// The data-processing group: `op` is bits 12:10 (`PACIA` 0 .. `AUTDB` 7).
const fn pac1(op: u32, rd: u32, rn: u32) -> u32 {
    0xdac1_0000 | (op << 10) | (rn << 5) | rd
}
/// The same group's `Z` form: bit 13 set and `Rn` all ones.
const fn pac1z(op: u32, rd: u32) -> u32 {
    0xdac1_2000 | (op << 10) | (31 << 5) | rd
}
const PACIA: u32 = 0;
const PACIB: u32 = 1;
const PACDA: u32 = 2;
const PACDB: u32 = 3;
const AUTIA: u32 = 4;
const AUTIB: u32 = 5;
const AUTDA: u32 = 6;
const AUTDB: u32 = 7;
const fn xpaci(rd: u32) -> u32 {
    0xdac1_43e0 | rd
}
const fn xpacd(rd: u32) -> u32 {
    0xdac1_47e0 | rd
}
const fn pacga(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9ac0_3000 | (rm << 16) | (rn << 5) | rd
}
const fn braa(rn: u32, rm: u32) -> u32 {
    0xd71f_0800 | (rn << 5) | rm
}
const fn blraa(rn: u32, rm: u32) -> u32 {
    0xd73f_0800 | (rn << 5) | rm
}
const fn blrabz(rn: u32) -> u32 {
    0xd63f_0c1f | (rn << 5)
}
/// `LDRAA`/`LDRAB Xt, [Xn|SP, #simm]{!}`.
const fn ldra(key_b: bool, rt: u32, rn: u32, simm: i32, wback: bool) -> u32 {
    let s10 = ((simm / 8) as u32) & 0x3ff;
    0xf820_0400
        | ((key_b as u32) << 23)
        | ((s10 >> 9) << 22)
        | ((s10 & 0x1ff) << 12)
        | ((wback as u32) << 11)
        | (rn << 5)
        | rt
}
const fn adr(rd: u32, offset: i32) -> u32 {
    let imm = offset as u32;
    0x1000_0000 | ((imm & 3) << 29) | (((imm >> 2) & 0x7ffff) << 5) | rd
}
const PACIASP: u32 = 0xd503_233f;
const PACIBSP: u32 = 0xd503_237f;
const AUTIASP: u32 = 0xd503_23bf;
const XPACLRI: u32 = 0xd503_20ff;
const PACIA1716: u32 = 0xd503_211f;
const AUTIA1716: u32 = 0xd503_219f;
const RETAA: u32 = 0xd65f_0bff;
const RETAB: u32 = 0xd65f_0fff;
const ERETAA: u32 = 0xd69f_0bff;

/// Five distinct keys, so a test that used the wrong one would notice.
const KEYS: PauthKeys = PauthKeys {
    ia: PacKey::new(0x1111_2222_3333_4444, 0x5555_6666_7777_8888),
    ib: PacKey::new(0x0123_4567_89ab_cdef, 0x0fed_cba9_8765_4321),
    da: PacKey::new(0xdead_beef_0bad_f00d, 0x1234_5678_9abc_def0),
    db: PacKey::new(0xa5a5_a5a5_5a5a_5a5a, 0x3c3c_3c3c_c3c3_c3c3),
    ga: PacKey::new(0x84be_85ce_9804_e94b, 0xec28_02d4_e0a4_88e9),
};

/// The vector base every faulting test installs.
const VBAR: u64 = 0x4000;

/// A part with pointer authentication, its keys installed and all four
/// enabled, at EL1 on `SP_EL1 = 0x8000`.
fn armed(program: &[u32]) -> Harness {
    let h = Harness::new(Config::max(), program);
    h.cpu.set_pauth_keys(&KEYS);
    h.cpu.set_pauth_enables(PauthEnables::ALL);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = VBAR;
    h.cpu.set_sysregs(regs);
    h.cpu.set_sp(0x8000);
    h
}

/// The PAC Fail syndrome `ESR_EL1` should hold: `EC == 0x1C`, `IL` set, and
/// the key in `ISS[1:0]`.
fn pac_fail_esr(key: Key) -> u64 {
    (ec::PAC_FAIL << 26) | (1 << 25) | key.fail_iss()
}

#[test]
fn every_new_row_decodes_and_disassembles_as_itself() {
    let text = |word: u32| super::super::disasm::disassemble(word, 0, Features::ALL).text;
    for (word, want) in [
        (pac1(PACIA, 0, 1), "pacia\tx0, x1"),
        (pac1(PACIB, 2, 31), "pacib\tx2, sp"),
        (pac1(PACDA, 3, 4), "pacda\tx3, x4"),
        (pac1(PACDB, 5, 6), "pacdb\tx5, x6"),
        (pac1(AUTIA, 7, 8), "autia\tx7, x8"),
        (pac1(AUTIB, 9, 10), "autib\tx9, x10"),
        (pac1(AUTDA, 11, 12), "autda\tx11, x12"),
        (pac1(AUTDB, 13, 14), "autdb\tx13, x14"),
        (pac1z(PACIA, 0), "paciza\tx0"),
        (pac1z(PACIB, 1), "pacizb\tx1"),
        (pac1z(PACDA, 2), "pacdza\tx2"),
        (pac1z(PACDB, 3), "pacdzb\tx3"),
        (pac1z(AUTIA, 4), "autiza\tx4"),
        (pac1z(AUTIB, 5), "autizb\tx5"),
        (pac1z(AUTDA, 6), "autdza\tx6"),
        (pac1z(AUTDB, 7), "autdzb\tx7"),
        (xpaci(8), "xpaci\tx8"),
        (xpacd(9), "xpacd\tx9"),
        (pacga(0, 1, 31), "pacga\tx0, x1, sp"),
        (braa(1, 2), "braa\tx1, x2"),
        (0xd71f_0c00 | (3 << 5) | 31, "brab\tx3, sp"),
        (blraa(16, 17), "blraa\tx16, x17"),
        (0xd73f_0c00 | (4 << 5) | 5, "blrab\tx4, x5"),
        (0xd61f_081f | (6 << 5), "braaz\tx6"),
        (0xd61f_0c1f | (7 << 5), "brabz\tx7"),
        (0xd63f_081f | (8 << 5), "blraaz\tx8"),
        (blrabz(9), "blrabz\tx9"),
        (RETAA, "retaa"),
        (RETAB, "retab"),
        (ERETAA, "eretaa"),
        (0xd69f_0fff, "eretab"),
        (ldra(false, 0, 1, 0, false), "ldraa\tx0, [x1]"),
        (ldra(false, 0, 1, 8, false), "ldraa\tx0, [x1, #8]"),
        (ldra(true, 2, 31, -4096, true), "ldrab\tx2, [sp, #-0x1000]!"),
        (ldra(true, 3, 4, 4088, false), "ldrab\tx3, [x4, #0xff8]"),
        (XPACLRI, "xpaclri"),
        (PACIA1716, "pacia1716"),
        (0xd503_215f, "pacib1716"),
        (AUTIA1716, "autia1716"),
        (0xd503_21df, "autib1716"),
        (0xd503_231f, "paciaz"),
        (PACIASP, "paciasp"),
        (0xd503_235f, "pacibz"),
        (PACIBSP, "pacibsp"),
        (0xd503_239f, "autiaz"),
        (AUTIASP, "autiasp"),
        (0xd503_23df, "autibz"),
        (0xd503_23ff, "autibsp"),
    ] {
        assert_eq!(text(word), want, "{word:08x}");
    }
}

/// Without `FEAT_PAuth` the integer forms are UNDEFINED and the `HINT`-space
/// forms are `NOP`s; the keys and `ID_AA64ISAR1_EL1` say the same thing.
#[test]
fn a_part_without_pauth_refuses_the_integer_forms_and_retires_the_hints() {
    use super::super::isa::{Op, decode};
    let none = Config::cortex_a53().features;
    for word in [PACIASP, AUTIASP, PACIBSP, XPACLRI, PACIA1716] {
        assert_eq!(
            decode(word, none).map(|i| i.op),
            Some(Op::Hint),
            "{word:08x}"
        );
    }
    for word in [
        pac1(PACIA, 0, 1),
        pac1z(AUTDB, 0),
        xpaci(0),
        pacga(0, 1, 2),
        braa(1, 2),
        RETAA,
        ERETAA,
        ldra(false, 0, 1, 0, false),
    ] {
        assert!(decode(word, none).is_none(), "{word:08x}");
        assert!(decode(word, Features::ALL).is_some(), "{word:08x}");
    }
    // A `Z` form with any other `Rn` is unallocated.
    assert!(decode(pac1z(PACIA, 0) & !(31 << 5) | (1 << 5), Features::ALL).is_none());
    // So is a zero-modifier branch whose `Rm` is not all ones.
    assert!(decode(0xd61f_0800 | (1 << 5) | 2, Features::ALL).is_none());

    // On the core: the hint retires with LR untouched, the integer form
    // takes an UNDEFINED, and so does a key register.
    let h = Harness::a53(&[PACIASP, pac1(PACIA, 0, 1)]);
    h.cpu.set_x(30, 0x1234);
    let mut regs = h.cpu.sysregs();
    regs.vbar_el1 = VBAR;
    regs.sctlr |= sctlr::EN_ALL;
    h.cpu.set_sysregs(regs);
    h.steps(1);
    assert_eq!((h.cpu.pc(), h.cpu.x(30)), (4, 0x1234));
    h.steps(1);
    assert_eq!(h.cpu.pc(), VBAR + 0x200);
    assert_eq!(h.cpu.sysregs().esr_el1 >> 26, ec::UNKNOWN);

    let read = |cfg: Config, reg: SysReg| {
        let h = Harness::new(cfg, &[mrs(key(reg), 0)]);
        let mut regs = h.cpu.sysregs();
        regs.vbar_el1 = VBAR;
        h.cpu.set_sysregs(regs);
        h.cpu.set_x(0, 0xdead);
        h.steps(1);
        (h.cpu.pc(), h.cpu.x(0))
    };
    assert_eq!(
        read(Config::cortex_a53(), SysReg::ApiaKeyLo).0,
        VBAR + 0x200
    );
    assert_eq!(read(Config::cortex_a53(), SysReg::IdAa64Isar1), (4, 0));
    // GPA = 0b0001 at [27:24], APA = 0b0101 at [7:4]; API and GPI zero.
    // The other fields are the other extensions' (`tests::ext`).
    let (pc, isar1) = read(Config::max(), SysReg::IdAa64Isar1);
    assert_eq!((pc, isar1 & 0xff00_0ff0), (4, 0x0100_0050));
}

/// Sign, then authenticate, for every key, through the instructions; then
/// the same with one bit of the code flipped, which faults with that key's
/// syndrome.
#[test]
fn every_key_signs_and_authenticates_through_the_instructions() {
    for (pac, aut, key) in [
        (PACIA, AUTIA, Key::Ia),
        (PACIB, AUTIB, Key::Ib),
        (PACDA, AUTDA, Key::Da),
        (PACDB, AUTDB, Key::Db),
    ] {
        let ptr = 0x0000_7fff_1234_5670u64;
        let h = armed(&[
            pac1(pac, 0, 1),
            mov_x(2, 0),
            pac1(aut, 0, 1),
            pac1(aut, 2, 3),
        ]);
        h.cpu.set_x(0, ptr);
        h.cpu.set_x(1, 0x77);
        h.cpu.set_x(3, 0x78);
        h.steps(1);
        let signed = h.cpu.x(0);
        assert_eq!(
            signed,
            pac::add_pac(ptr, 0x77, KEYS.get(key), key.is_data(), 0),
            "{key:?}: the instruction signs exactly as `AddPAC` does"
        );
        assert_ne!(signed, ptr);
        h.steps(2);
        assert_eq!(h.cpu.x(0), ptr, "{key:?}: authenticated back");
        assert_eq!(h.cpu.pc(), 12);

        // The wrong modifier: FEAT_FPAC faults at the AUT itself, returning
        // to it, and leaves the register as it was.
        h.steps(1);
        assert_eq!(h.cpu.pc(), VBAR + 0x200, "{key:?}");
        let regs = h.cpu.sysregs();
        assert_eq!(regs.esr_el1, pac_fail_esr(key), "{key:?}");
        assert_eq!(regs.elr_el1, 12, "the preferred return is the AUT");
        assert_eq!(h.cpu.x(2), signed, "the destination is untouched");
    }
}

/// `MOV Xd, Xn` — `ORR Xd, XZR, Xn`.
const fn mov_x(rd: u32, rn: u32) -> u32 {
    orr_reg(1, rd, 31, rn)
}

#[test]
fn the_zero_modifier_forms_and_the_1716_forms_use_their_implicit_operands() {
    let h = armed(&[pac1z(PACIA, 0), pac1z(AUTIA, 0), PACIA1716, AUTIA1716]);
    h.cpu.set_x(0, 0x1000);
    h.cpu.set_x(16, 0x99);
    h.cpu.set_x(17, 0x2000);
    h.steps(1);
    assert_eq!(h.cpu.x(0), pac::add_pac(0x1000, 0, KEYS.ia, false, 0));
    h.steps(1);
    assert_eq!(h.cpu.x(0), 0x1000);
    h.steps(1);
    assert_eq!(h.cpu.x(17), pac::add_pac(0x2000, 0x99, KEYS.ia, false, 0));
    h.steps(1);
    assert_eq!(h.cpu.x(17), 0x2000);
}

#[test]
fn xpac_strips_without_checking() {
    let h = armed(&[pac1z(PACDB, 0), xpacd(0), PACIBSP, XPACLRI, xpaci(1)]);
    h.cpu.set_x(0, 0x0000_0000_dead_0000);
    h.cpu.set_x(30, 0x0000_0000_0000_4000);
    // A high-half pointer with garbage in its PAC field (bits 63:48, with
    // `TCR_EL1` zero) strips to a canonical high-half pointer: bit 55 decides
    // the extension.
    h.cpu.set_x(1, 0x5aff_cafe_0000_1000);
    h.steps(2);
    assert_eq!(h.cpu.x(0), 0x0000_0000_dead_0000);
    h.steps(1);
    assert_ne!(h.cpu.x(30), 0x4000);
    h.steps(1);
    assert_eq!(h.cpu.x(30), 0x4000);
    h.steps(1);
    assert_eq!(h.cpu.x(1), 0xffff_cafe_0000_1000);
}

/// `PACGA` on the QARMA paper's vector (Avanzi, ToSC 2017(1), A.1: P =
/// fb623599da6e8127, T = 477d469dec0b8762, w0 = 84be85ce9804e94b,
/// k0 = ec2802d4e0a488e9, σ2, five rounds: C = c003b93999b33765), with the
/// generic key holding `w0:k0`. `PACGA` has no enable, so it computes with
/// every enable clear too; and `Rm == 31` is `SP`.
#[test]
fn pacga_computes_the_generic_code() {
    let h = armed(&[pacga(0, 1, 2), pacga(3, 1, 31)]);
    h.cpu.set_pauth_enables(PauthEnables::NONE);
    h.cpu.set_x(1, 0xfb62_3599_da6e_8127);
    h.cpu.set_x(2, 0x477d_469d_ec0b_8762);
    h.cpu.set_sp(0x477d_469d_ec0b_8762);
    h.steps(2);
    assert_eq!(h.cpu.x(0), 0xc003_b939_0000_0000);
    assert_eq!(h.cpu.x(3), 0xc003_b939_0000_0000);
}

/// The canonical prologue and epilogue: `PACIASP` signs LR against SP, the
/// frame is pushed and popped, and `RETAA` authenticates and returns.
const FRAME: [u32; 7] = [
    bl(12),                     // 0: call 12
    movz(1, 0, 1, 0),           // 4: x0 = 1, after the return
    NOP,                        // 8
    PACIASP,                    // 12
    stp_x_pre(29, 30, 31, -16), // 16
    ldp_x_post(29, 30, 31, 16), // 20
    RETAA,                      // 24
];

#[test]
fn retaa_returns_through_a_paciasp_frame() {
    let h = armed(&FRAME);
    h.steps(2);
    let signed = h.cpu.x(30);
    assert_ne!(signed, 4, "LR carries a code");
    assert_eq!(signed & 0xffff_ffff_ffff, 4, "and nothing else changed");
    h.steps(3);
    assert_eq!(h.cpu.pc(), 4, "RETAA returned past the BL");
    assert_eq!(
        h.cpu.x(30),
        signed,
        "the authenticated address is not written back"
    );
    h.steps(1);
    assert_eq!(h.cpu.x(0), 1);
    assert_eq!(h.cpu.sp(), 0x8000);
}

/// A return address overwritten on the stack — the attack the feature exists
/// for — faults at the `RETAA` rather than returning there (FEAT_FPACCOMBINE).
#[test]
fn a_smashed_return_address_faults_at_retaa() {
    let h = armed(&FRAME);
    h.steps(3);
    let slot = h.cpu.sp() + 8;
    h.write64(slot, 0x0000_0000_0000_0008);
    h.steps(2);
    assert_eq!(h.cpu.pc(), VBAR + 0x200);
    let regs = h.cpu.sysregs();
    assert_eq!(regs.esr_el1, pac_fail_esr(Key::Ia));
    assert_eq!(regs.elr_el1, 24);
}

/// With the enables clear, every `PAC*`/`AUT*` passes its operand through and
/// the hint forms are `NOP`s — so the same frame runs, unsigned.
#[test]
fn with_the_enables_clear_the_hints_are_nops() {
    let h = armed(&FRAME);
    h.cpu.set_pauth_enables(PauthEnables::NONE);
    h.steps(2);
    assert_eq!(h.cpu.x(30), 4, "PACIASP was a NOP");
    h.steps(3);
    assert_eq!(h.cpu.pc(), 4);

    // One key off and the others on: only that key's instructions pass
    // through.
    let h = armed(&[pac1(PACIA, 0, 1), pac1(PACIB, 2, 1), AUTIASP]);
    h.cpu
        .set_pauth_enables(PauthEnables::IB | PauthEnables::DA | PauthEnables::DB);
    assert_eq!(
        h.cpu.pauth_enables(),
        PauthEnables(sctlr::EN_ALL & !sctlr::EN_IA)
    );
    h.cpu.set_x(0, 0x1000);
    h.cpu.set_x(2, 0x1000);
    h.cpu.set_x(30, 0x0bad_0000_0000_1000);
    h.steps(3);
    assert_eq!(h.cpu.x(0), 0x1000, "key A disabled");
    assert_ne!(h.cpu.x(2), 0x1000, "key B enabled");
    assert_eq!(h.cpu.x(30), 0x0bad_0000_0000_1000, "AUTIASP did not check");
}

/// A guest kernel's way in: the keys by `MSR`, the enables by `SCTLR_EL1`,
/// and the keys read back by `MRS`. EL0 may reach none of them.
#[test]
fn the_keys_are_el1_system_registers() {
    let regs = [
        SysReg::ApiaKeyLo,
        SysReg::ApiaKeyHi,
        SysReg::ApibKeyLo,
        SysReg::ApibKeyHi,
        SysReg::ApdaKeyLo,
        SysReg::ApdaKeyHi,
        SysReg::ApdbKeyLo,
        SysReg::ApdbKeyHi,
        SysReg::ApgaKeyLo,
        SysReg::ApgaKeyHi,
    ];
    let mut program: Vec<u32> = regs.iter().map(|r| msr(key(*r), 0)).collect();
    program.extend(
        regs.iter()
            .enumerate()
            .map(|(i, r)| mrs(key(*r), i as u32 + 1)),
    );
    let h = Harness::new(Config::max(), &program);
    h.cpu.set_x(0, 0);
    for (i, _) in regs.iter().enumerate() {
        // One MSR at a time, each writing a different value.
        h.cpu.set_x(0, 0x1000 + i as u64);
        h.steps(1);
    }
    let keys = h.cpu.pauth_keys();
    assert_eq!(
        keys.words(),
        [
            0x1000, 0x1001, 0x1002, 0x1003, 0x1004, 0x1005, 0x1006, 0x1007, 0x1008, 0x1009
        ]
    );
    h.steps(regs.len());
    for i in 0..regs.len() {
        assert_eq!(h.cpu.x(i as u32 + 1), 0x1000 + i as u64);
    }

    let h = Harness::new(Config::max(), &[mrs(key(SysReg::ApiaKeyLo), 0)]);
    let mut regs = h.cpu.sysregs();
    regs.el = El::El0;
    regs.spsel = false;
    regs.vbar_el1 = VBAR;
    h.cpu.set_sysregs(regs);
    h.steps(1);
    assert_eq!(h.cpu.pc(), VBAR + 0x400, "UNDEFINED at EL0");
}

#[test]
fn ldraa_authenticates_its_base_and_writes_back_the_stripped_address() {
    let h = armed(&[
        pac1z(PACDA, 1),
        ldra(false, 0, 1, 8, false),
        ldra(false, 2, 1, 8, true),
        pac1z(PACDB, 3),
        ldra(true, 4, 3, 0, false),
        ldra(false, 5, 3, 0, false),
    ]);
    h.write64(0x2000, 0x1111);
    h.write64(0x2008, 0x2222);
    h.cpu.set_x(1, 0x2000);
    h.cpu.set_x(3, 0x2000);
    h.steps(2);
    assert_eq!(h.cpu.x(0), 0x2222);
    let signed = h.cpu.x(1);
    assert_ne!(signed, 0x2000, "the offset form leaves the base signed");
    h.steps(1);
    assert_eq!(h.cpu.x(2), 0x2222);
    assert_eq!(
        h.cpu.x(1),
        0x2008,
        "the pre-indexed form writes back the plain address"
    );
    h.steps(2);
    assert_eq!(h.cpu.x(4), 0x1111, "key B");
    // A base signed with key B, authenticated with key A.
    h.steps(1);
    assert_eq!(h.cpu.pc(), VBAR + 0x200);
    assert_eq!(h.cpu.sysregs().esr_el1, pac_fail_esr(Key::Da));
    assert_eq!(h.cpu.sysregs().elr_el1, 20);
}

#[test]
fn braa_and_blraa_branch_to_the_authenticated_target() {
    let h = armed(&[
        pac1(PACIA, 1, 2), // 0
        braa(1, 2),        // 4: to 16
        NOP,               // 8
        NOP,               // 12
        pac1(PACIA, 3, 2), // 16
        blraa(3, 2),       // 20: to 32, LR = 24
        NOP,               // 24
        NOP,               // 28
        blraa(3, 4),       // 32: the wrong modifier
    ]);
    h.cpu.set_x(1, 16);
    h.cpu.set_x(2, 0x55);
    h.cpu.set_x(3, 32);
    h.cpu.set_x(4, 0x56);
    h.steps(2);
    assert_eq!(h.cpu.pc(), 16);
    h.steps(2);
    assert_eq!((h.cpu.pc(), h.cpu.x(30)), (32, 24));
    h.steps(1);
    assert_eq!(h.cpu.pc(), VBAR + 0x200);
    assert_eq!(h.cpu.sysregs().esr_el1, pac_fail_esr(Key::Ia));
    assert_eq!(h.cpu.x(30), 24, "a failed BLRAA does not link");
}

#[test]
fn eretaa_authenticates_elr_against_sp() {
    let h = armed(&[
        adr(0, 16),               // 0: x0 = 16
        pac1(PACIA, 0, 31),       // 4: sign against SP
        msr(key(SysReg::Elr), 0), // 8
        ERETAA,                   // 12
        movz(1, 1, 7, 0),         // 16
    ]);
    let mut regs = h.cpu.sysregs();
    regs.spsr_el1 = 0x3c5; // EL1h, every mask set
    h.cpu.set_sysregs(regs);
    h.steps(4);
    assert_eq!(h.cpu.pc(), 16);
    h.steps(1);
    assert_eq!(h.cpu.x(1), 7);
}

/// The keys are snapshot state: a restored core authenticates what the
/// saved one signed, and the round trip is a fixed point.
#[test]
fn a_snapshot_carries_the_keys() -> Result<()> {
    let h = armed(&[pac1(PACIA, 0, 1)]);
    h.cpu.set_x(0, 0x4000);
    h.steps(1);

    let mut shape = MachineShape::new();
    shape.add_device("cpu", CLASS.name)?;
    let mut w = StateWriter::new(shape);
    {
        let mut chunk = w.chunk("cpu", CLASS.name, CLASS.version)?;
        h.cpu.save(&mut chunk)?;
    }
    let bytes = w.to_vec()?;

    let restored = Cpu::new(h.cpu.config());
    let reader = StateReader::new(&bytes)?;
    let chunk = reader.load("cpu", CLASS.name, CLASS.version, &Migrations::new())?;
    let mut cr = chunk.reader();
    restored.load(&mut cr)?;
    cr.end()?;
    assert_eq!(restored.pauth_keys(), KEYS);
    assert_eq!(restored.pauth_enables(), PauthEnables::ALL);
    assert_eq!(restored.sysregs(), h.cpu.sysregs());

    let mut shape2 = MachineShape::new();
    shape2.add_device("cpu", CLASS.name)?;
    let mut w2 = StateWriter::new(shape2);
    {
        let mut chunk = w2.chunk("cpu", CLASS.name, CLASS.version)?;
        restored.save(&mut chunk)?;
    }
    assert_eq!(w2.to_vec()?, bytes, "a round trip must be a fixed point");
    Ok(())
}

/// An arm64e-shaped function in a level-3 process: a `PACIBSP` prologue, a
/// call through a signed function pointer with `BLRAA` and a discriminator,
/// and a `RETAB` epilogue — then an `SVC` that leaves the core. The embedder
/// stands in for the kernel: it installs the keys and turns them on, and the
/// process runs at EL0 with nothing else configured.
fn arm64e_program(discriminator_reg: u32) -> Harness {
    let program = [
        bl(16),                       // 0: call caller
        svc(0),                       // 4: exit
        NOP,                          // 8
        NOP,                          // 12
        PACIBSP,                      // 16 caller:
        stp_x_pre(29, 30, 31, -16),   // 20
        adr(16, 52 - 24),             // 24: x16 = &leaf
        movz(1, 17, 0x1234, 0),       // 28: the discriminator
        pac1(PACIA, 16, 17),          // 32: sign the pointer
        blraa(16, discriminator_reg), // 36: call it
        ldp_x_post(29, 30, 31, 16),   // 40
        RETAB,                        // 44
        NOP,                          // 48
        movz(1, 0, 42, 0),            // 52 leaf:
        ret(30),                      // 56
    ];
    let h = Harness::new(Config::max(), &program);
    let mut regs = h.cpu.sysregs();
    regs.el = El::El0;
    regs.spsel = false;
    h.cpu.set_sysregs(regs);
    h.cpu.set_sp(0x8000);
    h.cpu.set_pauth_keys(&KEYS);
    h.cpu.set_pauth_enables(PauthEnables::ALL);
    h.cpu.set_exit_mask(ExitMask::USER);
    h
}

/// Step until the core leaves, or give up.
fn run_to_exit(h: &Harness) -> crate::core::exec::Exit {
    for _ in 0..64 {
        if let (_, Some(exit)) = h.cpu.step_to_exit() {
            return exit;
        }
    }
    panic!("the program never left the core; pc = {:#x}", h.cpu.pc());
}

#[test]
fn an_arm64e_user_program_runs_and_a_forged_pointer_exits_as_a_fault() {
    let h = arm64e_program(17);
    let exit = run_to_exit(&h);
    assert_eq!(exit.reason, ExitReason::SYSCALL);
    assert_eq!(h.cpu.x(0), 42, "the leaf ran");
    assert_eq!(h.cpu.pc(), 8, "resumed past the SVC");
    assert_eq!(h.cpu.sp(), 0x8000, "the frame was popped");
    assert_eq!(h.cpu.el(), El::El0);

    // The same call with the wrong discriminator: the BLRAA faults, and with
    // the user exit mask armed the fault leaves the core carrying the PAC
    // Fail syndrome instead of vectoring into a kernel that is not there.
    let h = arm64e_program(18);
    let exit = run_to_exit(&h);
    assert_eq!(exit.reason, ExitReason::FAULT);
    assert_eq!(exit.pc, 36);
    assert_eq!(exit.detail, (ec::PAC_FAIL << 26) | Key::Ia.fail_iss());
    assert_eq!(h.cpu.x(0), 0, "the leaf did not run");
}

/// The same program on a process whose regime is Linux's — 48-bit halves
/// with `TBI0` set — signs into bits 54:48 only and still runs.
#[test]
fn the_arm64e_program_runs_under_a_linux_tcr() {
    let h = arm64e_program(17);
    let mut regs = h.cpu.sysregs();
    regs.tcr = 16 | (16 << 16) | (1 << 37);
    h.cpu.set_sysregs(regs);
    let exit = run_to_exit(&h);
    assert_eq!(exit.reason, ExitReason::SYSCALL);
    assert_eq!(h.cpu.x(0), 42);
}

/// Every engine runs pointer-authenticated code to the interpreter's state.
///
/// The lifter does not lift any of these instructions: each one ends the
/// block in front of it and the interpreter executes it (`lift`'s module
/// documentation says why). So this is the test that the hand-over is exact
/// — that a block ending at `PACIASP`, `AUTIASP`, `PACGA` or `RETAA` leaves
/// the registers, the stack, the cycle count and the PC exactly where the
/// interpreter would, in chunks of every size.
#[test]
fn every_engine_agrees_with_the_interpreter_on_authenticated_code() {
    let program = [
        movz(1, 20, 0, 0),          // 00
        bl(0x1c),                   // 04: call 20
        bl(0x38),                   // 08: call 40
        add_imm(1, 20, 20, 1),      // 0c
        pacga(21, 20, 21),          // 10: fold the counter into x21
        b(-0x10),                   // 14: back to 04
        NOP,                        // 18
        NOP,                        // 1c
        PACIASP,                    // 20 func:
        stp_x_pre(29, 30, 31, -16), // 24
        pac1z(PACDB, 22),           // 28: x22 accumulates signed values
        add_imm(1, 22, 22, 3),      // 2c
        xpacd(22),                  // 30
        ldp_x_post(29, 30, 31, 16), // 34
        AUTIASP,                    // 38
        ret(30),                    // 3c
        PACIBSP,                    // 40 leaf:
        RETAB,                      // 44
    ];
    const TICKS: u64 = 3000;
    let build = |engine: &str| {
        let props = Props::new().with("cpu", "max").with("engine", engine);
        let cpu = Cpu::from_props(&props).expect("a part with pointer authentication");
        let ram = Arc::new(RamStore::new(RAM));
        let space = AddressSpace::new("mem", 64);
        space
            .topology()
            .map(Region::ram("ram", Arc::clone(&ram)), 0)
            .expect("the map fits");
        cpu.attach_space(Arc::new(space));
        for (i, word) in program.iter().enumerate() {
            for (b, byte) in word.to_le_bytes().iter().enumerate() {
                ram.write_u8(4 * i as u64 + b as u64, *byte)
                    .expect("in range");
            }
        }
        cpu.set_pauth_keys(&KEYS);
        cpu.set_pauth_enables(PauthEnables::ALL);
        cpu.set_sp(0x8000);
        cpu
    };
    let stepped = build("interp");
    drive_by_step(&stepped, TICKS);
    assert!(stepped.x(20) > 20, "the loop went round: {}", stepped.x(20));
    let want = (observed(&stepped), stepped.sp());
    for engine in engines() {
        for chunk in [TICKS, 97, 5] {
            let run = build(engine);
            drive_by_run(&run, TICKS, chunk);
            assert_eq!(
                (observed(&run), run.sp()),
                want,
                "{engine}, {chunk} ticks at a time"
            );
        }
    }
}
