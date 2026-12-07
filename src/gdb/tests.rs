use super::*;

#[cfg(feature = "cpu-arm-a64")]
#[test]
fn the_aarch64_g_packet_is_gdbs_own_layout() {
    // 31 * 8 + sp + pc + a four-byte cpsr, which is what GDB's AArch64
    // gdbarch expects of `org.gnu.gdb.aarch64.core`.
    assert_eq!(A64.packet_len(), 268);
    assert_eq!(A64.regs[31].name, "sp");
    assert_eq!(A64.regs[A64.pc].name, "pc");
    assert_eq!(A64.regs[33].name, "cpsr");
    // The chunk has to be long enough for the fields behind the exclusive
    // monitor even when the monitor is disarmed and they are at their
    // lowest offsets.
    assert_eq!(A64.chunk_reach(), a64_layout::MIN_REACH);
}

/// The split description, which is the whole point of [`Feature`].
#[cfg(feature = "cpu-arm-v7m")]
#[test]
fn the_m_profile_description_has_two_features_and_keeps_one_numbering() {
    let xml = V7M.target_xml();
    let profile = xml
        .find("<feature name=\"org.gnu.gdb.arm.m-profile\">")
        .expect("the core feature");
    let system = xml
        .find("<feature name=\"org.gnu.gdb.arm.m-system\">")
        .expect("the system feature");
    assert!(profile < system, "the core feature comes first");
    // `xpsr` is the last register of the core feature and `msp` the first
    // of the system one, and the numbering runs straight through: GDB
    // numbers by `regnum`, not by feature.
    assert!(xml.contains("<reg name=\"xpsr\" bitsize=\"32\" type=\"int\" regnum=\"16\"/>"));
    assert!(xml.contains("<reg name=\"msp\" bitsize=\"32\" type=\"data_ptr\" regnum=\"17\"/>"));
    assert!(xml.contains("<reg name=\"control\" bitsize=\"32\" type=\"int\" regnum=\"22\"/>"));
    assert_eq!(V7M.feature_of(16), Some("org.gnu.gdb.arm.m-profile"));
    assert_eq!(V7M.feature_of(17), Some("org.gnu.gdb.arm.m-system"));
    assert_eq!(V7M.feature_of(23), None);
    // Twenty-three words: seventeen in the core feature and six in the
    // system one, which is what the `g` packet is once the description
    // declares them.
    assert_eq!(V7M.packet_len(), 92);
}
