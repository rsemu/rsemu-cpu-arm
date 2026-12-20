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

#[test]
fn register_maps_match_their_snapshot_versions() {
    #[cfg(feature = "cpu-arm-aprofile")]
    assert!(ARM.check());
    #[cfg(feature = "cpu-arm-v7m")]
    assert!(V7M.check());
    #[cfg(feature = "cpu-arm-a64")]
    assert!(A64.check());
}

#[cfg(feature = "cpu-arm-aprofile")]
#[test]
fn a_profile_registers_are_before_the_optional_timer() {
    use crate::aprofile::{Arm, CLASS, Config};
    use rsemu_core::device::Device;
    use rsemu_core::state::{MachineShape, StateReader, StateWriter};

    for config in [
        Config::ARM926EJS,
        Config::ARM1176JZFS,
        Config::CORTEX_A9,
        Config::CORTEX_A53_A32,
    ] {
        let cpu = Arm::new(config);
        for index in 0..16 {
            cpu.set_reg(index, 0x1234_1000 + 4 * u32::from(index));
        }
        let mut shape = MachineShape::new();
        shape.add_device("cpu", CLASS.name).unwrap();
        let mut writer = StateWriter::new(shape);
        cpu.save(&mut writer.chunk("cpu", CLASS.name, CLASS.version).unwrap())
            .unwrap();
        let state = writer.to_vec().unwrap();
        let reader = StateReader::new(&state).unwrap();
        let (_, version, data) = reader.load_raw("cpu").unwrap();
        assert_eq!(version, ARM.verified_version);
        let regs = cpu.regs();
        let expected = regs.r.into_iter().chain([regs.cpsr]);
        assert_eq!(ARM.regs.len(), 17);
        for (reg, value) in ARM.regs.iter().zip(expected) {
            assert_eq!(
                &data[reg.offset..reg.offset + reg.bytes],
                value.to_le_bytes(),
                "{}",
                reg.name
            );
        }
        let counter = ARM.retire.unwrap();
        assert_eq!(
            &data[counter.offset..counter.offset + counter.bytes],
            cpu.cycles().to_le_bytes()
        );
    }
}
