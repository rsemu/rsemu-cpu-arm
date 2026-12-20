//! Optional M-profile observations for a board's integrity hardware.
//!
//! Install a receiver with [`ArmV7m::set_observer`]. Delivery is synchronous
//! with the CPU, so a register write can start or stop observation within a
//! single run. No bus access is repeated to obtain the values.

use alloc::sync::Arc;
use rsemu_core::value::Width;

use super::{ArmV7m, sys::Exception};

/// A core event. Data transfers and exception entries follow the
/// instruction that caused them, if any.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    /// A complete instruction has been fetched and decoded. Delivered
    /// before execution, including on a failed condition or a later trap.
    Instruction {
        /// Current IPSR, zero in Thread mode.
        exception: Exception,
        /// Address of the first halfword.
        pc: u32,
        /// First halfword in memory order.
        first: u16,
        /// Second halfword of a wide instruction.
        second: Option<u16>,
        /// A conditional B or a compare-and-branch, regardless of outcome.
        conditional_branch: bool,
    },
    /// One successful logical data transfer of an instruction. A multiple
    /// transfer generates one event per successful access. Vector reads,
    /// exception stacking and unstacking, and debug accesses are excluded.
    Data {
        /// Current IPSR, zero in Thread mode.
        exception: Exception,
        /// Address issued by the instruction.
        address: u32,
        /// Width before sign extension.
        width: Width,
        /// CPU-order bits transferred, zero-extended to 32 bits.
        value: u32,
        /// True for a store, false for a load.
        write: bool,
    },
    /// An exception is being taken, including a tail chain.
    Exception(Exception),
}

/// A passive receiver for the instruction and data streams.
///
/// Both methods run under the CPU's session lock. Implementations must
/// never reenter the CPU. Keep accumulated state in the receiving
/// device, including any snapshot fields it needs.
pub trait Observer: Send + Sync {
    /// Sampled before an instruction, after each successful data
    /// transfer and on exception entry. The store enabling a peripheral
    /// may therefore deliver a data event without an instruction event.
    /// While active, every loop iteration executes.
    fn active(&self) -> bool {
        true
    }

    /// Receive an event while active.
    fn observe(&self, event: Event);
}

impl ArmV7m {
    /// Attach, replace or detach a board's execution observer.
    ///
    /// An attached observer selects the interpreter, including while
    /// inactive, so it can be enabled by a store within a basic block.
    /// The wiring survives reset and snapshot restore. The receiver
    /// owns its own state. Passing `None` restores the selected engine.
    pub fn set_observer(&self, observer: Option<Arc<dyn Observer>>) {
        let mut session = self.session.lock();
        session.observer = observer;
        session.idle.restart();
        #[cfg(all(feature = "cpu-arm-v7m-lift", feature = "jit"))]
        {
            session.jit = None;
        }
    }
}
