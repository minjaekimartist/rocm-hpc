//! Separate from `smoke.rs` because amdsmi must not share a process with rccl.
//! Run with `cargo test -p rocm-hpc-sys --features amdsmi --test amdsmi`.
#![cfg(all(feature = "amdsmi", not(feature = "rccl")))]

use rocm_sys::amdsmi::*;
use std::ptr::null_mut;

#[test]
fn finds_a_socket() {
    unsafe {
        let ok = amdsmi_status_t::AMDSMI_STATUS_SUCCESS;
        assert_eq!(
            amdsmi_init(amdsmi_init_flags_t::AMDSMI_INIT_AMD_GPUS.0 as u64),
            ok
        );
        let mut n = 0;
        assert_eq!(amdsmi_get_socket_handles(&mut n, null_mut()), ok);
        assert!(n >= 1);
        assert_eq!(amdsmi_shut_down(), ok);
    }
}
