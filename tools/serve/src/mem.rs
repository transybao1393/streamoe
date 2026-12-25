//! Host memory, and `--cap auto`.

const GIB: f64 = (1u64 << 30) as f64;

/// Memory the host can hand out without swapping: free + inactive +
/// speculative + purgeable pages (what `scripts/check_test_host.sh`
/// calls reclaimable).
pub fn host_reclaimable() -> Option<u64> {
    let mut st: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
    let mut count = (std::mem::size_of::<libc::vm_statistics64>() / 4) as libc::mach_msg_type_number_t;
    // SAFETY: `st` is a vm_statistics64 and `count` its size in ints.
    #[allow(deprecated)]
    let rc = unsafe {
        libc::host_statistics64(
            libc::mach_host_self(),
            libc::HOST_VM_INFO64,
            (&mut st as *mut libc::vm_statistics64).cast(),
            &mut count,
        )
    };
    if rc != 0 {
        return None;
    }
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64;
    let pages = st.free_count as u64 + st.inactive_count as u64 + st.speculative_count as u64
        + st.purgeable_count as u64;
    Some(pages * page)
}

/// GiB left to the rest of the host by `--cap auto`.
pub const AUTO_SPARE_GIB: f64 = 1.5;
/// Below this a model does not open usefully (a3b's floor is ~2.5 GiB).
pub const AUTO_MIN_GIB: f64 = 2.5;

/// `--cap auto`: reclaimable memory less `spare`, at most `max`,
/// rounded down to 0.25 GiB. `Err` when that is under `min`.
pub fn auto_cap(reclaimable: u64, spare: f64, max: f64, min: f64) -> Result<f64, String> {
    let free = reclaimable as f64 / GIB;
    let cap = ((free - spare).min(max) * 4.0).floor() / 4.0;
    if cap < min {
        return Err(format!(
            "--cap auto: {free:.2} GiB reclaimable leaves {cap:.2} GiB after {spare} GiB spare, \
             under the {min} GiB minimum; free memory or pass --cap-gib"));
    }
    Ok(cap)
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = 1 << 30;

    #[test]
    fn auto_cap_leaves_spare_and_respects_bounds() {
        assert_eq!(auto_cap(7 * G, 1.5, 16.0, 2.5), Ok(5.5));
        // Bounded by --cap-max.
        assert_eq!(auto_cap(30 * G, 1.5, 8.0, 2.5), Ok(8.0));
        // Rounded down to a quarter GiB.
        assert_eq!(auto_cap(6 * G + G / 3, 1.5, 16.0, 2.5), Ok(4.75));
        // Too little free memory.
        assert!(auto_cap(3 * G, 1.5, 16.0, 2.5).is_err());
        assert_eq!(auto_cap(4 * G, 1.5, 16.0, 2.5), Ok(2.5));
    }

    #[test]
    fn host_reclaimable_reads() {
        assert!(host_reclaimable().is_some_and(|b| b > 0));
    }
}
