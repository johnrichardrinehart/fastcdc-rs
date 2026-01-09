//
// Copyright (c) 2025 Nathan Fiedler
//

//! ARM NEON-accelerated implementations of the FastCDC cut functions.
//!
//! These functions process 2 hash computations in parallel using 128-bit NEON
//! vectors, providing acceleration on ARM64 processors (Apple Silicon, AWS
//! Graviton, Raspberry Pi 4+, etc.).
//!
//! NEON is always available on AArch64 processors.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// Batch size for NEON processing (2 x u64 = 128 bits).
const BATCH_SIZE: usize = 2;

/// NEON-accelerated cut function for v2016 algorithm (single-byte rolling).
///
/// # Safety
///
/// This is safe to call on any AArch64 processor as NEON is always available.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn cut_v2016_neon(
    source: &[u8],
    min_size: usize,
    avg_size: usize,
    max_size: usize,
    mask_s: u64,
    mask_l: u64,
    gear: &[u64; 256],
) -> (u64, usize) {
    let mut remaining = source.len();
    if remaining <= min_size {
        return (0, remaining);
    }

    let mut center = avg_size;
    if remaining > max_size {
        remaining = max_size;
    } else if remaining < center {
        center = remaining;
    }

    let mut index = min_size;
    let mut hash: u64 = 0;

    // Create mask vector for SIMD comparison
    let mask_s_vec = vdupq_n_u64(mask_s);
    let zero_vec = vdupq_n_u64(0);

    // Phase 1: min_size to center with strict mask (mask_s)
    while index + BATCH_SIZE <= center {
        // Gather 2 GEAR values from the table
        let g0 = gear[source[index] as usize];
        let g1 = gear[source[index + 1] as usize];

        // Compute prefix sums
        let prefix0 = g0;
        let prefix1 = (g0 << 1).wrapping_add(g1);

        // Compute actual hashes
        let h0 = (hash << 1).wrapping_add(prefix0);
        let h1 = (hash << 2).wrapping_add(prefix1);

        // Load hashes into NEON vector
        let hashes = vcombine_u64(vcreate_u64(h0), vcreate_u64(h1));

        // Check mask condition: (hash & mask) == 0
        let masked = vandq_u64(hashes, mask_s_vec);
        let zeros = vceqq_u64(masked, zero_vec);

        // Extract comparison results
        let lane0 = vgetq_lane_u64(zeros, 0);
        let lane1 = vgetq_lane_u64(zeros, 1);

        // Check for matches (all bits set means equal to zero)
        if lane0 != 0 {
            return (h0, index);
        }
        if lane1 != 0 {
            return (h1, index + 1);
        }

        // No match found, continue with the last hash
        hash = h1;
        index += BATCH_SIZE;
    }

    // Handle remaining bytes in phase 1 with scalar code
    while index < center {
        hash = (hash << 1).wrapping_add(gear[source[index] as usize]);
        if (hash & mask_s) == 0 {
            return (hash, index);
        }
        index += 1;
    }

    // Phase 2: center to remaining with loose mask (mask_l)
    let mask_l_vec = vdupq_n_u64(mask_l);

    while index + BATCH_SIZE <= remaining {
        let g0 = gear[source[index] as usize];
        let g1 = gear[source[index + 1] as usize];

        let prefix0 = g0;
        let prefix1 = (g0 << 1).wrapping_add(g1);

        let h0 = (hash << 1).wrapping_add(prefix0);
        let h1 = (hash << 2).wrapping_add(prefix1);

        let hashes = vcombine_u64(vcreate_u64(h0), vcreate_u64(h1));
        let masked = vandq_u64(hashes, mask_l_vec);
        let zeros = vceqq_u64(masked, zero_vec);

        let lane0 = vgetq_lane_u64(zeros, 0);
        let lane1 = vgetq_lane_u64(zeros, 1);

        if lane0 != 0 {
            return (h0, index);
        }
        if lane1 != 0 {
            return (h1, index + 1);
        }

        hash = h1;
        index += BATCH_SIZE;
    }

    // Handle remaining bytes in phase 2 with scalar code
    while index < remaining {
        hash = (hash << 1).wrapping_add(gear[source[index] as usize]);
        if (hash & mask_l) == 0 {
            return (hash, index);
        }
        index += 1;
    }

    (hash, remaining)
}

/// NEON-accelerated cut function for v2020 algorithm (two-byte rolling).
///
/// # Safety
///
/// This is safe to call on any AArch64 processor as NEON is always available.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn cut_v2020_neon(
    source: &[u8],
    min_size: usize,
    avg_size: usize,
    max_size: usize,
    mask_s: u64,
    mask_l: u64,
    mask_s_ls: u64,
    mask_l_ls: u64,
    gear: &[u64; 256],
    gear_ls: &[u64; 256],
) -> (u64, usize) {
    let mut remaining = source.len();
    if remaining <= min_size {
        return (0, remaining);
    }

    let mut center = avg_size;
    if remaining > max_size {
        remaining = max_size;
    } else if remaining < center {
        center = remaining;
    }

    let mut index = min_size / 2;
    let mut hash: u64 = 0;

    let zero_vec = vdupq_n_u64(0);

    // Phase 1: min/2 to center/2 with strict masks
    let mask_s_vec = vdupq_n_u64(mask_s);
    let mask_s_ls_vec = vdupq_n_u64(mask_s_ls);

    while index + BATCH_SIZE <= center / 2 {
        let a0 = index * 2;
        let a1 = (index + 1) * 2;

        let gls0 = gear_ls[source[a0] as usize];
        let g0 = gear[source[a0 + 1] as usize];
        let gls1 = gear_ls[source[a1] as usize];
        let g1 = gear[source[a1 + 1] as usize];

        let h_even0 = (hash << 2).wrapping_add(gls0);
        let h_odd0 = h_even0.wrapping_add(g0);
        let h_even1 = (h_odd0 << 2).wrapping_add(gls1);
        let h_odd1 = h_even1.wrapping_add(g1);

        // Check even positions with mask_s_ls
        let hashes_even = vcombine_u64(vcreate_u64(h_even0), vcreate_u64(h_even1));
        let masked_even = vandq_u64(hashes_even, mask_s_ls_vec);
        let zeros_even = vceqq_u64(masked_even, zero_vec);

        let lane0_even = vgetq_lane_u64(zeros_even, 0);
        let lane1_even = vgetq_lane_u64(zeros_even, 1);

        if lane0_even != 0 {
            return (h_even0, a0);
        }
        if lane1_even != 0 {
            return (h_even1, a1);
        }

        // Check odd positions with mask_s
        let hashes_odd = vcombine_u64(vcreate_u64(h_odd0), vcreate_u64(h_odd1));
        let masked_odd = vandq_u64(hashes_odd, mask_s_vec);
        let zeros_odd = vceqq_u64(masked_odd, zero_vec);

        let lane0_odd = vgetq_lane_u64(zeros_odd, 0);
        let lane1_odd = vgetq_lane_u64(zeros_odd, 1);

        if lane0_odd != 0 {
            return (h_odd0, a0 + 1);
        }
        if lane1_odd != 0 {
            return (h_odd1, a1 + 1);
        }

        hash = h_odd1;
        index += BATCH_SIZE;
    }

    // Scalar tail for phase 1
    while index < center / 2 {
        let a = index * 2;
        hash = (hash << 2).wrapping_add(gear_ls[source[a] as usize]);
        if (hash & mask_s_ls) == 0 {
            return (hash, a);
        }
        hash = hash.wrapping_add(gear[source[a + 1] as usize]);
        if (hash & mask_s) == 0 {
            return (hash, a + 1);
        }
        index += 1;
    }

    // Phase 2: center/2 to remaining/2 with loose masks
    let mask_l_vec = vdupq_n_u64(mask_l);
    let mask_l_ls_vec = vdupq_n_u64(mask_l_ls);

    while index + BATCH_SIZE <= remaining / 2 {
        let a0 = index * 2;
        let a1 = (index + 1) * 2;

        let gls0 = gear_ls[source[a0] as usize];
        let g0 = gear[source[a0 + 1] as usize];
        let gls1 = gear_ls[source[a1] as usize];
        let g1 = gear[source[a1 + 1] as usize];

        let h_even0 = (hash << 2).wrapping_add(gls0);
        let h_odd0 = h_even0.wrapping_add(g0);
        let h_even1 = (h_odd0 << 2).wrapping_add(gls1);
        let h_odd1 = h_even1.wrapping_add(g1);

        let hashes_even = vcombine_u64(vcreate_u64(h_even0), vcreate_u64(h_even1));
        let masked_even = vandq_u64(hashes_even, mask_l_ls_vec);
        let zeros_even = vceqq_u64(masked_even, zero_vec);

        let lane0_even = vgetq_lane_u64(zeros_even, 0);
        let lane1_even = vgetq_lane_u64(zeros_even, 1);

        if lane0_even != 0 {
            return (h_even0, a0);
        }
        if lane1_even != 0 {
            return (h_even1, a1);
        }

        let hashes_odd = vcombine_u64(vcreate_u64(h_odd0), vcreate_u64(h_odd1));
        let masked_odd = vandq_u64(hashes_odd, mask_l_vec);
        let zeros_odd = vceqq_u64(masked_odd, zero_vec);

        let lane0_odd = vgetq_lane_u64(zeros_odd, 0);
        let lane1_odd = vgetq_lane_u64(zeros_odd, 1);

        if lane0_odd != 0 {
            return (h_odd0, a0 + 1);
        }
        if lane1_odd != 0 {
            return (h_odd1, a1 + 1);
        }

        hash = h_odd1;
        index += BATCH_SIZE;
    }

    // Scalar tail for phase 2
    while index < remaining / 2 {
        let a = index * 2;
        hash = (hash << 2).wrapping_add(gear_ls[source[a] as usize]);
        if (hash & mask_l_ls) == 0 {
            return (hash, a);
        }
        hash = hash.wrapping_add(gear[source[a + 1] as usize]);
        if (hash & mask_l) == 0 {
            return (hash, a + 1);
        }
        index += 1;
    }

    (hash, remaining)
}

#[cfg(test)]
mod tests {
    #[cfg(target_arch = "aarch64")]
    use super::*;

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn test_neon_v2016() {
        let gear = [0x123456789abcdef0u64; 256];
        let source = vec![42u8; 2048];

        let (hash, pos) =
            unsafe { cut_v2016_neon(&source, 64, 256, 1024, 0xFFFFFFFF, 0xFFFF, &gear) };

        assert!(pos >= 64);
        assert!(pos <= 1024);
        println!("NEON v2016: hash={:016x}, pos={}", hash, pos);
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn test_neon_v2020() {
        let gear = [0x123456789abcdef0u64; 256];
        let gear_ls = [0x2468acf13579bde0u64; 256];
        let source = vec![42u8; 2048];

        let (hash, pos) = unsafe {
            cut_v2020_neon(
                &source,
                64,
                256,
                1024,
                0xFFFFFFFF,
                0xFFFF,
                0x1FFFFFFFE,
                0x1FFFE,
                &gear,
                &gear_ls,
            )
        };

        assert!(pos >= 32);
        assert!(pos <= 1024);
        println!("NEON v2020: hash={:016x}, pos={}", hash, pos);
    }
}
