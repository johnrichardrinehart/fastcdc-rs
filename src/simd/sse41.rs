//
// Copyright (c) 2025 Nathan Fiedler
//

//! SSE4.1-accelerated implementations of the FastCDC cut functions.
//!
//! These functions process 2 hash computations in parallel using 128-bit SSE4.1
//! vectors, providing a fallback for x86_64 processors without AVX2 support.
//! SSE4.1 is widely available on processors from 2008 onwards.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Batch size for SSE4.1 processing (2 x u64 = 128 bits).
const BATCH_SIZE: usize = 2;

/// SSE4.1-accelerated cut function for v2016 algorithm (single-byte rolling).
///
/// # Safety
///
/// Caller must ensure SSE4.1 is available (use `is_x86_feature_detected!("sse4.1")`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
pub unsafe fn cut_v2016_sse41(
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
    let mask_s_vec = _mm_set1_epi64x(mask_s as i64);

    // Phase 1: min_size to center with strict mask (mask_s)
    while index + BATCH_SIZE <= center {
        // Gather 2 GEAR values from the table
        let g0 = gear[source[index] as usize];
        let g1 = gear[source[index + 1] as usize];

        // Compute prefix sums with appropriate shifts:
        // prefix[0] = g0
        // prefix[1] = (g0 << 1) + g1
        let prefix0 = g0;
        let prefix1 = (g0 << 1).wrapping_add(g1);

        // Compute actual hashes:
        // h[i] = (hash << (i+1)) + prefix[i]
        let h0 = (hash << 1).wrapping_add(prefix0);
        let h1 = (hash << 2).wrapping_add(prefix1);

        // Load hashes into SSE4.1 vector
        let hashes = _mm_set_epi64x(h1 as i64, h0 as i64);

        // Check mask condition: (hash & mask) == 0
        let masked = _mm_and_si128(hashes, mask_s_vec);
        let zeros = _mm_cmpeq_epi64(masked, _mm_setzero_si128());

        // Get comparison result as bitmask
        let match_mask = _mm_movemask_epi8(zeros) as u32;

        if match_mask != 0 {
            // Find the first matching lane (each lane is 8 bytes)
            let first_byte = match_mask.trailing_zeros();
            let first_lane = (first_byte / 8) as usize;

            return match first_lane {
                0 => (h0, index),
                1 => (h1, index + 1),
                _ => unreachable!(),
            };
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
    let mask_l_vec = _mm_set1_epi64x(mask_l as i64);

    while index + BATCH_SIZE <= remaining {
        let g0 = gear[source[index] as usize];
        let g1 = gear[source[index + 1] as usize];

        let prefix0 = g0;
        let prefix1 = (g0 << 1).wrapping_add(g1);

        let h0 = (hash << 1).wrapping_add(prefix0);
        let h1 = (hash << 2).wrapping_add(prefix1);

        let hashes = _mm_set_epi64x(h1 as i64, h0 as i64);
        let masked = _mm_and_si128(hashes, mask_l_vec);
        let zeros = _mm_cmpeq_epi64(masked, _mm_setzero_si128());
        let match_mask = _mm_movemask_epi8(zeros) as u32;

        if match_mask != 0 {
            let first_byte = match_mask.trailing_zeros();
            let first_lane = (first_byte / 8) as usize;

            return match first_lane {
                0 => (h0, index),
                1 => (h1, index + 1),
                _ => unreachable!(),
            };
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

/// SSE4.1-accelerated cut function for v2020 algorithm (two-byte rolling).
///
/// # Safety
///
/// Caller must ensure SSE4.1 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn cut_v2020_sse41(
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

    // Phase 1: min/2 to center/2 with strict masks
    let mask_s_vec = _mm_set1_epi64x(mask_s as i64);
    let mask_s_ls_vec = _mm_set1_epi64x(mask_s_ls as i64);

    while index + BATCH_SIZE <= center / 2 {
        let a0 = index * 2;
        let a1 = (index + 1) * 2;

        let gls0 = gear_ls[source[a0] as usize];
        let g0 = gear[source[a0 + 1] as usize];
        let gls1 = gear_ls[source[a1] as usize];
        let g1 = gear[source[a1 + 1] as usize];

        // Compute hashes sequentially (v2020 has more dependencies)
        let h_even0 = (hash << 2).wrapping_add(gls0);
        let h_odd0 = h_even0.wrapping_add(g0);
        let h_even1 = (h_odd0 << 2).wrapping_add(gls1);
        let h_odd1 = h_even1.wrapping_add(g1);

        // Check even positions with mask_s_ls
        let hashes_even = _mm_set_epi64x(h_even1 as i64, h_even0 as i64);
        let masked_even = _mm_and_si128(hashes_even, mask_s_ls_vec);
        let zeros_even = _mm_cmpeq_epi64(masked_even, _mm_setzero_si128());
        let match_even = _mm_movemask_epi8(zeros_even) as u32;

        if match_even != 0 {
            let first_byte = match_even.trailing_zeros();
            let first_lane = (first_byte / 8) as usize;
            return match first_lane {
                0 => (h_even0, a0),
                1 => (h_even1, a1),
                _ => unreachable!(),
            };
        }

        // Check odd positions with mask_s
        let hashes_odd = _mm_set_epi64x(h_odd1 as i64, h_odd0 as i64);
        let masked_odd = _mm_and_si128(hashes_odd, mask_s_vec);
        let zeros_odd = _mm_cmpeq_epi64(masked_odd, _mm_setzero_si128());
        let match_odd = _mm_movemask_epi8(zeros_odd) as u32;

        if match_odd != 0 {
            let first_byte = match_odd.trailing_zeros();
            let first_lane = (first_byte / 8) as usize;
            return match first_lane {
                0 => (h_odd0, a0 + 1),
                1 => (h_odd1, a1 + 1),
                _ => unreachable!(),
            };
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
    let mask_l_vec = _mm_set1_epi64x(mask_l as i64);
    let mask_l_ls_vec = _mm_set1_epi64x(mask_l_ls as i64);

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

        let hashes_even = _mm_set_epi64x(h_even1 as i64, h_even0 as i64);
        let masked_even = _mm_and_si128(hashes_even, mask_l_ls_vec);
        let zeros_even = _mm_cmpeq_epi64(masked_even, _mm_setzero_si128());
        let match_even = _mm_movemask_epi8(zeros_even) as u32;

        if match_even != 0 {
            let first_byte = match_even.trailing_zeros();
            let first_lane = (first_byte / 8) as usize;
            return match first_lane {
                0 => (h_even0, a0),
                1 => (h_even1, a1),
                _ => unreachable!(),
            };
        }

        let hashes_odd = _mm_set_epi64x(h_odd1 as i64, h_odd0 as i64);
        let masked_odd = _mm_and_si128(hashes_odd, mask_l_vec);
        let zeros_odd = _mm_cmpeq_epi64(masked_odd, _mm_setzero_si128());
        let match_odd = _mm_movemask_epi8(zeros_odd) as u32;

        if match_odd != 0 {
            let first_byte = match_odd.trailing_zeros();
            let first_lane = (first_byte / 8) as usize;
            return match first_lane {
                0 => (h_odd0, a0 + 1),
                1 => (h_odd1, a1 + 1),
                _ => unreachable!(),
            };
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
    use super::*;

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_sse41_v2016() {
        if !is_x86_feature_detected!("sse4.1") {
            println!("SSE4.1 not available, skipping test");
            return;
        }

        let gear = [0x123456789abcdef0u64; 256];
        let source = vec![42u8; 2048];

        let (hash, pos) =
            unsafe { cut_v2016_sse41(&source, 64, 256, 1024, 0xFFFFFFFF, 0xFFFF, &gear) };

        assert!(pos >= 64);
        assert!(pos <= 1024);
        println!("SSE4.1 v2016: hash={:016x}, pos={}", hash, pos);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_sse41_v2020() {
        if !is_x86_feature_detected!("sse4.1") {
            println!("SSE4.1 not available, skipping test");
            return;
        }

        let gear = [0x123456789abcdef0u64; 256];
        let gear_ls = [0x2468acf13579bde0u64; 256];
        let source = vec![42u8; 2048];

        let (hash, pos) = unsafe {
            cut_v2020_sse41(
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
        println!("SSE4.1 v2020: hash={:016x}, pos={}", hash, pos);
    }
}
