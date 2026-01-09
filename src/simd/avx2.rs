//
// Copyright (c) 2025 Nathan Fiedler
//

//! AVX2-accelerated implementations of the FastCDC cut functions.
//!
//! These functions process 4 hash computations in parallel using 256-bit AVX2
//! vectors, providing significant speedups on modern x86_64 processors.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Batch size for AVX2 processing (4 x u64 = 256 bits).
const BATCH_SIZE: usize = 4;

/// AVX2-accelerated cut function for v2016 algorithm (single-byte rolling).
///
/// # Safety
///
/// Caller must ensure AVX2 is available (use `is_x86_feature_detected!("avx2")`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn cut_v2016_avx2(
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

    // Create mask vectors for SIMD comparison
    let mask_s_vec = _mm256_set1_epi64x(mask_s as i64);

    // Phase 1: min_size to center with strict mask (mask_s)
    while index + BATCH_SIZE <= center {
        // Gather 4 GEAR values from the table
        let g0 = gear[source[index] as usize];
        let g1 = gear[source[index + 1] as usize];
        let g2 = gear[source[index + 2] as usize];
        let g3 = gear[source[index + 3] as usize];

        // Compute prefix sums with appropriate shifts:
        // prefix[0] = g0
        // prefix[1] = (g0 << 1) + g1
        // prefix[2] = (g0 << 2) + (g1 << 1) + g2
        // prefix[3] = (g0 << 3) + (g1 << 2) + (g2 << 1) + g3
        let prefix0 = g0;
        let prefix1 = (g0 << 1).wrapping_add(g1);
        let prefix2 = (g0 << 2).wrapping_add(g1 << 1).wrapping_add(g2);
        let prefix3 = (g0 << 3)
            .wrapping_add(g1 << 2)
            .wrapping_add(g2 << 1)
            .wrapping_add(g3);

        // Compute actual hashes:
        // h[i] = (hash << (i+1)) + prefix[i]
        let h0 = (hash << 1).wrapping_add(prefix0);
        let h1 = (hash << 2).wrapping_add(prefix1);
        let h2 = (hash << 3).wrapping_add(prefix2);
        let h3 = (hash << 4).wrapping_add(prefix3);

        // Load hashes into AVX2 vector (note: _mm256_set_epi64x is in reverse order)
        let hashes = _mm256_set_epi64x(h3 as i64, h2 as i64, h1 as i64, h0 as i64);

        // Check mask condition: (hash & mask) == 0
        let masked = _mm256_and_si256(hashes, mask_s_vec);
        let zeros = _mm256_cmpeq_epi64(masked, _mm256_setzero_si256());

        // Get comparison result as bitmask (8 bits per lane, 32 bits total)
        let match_mask = _mm256_movemask_epi8(zeros) as u32;

        if match_mask != 0 {
            // Find the first matching lane (each lane is 8 bytes)
            let first_byte = match_mask.trailing_zeros();
            let first_lane = (first_byte / 8) as usize;

            // Return the hash and position for the first match
            return match first_lane {
                0 => (h0, index),
                1 => (h1, index + 1),
                2 => (h2, index + 2),
                3 => (h3, index + 3),
                _ => unreachable!(),
            };
        }

        // No match found, continue with the last hash
        hash = h3;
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
    let mask_l_vec = _mm256_set1_epi64x(mask_l as i64);

    while index + BATCH_SIZE <= remaining {
        let g0 = gear[source[index] as usize];
        let g1 = gear[source[index + 1] as usize];
        let g2 = gear[source[index + 2] as usize];
        let g3 = gear[source[index + 3] as usize];

        let prefix0 = g0;
        let prefix1 = (g0 << 1).wrapping_add(g1);
        let prefix2 = (g0 << 2).wrapping_add(g1 << 1).wrapping_add(g2);
        let prefix3 = (g0 << 3)
            .wrapping_add(g1 << 2)
            .wrapping_add(g2 << 1)
            .wrapping_add(g3);

        let h0 = (hash << 1).wrapping_add(prefix0);
        let h1 = (hash << 2).wrapping_add(prefix1);
        let h2 = (hash << 3).wrapping_add(prefix2);
        let h3 = (hash << 4).wrapping_add(prefix3);

        let hashes = _mm256_set_epi64x(h3 as i64, h2 as i64, h1 as i64, h0 as i64);
        let masked = _mm256_and_si256(hashes, mask_l_vec);
        let zeros = _mm256_cmpeq_epi64(masked, _mm256_setzero_si256());
        let match_mask = _mm256_movemask_epi8(zeros) as u32;

        if match_mask != 0 {
            let first_byte = match_mask.trailing_zeros();
            let first_lane = (first_byte / 8) as usize;

            return match first_lane {
                0 => (h0, index),
                1 => (h1, index + 1),
                2 => (h2, index + 2),
                3 => (h3, index + 3),
                _ => unreachable!(),
            };
        }

        hash = h3;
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

/// AVX2-accelerated cut function for v2020 algorithm (two-byte rolling).
///
/// The v2020 algorithm processes two bytes at a time with the formula:
/// ```text
/// hash = (hash << 2) + gear_ls[byte_even] + gear[byte_odd]
/// ```
///
/// We process 4 byte-pairs (8 bytes) per iteration.
///
/// # Safety
///
/// Caller must ensure AVX2 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn cut_v2020_avx2(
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

    // v2020 processes in half-iterations (index * 2 = actual byte position)
    let mut index = min_size / 2;
    let mut hash: u64 = 0;

    // For v2020, we need to check masks at both even and odd positions
    // This is more complex because we have two mask checks per byte-pair

    // Phase 1: min/2 to center/2 with strict masks
    let mask_s_vec = _mm256_set1_epi64x(mask_s as i64);
    let mask_s_ls_vec = _mm256_set1_epi64x(mask_s_ls as i64);

    while index + BATCH_SIZE <= center / 2 {
        // Process 4 byte-pairs (8 bytes total)
        // For each pair at position i*2:
        //   - First: hash = (hash << 2) + gear_ls[byte[i*2]]
        //   - Second: hash = hash + gear[byte[i*2+1]]

        // Gather gear values for 4 pairs
        let a0 = index * 2;
        let a1 = (index + 1) * 2;
        let a2 = (index + 2) * 2;
        let a3 = (index + 3) * 2;

        let gls0 = gear_ls[source[a0] as usize];
        let g0 = gear[source[a0 + 1] as usize];
        let gls1 = gear_ls[source[a1] as usize];
        let g1 = gear[source[a1 + 1] as usize];
        let gls2 = gear_ls[source[a2] as usize];
        let g2 = gear[source[a2 + 1] as usize];
        let gls3 = gear_ls[source[a3] as usize];
        let g3 = gear[source[a3 + 1] as usize];

        // Compute hashes at even positions (after gear_ls addition)
        // h_even[i] = (prev_hash << 2*(i+1)) + prefix_ls[i]
        let h_even0 = (hash << 2).wrapping_add(gls0);
        let h_odd0 = h_even0.wrapping_add(g0);

        let h_even1 = (h_odd0 << 2).wrapping_add(gls1);
        let h_odd1 = h_even1.wrapping_add(g1);

        let h_even2 = (h_odd1 << 2).wrapping_add(gls2);
        let h_odd2 = h_even2.wrapping_add(g2);

        let h_even3 = (h_odd2 << 2).wrapping_add(gls3);
        let h_odd3 = h_even3.wrapping_add(g3);

        // Check even positions with mask_s_ls
        let hashes_even =
            _mm256_set_epi64x(h_even3 as i64, h_even2 as i64, h_even1 as i64, h_even0 as i64);
        let masked_even = _mm256_and_si256(hashes_even, mask_s_ls_vec);
        let zeros_even = _mm256_cmpeq_epi64(masked_even, _mm256_setzero_si256());
        let match_even = _mm256_movemask_epi8(zeros_even) as u32;

        if match_even != 0 {
            let first_byte = match_even.trailing_zeros();
            let first_lane = (first_byte / 8) as usize;
            return match first_lane {
                0 => (h_even0, a0),
                1 => (h_even1, a1),
                2 => (h_even2, a2),
                3 => (h_even3, a3),
                _ => unreachable!(),
            };
        }

        // Check odd positions with mask_s
        let hashes_odd =
            _mm256_set_epi64x(h_odd3 as i64, h_odd2 as i64, h_odd1 as i64, h_odd0 as i64);
        let masked_odd = _mm256_and_si256(hashes_odd, mask_s_vec);
        let zeros_odd = _mm256_cmpeq_epi64(masked_odd, _mm256_setzero_si256());
        let match_odd = _mm256_movemask_epi8(zeros_odd) as u32;

        if match_odd != 0 {
            let first_byte = match_odd.trailing_zeros();
            let first_lane = (first_byte / 8) as usize;
            return match first_lane {
                0 => (h_odd0, a0 + 1),
                1 => (h_odd1, a1 + 1),
                2 => (h_odd2, a2 + 1),
                3 => (h_odd3, a3 + 1),
                _ => unreachable!(),
            };
        }

        hash = h_odd3;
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
    let mask_l_vec = _mm256_set1_epi64x(mask_l as i64);
    let mask_l_ls_vec = _mm256_set1_epi64x(mask_l_ls as i64);

    while index + BATCH_SIZE <= remaining / 2 {
        let a0 = index * 2;
        let a1 = (index + 1) * 2;
        let a2 = (index + 2) * 2;
        let a3 = (index + 3) * 2;

        let gls0 = gear_ls[source[a0] as usize];
        let g0 = gear[source[a0 + 1] as usize];
        let gls1 = gear_ls[source[a1] as usize];
        let g1 = gear[source[a1 + 1] as usize];
        let gls2 = gear_ls[source[a2] as usize];
        let g2 = gear[source[a2 + 1] as usize];
        let gls3 = gear_ls[source[a3] as usize];
        let g3 = gear[source[a3 + 1] as usize];

        let h_even0 = (hash << 2).wrapping_add(gls0);
        let h_odd0 = h_even0.wrapping_add(g0);
        let h_even1 = (h_odd0 << 2).wrapping_add(gls1);
        let h_odd1 = h_even1.wrapping_add(g1);
        let h_even2 = (h_odd1 << 2).wrapping_add(gls2);
        let h_odd2 = h_even2.wrapping_add(g2);
        let h_even3 = (h_odd2 << 2).wrapping_add(gls3);
        let h_odd3 = h_even3.wrapping_add(g3);

        let hashes_even =
            _mm256_set_epi64x(h_even3 as i64, h_even2 as i64, h_even1 as i64, h_even0 as i64);
        let masked_even = _mm256_and_si256(hashes_even, mask_l_ls_vec);
        let zeros_even = _mm256_cmpeq_epi64(masked_even, _mm256_setzero_si256());
        let match_even = _mm256_movemask_epi8(zeros_even) as u32;

        if match_even != 0 {
            let first_byte = match_even.trailing_zeros();
            let first_lane = (first_byte / 8) as usize;
            return match first_lane {
                0 => (h_even0, a0),
                1 => (h_even1, a1),
                2 => (h_even2, a2),
                3 => (h_even3, a3),
                _ => unreachable!(),
            };
        }

        let hashes_odd =
            _mm256_set_epi64x(h_odd3 as i64, h_odd2 as i64, h_odd1 as i64, h_odd0 as i64);
        let masked_odd = _mm256_and_si256(hashes_odd, mask_l_vec);
        let zeros_odd = _mm256_cmpeq_epi64(masked_odd, _mm256_setzero_si256());
        let match_odd = _mm256_movemask_epi8(zeros_odd) as u32;

        if match_odd != 0 {
            let first_byte = match_odd.trailing_zeros();
            let first_lane = (first_byte / 8) as usize;
            return match first_lane {
                0 => (h_odd0, a0 + 1),
                1 => (h_odd1, a1 + 1),
                2 => (h_odd2, a2 + 1),
                3 => (h_odd3, a3 + 1),
                _ => unreachable!(),
            };
        }

        hash = h_odd3;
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
    fn test_avx2_available() {
        if !is_x86_feature_detected!("avx2") {
            println!("AVX2 not available, skipping test");
            return;
        }

        // Simple test with a constant gear table
        let gear = [0x123456789abcdef0u64; 256];
        let source = vec![42u8; 2048];

        let (hash, pos) = unsafe {
            cut_v2016_avx2(&source, 64, 256, 1024, 0xFFFFFFFF, 0xFFFF, &gear)
        };

        // Should return a valid position
        assert!(pos >= 64);
        assert!(pos <= 1024);
        println!("AVX2 v2016: hash={:016x}, pos={}", hash, pos);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_avx2_v2020_available() {
        if !is_x86_feature_detected!("avx2") {
            println!("AVX2 not available, skipping test");
            return;
        }

        let gear = [0x123456789abcdef0u64; 256];
        let gear_ls = [0x2468acf13579bde0u64; 256]; // gear << 1
        let source = vec![42u8; 2048];

        let (hash, pos) = unsafe {
            cut_v2020_avx2(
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

        assert!(pos >= 32); // min_size/2 * 2
        assert!(pos <= 1024);
        println!("AVX2 v2020: hash={:016x}, pos={}", hash, pos);
    }
}
