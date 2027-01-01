//! Cyclic BWT uses zero-based rows, unlike the ordinary sentinel BWT.
use std::cmp::Ordering;

// Compare rotations in linear time. A mismatch after k equal symbols rules
// out the losing start and its next k shifts. Keep the earliest equal start
// so periodic input gets the same primary row as libsais.
fn least_rotation(t: &[u8]) -> usize {
    let n = t.len();
    let (mut i, mut j, mut k) = (0, 1, 0);
    while i < n && j < n && k < n {
        let at = |p: usize| t[if p >= n { p - n } else { p }];
        match at(i + k).cmp(&at(j + k)) {
            Ordering::Equal => {
                k += 1;
                continue;
            }
            Ordering::Greater => {
                i += k + 1;
                if i == j {
                    i += 1;
                }
            }
            Ordering::Less => {
                j += k + 1;
                if j == i {
                    j += 1;
                }
            }
        }
        k = 0;
    }
    i.min(j)
}

pub(crate) fn forward<I>(
    t: &[u8],
    u: &mut [u8],
    a: &mut [I],
    fs: I,
    sort: impl FnOnce(&[u8], &mut [I]) -> I,
) -> Result<I, I>
where
    I: Copy + TryFrom<usize> + TryInto<usize> + From<i8> + Ord,
{
    let n = t.len();
    let invalid = I::from(-1);
    let extra = fs.try_into().map_err(|_| invalid)?;
    if I::try_from(n).is_err() || u.len() < n || a.len() < n.saturating_add(extra) {
        return Err(invalid);
    }
    // The suffix order of the least rotation is also its cyclic order.
    // Use the output slice for the rotation and read preceding bytes from
    // the original input, so no additional input-sized allocation is needed.
    let start = least_rotation(t);
    let origin = n - start;
    u[..origin].copy_from_slice(&t[start..]);
    u[origin..n].copy_from_slice(&t[..start]);
    let status = sort(&u[..n], a);
    if status < I::from(0) {
        return Err(status);
    }
    let mut row = 0;
    for (i, (&suffix, byte)) in a.iter().zip(&mut u[..n]).enumerate() {
        let pos = suffix.try_into().map_err(|_| invalid)?;
        let offset = if pos >= origin {
            pos - origin
        } else {
            pos + start
        };
        if offset == 0 {
            row = i;
        }
        *byte = t[if offset == 0 { n - 1 } else { offset - 1 }];
    }
    I::try_from(row).map_err(|_| invalid)
}

// Build the last-to-first permutation in the caller's workspace. Construct
// ranks from the actual bytes so a stale frequency hint cannot index outside it.
pub(crate) fn inverse<I: Copy + TryFrom<usize> + TryInto<usize> + From<i8> + Eq>(
    t: &[u8],
    u: &mut [u8],
    a: &mut [I],
    freq: Option<&[I]>,
    index: I,
) -> Result<I, I> {
    let n = t.len();
    let invalid = I::from(-1);
    let mut row = index.try_into().map_err(|_| invalid)?;
    if I::try_from(n).is_err()
        || u.len() < n
        || a.len() < n
        || row >= n.max(1)
        || freq.is_some_and(|f| f.len() < 256)
    {
        return Err(invalid);
    }
    let mut ranks = [0usize; 256];
    for &byte in t {
        ranks[byte as usize] += 1;
    }
    let mut sum = 0;
    for (c, slot) in ranks.iter_mut().enumerate() {
        if freq.is_some_and(|f| f[c].try_into().ok() != Some(*slot)) {
            return Err(invalid);
        }
        let count = *slot;
        *slot = sum;
        sum += count;
    }
    for (&byte, slot) in t.iter().zip(a.iter_mut()) {
        let next = &mut ranks[byte as usize];
        *slot = I::try_from(*next).map_err(|_| invalid)?;
        *next += 1;
    }
    for byte in u[..n].iter_mut().rev() {
        *byte = t[row];
        row = a[row].try_into().map_err(|_| invalid)?;
    }
    Ok(I::from(0))
}

#[cfg(test)]
mod tests {
    use crate::{libsais64::*, *};
    #[cfg(feature = "upstream-c")]
    unsafe extern "C" {
        #[link_name = "libsais_bwt_cyclic"]
        fn c_forward(t: *const u8, u: *mut u8, a: *mut i32, n: i32, fs: i32, f: *mut i32) -> i32;
        #[link_name = "libsais_unbwt_cyclic"]
        fn c_inverse(
            t: *const u8,
            u: *mut u8,
            a: *mut i32,
            n: i32,
            f: *const i32,
            index: i32,
        ) -> i32;
    }

    fn check(t: &[u8]) {
        let n = t.len();
        let mut a = vec![0; n + 1];
        let mut wide = vec![0i64; n + 1];
        let mut f = [0; 256];
        let mut u = vec![0; n + 1];
        let mut v = vec![0; n + 1];
        let i = libsais_bwt_cyclic(t, &mut u, &mut a, 1, Some(&mut f));
        assert!(i >= 0 && (i as usize) < n.max(1));
        assert_eq!(
            libsais64_bwt_cyclic(t, &mut v, &mut wide, 1, None),
            i as i64
        );
        assert_eq!(u, v);
        assert_eq!(
            libsais_unbwt_cyclic(&u[..n], &mut v, &mut a, Some(&f), i),
            0
        );
        assert_eq!(&v[..n], t);
        v.fill(0);
        assert_eq!(
            libsais64_unbwt_cyclic(&u[..n], &mut v, &mut wide, None, i as i64),
            0
        );
        assert_eq!(&v[..n], t);
        #[cfg(feature = "upstream-c")]
        {
            let mut cf = [0; 256];
            // SAFETY: n fits i32, a has n+1 slots, v and t hold at least n
            // bytes. Neither buffer aliases the other or the frequency table.
            let expected = unsafe {
                c_forward(
                    t.as_ptr(),
                    v.as_mut_ptr(),
                    a.as_mut_ptr(),
                    n as i32,
                    1,
                    cf.as_mut_ptr(),
                )
            };
            assert_eq!(i, expected, "input {t:?}");
            assert_eq!(u, v);
            assert_eq!(f, cf);
            // SAFETY: same bounds, with the C primary row and frequencies.
            assert_eq!(
                unsafe {
                    c_inverse(
                        u.as_ptr(),
                        v.as_mut_ptr(),
                        a.as_mut_ptr(),
                        n as i32,
                        cf.as_ptr(),
                        i,
                    )
                },
                0
            );
            assert_eq!(&v[..n], t);
        }
    }

    #[test]
    fn cyclic_rows_and_round_trips() {
        for n in 0..=8 {
            for bits in 0..1usize << n {
                let input: Vec<_> = (0..n).map(|pos| ((bits >> pos) & 1) as u8).collect();
                check(&input);
            }
        }
        check(b"mississippi");
        check(b"\xff\0\x01\xff\0\x01");
        check(
            &(0..70001u32)
                .map(|i| i.wrapping_mul(2654435761).rotate_left(13) as u8)
                .collect::<Vec<_>>(),
        );
    }

    #[test]
    fn cyclic_context_and_threads() {
        let mut ctx = crate::create_ctx().unwrap();
        let mut reverse = crate::unbwt_create_ctx().unwrap();
        let mut a = [0; 7];
        let mut wide = [0; 7];
        let mut out = [0; 6];
        let mut restored = [0; 6];
        for t in [b"banana", b"ababab", b"aaaaaa"] {
            let i = libsais_bwt_cyclic_ctx(&mut ctx, t, &mut out, &mut a, 0, None);
            assert_eq!(
                libsais_unbwt_cyclic_ctx(&mut reverse, &out, &mut restored, &mut a, None, i),
                0
            );
            assert_eq!(&restored, t);
            assert_eq!(
                libsais_bwt_cyclic_omp(t, &mut restored, &mut a, 0, None, 2),
                i
            );
            assert_eq!(out, restored);
            assert_eq!(
                libsais_unbwt_cyclic_omp(&out, &mut restored, &mut a, None, i, 2),
                0
            );
            assert_eq!(&restored, t);
            assert_eq!(
                libsais64_bwt_cyclic_omp(t, &mut restored, &mut wide, 0, None, 2),
                i as i64
            );
            assert_eq!(out, restored);
            assert_eq!(
                libsais64_unbwt_cyclic_omp(&out, &mut restored, &mut wide, None, i as i64, 2),
                0
            );
            assert_eq!(&restored, t);
        }
    }

    #[test]
    fn reject_invalid_dimensions() {
        assert_eq!(libsais_omp(b"a", &mut [], 0, None, 1), -1);
        assert_eq!(libsais_gsa_omp(&[0], &mut [], 0, None, 1), -1);
        assert_eq!(libsais_int_omp(&mut [0], &mut [], 1, 0, 1), -1);
        assert_eq!(libsais_int(&mut [0, 2], &mut [0; 2], 2, 0), -1);
        assert_eq!(libsais64_omp(&[], &mut [], 0, None, 1 << 32), -1);
        assert_eq!(
            libsais16x64::libsais16x64_omp(&[], &mut [], 0, None, 1 << 32),
            -1
        );
        assert_eq!(libsais_bwt_cyclic(b"a", &mut [], &mut [0], 0, None), -1);
        assert_eq!(libsais_unbwt_cyclic(b"a", &mut [0], &mut [0], None, 1), -1);
        assert_eq!(
            libsais_unbwt_cyclic(b"a", &mut [0], &mut [0], Some(&[0; 256]), 0),
            -1
        );
    }
}

#[cfg(test)]
mod validation {
    use crate::{libsais64::*, *};

    #[test]
    fn malformed_suffixes_and_frequencies() {
        for sa in [[-1, 0], [0, 2], [0, 0]] {
            let mut out = [i32::MAX; 2];
            assert_eq!(libsais_plcp(b"ab", &sa, &mut out), -1);
            assert_eq!(libsais16::libsais16_plcp(&[1, 2], &sa, &mut out), -1);
            let wide = sa.map(i64::from);
            assert_eq!(libsais64_plcp(b"ab", &wide, &mut [0; 2]), -1);
            assert_eq!(
                libsais16x64::libsais16x64_plcp(&[1, 2], &wide, &mut [0; 2]),
                -1
            );
        }
        assert_eq!(libsais_lcp(&[0], &[-1], &mut [0]), -1);
        assert_eq!(libsais64_lcp_omp(&[0], &[1], &mut [0], 2), -1);
        assert_eq!(
            libsais_unbwt(b"ba", &mut [0; 2], &mut [0; 3], Some(&[i32::MAX; 256]), 1),
            -1
        );
        assert_eq!(
            libsais64_unbwt(b"ba", &mut [0; 2], &mut [0; 3], Some(&[i64::MAX; 256]), 1),
            -1
        );
        assert_eq!(
            libsais16::libsais16_unbwt(
                &[2, 1],
                &mut [0; 2],
                &mut [0; 3],
                Some(&vec![-1; 65536]),
                1
            ),
            -1
        );
    }

    #[test]
    fn sparse_alphabets_preserve_input_and_suffix_order() {
        let input = [i64::MAX - 1, 0, i64::MAX - 1, 1];
        let mut t = input;
        let mut sa = [0; 4];
        assert_eq!(libsais64_long_omp(&mut t, &mut sa, i64::MAX, 0, 2), 0);
        assert_eq!(sa, [1, 3, 0, 2]);
        assert_eq!(t, input);
        assert_eq!(
            libsais16x64::libsais16x64_long(&mut t, &mut sa, i64::MAX, 0),
            0
        );
        assert_eq!(sa, [1, 3, 0, 2]);
        assert_eq!(t, input);
    }

    #[test]
    fn arbitrary_inverse_inputs_stay_in_bounds() {
        for t in [b"aaaa", b"abaa", b"baaa", b"abba", b"bbba", b"\xff\0\xff\0"] {
            for i in 1..=4 {
                let mut out = [0; 5];
                out[4] = 99;
                let _ = libsais_unbwt(t, &mut out, &mut [0; 5], None, i);
                assert_eq!(out[4], 99);
                let _ = libsais64_unbwt(t, &mut out, &mut [0; 5], None, i as i64);
                assert_eq!(out[4], 99);
            }
        }
    }

    #[test]
    fn prefix_comparison_stops_at_boundaries() {
        for n in 1..=65 {
            let mut t = vec![42u8; 2 * n];
            assert_eq!(extend_prefix::<_, false>(&t, 0, n, 0, n), n);
            t[n - 1] = 0;
            t[2 * n - 1] = 0;
            assert_eq!(extend_prefix::<_, true>(&t, 0, n, 0, n), n - 1);
            t[2 * n - 1] = 1;
            assert_eq!(extend_prefix::<_, false>(&t, 0, n, 0, n), n - 1);
        }
    }
}

#[test]
fn packed_workspace_respects_odd_lengths_and_scratch_boundary() {
    for n in 2..=128 {
        let t: Vec<_> = (0..n).map(|p| ((p * 13) % 17) as u8).collect();
        let mut sa = vec![-1i64; n + 4];
        let mut expected: Vec<_> = (0..n as i64).collect();
        expected.sort_by_key(|&i| &t[i as usize..]);
        assert_eq!(crate::libsais64::libsais64(&t, &mut sa, 3, None), 0);
        assert_eq!(sa[..n], expected);
        assert_eq!(sa[n + 3], -1);
    }
}
