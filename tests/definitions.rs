//! Checks every public transform against its definition, not against upstream,
//! so that it needs no C compiler. Invalid input must be refused, without a panic.
//!
//! `LIBSAIS_TEST_SECONDS` runs the random part longer, `LIBSAIS_TEST_SEED`
//! changes its input.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::{Duration, Instant};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 16
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn pick(&mut self, values: &[usize]) -> usize {
        values[self.below(values.len())]
    }
}

/// Random, periodic, mutated periodic, Thue-Morse, long runs, alternating.
fn text(rng: &mut Rng, n: usize, alphabet: usize) -> Vec<usize> {
    let sizes = [1, 2, 2, 3, 4, 20, 256, alphabet];
    let symbols = rng.pick(&sizes).min(alphabet);
    let low = rng.below(alphabet - symbols + 1);
    let longest = if rng.below(3) == 0 { 5_000 } else { 20 };
    let period = 1 + rng.below(n.min(longest));
    let kind = rng.below(6);
    let mut t: Vec<usize> = Vec::with_capacity(n);
    for i in 0..n {
        let fresh = low + rng.below(symbols);
        t.push(match kind {
            1 if i >= period => t[i - period],
            2 if i >= period && rng.below(500) != 0 => t[i - period],
            3 => low + (i.count_ones() as usize & 1) % symbols,
            4 if i > 0 && rng.below(64) != 0 => t[i - 1],
            5 if i % 2 == 0 => low + symbols - 1,
            5 if i % 2 == 1 && symbols > 1 => low + rng.below(symbols.min(3) - 1),
            _ => fresh,
        });
    }
    t
}

/// Suffix order in linear time. Separators (0) of a string set sort by position.
fn is_suffix_array(t: &[usize], sa: &[usize], set: bool) -> bool {
    let n = t.len();
    let mut rank = vec![usize::MAX; n + 1];
    for (i, &s) in sa.iter().enumerate() {
        if s >= n || rank[s] != usize::MAX {
            return false;
        }
        rank[s] = i + 1;
    }
    rank[n] = 0;
    sa.windows(2).all(|w| {
        let (a, b) = (w[0], w[1]);
        t[a] < t[b]
            || (t[a] == t[b]
                && if set && t[a] == 0 {
                    a < b
                } else {
                    rank[a + 1] < rank[b + 1]
                })
    })
}

fn plcp(t: &[usize], sa: &[usize], set: bool) -> Vec<usize> {
    let n = t.len();
    let mut before = vec![n; n];
    for w in sa.windows(2) {
        before[w[1]] = w[0];
    }
    let mut l = 0;
    (0..n)
        .map(|i| {
            let k = before[i];
            if k == n {
                l = 0;
                return 0;
            }
            while i.max(k) + l < n && t[i + l] == t[k + l] && !(set && t[i + l] == 0) {
                l += 1;
            }
            let value = l;
            l = l.saturating_sub(1);
            value
        })
        .collect()
}

macro_rules! check {
    ($context:expr, $what:expr, $ok:expr) => {
        if !$ok {
            return Err(format!("{}: {}", $what, $context));
        }
    };
}

macro_rules! module {
    ($check:ident, $path:path, $symbol:ty, $index:ty, $alphabet:expr,
     $sa:ident, $sa_omp:ident, $gsa:ident, $gsa_omp:ident, $int:ident, $int_omp:ident,
     $bwt:ident, $bwt_omp:ident, $aux:ident, $aux_omp:ident,
     $unbwt:ident, $unbwt_omp:ident, $unaux:ident, $unaux_omp:ident,
     $plcp:ident, $plcp_gsa:ident, $lcp:ident, $lcp_omp:ident
     $(, $cyclic:ident, $uncyclic:ident)?) => {
        fn $check(text: &[usize], fs: usize, r: usize, threads: usize) -> Result<(), String> {
            use $path::*;
            let n = text.len();
            let context = || {
                let head = &text[..n.min(24)];
                format!("{} n={n} fs={fs} r={r} threads={threads} text={head:?}", stringify!($check))
            };
            let t: Vec<$symbol> = text.iter().map(|&c| c as $symbol).collect();
            let wide = |v: &[$index]| v.iter().map(|&x| x as usize).collect::<Vec<_>>();
            let narrow = |v: &[usize]| v.iter().map(|&x| x as $index).collect::<Vec<_>>();
            let (f, th) = (fs as $index, threads as $index);
            let omp = threads > 1;
            let mut counts = vec![0 as $index; $alphabet];
            for &c in text {
                counts[c] += 1;
            }

            let mut sa = vec![0 as $index; n + fs];
            let mut freq = vec![7 as $index; $alphabet];
            let status = if omp {
                $sa_omp(&t, &mut sa, f, Some(&mut freq), th)
            } else {
                $sa(&t, &mut sa, f, Some(&mut freq))
            };
            let order = wide(&sa[..n]);
            check!(context(), "suffix array", status == 0 && is_suffix_array(text, &order, false));
            check!(context(), "frequencies", freq == counts);

            let lengths = plcp(text, &order, false);
            let mut p = vec![0 as $index; n];
            let mut l = vec![0 as $index; n];
            check!(context(), "plcp", $plcp(&t, &sa[..n], &mut p) == 0 && wide(&p) == lengths);
            let status = if omp { $lcp_omp(&p, &sa[..n], &mut l, th) } else { $lcp(&p, &sa[..n], &mut l) };
            let by_rank: Vec<usize> = order.iter().map(|&s| lengths[s]).collect();
            check!(context(), "lcp", status == 0 && wide(&l) == by_rank);

            // BWT with the sentinel row removed; rows are counted from one.
            let primary = order.iter().position(|&s| s == 0).unwrap() + 1;
            let mut bwt = vec![t[n - 1]];
            bwt.extend(order.iter().filter(|&&s| s > 0).map(|&s| t[s - 1]));
            let mut u = vec![0 as $symbol; n];
            let mut a = vec![0 as $index; n + fs + 1];
            let row = if omp { $bwt_omp(&t, &mut u, &mut a, f, None, th) } else { $bwt(&t, &mut u, &mut a, f, None) };
            check!(context(), "bwt", row as usize == primary && u == bwt);
            let status = if omp {
                $unbwt_omp(&bwt, &mut u, &mut a, Some(&counts), row, th)
            } else {
                $unbwt(&bwt, &mut u, &mut a, None, row)
            };
            check!(context(), "inverse bwt", status == 0 && u == t);

            let mut rows = vec![0usize; (n - 1) / r + 1];
            for (i, &s) in order.iter().enumerate().filter(|(_, &s)| s % r == 0) {
                rows[s / r] = i + 1;
            }
            let mut sampled = vec![0 as $index; rows.len()];
            let status = if omp {
                $aux_omp(&t, &mut u, &mut a, f, None, r as $index, &mut sampled, th)
            } else {
                $aux(&t, &mut u, &mut a, f, None, r as $index, &mut sampled)
            };
            check!(context(), "bwt with samples", status == 0 && u == bwt && wide(&sampled) == rows);
            let rows = narrow(&rows);
            let status = if omp {
                $unaux_omp(&bwt, &mut u, &mut a, None, r as $index, &rows, th)
            } else {
                $unaux(&bwt, &mut u, &mut a, Some(&counts), r as $index, &rows)
            };
            check!(context(), "inverse bwt with samples", status == 0 && u == t);

            $(
                let row = $cyclic(&t, &mut u, &mut a, f, None);
                check!(context(), "cyclic bwt", row >= 0);
                if n <= 300 {
                    let mut turns: Vec<usize> = (0..n).collect();
                    let turn = |s: usize| (0..n).map(move |i| text[(s + i) % n]);
                    turns.sort_by(|&x, &y| turn(x).cmp(turn(y)));
                    let last = turns.iter().map(|&s| t[(s + n - 1) % n]);
                    check!(context(), "cyclic bwt", u.iter().copied().eq(last));
                }
                let transformed = u.clone();
                let status = $uncyclic(&transformed, &mut u, &mut a, None, row);
                check!(context(), "inverse cyclic bwt", status == 0 && u == t);
            )?

            // Integer alphabets, as small as the text allows or larger.
            let k = text.iter().max().unwrap() + 1 + if r == 2 { 0 } else { r.min(5_000) };
            let integers = narrow(text);
            let mut work = integers.clone();
            let status = if omp {
                $int_omp(&mut work, &mut sa, k as $index, f, th)
            } else {
                $int(&mut work, &mut sa, k as $index, f)
            };
            check!(context(), "integer suffix array", status == 0 && wide(&sa[..n]) == order);
            check!(context(), "integer text restored", work == integers);

            // String sets without empty strings.
            let mut set: Vec<usize> = text.to_vec();
            set[n - 1] = 0;
            set[0] = set[0].max(1);
            for i in 1..n {
                if set[i - 1] == 0 && set[i] == 0 {
                    set[i - 1] = 1;
                }
            }
            if n > 1 {
                set[0] = set[0].max(1);
                let t: Vec<$symbol> = set.iter().map(|&c| c as $symbol).collect();
                let status = if omp { $gsa_omp(&t, &mut sa, f, None, th) } else { $gsa(&t, &mut sa, f, None) };
                let order = wide(&sa[..n]);
                check!(context(), "string set", status == 0 && is_suffix_array(&set, &order, true));
                let status = $plcp_gsa(&t, &sa[..n], &mut p);
                check!(context(), "string set plcp", status == 0 && wide(&p) == plcp(&set, &order, true));
            }
            Ok(())
        }
    };
}

module!(
    bytes,
    libsais_rs,
    u8,
    i32,
    256,
    libsais,
    libsais_omp,
    libsais_gsa,
    libsais_gsa_omp,
    libsais_int,
    libsais_int_omp,
    libsais_bwt,
    libsais_bwt_omp,
    libsais_bwt_aux,
    libsais_bwt_aux_omp,
    libsais_unbwt,
    libsais_unbwt_omp,
    libsais_unbwt_aux,
    libsais_unbwt_aux_omp,
    libsais_plcp,
    libsais_plcp_gsa,
    libsais_lcp,
    libsais_lcp_omp,
    libsais_bwt_cyclic,
    libsais_unbwt_cyclic
);
module!(
    bytes64,
    libsais_rs::libsais64,
    u8,
    i64,
    256,
    libsais64,
    libsais64_omp,
    libsais64_gsa,
    libsais64_gsa_omp,
    libsais64_int,
    libsais64_int_omp,
    libsais64_bwt,
    libsais64_bwt_omp,
    libsais64_bwt_aux,
    libsais64_bwt_aux_omp,
    libsais64_unbwt,
    libsais64_unbwt_omp,
    libsais64_unbwt_aux,
    libsais64_unbwt_aux_omp,
    libsais64_plcp,
    libsais64_plcp_gsa,
    libsais64_lcp,
    libsais64_lcp_omp,
    libsais64_bwt_cyclic,
    libsais64_unbwt_cyclic
);
module!(
    words,
    libsais_rs::libsais16,
    u16,
    i32,
    65_536,
    libsais16,
    libsais16_omp,
    libsais16_gsa,
    libsais16_gsa_omp,
    libsais16_int,
    libsais16_int_omp,
    libsais16_bwt,
    libsais16_bwt_omp,
    libsais16_bwt_aux,
    libsais16_bwt_aux_omp,
    libsais16_unbwt,
    libsais16_unbwt_omp,
    libsais16_unbwt_aux,
    libsais16_unbwt_aux_omp,
    libsais16_plcp,
    libsais16_plcp_gsa,
    libsais16_lcp,
    libsais16_lcp_omp
);
module!(
    words64,
    libsais_rs::libsais16x64,
    u16,
    i64,
    65_536,
    libsais16x64,
    libsais16x64_omp,
    libsais16x64_gsa,
    libsais16x64_gsa_omp,
    libsais16x64_int,
    libsais16x64_int_omp,
    libsais16x64_bwt,
    libsais16x64_bwt_omp,
    libsais16x64_bwt_aux,
    libsais16x64_bwt_aux_omp,
    libsais16x64_unbwt,
    libsais16x64_unbwt_omp,
    libsais16x64_unbwt_aux,
    libsais16x64_unbwt_aux_omp,
    libsais16x64_plcp,
    libsais16x64_plcp_gsa,
    libsais16x64_lcp,
    libsais16x64_lcp_omp
);

type Check = fn(&[usize], usize, usize, usize) -> Result<(), String>;

/// Collect failures, including panics, so that one run shows their pattern.
fn run(failures: &mut Vec<String>, check: Check, t: &[usize], fs: usize, r: usize, threads: usize) {
    let result = catch_unwind(AssertUnwindSafe(|| check(t, fs, r, threads)));
    match result {
        Ok(Ok(())) => {}
        Ok(Err(message)) => failures.push(message),
        Err(_) => failures.push(format!(
            "panic: n={} fs={fs} r={r} threads={threads} {t:.24?}",
            t.len()
        )),
    }
}

fn report(failures: &[String], checked: usize) {
    assert!(
        failures.is_empty(),
        "{} of {checked} inputs failed, the first ones:\n{}",
        failures.len(),
        failures[..failures.len().min(12)].join("\n")
    );
}

fn all_strings(check: Check, symbols: &[usize], longest: usize) {
    let mut failures = Vec::new();
    let mut checked = 0;
    for n in 1..=longest {
        for code in 0..symbols.len().pow(n as u32) {
            let mut code = code;
            let t: Vec<usize> = (0..n)
                .map(|_| {
                    let symbol = symbols[code % symbols.len()];
                    code /= symbols.len();
                    symbol
                })
                .collect();
            run(&mut failures, check, &t, 0, 2, 1);
            checked += 1;
        }
    }
    report(&failures, checked);
}

#[test]
fn all_short_strings_of_two_bytes() {
    all_strings(bytes, &[65, 67], 13);
}

#[test]
fn all_short_strings_of_three_bytes() {
    all_strings(bytes, &[0, 1, 255], 8);
}

#[test]
fn all_short_strings_of_two_bytes_with_64_bit_indexes() {
    all_strings(bytes64, &[65, 67], 11);
}

#[test]
fn all_short_strings_of_words() {
    all_strings(words, &[1, 65_535], 5);
    all_strings(words64, &[0, 300], 5);
}

/// Two alternating symbols have the most LMS suffixes a text can have.
#[test]
fn alternating_symbols_of_every_length() {
    let mut failures = Vec::new();
    for n in 1..700 {
        for (even, odd) in [(67, 65), (65, 67)] {
            let t: Vec<usize> = (0..n)
                .map(|i| if i % 2 == 0 { even } else { odd })
                .collect();
            run(&mut failures, bytes, &t, 0, 4, 1);
            run(&mut failures, bytes64, &t, 0, 4, 1);
        }
    }
    report(&failures, 2_800);
}

/// Every place where the buckets of an integer alphabet can lie: on their own
/// or in the free space of the suffix array. Small enough for Miri.
#[test]
fn integer_buckets_in_the_free_space() {
    let mut rng = Rng(5);
    for (n, k) in [(90, 600), (90, 3), (260, 1_100)] {
        let period = 7;
        let mut t: Vec<i32> = (0..n).map(|_| rng.below(k) as i32).collect();
        for i in period..n {
            if rng.below(12) != 0 {
                t[i] = t[i - period];
            }
        }
        t[0] = k as i32 - 1;
        let text: Vec<usize> = t.iter().map(|&c| c as usize).collect();
        for buckets in [0, 1, 2, 4, 6] {
            let fs = 2_000.max(buckets * k + 16);
            let mut sa = vec![0; n + fs];
            let status = libsais_rs::libsais_int(&mut t, &mut sa, k as i32, fs as i32);
            let order: Vec<usize> = sa[..n].iter().map(|&s| s as usize).collect();
            assert!(
                status == 0 && is_suffix_array(&text, &order, false),
                "n={n} k={k} fs={fs}"
            );
            // These sort 32-bit values in the memory of the 64-bit arrays.
            let mut long: Vec<i64> = t.iter().map(|&c| i64::from(c)).collect();
            let mut sa = vec![0; n + fs];
            let status =
                libsais_rs::libsais64::libsais64_int(&mut long, &mut sa, k as i64, fs as i64);
            assert!(status == 0 && sa[..n].iter().map(|&s| s as usize).eq(order));
            assert!(long.iter().zip(&t).all(|(&a, &b)| a == i64::from(b)));
        }
    }
}

/// The last worker also takes the remainder of the other blocks. Here all
/// suffixes of the largest symbol form one block with two cache entries each.
#[test]
fn bwt_samples_when_blocks_fill_the_worker_cache() {
    let mut failures = Vec::new();
    let mut rng = Rng(7);
    for threads in [4, 8] {
        for size in (98_080..98_200).step_by(5).chain(97_960..97_990) {
            let t: Vec<usize> = (0..2 * size)
                .map(|i| if i % 2 == 1 { 208 } else { rng.below(200) })
                .collect();
            let t8: Vec<u8> = t.iter().map(|&c| c as u8).collect();
            let result = catch_unwind(|| {
                let mut u = vec![0; t8.len()];
                let (mut a, mut rows) = (vec![0; t8.len()], vec![0; t8.len() / 64 + 1]);
                let status = libsais_rs::libsais_bwt_aux_omp(
                    &t8, &mut u, &mut a, 0, None, 64, &mut rows, threads,
                );
                let mut back = vec![0; t8.len()];
                let mut a = vec![0; t8.len() + 1];
                status == 0
                    && libsais_rs::libsais_unbwt_aux(&u, &mut back, &mut a, None, 64, &rows) == 0
                    && back == t8
            });
            if !matches!(result, Ok(true)) {
                failures.push(format!("size={size} threads={threads}"));
            }
        }
    }
    report(&failures, 108);
}

fn random(check: Check, alphabet: usize, longest: usize, seed: u64) {
    let number = |name| {
        std::env::var(name)
            .ok()
            .and_then(|v: String| v.parse::<u64>().ok())
    };
    let time = Duration::from_secs(number("LIBSAIS_TEST_SECONDS").unwrap_or(4));
    let mut rng =
        Rng((number("LIBSAIS_TEST_SEED").unwrap_or(1) << 8 | seed)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let start = Instant::now();
    let mut failures = Vec::new();
    let mut checked = 0;
    while start.elapsed() < time {
        let limit = rng.pick(&[20, 40, 40, 300, 600, 600, 2_000, 5_000]);
        let limit = if rng.below(12) == 0 { longest } else { limit };
        let n = 1 + rng.below(limit);
        let t = text(&mut rng, n, alphabet);
        let fs = rng.pick(&[0, 0, 1, 1_000, 2_100, 6 * alphabet.min(1_000), 2 * n]);
        let r = 2 << rng.below(12);
        let threads = rng.pick(&[1, 1, 2, 4, 5, 8]);
        run(&mut failures, check, &t, fs, r, threads);
        checked += 1;
    }
    println!("{checked} random inputs");
    report(&failures, checked);
}

#[test]
fn random_bytes() {
    random(bytes, 256, 300_000, 1);
}

#[test]
fn random_bytes_with_64_bit_indexes() {
    random(bytes64, 256, 300_000, 2);
}

#[test]
fn random_words() {
    random(words, 65_536, 150_000, 3);
}

#[test]
fn random_words_with_64_bit_indexes() {
    random(words64, 65_536, 150_000, 4);
}

macro_rules! refuses_damaged_arrays {
    ($name:ident, $path:path, $symbol:ty, $index:ty, [$($plcp:ident),*], [$($plcp_omp:ident),*],
     [$($plcp_int:ident, $plcp_int_omp:ident)?], $lcp:ident, $lcp_omp:ident,
     $int:ident, $int_omp:ident) => {
        /// Suffixes that are missing, doubled or out of range, in short arrays
        /// and in ones long enough for the worker threads.
        #[test]
        fn $name() {
            use $path::*;
            for n in [1usize, 2, 9, 200, 70_000] {
                let mut t = vec![1 as $symbol; n];
                t[n - 1] = 0;
                let integers: Vec<$index> = t.iter().map(|&c| c as $index).collect();
                let good: Vec<$index> = (0..n as $index).rev().collect();
                let bad = [n as $index, <$index>::MAX, -1, <$index>::MIN];
                for at in [0, n / 2, n - 1] {
                    for value in bad.into_iter().chain([good[(at + 1) % n]]) {
                        let mut sa = good.clone();
                        sa[at] = value;
                        let doubled = (0..n as $index).contains(&value);
                        if doubled && n == 1 {
                            continue;
                        }
                        let what = format!("n={n} at={at} value={value}");
                        let mut out = vec![0 as $index; n];
                        $(assert_eq!($plcp(&t, &sa, &mut out), -1, "{what}");)*
                        $(assert_eq!($plcp_int(&integers, &sa, &mut out), -1, "{what}");)?
                        for threads in [1, 2, 7] {
                            $(assert_eq!($plcp_omp(&t, &sa, &mut out, threads), -1, "{what}");)*
                            $(assert_eq!($plcp_int_omp(&integers, &sa, &mut out, threads), -1, "{what}");)?
                        }
                        if !doubled {
                            let plcp = vec![0 as $index; n];
                            assert_eq!($lcp(&plcp, &sa, &mut out), -1, "{what}");
                            assert_eq!($lcp_omp(&plcp, &sa, &mut out, 3), -1, "{what}");
                        }
                    }
                    for value in [5, <$index>::MAX, -1, <$index>::MIN] {
                        // Upstream sorts a single symbol without looking at it.
                        if n == 1 {
                            continue;
                        }
                        let mut work = integers.clone();
                        work[at] = value;
                        let mut sa = vec![0 as $index; n];
                        assert_eq!($int(&mut work, &mut sa, 5, 0), -1, "symbol {value}");
                        assert_eq!($int_omp(&mut work, &mut sa, 5, 0, 3), -1, "symbol {value}");
                    }
                }
            }
        }
    };
}

refuses_damaged_arrays!(
    refuses_damaged_arrays_of_bytes,
    libsais_rs,
    u8,
    i32,
    [libsais_plcp, libsais_plcp_gsa],
    [libsais_plcp_omp, libsais_plcp_gsa_omp],
    [libsais_plcp_int, libsais_plcp_int_omp],
    libsais_lcp,
    libsais_lcp_omp,
    libsais_int,
    libsais_int_omp
);
refuses_damaged_arrays!(
    refuses_damaged_arrays_of_bytes_with_64_bit_indexes,
    libsais_rs::libsais64,
    u8,
    i64,
    [libsais64_plcp, libsais64_plcp_gsa],
    [libsais64_plcp_omp, libsais64_plcp_gsa_omp],
    [libsais64_plcp_int, libsais64_plcp_int_omp],
    libsais64_lcp,
    libsais64_lcp_omp,
    libsais64_int,
    libsais64_int_omp
);
refuses_damaged_arrays!(
    refuses_damaged_arrays_of_words,
    libsais_rs::libsais16,
    u16,
    i32,
    [libsais16_plcp, libsais16_plcp_gsa],
    [libsais16_plcp_omp, libsais16_plcp_gsa_omp],
    [],
    libsais16_lcp,
    libsais16_lcp_omp,
    libsais16_int,
    libsais16_int_omp
);
refuses_damaged_arrays!(
    refuses_damaged_arrays_of_words_with_64_bit_indexes,
    libsais_rs::libsais16x64,
    u16,
    i64,
    [libsais16x64_plcp, libsais16x64_plcp_gsa],
    [libsais16x64_plcp_omp, libsais16x64_plcp_gsa_omp],
    [],
    libsais16x64_lcp,
    libsais16x64_lcp_omp,
    libsais16x64_int,
    libsais16x64_int_omp
);

/// The last string of a set must end with a separator, also if it is alone.
#[test]
fn string_sets_must_end_with_a_separator() {
    use libsais_rs::{libsais16::*, libsais16x64::*, libsais64::*, *};
    for n in [1, 2, 50] {
        let (bytes, words) = (vec![5u8; n], vec![5u16; n]);
        let (mut a, mut b) = (vec![0i32; n], vec![0i64; n]);
        assert_eq!(libsais_gsa(&bytes, &mut a, 0, None), -1);
        assert_eq!(libsais_gsa_omp(&bytes, &mut a, 0, None, 2), -1);
        assert_eq!(libsais64_gsa(&bytes, &mut b, 0, None), -1);
        assert_eq!(libsais64_gsa_omp(&bytes, &mut b, 0, None, 2), -1);
        assert_eq!(libsais16_gsa(&words, &mut a, 0, None), -1);
        assert_eq!(libsais16_gsa_omp(&words, &mut a, 0, None, 2), -1);
        assert_eq!(libsais16x64_gsa(&words, &mut b, 0, None), -1);
        assert_eq!(libsais16x64_gsa_omp(&words, &mut b, 0, None, 2), -1);
    }
}
