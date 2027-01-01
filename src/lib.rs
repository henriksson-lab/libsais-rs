//! Rust translation of upstream [libsais](https://github.com/IlyaGrebnov/libsais)
//! 2.12.3 by Ilya Grebnov.
//!
//! This module exposes the 32-bit suffix array, BWT, unBWT, PLCP and LCP entry
//! points (mirroring `libsais.h`). The 16-bit (`libsais16`), 64-bit
//! (`libsais64`) and 16-bit/64-bit (`libsais16x64`) variants live in the
//! sibling modules.

use std::collections::HashMap;
use std::marker::PhantomData;
use std::mem;
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

// A request for billions of threads must not turn into billions of private
// bucket arrays. Keep explicit small requests, including nested Rayon calls.
fn worker_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .max(64)
    })
}

// A small input can declare a huge alphabet, including one wider than
// usize. Rank the symbols in order before allocating k bucket entries.
// The reduced alphabet is at most n, so this path cannot recur twice.
fn compact_sparse_alphabet<I: Copy + Ord + TryInto<usize> + TryFrom<usize>>(
    t: &[I],
    k: I,
) -> Option<(Vec<I>, I)> {
    if k.try_into()
        .is_ok_and(|size| size <= t.len().saturating_mul(8).max(65536))
    {
        return None;
    }
    let mut keys = t.to_vec();
    keys.sort_unstable();
    keys.dedup();
    let mut ranks = Vec::with_capacity(t.len());
    for symbol in t {
        ranks.push(I::try_from(keys.binary_search(symbol).ok()?).ok()?);
    }
    Some((ranks, I::try_from(keys.len()).ok()?))
}

fn matches_histogram<T: Copy + Into<usize>, I: Copy + TryInto<usize>>(
    t: &[T],
    freq: &[I],
    alphabet: usize,
) -> bool {
    if freq.len() < alphabet {
        return false;
    }
    let mut counts = vec![0usize; alphabet];
    for &v in t {
        counts[v.into()] += 1;
    }
    counts
        .iter()
        .zip(freq)
        .all(|(&expected, &actual)| actual.try_into().ok() == Some(expected))
}

/// Whether `0 <= symbol < k` for all symbols. Folds instead of stopping at the
/// first bad symbol, so that it is vectorized and its cost is negligible.
fn symbols_are_below<I: Copy + Ord + Default>(t: &[I], k: I) -> bool {
    let zero = I::default();
    let (low, high) = t
        .iter()
        .fold((zero, zero), |(low, high), &c| (low.min(c), high.max(c)));
    low == zero && high < k
}

// Match a 16-byte block at a time as in 2.12.3, using bounded slices
// so neither an unaligned load nor the final tail can cross the input.
#[inline]
fn extend_prefix<T: Copy + Eq + Default, const GSA: bool>(
    t: &[T],
    i: usize,
    k: usize,
    mut l: usize,
    end: usize,
) -> usize {
    let width = 16 / std::mem::size_of::<T>();
    l = l.min(end);
    while end - l >= width {
        let left = &t[i + l..i + l + width];
        if left != &t[k + l..k + l + width] || (GSA && left.contains(&T::default())) {
            break;
        }
        l += width;
    }
    while l < end && (!GSA || t[i + l] != T::default()) && t[i + l] == t[k + l] {
        l += 1;
    }
    l
}

mod cyclic;
pub mod libsais16;
pub mod libsais16x64;
pub mod libsais64;
// Public only when the developer-only `profile` feature is on, so a default
// build adds no public API surface.
#[cfg(feature = "profile")]
pub mod profile;
#[cfg(not(feature = "profile"))]
pub(crate) mod profile;
pub use libsais16::{libsais16, SaSint as SaSint16, SaUint as SaUint16};
pub use libsais16x64::{libsais16x64, SaSint as SaSint16x64, SaUint as SaUint16x64};
pub use libsais64::{libsais64, SaSint as SaSint64, SaUint as SaUint64};

pub type SaSint = i32;
pub type SaUint = u32;
pub type FastSint = isize;
pub type FastUint = usize;

pub const SAINT_BIT: u32 = 32;
pub const SAINT_MAX: SaSint = i32::MAX;
pub const SAINT_MIN: SaSint = i32::MIN;

pub const ALPHABET_SIZE: usize = 1usize << 8;
pub const UNBWT_FASTBITS: usize = 17;

/// Software prefetch for read. Mirrors C `__builtin_prefetch(p, 0, 3)` /
/// `_mm_prefetch(p, _MM_HINT_T0)`. Hint-only: passing a pointer outside an
/// allocation (or null) is safe, the CPU just ignores the hint.
#[inline(always)]
pub(crate) fn libsais_prefetchr<T>(ptr: *const T) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr as *const i8, std::arch::x86_64::_MM_HINT_T0);
    }
    // `core::arch::aarch64::_prefetch` is still unstable, so emit the
    // instruction directly. `pldl1keep` is the aarch64 spelling of the
    // `__builtin_prefetch` upstream compiles to on this target. A prefetch is a
    // hint: it cannot fault, cannot change registers or memory, and cannot
    // alter results, only when a cache line arrives.
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, readonly, preserves_flags),
        );
    }
    // Miri models no cache and rejects both `_mm_prefetch` and inline assembly,
    // so under Miri the hint compiles away. Dropping it is sound for the same
    // reason it is only a hint: it cannot alter results.
    #[cfg(any(miri, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        let _ = ptr;
    }
}

/// Software prefetch for write. Same backing as `_mm_prefetch(_MM_HINT_T0)`
/// since `prefetchw` requires an extension not always present; the T0 hint is
/// adequate for the libsais usage and keeps behavior portable across CPUs.
#[inline(always)]
pub(crate) fn libsais_prefetchw<T>(ptr: *const T) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr as *const i8, std::arch::x86_64::_MM_HINT_T0);
    }
    // `core::arch::aarch64::_prefetch` is still unstable, so emit the
    // instruction directly. `pstl1keep` is the aarch64 spelling of the
    // `__builtin_prefetch` upstream compiles to on this target. A prefetch is a
    // hint: it cannot fault, cannot change registers or memory, and cannot
    // alter results, only when a cache line arrives.
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    unsafe {
        std::arch::asm!(
            "prfm pstl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, readonly, preserves_flags),
        );
    }
    // See `libsais_prefetchr`: Miri cannot execute either form of the hint.
    #[cfg(any(miri, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        let _ = ptr;
    }
}

pub const SUFFIX_GROUP_BIT: u32 = SAINT_BIT - 1;
pub const SUFFIX_GROUP_MARKER: SaSint = 1_i32 << (SUFFIX_GROUP_BIT - 1);

pub const LIBSAIS_LOCAL_BUFFER_SIZE: usize = 2000;
pub const LIBSAIS_PER_THREAD_CACHE_SIZE: usize = 49_152;

// Integer induction passes each block from the parallel gather to a
// single ordered scan and back to the workers. Smaller blocks reduce
// the serial scan's working set. Final induction also reads masks.
const PARTIAL_BLOCK_32S: usize = 24 * 1024;
const FINAL_BLOCK_32S: usize = 12 * 1024;

pub const LIBSAIS_FLAGS_NONE: SaSint = 0;
pub const LIBSAIS_FLAGS_BWT: SaSint = 1;
pub const LIBSAIS_FLAGS_GSA: SaSint = 2;

/// Runs `f` on a rayon thread pool sized to `threads` workers.
///
/// Mirrors the OpenMP `num_threads(threads)` clause used throughout upstream
/// libsais. If we are already executing inside a rayon worker (i.e. the
/// caller invoked us from within another rayon `install`/`scope`), we reuse
/// the ambient pool instead of building a nested one — building a nested
/// pool from inside a worker can deadlock on the rayon job queue (the
/// futex-deadlock symptom previously seen by downstream callers running
/// libsais inside their own rayon pool).
pub(crate) fn install_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    let threads = threads.min(worker_limit());
    if threads <= 1 {
        return f();
    }
    // An ambient pool of exactly the right size is already what we want, which
    // is what makes the libsais64 to libsais delegation free.
    if rayon::current_thread_index().is_some() && rayon::current_num_threads() == threads {
        return f();
    }
    match rayon_pool_for_threads(threads) {
        Some(pool) => pool.install(f),
        None => f(),
    }
}

/// Runs `f` in the ambient pool established by [`install_pool`].
///
/// Interior parallel regions call this. It deliberately installs nothing:
/// entering a pool once per call rather than once per region is worth about 2%
/// at 8 threads on a genome-sized input, because the induction block loops enter
/// thousands of regions per call.
///
/// The `threads` argument is retained because call sites use it to size their
/// own work partitioning, which must stay derived from the caller's request
/// rather than from whatever pool happens to be ambient.
pub(crate) fn run_rayon_with_threads<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    let _ = threads;
    f()
}

/// Runs `f(thread_index)` for `omp_num_threads` OpenMP-style block indices.
///
/// At one thread this calls `f(0)` directly rather than going through rayon.
/// The serial entry points install no pool, so a `(0..1).into_par_iter()` there
/// would reach for rayon's *global* pool, spawning workers to run a single
/// block: a pure-serial `libsais()` call ran with 17 OS threads on a 16-core
/// machine. The C original simply calls the block function when
/// `omp_num_threads == 1`.
#[inline]
pub(crate) fn for_each_thread(omp_num_threads: usize, f: impl Fn(usize) + Send + Sync) {
    if omp_num_threads <= 1 {
        f(0);
        return;
    }
    (0..omp_num_threads).into_par_iter().for_each(f);
}

fn rayon_pool_for_threads(threads: usize) -> Option<Arc<rayon::ThreadPool>> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();

    let pools = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = pools.lock() {
        if let Some(pool) = guard.get(&threads) {
            return Some(Arc::clone(pool));
        }
    } else {
        return None;
    }

    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .ok()?,
    );

    crate::profile::count_pool_build();
    let mut guard = pools.lock().ok()?;
    let pool = guard.entry(threads).or_insert_with(|| Arc::clone(&pool));
    Some(Arc::clone(pool))
}

/// A scoped pointer to shared working storage. Parallel phases use either
/// exclusive subranges or individual scatter accesses. The unsafe methods
/// require the caller to establish the corresponding access rights.
#[derive(Copy, Clone)]
pub(crate) struct SyncMutPtr<'a, T> {
    ptr: *mut T,
    len: usize,
    borrow: PhantomData<&'a mut [T]>,
}

unsafe impl<T: Send> Send for SyncMutPtr<'_, T> {}
unsafe impl<T: Send> Sync for SyncMutPtr<'_, T> {}

impl<'a, T> SyncMutPtr<'a, T> {
    pub(crate) fn new(slice: &'a mut [T]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
            borrow: PhantomData,
        }
    }

    pub(crate) fn as_ptr(&self) -> *mut T {
        self.ptr
    }

    /// # Safety
    /// The addressed element must be initialized and have no concurrent writer.
    pub(crate) unsafe fn read(&self, index: usize) -> T
    where
        T: Copy,
    {
        assert!(index < self.len);
        unsafe { *self.ptr.add(index) }
    }

    /// # Safety
    /// The caller must exclusively own the addressed element during the write.
    pub(crate) unsafe fn write(&self, index: usize, value: T) {
        assert!(index < self.len);
        unsafe { *self.ptr.add(index) = value };
    }

    /// # Safety
    /// The range must be exclusive for the duration of the returned borrow.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn slice_mut(&self, range: std::ops::Range<usize>) -> &mut [T] {
        assert!(range.start <= range.end && range.end <= self.len);
        unsafe {
            std::slice::from_raw_parts_mut(self.ptr.add(range.start), range.end - range.start)
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
struct ThreadCache {
    symbol: SaSint,
    index: SaSint,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ThreadState {
    position: FastSint,
    count: FastSint,
    m: FastSint,
    last_lms_suffix: FastSint,
    buckets: Vec<SaSint>,
    cache: Vec<ThreadCache>,
}

impl ThreadState {
    #[cfg(all(test, feature = "upstream-c"))]
    fn new() -> Self {
        Self::with_capacity(LIBSAIS_PER_THREAD_CACHE_SIZE)
    }
    fn with_capacity(capacity: usize) -> Self {
        Self {
            position: 0,
            count: 0,
            m: 0,
            last_lms_suffix: 0,
            buckets: vec![0; 4 * ALPHABET_SIZE],
            cache: vec![ThreadCache::default(); capacity],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Context {
    buckets: Vec<SaSint>,
    thread_state: Option<Vec<ThreadState>>,
    threads: FastSint,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnbwtContext {
    bucket2: Vec<SaUint>,
    fastbits: Vec<u16>,
    buckets: Option<Vec<SaUint>>,
    threads: FastSint,
}

/// Internal helper: buckets index2.
fn buckets_index2(c: FastUint, s: FastUint) -> FastUint {
    (c << 1) + s
}

/// Internal helper: buckets index4.
fn buckets_index4(c: FastUint, s: FastUint) -> FastUint {
    (c << 2) + s
}

/// Internal helper: align up.
fn align_up(value: usize, alignment: usize) -> usize {
    debug_assert!(alignment.is_power_of_two());
    (value + alignment - 1) & !(alignment - 1)
}

/// Internal helper: alloc thread state.
fn alloc_thread_state(threads: SaSint) -> Option<Vec<ThreadState>> {
    alloc_for_input(threads, usize::MAX, 1)
}

fn cache_limit(workers: usize) -> usize {
    if workers == 2 {
        2 * LIBSAIS_PER_THREAD_CACHE_SIZE
    } else {
        LIBSAIS_PER_THREAD_CACHE_SIZE
    }
}

fn alloc_for_input(threads: SaSint, n: usize, entries: usize) -> Option<Vec<ThreadState>> {
    if threads <= 0 {
        return None;
    }

    let len = usize::try_from(threads).ok()?;
    // Block boundaries round down to a multiple of 16. The last worker
    // can inherit the rounding remainder of every preceding worker.
    let capacity = cache_limit(len).min((n / len).saturating_add(16 * len).saturating_mul(entries));
    Some(
        (0..len)
            .map(|_| ThreadState::with_capacity(capacity))
            .collect(),
    )
}

/// Internal helper: create ctx main.
fn create_ctx_main(threads: SaSint) -> Option<Context> {
    if threads <= 0 {
        return None;
    }

    let thread_state = if threads > 1 {
        Some(alloc_thread_state(threads)?)
    } else {
        None
    };

    Some(Context {
        buckets: vec![0; 8 * ALPHABET_SIZE],
        thread_state,
        threads: threads as FastSint,
    })
}

/// Creates the libsais context that allows reusing allocated memory with each libsais operation.
/// In multi-threaded environments, use one context per thread for parallel executions.
///
/// # Returns
/// the libsais context, NULL otherwise.
pub fn create_ctx() -> Option<Context> {
    create_ctx_main(1)
}

/// Destroys the libsass context and free previusly allocated memory.
///
/// # Arguments
/// - `ctx`: The libsais context (can be NULL).
pub fn free_ctx(_ctx: Context) {}

/// Internal helper: unbwt create ctx main.
fn unbwt_create_ctx_main(threads: SaSint) -> Option<UnbwtContext> {
    if threads <= 0 {
        return None;
    }

    let buckets = if threads > 1 {
        let len = usize::try_from(threads).ok()? * (ALPHABET_SIZE + ALPHABET_SIZE * ALPHABET_SIZE);
        Some(vec![0; len])
    } else {
        None
    };

    Some(UnbwtContext {
        bucket2: vec![0; ALPHABET_SIZE * ALPHABET_SIZE],
        fastbits: vec![0; 1 + (1 << UNBWT_FASTBITS)],
        buckets,
        threads: threads as FastSint,
    })
}

/// Creates the libsais reverse BWT context that allows reusing allocated memory with each libsais_unbwt_* operation.
/// In multi-threaded environments, use one context per thread for parallel executions.
///
/// # Returns
/// the libsais context, NULL otherwise.
pub fn unbwt_create_ctx() -> Option<UnbwtContext> {
    unbwt_create_ctx_main(1)
}

/// Destroys the libsass reverse BWT context and free previusly allocated memory.
///
/// # Arguments
/// - `ctx`: The libsais context (can be NULL).
pub fn unbwt_free_ctx(_ctx: UnbwtContext) {}

/// Internal helper: count negative marked suffixes.
fn count_negative_marked_suffixes(
    sa: &[SaSint],
    block_start: FastSint,
    block_size: FastSint,
) -> SaSint {
    block_slice(sa, block_start, block_size)
        .iter()
        .map(|&value| SaSint::from(value < 0))
        .sum()
}

/// Internal helper: count zero marked suffixes.
fn count_zero_marked_suffixes(
    sa: &[SaSint],
    block_start: FastSint,
    block_size: FastSint,
) -> SaSint {
    block_slice(sa, block_start, block_size)
        .iter()
        .map(|&value| SaSint::from(value == 0))
        .sum()
}

/// # Safety
/// The caller must have exclusive access to their destinations.
unsafe fn place_cached_suffixes(
    sa: crate::SyncMutPtr<'_, SaSint>,
    cache: &[ThreadCache],
    block_start: FastSint,
    block_size: FastSint,
) {
    let start = usize::try_from(block_start).expect("block_start must be non-negative");
    let len = usize::try_from(block_size).expect("block_size must be non-negative");
    let entries = if cache.len() >= start + len {
        &cache[start..start + len]
    } else {
        &cache[..len]
    };

    for entry in entries {
        let slot = usize::try_from(entry.symbol).expect("cache symbol must be non-negative");
        unsafe { sa.write(slot, entry.index) };
    }
}

/// # Safety
/// No other worker may access the slots named by nonnegative symbols.
unsafe fn compact_and_place_cached_suffixes(
    sa: crate::SyncMutPtr<'_, SaSint>,
    cache: &mut [ThreadCache],
) {
    let mut write = 0;
    for read in 0..cache.len() {
        let entry = cache[read];
        if entry.symbol >= 0 {
            // SAFETY: write never advances past read, and the caller owns the destination.
            unsafe {
                *cache.get_unchecked_mut(write) = entry;
                sa.write(entry.symbol as usize, entry.index);
            }
            write += 1;
        }
    }
}

/// Internal helper: flip suffix markers (OpenMP variant).
fn flip_suffix_markers_omp(sa: &mut [SaSint], l: SaSint, threads: SaSint) {
    let len = usize::try_from(l).expect("l must be non-negative");
    let omp_num_threads = if threads > 1 && l >= 65_536 {
        usize::try_from(threads).expect("threads must be non-negative")
    } else {
        1
    };
    if omp_num_threads > 1 {
        let chunk_size = ((len / omp_num_threads) & !15usize).max(16);
        run_rayon_with_threads(omp_num_threads, || {
            sa[..len].par_chunks_mut(chunk_size).for_each(|chunk| {
                for value in chunk {
                    *value ^= SAINT_MIN;
                }
            });
        });
        return;
    }

    let omp_block_stride = (len / omp_num_threads) & !15usize;
    for omp_thread_num in 0..omp_num_threads {
        let omp_block_start = omp_thread_num * omp_block_stride;
        let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
            omp_block_stride
        } else {
            len - omp_block_start
        };
        for value in &mut sa[omp_block_start..omp_block_start + omp_block_size] {
            *value ^= SAINT_MIN;
        }
    }
}

/// Bit zero describes the rightmost comparison. Carry propagation resolves
/// runs of equal bytes, including runs continuing from the preceding block.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn classify_bytes(window: &[u8; 65], carry: usize) -> u64 {
    use core::arch::x86_64::*;
    let (mut ge, mut eq) = (0u64, 0u64);
    // SAFETY: SSE2 is baseline on x86-64. The last unaligned load spans
    // bytes 49..65, within the supplied window.
    unsafe {
        for offset in [0, 16, 32, 48] {
            let p = window.as_ptr().add(offset);
            let a = _mm_loadu_si128(p.cast());
            let b = _mm_loadu_si128(p.add(1).cast());
            let mask = |x| (_mm_movemask_epi8(x) as u64) << offset;
            ge |= mask(_mm_cmpeq_epi8(a, _mm_max_epu8(a, b)));
            eq |= mask(_mm_cmpeq_epi8(a, b));
        }
    }
    let ge = ge.reverse_bits();
    let eq = eq.reverse_bits();
    ge ^ (eq & ge.wrapping_add(ge ^ eq).wrapping_add(carry as u64))
}

/// For a block over a four-symbol alphabet, count the intersections of
/// symbol and suffix-type masks instead of incrementing one bucket per byte.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn count_small_pairs<T: std::ops::AddAssign + From<u8>>(
    window: &[u8; 65],
    types: u64,
    carry: usize,
    hist: &mut [T],
) -> bool {
    use core::arch::x86_64::*;
    let (mut low, mut high) = (0u64, 0u64);
    let mut union = _mm_setzero_si128();
    for offset in [0, 16, 32, 48] {
        // SAFETY: The final 16-byte load starts at 49 and ends within window.
        let v = unsafe { _mm_loadu_si128(window.as_ptr().add(1 + offset).cast()) };
        union = _mm_or_si128(union, v);
        low |= (_mm_movemask_epi8(_mm_slli_epi16::<7>(v)) as u64) << offset;
        high |= (_mm_movemask_epi8(_mm_slli_epi16::<6>(v)) as u64) << offset;
    }
    if _mm_movemask_epi8(_mm_cmpeq_epi8(
        _mm_and_si128(union, _mm_set1_epi8(-4)),
        _mm_setzero_si128(),
    )) != 0xffff
    {
        return false;
    }
    let left = types.reverse_bits();
    let right = (left >> 1) | ((carry as u64) << 63);
    let classes = [!left & !right, left & !right, !left & right, left & right];
    let symbols = [!low & !high, low & !high, !low & high, low & high];
    for (row, symbol) in hist[..16].as_chunks_mut::<4>().0.iter_mut().zip(symbols) {
        for (count, class) in row.iter_mut().zip(classes) {
            *count += T::from((symbol & class).count_ones() as u8);
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn count_byte_pairs<T: std::ops::AddAssign + From<u8>>(
    window: &[u8; 65],
    types: u64,
    carry: usize,
    buckets: &mut [T],
) {
    let hist = &mut buckets[..4 * ALPHABET_SIZE];
    if window[1] < 4 && is_x86_feature_detected!("popcnt")
        // SAFETY: The required feature was checked immediately above.
        && unsafe { count_small_pairs(window, types, carry, hist) }
    {
        return;
    }
    count_full_pairs(window, types, carry, hist);
}

#[cfg(target_arch = "x86_64")]
/// Adjacent type bits select one of four counters per byte. Process
/// eight independent counters at a time with constant shifts.
#[inline(never)]
fn count_full_pairs<T: std::ops::AddAssign + From<u8>>(
    window: &[u8; 65],
    types: u64,
    carry: usize,
    hist: &mut [T],
) {
    let hist = &mut hist[..4 * ALPHABET_SIZE];
    let mut pairs = types.reverse_bits() as u128 | ((carry as u128) << 64);
    for chunk in window[1..].as_chunks::<8>().0 {
        let bits = pairs as usize;
        for (lane, &symbol) in chunk.iter().enumerate() {
            let index = 4 * symbol as usize + ((bits >> lane) & 3);
            hist[index] += T::from(1);
        }
        pairs >>= 8;
    }
}

/// Internal helper: gather lms suffixes 8u.
fn gather_lms_suffixes_8u(
    t: &[u8],
    sa: &mut [SaSint],
    n: SaSint,
    mut m: FastSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }

    let n = usize::try_from(n).expect("n must be non-negative");
    let block_start =
        usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let block_size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");

    let mut j = block_start + block_size;
    let mut c0 = t[block_start + block_size - 1] as FastSint;
    let mut c1 = -1;
    while j < n {
        c1 = t[j] as FastSint;
        if c1 != c0 {
            break;
        }
        j += 1;
    }

    let mut f0 = usize::from(c0 >= c1);
    let mut f1: usize;
    let Some(mut i) = (block_start + block_size).checked_sub(2) else {
        return;
    };

    // Upstream uses a prefetch distance of 256 in this gather loop.
    let prefetch_distance = 256isize;
    let t_ptr = t.as_ptr();
    #[cfg(target_arch = "x86_64")]
    while i >= block_start + 64 && m >= 31 {
        let end = i + 2;
        let window: &[u8; 65] = t[end - 65..end].try_into().unwrap();
        let types = crate::classify_bytes(window, f0);
        let mut lms = types & !((types << 1) | f0 as u64);
        while lms != 0 {
            sa[m as usize] = (end - 1 - lms.trailing_zeros() as usize) as SaSint;
            m -= 1;
            lms &= lms - 1;
        }

        c0 = window[0] as FastSint;
        f0 = (types >> 63) as usize;
        i -= 64;
    }
    // Signed, as it ends at -1 in the first block.
    let mut i = i as isize;
    let limit = (block_start + 3) as isize;
    while i >= limit && m >= 3 {
        libsais_prefetchr(t_ptr.wrapping_offset(i - prefetch_distance));
        c1 = t[i as usize] as FastSint;
        f1 = usize::from(c1 > (c0 - f0 as FastSint));
        sa[m as usize] = (i + 1) as SaSint;
        m -= (f1 & !f0) as FastSint;

        c0 = t[(i - 1) as usize] as FastSint;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        sa[m as usize] = i as SaSint;
        m -= (f0 & !f1) as FastSint;

        c1 = t[(i - 2) as usize] as FastSint;
        f1 = usize::from(c1 > (c0 - f0 as FastSint));
        sa[m as usize] = (i - 1) as SaSint;
        m -= (f1 & !f0) as FastSint;

        c0 = t[(i - 3) as usize] as FastSint;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        sa[m as usize] = (i - 2) as SaSint;
        m -= (f0 & !f1) as FastSint;

        i -= 4;
    }

    while i >= block_start as isize && m >= 0 {
        c1 = c0;
        c0 = t[i as usize] as FastSint;
        f1 = f0;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        sa[m as usize] = (i + 1) as SaSint;
        m -= (f0 & !f1) as FastSint;
        i -= 1;
    }

    if m >= 0 {
        sa[m as usize] = (i + 1) as SaSint;
    }
}

/// Internal helper: gather lms suffixes 8u (OpenMP variant).
fn gather_lms_suffixes_8u_omp(
    t: &[u8],
    sa: &mut [SaSint],
    n: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let omp_num_threads = if threads > 1 && n >= 65_536 {
        usize::try_from(threads)
            .expect("threads must be non-negative")
            .min(thread_state.len())
            .max(1)
    } else {
        1
    };
    if omp_num_threads == 1 {
        gather_lms_suffixes_8u(t, sa, n, n as FastSint - 1, 0, n as FastSint);
        return;
    }

    let omp_block_stride = (n_usize / omp_num_threads) & !15usize;
    let m = thread_state[..omp_num_threads]
        .iter()
        .map(|state| state.m as usize)
        .sum::<usize>();
    gather_lms_blocks(
        &t[..n_usize],
        &mut sa[n_usize - m..n_usize],
        &thread_state[..omp_num_threads],
        omp_block_stride,
        omp_num_threads,
    );
}

/// Counts partition the output in text order. The first gather can skip
/// the last block because its suffixes are already at the end of SA.
fn gather_lms_blocks(
    t: &[u8],
    mut output: &mut [SaSint],
    states: &[ThreadState],
    stride: usize,
    workers: usize,
) {
    let mut jobs = Vec::with_capacity(states.len());
    for (worker, state) in states.iter().enumerate() {
        let (block, tail) = output.split_at_mut(state.m as usize);
        output = tail;
        if !block.is_empty() {
            jobs.push((worker, block, state.last_lms_suffix as SaSint));
        }
    }
    debug_assert!(output.is_empty());
    jobs.into_par_iter().for_each(|(worker, block, last)| {
        let start = worker * stride;
        let size = if worker + 1 == workers {
            t.len() - start
        } else {
            stride
        };
        let m = block.len() - 1;
        gather_lms_suffixes_8u(
            t,
            block,
            t.len() as SaSint,
            m as FastSint,
            start as FastSint,
            size as FastSint,
        );
        block[m] = last;
    });
}

/// Internal helper: gather lms suffixes 32s.
fn gather_lms_suffixes_32s(t: &[SaSint], sa: &mut [SaSint], n: SaSint) -> SaSint {
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let mut i = n as FastSint - 2;
    let mut m = n_usize - 1;
    let mut f0 = 1usize;
    let mut f1: usize;
    let mut c0 = t[n_usize - 1] as FastSint;
    let mut c1: FastSint;

    while i >= 3 {
        c1 = t[i as usize] as FastSint;
        f1 = usize::from(c1 > (c0 - f0 as FastSint));
        sa[m] = (i + 1) as SaSint;
        m -= f1 & !f0;

        c0 = t[(i - 1) as usize] as FastSint;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        sa[m] = i as SaSint;
        m -= f0 & !f1;

        c1 = t[(i - 2) as usize] as FastSint;
        f1 = usize::from(c1 > (c0 - f0 as FastSint));
        sa[m] = (i - 1) as SaSint;
        m -= f1 & !f0;

        c0 = t[(i - 3) as usize] as FastSint;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        sa[m] = (i - 2) as SaSint;
        m -= f0 & !f1;

        i -= 4;
    }

    while i >= 0 {
        c1 = c0;
        c0 = t[i as usize] as FastSint;
        f1 = f0;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        sa[m] = (i + 1) as SaSint;
        m -= f0 & !f1;
        i -= 1;
    }

    (n_usize - 1 - m) as SaSint
}

/// Internal helper: gather compacted lms suffixes 32s.
fn gather_compacted_lms_suffixes_32s(t: &[SaSint], sa: &mut [SaSint], n: SaSint) -> SaSint {
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let mut i = n as FastSint - 2;
    let mut m = n_usize - 1;
    let mut f0 = 1usize;
    let mut f1: usize;
    let mut c0 = t[n_usize - 1] as FastSint;
    let mut c1: FastSint;

    while i >= 3 {
        c1 = t[i as usize] as FastSint;
        f1 = usize::from(c1 > (c0 - f0 as FastSint));
        sa[m] = (i + 1) as SaSint;
        m -= f1 & !f0 & usize::from(c0 >= 0);

        c0 = t[(i - 1) as usize] as FastSint;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        sa[m] = i as SaSint;
        m -= f0 & !f1 & usize::from(c1 >= 0);

        c1 = t[(i - 2) as usize] as FastSint;
        f1 = usize::from(c1 > (c0 - f0 as FastSint));
        sa[m] = (i - 1) as SaSint;
        m -= f1 & !f0 & usize::from(c0 >= 0);

        c0 = t[(i - 3) as usize] as FastSint;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        sa[m] = (i - 2) as SaSint;
        m -= f0 & !f1 & usize::from(c1 >= 0);

        i -= 4;
    }

    while i >= 0 {
        c1 = c0;
        c0 = t[i as usize] as FastSint;
        f1 = f0;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        sa[m] = (i + 1) as SaSint;
        m -= f0 & !f1 & usize::from(c1 >= 0);
        i -= 1;
    }

    (n_usize - 1 - m) as SaSint
}

/// Internal helper: count lms suffixes 32s 4k.
fn count_lms_suffixes_32s_4k(t: &[SaSint], n: SaSint, k: SaSint, buckets: &mut [SaSint]) {
    buckets.fill(0);
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let _k_usize = usize::try_from(k).expect("k must be non-negative");
    let mut i = n as FastSint - 2;
    let mut f0 = 1usize;
    let mut f1: usize;
    let mut c0 = t[n_usize - 1] as FastSint;
    let mut c1: FastSint;

    while i >= 3 {
        c1 = t[i as usize] as FastSint;
        f1 = usize::from(c1 > (c0 - f0 as FastSint));
        buckets[buckets_index4((c0 as SaSint & SAINT_MAX) as usize, f0 + f0 + f1)] += 1;

        c0 = t[(i - 1) as usize] as FastSint;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        buckets[buckets_index4((c1 as SaSint & SAINT_MAX) as usize, f1 + f1 + f0)] += 1;

        c1 = t[(i - 2) as usize] as FastSint;
        f1 = usize::from(c1 > (c0 - f0 as FastSint));
        buckets[buckets_index4((c0 as SaSint & SAINT_MAX) as usize, f0 + f0 + f1)] += 1;

        c0 = t[(i - 3) as usize] as FastSint;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        buckets[buckets_index4((c1 as SaSint & SAINT_MAX) as usize, f1 + f1 + f0)] += 1;

        i -= 4;
    }

    while i >= 0 {
        c1 = c0;
        c0 = t[i as usize] as FastSint;
        f1 = f0;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        buckets[buckets_index4((c1 as SaSint & SAINT_MAX) as usize, f1 + f1 + f0)] += 1;
        i -= 1;
    }

    buckets[buckets_index4((c0 as SaSint & SAINT_MAX) as usize, f0 + f0)] += 1;
}

/// Internal helper: count lms suffixes 32s 2k.
fn count_lms_suffixes_32s_2k(t: &[SaSint], n: SaSint, k: SaSint, buckets: &mut [SaSint]) {
    buckets[..2 * k as usize].fill(0);
    let n_usize = usize::try_from(n).expect("n must be non-negative");

    let mut i = n as FastSint - 2;
    let mut f0 = 1usize;
    let mut f1: usize;
    let mut c0 = t[n_usize - 1] as FastSint;
    let mut c1: FastSint;

    while i >= 3 {
        if i >= 67 {
            for lane in 0..4 {
                let symbol = (t[i as usize - 64 - lane] & SAINT_MAX) as usize;
                libsais_prefetchw(buckets.as_ptr().wrapping_add(2 * symbol));
            }
        }
        c1 = t[i as usize] as FastSint;
        f1 = usize::from(c1 > (c0 - f0 as FastSint));
        buckets[buckets_index2((c0 as SaSint & SAINT_MAX) as usize, f1 & !f0)] += 1;

        c0 = t[(i - 1) as usize] as FastSint;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        buckets[buckets_index2((c1 as SaSint & SAINT_MAX) as usize, f0 & !f1)] += 1;

        c1 = t[(i - 2) as usize] as FastSint;
        f1 = usize::from(c1 > (c0 - f0 as FastSint));
        buckets[buckets_index2((c0 as SaSint & SAINT_MAX) as usize, f1 & !f0)] += 1;

        c0 = t[(i - 3) as usize] as FastSint;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        buckets[buckets_index2((c1 as SaSint & SAINT_MAX) as usize, f0 & !f1)] += 1;

        i -= 4;
    }

    while i >= 0 {
        c1 = c0;
        c0 = t[i as usize] as FastSint;
        f1 = f0;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        buckets[buckets_index2((c1 as SaSint & SAINT_MAX) as usize, f0 & !f1)] += 1;
        i -= 1;
    }

    buckets[buckets_index2((c0 as SaSint & SAINT_MAX) as usize, 0)] += 1;
}

/// Internal helper: count compacted lms suffixes 32s 2k.
fn count_compacted_lms_suffixes_32s_2k(t: &[SaSint], n: SaSint, k: SaSint, buckets: &mut [SaSint]) {
    buckets.fill(0);
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let _k_usize = usize::try_from(k).expect("k must be non-negative");
    let mut i = n as FastSint - 2;
    let mut f0 = 1usize;
    let mut f1: usize;
    let mut c0 = t[n_usize - 1] as FastSint;
    let mut c1: FastSint;

    while i >= 3 {
        c1 = t[i as usize] as FastSint;
        f1 = usize::from(c1 > (c0 - f0 as FastSint));
        buckets[buckets_index2((c0 as SaSint & SAINT_MAX) as usize, f1 & !f0)] += 1;

        c0 = t[(i - 1) as usize] as FastSint;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        buckets[buckets_index2((c1 as SaSint & SAINT_MAX) as usize, f0 & !f1)] += 1;

        c1 = t[(i - 2) as usize] as FastSint;
        f1 = usize::from(c1 > (c0 - f0 as FastSint));
        buckets[buckets_index2((c0 as SaSint & SAINT_MAX) as usize, f1 & !f0)] += 1;

        c0 = t[(i - 3) as usize] as FastSint;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        buckets[buckets_index2((c1 as SaSint & SAINT_MAX) as usize, f0 & !f1)] += 1;

        i -= 4;
    }

    while i >= 0 {
        c1 = c0;
        c0 = t[i as usize] as FastSint;
        f1 = f0;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        buckets[buckets_index2((c1 as SaSint & SAINT_MAX) as usize, f0 & !f1)] += 1;
        i -= 1;
    }

    buckets[buckets_index2((c0 as SaSint & SAINT_MAX) as usize, 0)] += 1;
}

/// Internal helper: count and gather lms suffixes 8u.
fn count_and_gather_lms_suffixes_8u(
    t: &[u8],
    sa: &mut [SaSint],
    n: SaSint,
    buckets: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> SaSint {
    buckets.fill(0);
    let n = n as FastSint;
    let mut m = omp_block_start + omp_block_size - 1;

    if omp_block_size > 0 {
        let prefetch_distance = 256 as FastSint;
        let mut j = m + 1;
        let mut c0 = t[m as usize] as FastSint;
        let mut c1 = -1;
        while j < n {
            c1 = t[j as usize] as FastSint;
            if c1 != c0 {
                break;
            }
            j += 1;
        }

        let mut f0 = usize::from(c0 >= c1);
        let mut f1: usize;
        let mut i = m - 1;
        let limit = omp_block_start + 3;

        let t_ptr = t.as_ptr();
        #[cfg(target_arch = "x86_64")]
        while i >= omp_block_start + 63 {
            let end = i as usize + 2;
            let window: &[u8; 65] = t[end - 65..end].try_into().unwrap();
            let types = crate::classify_bytes(window, f0);
            let mut lms = types & !((types << 1) | f0 as u64);
            while lms != 0 {
                sa[(m - omp_block_start) as usize] =
                    (end - 1 - lms.trailing_zeros() as usize) as SaSint;
                m -= 1;
                lms &= lms - 1;
            }
            crate::count_byte_pairs(window, types, f0, buckets);
            c0 = window[0] as FastSint;
            f0 = (types >> 63) as usize;
            i -= 64;
        }
        while i >= limit {
            libsais_prefetchr(t_ptr.wrapping_offset(i - prefetch_distance));
            c1 = t[i as usize] as FastSint;
            f1 = usize::from(c1 > (c0 - f0 as FastSint));
            sa[(m - omp_block_start) as usize] = (i + 1) as SaSint;
            m -= (f1 & !f0) as FastSint;
            buckets[buckets_index4((c0 as SaSint & SAINT_MAX) as usize, f0 + f0 + f1)] += 1;

            c0 = t[(i - 1) as usize] as FastSint;
            f0 = usize::from(c0 > (c1 - f1 as FastSint));
            sa[(m - omp_block_start) as usize] = i as SaSint;
            m -= (f0 & !f1) as FastSint;
            buckets[buckets_index4((c1 as SaSint & SAINT_MAX) as usize, f1 + f1 + f0)] += 1;

            c1 = t[(i - 2) as usize] as FastSint;
            f1 = usize::from(c1 > (c0 - f0 as FastSint));
            sa[(m - omp_block_start) as usize] = (i - 1) as SaSint;
            m -= (f1 & !f0) as FastSint;
            buckets[buckets_index4((c0 as SaSint & SAINT_MAX) as usize, f0 + f0 + f1)] += 1;

            c0 = t[(i - 3) as usize] as FastSint;
            f0 = usize::from(c0 > (c1 - f1 as FastSint));
            sa[(m - omp_block_start) as usize] = (i - 2) as SaSint;
            m -= (f0 & !f1) as FastSint;
            buckets[buckets_index4((c1 as SaSint & SAINT_MAX) as usize, f1 + f1 + f0)] += 1;

            i -= 4;
        }

        let tail_limit = limit - 3;
        while i >= tail_limit {
            c1 = c0;
            c0 = t[i as usize] as FastSint;
            f1 = f0;
            f0 = usize::from(c0 > (c1 - f1 as FastSint));
            sa[(m - omp_block_start) as usize] = (i + 1) as SaSint;
            m -= (f0 & !f1) as FastSint;
            buckets[buckets_index4((c1 as SaSint & SAINT_MAX) as usize, f1 + f1 + f0)] += 1;
            i -= 1;
        }

        c1 = if i >= 0 {
            t[i as usize] as FastSint
        } else {
            -1
        };
        f1 = usize::from(c1 > (c0 - f0 as FastSint));
        sa[(m - omp_block_start) as usize] = (i + 1) as SaSint;
        m -= (f1 & !f0) as FastSint;
        buckets[buckets_index4((c0 as SaSint & SAINT_MAX) as usize, f0 + f0 + f1)] += 1;
    }

    (omp_block_start + omp_block_size - 1 - m) as SaSint
}

/// Internal helper: count and gather lms suffixes 8u (OpenMP variant).
fn count_and_gather_lms_suffixes_8u_omp(
    t: &[u8],
    sa: &mut [SaSint],
    n: SaSint,
    buckets: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    let mut m = 0;
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let omp_num_threads = if threads > 1 && n >= 65_536 {
        usize::try_from(threads)
            .expect("threads must be non-negative")
            .min(thread_state.len())
            .max(1)
    } else {
        1
    };
    let omp_block_stride = (n_usize / omp_num_threads) & !15usize;

    if omp_num_threads == 1 {
        return count_and_gather_lms_suffixes_8u(t, sa, n, buckets, 0, n as FastSint);
    }

    let sa_ptr = SyncMutPtr::new(sa);
    run_rayon_with_threads(omp_num_threads, || {
        thread_state[..omp_num_threads]
            .par_iter_mut()
            .enumerate()
            .for_each(|(omp_thread_num, state)| {
                let omp_block_start = omp_thread_num * omp_block_stride;
                let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                    omp_block_stride
                } else {
                    n_usize - omp_block_start
                };

                // SAFETY: each thread writes only to sa[omp_block_start..omp_block_start+omp_block_size]
                // via count_and_gather_lms_suffixes_8u's m index walking backward from
                // omp_block_start+omp_block_size-1; the regions are disjoint per OMP partitioning.
                let sa =
                    unsafe { sa_ptr.slice_mut(omp_block_start..omp_block_start + omp_block_size) };

                state.position = FastSint::try_from(omp_block_start + omp_block_size)
                    .expect("position must fit FastSint");
                state.m = FastSint::try_from(count_and_gather_lms_suffixes_8u(
                    t,
                    sa,
                    n,
                    &mut state.buckets,
                    FastSint::try_from(omp_block_start).expect("block start must fit FastSint"),
                    FastSint::try_from(omp_block_size).expect("block size must fit FastSint"),
                ))
                .expect("m must fit FastSint");

                if state.m > 0 {
                    state.last_lms_suffix = FastSint::try_from(sa[omp_block_size - 1])
                        .expect("suffix must fit FastSint");
                }
            });
    });

    buckets.fill(0);

    for tnum in (0..omp_num_threads).rev() {
        let state = &mut thread_state[tnum];
        m += SaSint::try_from(state.m).expect("m must fit SaSint");

        for s in 0..4 * ALPHABET_SIZE {
            let a = buckets[s];
            let b = state.buckets[s];
            buckets[s] = a + b;
            state.buckets[s] = a;
        }
    }

    // Upstream gathers directly into the final tail while the remaining
    // workers clear the prefix. This also distributes first-touch page faults.
    let (prefix, tail) = sa[..n_usize].split_at_mut(n_usize - m as usize);
    let last = omp_num_threads - 1;
    let count = tail.len() - thread_state[last].m as usize;
    rayon::join(
        || prefix.par_chunks_mut(65536).for_each(|chunk| chunk.fill(0)),
        || {
            gather_lms_blocks(
                &t[..n_usize],
                &mut tail[..count],
                &thread_state[..last],
                omp_block_stride,
                omp_num_threads,
            )
        },
    );
    m
}

/// Equal symbols inherit the type to their right. Comparing directly
/// avoids subtracting from a potentially sign-marked minimum integer.
#[inline(always)]
fn suffix_type<T: Ord>(left: T, right: T, next: usize) -> usize {
    usize::from(left > right) | (usize::from(left == right) & next)
}

// Even a marked i32::MIN symbol can be decremented safely after widening.
// On a tie, subtracting the incoming type transfers it to the next symbol.
#[inline(always)]
fn bucket_type(left: FastSint, right: FastSint, next: usize) -> usize {
    usize::from((left as i64) > right as i64 - next as i64)
}

/// Internal helper: count and gather lms suffixes 32s 4k.
fn count_and_gather_lms_suffixes_32s_4k(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> SaSint {
    buckets[..4 * k as usize].fill(0);
    let n = n as FastSint;

    let mut m = omp_block_start + omp_block_size - 1;

    if omp_block_size > 0 {
        let prefetch_distance = 64 as FastSint;
        let mut j = m + 1;
        let mut c0 = t[m as usize] as FastSint;
        let mut c1 = -1;

        while j < n {
            c1 = t[j as usize] as FastSint;
            if c1 != c0 {
                break;
            }
            j += 1;
        }

        let mut f0 = usize::from(c0 >= c1);
        let mut f1: usize;
        let mut i = m - 1;
        let limit = omp_block_start + prefetch_distance + 3;

        let t_ptr = t.as_ptr();
        let buckets_ptr = buckets.as_ptr();
        while i >= limit {
            libsais_prefetchr(t_ptr.wrapping_offset(i - 2 * prefetch_distance));
            for lookahead in 0..4 {
                let idx = i - prefetch_distance - lookahead;
                if idx >= 0 {
                    let symbol = t[idx as usize] as SaSint & SAINT_MAX;
                    libsais_prefetchw(buckets_ptr.wrapping_add(buckets_index4(symbol as usize, 0)));
                }
            }
            c1 = t[i as usize] as FastSint;
            f1 = bucket_type(c1, c0, f0);
            sa[(m - omp_block_start) as usize] = (i + 1) as SaSint;
            m -= (f1 & !f0) as FastSint;
            buckets[buckets_index4((c0 as SaSint & SAINT_MAX) as usize, f0 + f0 + f1)] += 1;

            c0 = t[(i - 1) as usize] as FastSint;
            f0 = bucket_type(c0, c1, f1);
            sa[(m - omp_block_start) as usize] = i as SaSint;
            m -= (f0 & !f1) as FastSint;
            buckets[buckets_index4((c1 as SaSint & SAINT_MAX) as usize, f1 + f1 + f0)] += 1;

            c1 = t[(i - 2) as usize] as FastSint;
            f1 = bucket_type(c1, c0, f0);
            sa[(m - omp_block_start) as usize] = (i - 1) as SaSint;
            m -= (f1 & !f0) as FastSint;
            buckets[buckets_index4((c0 as SaSint & SAINT_MAX) as usize, f0 + f0 + f1)] += 1;

            c0 = t[(i - 3) as usize] as FastSint;
            f0 = bucket_type(c0, c1, f1);
            sa[(m - omp_block_start) as usize] = (i - 2) as SaSint;
            m -= (f0 & !f1) as FastSint;
            buckets[buckets_index4((c1 as SaSint & SAINT_MAX) as usize, f1 + f1 + f0)] += 1;

            i -= 4;
        }

        let tail_limit = omp_block_start;
        while i >= tail_limit {
            c1 = c0;
            c0 = t[i as usize] as FastSint;
            f1 = f0;
            f0 = bucket_type(c0, c1, f1);
            sa[(m - omp_block_start) as usize] = (i + 1) as SaSint;
            m -= (f0 & !f1) as FastSint;
            buckets[buckets_index4((c1 as SaSint & SAINT_MAX) as usize, f1 + f1 + f0)] += 1;
            i -= 1;
        }

        c1 = if i >= 0 {
            t[i as usize] as FastSint
        } else {
            -1
        };
        f1 = bucket_type(c1, c0, f0);
        sa[(m - omp_block_start) as usize] = (i + 1) as SaSint;
        m -= (f1 & !f0) as FastSint;
        buckets[buckets_index4((c0 as SaSint & SAINT_MAX) as usize, f0 + f0 + f1)] += 1;
    }

    (omp_block_start + omp_block_size - 1 - m) as SaSint
}

/// Internal helper: count and gather lms suffixes 32s 2k.
fn count_and_gather_lms_suffixes_32s_2k(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> SaSint {
    buckets[..2 * k as usize].fill(0);
    let n = n as FastSint;
    let _k = k as FastSint;
    let mut m = omp_block_start + omp_block_size - 1;

    if omp_block_size > 0 {
        let prefetch_distance = 64 as FastSint;
        let mut j = m + 1;
        let mut c0 = t[m as usize] as FastSint;
        let mut c1 = -1;

        while j < n {
            c1 = t[j as usize] as FastSint;
            if c1 != c0 {
                break;
            }
            j += 1;
        }

        let mut f0 = usize::from(c0 >= c1);
        let mut f1: usize;
        let mut i = m - 1;
        let limit = omp_block_start + prefetch_distance + 3;

        let t_ptr = t.as_ptr();
        let buckets_ptr = buckets.as_ptr();
        while i >= limit {
            libsais_prefetchr(t_ptr.wrapping_offset(i - 2 * prefetch_distance));
            for lookahead in 0..4 {
                let idx = i - prefetch_distance - lookahead;
                if idx >= 0 {
                    let symbol = t[idx as usize] as SaSint & SAINT_MAX;
                    libsais_prefetchw(buckets_ptr.wrapping_add(buckets_index2(symbol as usize, 0)));
                }
            }
            c1 = t[i as usize] as FastSint;
            f1 = bucket_type(c1, c0, f0);
            sa[(m - omp_block_start) as usize] = (i + 1) as SaSint;
            m -= (f1 & !f0) as FastSint;
            buckets[buckets_index2((c0 as SaSint & SAINT_MAX) as usize, f1 & !f0)] += 1;

            c0 = t[(i - 1) as usize] as FastSint;
            f0 = bucket_type(c0, c1, f1);
            sa[(m - omp_block_start) as usize] = i as SaSint;
            m -= (f0 & !f1) as FastSint;
            buckets[buckets_index2((c1 as SaSint & SAINT_MAX) as usize, f0 & !f1)] += 1;

            c1 = t[(i - 2) as usize] as FastSint;
            f1 = bucket_type(c1, c0, f0);
            sa[(m - omp_block_start) as usize] = (i - 1) as SaSint;
            m -= (f1 & !f0) as FastSint;
            buckets[buckets_index2((c0 as SaSint & SAINT_MAX) as usize, f1 & !f0)] += 1;

            c0 = t[(i - 3) as usize] as FastSint;
            f0 = bucket_type(c0, c1, f1);
            sa[(m - omp_block_start) as usize] = (i - 2) as SaSint;
            m -= (f0 & !f1) as FastSint;
            buckets[buckets_index2((c1 as SaSint & SAINT_MAX) as usize, f0 & !f1)] += 1;

            i -= 4;
        }

        let tail_limit = omp_block_start;
        while i >= tail_limit {
            c1 = c0;
            c0 = t[i as usize] as FastSint;
            f1 = f0;
            f0 = bucket_type(c0, c1, f1);
            sa[(m - omp_block_start) as usize] = (i + 1) as SaSint;
            m -= (f0 & !f1) as FastSint;
            buckets[buckets_index2((c1 as SaSint & SAINT_MAX) as usize, f0 & !f1)] += 1;
            i -= 1;
        }

        c1 = if i >= 0 {
            t[i as usize] as FastSint
        } else {
            -1
        };
        f1 = bucket_type(c1, c0, f0);
        sa[(m - omp_block_start) as usize] = (i + 1) as SaSint;
        m -= (f1 & !f0) as FastSint;
        buckets[buckets_index2((c0 as SaSint & SAINT_MAX) as usize, f1 & !f0)] += 1;
    }

    (omp_block_start + omp_block_size - 1 - m) as SaSint
}

/// Internal helper: count and gather compacted lms suffixes 32s 2k.
fn count_and_gather_compacted_lms_suffixes_32s_2k(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> SaSint {
    buckets[..2 * k as usize].fill(0);
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let _k_usize = usize::try_from(k).expect("k must be non-negative");
    let block_start =
        usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let block_size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let mut m = (block_start + block_size) as FastSint - 1;

    if omp_block_size > 0 {
        let mut j = m as usize + 1;
        let mut c0 = t[m as usize] as FastSint;
        let mut c1 = -1;

        while j < n_usize {
            c1 = t[j] as FastSint;
            if c1 != c0 {
                break;
            }
            j += 1;
        }

        let mut f0 = usize::from(c0 >= c1);
        let mut f1: usize;
        let mut i = m - 1;
        let limit = block_start as FastSint + 3;

        while i >= limit {
            if i >= 67 {
                crate::libsais_prefetchr(t.as_ptr().wrapping_offset(i - 128));
                for &v in &t[i as usize - 67..=i as usize - 64] {
                    let symbol = (v & SAINT_MAX) as usize;
                    crate::libsais_prefetchw(buckets.as_ptr().wrapping_add(symbol.wrapping_mul(2)));
                }
            }
            c1 = t[i as usize] as FastSint;
            f1 = bucket_type(c1, c0, f0);
            sa[(m - omp_block_start) as usize] = (i + 1) as SaSint;
            m -= (f1 & !f0 & usize::from(c0 >= 0)) as FastSint;
            buckets[buckets_index2((c0 as SaSint & SAINT_MAX) as usize, f1 & !f0)] += 1;

            c0 = t[(i - 1) as usize] as FastSint;
            f0 = bucket_type(c0, c1, f1);
            sa[(m - omp_block_start) as usize] = i as SaSint;
            m -= (f0 & !f1 & usize::from(c1 >= 0)) as FastSint;
            buckets[buckets_index2((c1 as SaSint & SAINT_MAX) as usize, f0 & !f1)] += 1;

            c1 = t[(i - 2) as usize] as FastSint;
            f1 = bucket_type(c1, c0, f0);
            sa[(m - omp_block_start) as usize] = (i - 1) as SaSint;
            m -= (f1 & !f0 & usize::from(c0 >= 0)) as FastSint;
            buckets[buckets_index2((c0 as SaSint & SAINT_MAX) as usize, f1 & !f0)] += 1;

            c0 = t[(i - 3) as usize] as FastSint;
            f0 = bucket_type(c0, c1, f1);
            sa[(m - omp_block_start) as usize] = (i - 2) as SaSint;
            m -= (f0 & !f1 & usize::from(c1 >= 0)) as FastSint;
            buckets[buckets_index2((c1 as SaSint & SAINT_MAX) as usize, f0 & !f1)] += 1;

            i -= 4;
        }

        let tail_limit = block_start as FastSint;
        while i >= tail_limit {
            c1 = c0;
            c0 = t[i as usize] as FastSint;
            f1 = f0;
            f0 = bucket_type(c0, c1, f1);
            sa[(m - omp_block_start) as usize] = (i + 1) as SaSint;
            m -= (f0 & !f1 & usize::from(c1 >= 0)) as FastSint;
            buckets[buckets_index2((c1 as SaSint & SAINT_MAX) as usize, f0 & !f1)] += 1;
            i -= 1;
        }

        c1 = if i >= 0 {
            t[i as usize] as FastSint
        } else {
            -1
        };
        f1 = bucket_type(c1, c0, f0);
        sa[(m - omp_block_start) as usize] = (i + 1) as SaSint;
        m -= (f1 & !f0 & usize::from(c0 >= 0)) as FastSint;
        buckets[buckets_index2((c0 as SaSint & SAINT_MAX) as usize, f1 & !f0)] += 1;
    }

    ((block_start + block_size) as FastSint - 1 - m) as SaSint
}

/// Internal helper: get bucket stride.
fn get_bucket_stride(
    free_space: FastSint,
    bucket_size: FastSint,
    num_buckets: FastSint,
) -> FastSint {
    let bucket_size_1024 = (bucket_size + 1023) & (-1024);
    if free_space / (num_buckets - 1) >= bucket_size_1024 {
        return bucket_size_1024;
    }
    let bucket_size_16 = (bucket_size + 15) & (-16);
    if free_space / (num_buckets - 1) >= bucket_size_16 {
        return bucket_size_16;
    }
    bucket_size
}

/// Internal helper: count and gather lms suffixes 32s 4k nofs (OpenMP variant).
#[cfg(all(test, feature = "upstream-c"))]
fn count_and_gather_lms_suffixes_32s_4k_nofs_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    threads: SaSint,
) -> SaSint {
    let m;
    let omp_num_threads = if threads > 1 && n >= 65_536 { 2 } else { 1 };

    if omp_num_threads == 1 {
        m = count_and_gather_lms_suffixes_32s_4k(t, sa, n, k, buckets, 0, n as FastSint);
    } else {
        count_lms_suffixes_32s_4k(t, n, k, buckets);
        m = gather_lms_suffixes_32s(t, sa, n);
    }

    m
}

/// Internal helper: count and gather lms suffixes 32s 2k nofs (OpenMP variant).
#[cfg(all(test, feature = "upstream-c"))]
fn count_and_gather_lms_suffixes_32s_2k_nofs_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    threads: SaSint,
) -> SaSint {
    let m;
    let omp_num_threads = if threads > 1 && n >= 65_536 { 2 } else { 1 };

    if omp_num_threads == 1 {
        m = count_and_gather_lms_suffixes_32s_2k(t, sa, n, k, buckets, 0, n as FastSint);
    } else {
        count_lms_suffixes_32s_2k(t, n, k, buckets);
        m = gather_lms_suffixes_32s(t, sa, n);
    }

    m
}

/// Internal helper: count and gather compacted lms suffixes 32s 2k nofs (OpenMP variant).
fn count_and_gather_compacted_lms_suffixes_32s_2k_nofs_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    threads: SaSint,
) -> SaSint {
    let omp_num_threads = if threads > 1 && n >= 65_536 { 2 } else { 1 };

    if omp_num_threads == 1 {
        count_and_gather_compacted_lms_suffixes_32s_2k(t, sa, n, k, buckets, 0, n as FastSint)
    } else {
        rayon::join(
            || count_compacted_lms_suffixes_32s_2k(t, n, k, buckets),
            || gather_compacted_lms_suffixes_32s(t, sa, n),
        )
        .1
    }
}

/// Internal helper: count and gather lms suffixes 32s 4k fs (OpenMP variant).
fn count_and_gather_lms_suffixes_32s_4k_fs_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    local_buckets: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let omp_num_threads = usize::try_from(threads).expect("threads must be non-negative");
    let bucket_size = FastSint::try_from(4 * k_usize).expect("bucket size must fit FastSint");

    if omp_num_threads <= 1 || n < 65_536 {
        return count_and_gather_lms_suffixes_32s_4k(t, sa, n, k, buckets, 0, n as FastSint);
    }

    let omp_block_stride = (n_usize / omp_num_threads) & !15usize;
    let free_space = if local_buckets == 1 {
        FastSint::try_from(LIBSAIS_LOCAL_BUFFER_SIZE).expect("free space must fit FastSint")
    } else if local_buckets > 1 {
        FastSint::try_from(local_buckets).expect("free space must fit FastSint")
    } else {
        FastSint::try_from(buckets.len()).expect("free space must fit FastSint")
    };
    let bucket_stride = get_bucket_stride(
        free_space,
        bucket_size,
        FastSint::try_from(omp_num_threads).expect("thread count must fit FastSint"),
    );
    let bucket_size_usize = usize::try_from(bucket_size).expect("bucket size must be non-negative");
    let bucket_stride_usize =
        usize::try_from(bucket_stride).expect("bucket stride must be non-negative");
    let workspace_len =
        bucket_size_usize + bucket_stride_usize.saturating_mul(omp_num_threads.saturating_sub(1));
    let mut workspace = vec![0; workspace_len];

    {
        let sa_ptr = SyncMutPtr::new(sa);
        let ws_ptr = SyncMutPtr::new(&mut workspace);
        run_rayon_with_threads(omp_num_threads, || {
            thread_state[..omp_num_threads]
                .par_iter_mut()
                .enumerate()
                .for_each(|(omp_thread_num, state)| {
                    let omp_block_start = omp_thread_num * omp_block_stride;
                    let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                        omp_block_stride
                    } else {
                        n_usize - omp_block_start
                    };
                    let workspace_end = workspace_len - omp_thread_num * bucket_stride_usize;
                    let workspace_start = workspace_end - bucket_size_usize;
                    // SAFETY: disjoint sa[omp_block_start..omp_block_start+omp_block_size]
                    // and workspace[workspace_start..workspace_end] per thread.
                    let sa = unsafe {
                        sa_ptr.slice_mut(omp_block_start..omp_block_start + omp_block_size)
                    };
                    let workspace = unsafe { ws_ptr.slice_mut(workspace_start..workspace_end) };
                    let count = count_and_gather_lms_suffixes_32s_4k(
                        t,
                        sa,
                        n,
                        k,
                        workspace,
                        omp_block_start as FastSint,
                        omp_block_size as FastSint,
                    );
                    state.position = (omp_block_start + omp_block_size) as FastSint;
                    state.count = count as FastSint;
                });
        });
    }

    let mut m = 0;
    for t in (0..omp_num_threads).rev() {
        m += thread_state[t].count as SaSint;

        if t + 1 != omp_num_threads && thread_state[t].count > 0 {
            let src_end =
                usize::try_from(thread_state[t].position).expect("position must be non-negative");
            let src_start = src_end
                - usize::try_from(thread_state[t].count).expect("count must be non-negative");
            let dst_start = usize::try_from(n - m).expect("destination must be non-negative");
            sa.copy_within(src_start..src_end, dst_start);
        }
    }

    let omp_num_threads = omp_num_threads - 1;
    let omp_block_stride = (bucket_size_usize / omp_num_threads) & !15usize;
    {
        let ws_ptr = SyncMutPtr::new(&mut workspace);
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_start = omp_thread_num * omp_block_stride;
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                bucket_size_usize - omp_block_start
            };
            // SAFETY: accumulate_counts_s32 only writes to bucket00_start..
            // bucket00_start+omp_block_size within its slice, and per-thread
            // omp_block_start offsets make the absolute write ranges disjoint
            // (same shape as the upstream OMP parallel region).
            unsafe {
                accumulate_counts_s32(
                    &ws_ptr,
                    omp_block_start,
                    omp_block_size as FastSint,
                    bucket_stride,
                    FastSint::try_from(omp_num_threads + 1)
                        .expect("thread count must fit FastSint"),
                );
            }
        });
    }

    let accumulated_start = omp_num_threads * bucket_stride_usize;
    buckets[..bucket_size_usize]
        .copy_from_slice(&workspace[accumulated_start..accumulated_start + bucket_size_usize]);
    m
}

/// Internal helper: count and gather lms suffixes 32s 2k fs (OpenMP variant).
fn count_and_gather_lms_suffixes_32s_2k_fs_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    local_buckets: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let omp_num_threads = usize::try_from(threads).expect("threads must be non-negative");
    let bucket_size = FastSint::try_from(2 * k_usize).expect("bucket size must fit FastSint");

    if omp_num_threads <= 1 || n < 65_536 {
        return count_and_gather_lms_suffixes_32s_2k(t, sa, n, k, buckets, 0, n as FastSint);
    }

    let omp_block_stride = (n_usize / omp_num_threads) & !15usize;
    let free_space = if local_buckets == 1 {
        FastSint::try_from(LIBSAIS_LOCAL_BUFFER_SIZE).expect("free space must fit FastSint")
    } else if local_buckets > 1 {
        FastSint::try_from(local_buckets).expect("free space must fit FastSint")
    } else {
        FastSint::try_from(buckets.len()).expect("free space must fit FastSint")
    };
    let bucket_stride = get_bucket_stride(
        free_space,
        bucket_size,
        FastSint::try_from(omp_num_threads).expect("thread count must fit FastSint"),
    );
    let bucket_size_usize = usize::try_from(bucket_size).expect("bucket size must be non-negative");
    let bucket_stride_usize =
        usize::try_from(bucket_stride).expect("bucket stride must be non-negative");
    let workspace_len =
        bucket_size_usize + bucket_stride_usize.saturating_mul(omp_num_threads.saturating_sub(1));
    let mut workspace = vec![0; workspace_len];

    {
        let sa_ptr = SyncMutPtr::new(sa);
        let ws_ptr = SyncMutPtr::new(&mut workspace);
        run_rayon_with_threads(omp_num_threads, || {
            thread_state[..omp_num_threads]
                .par_iter_mut()
                .enumerate()
                .for_each(|(omp_thread_num, state)| {
                    let omp_block_start = omp_thread_num * omp_block_stride;
                    let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                        omp_block_stride
                    } else {
                        n_usize - omp_block_start
                    };
                    let workspace_end = workspace_len - omp_thread_num * bucket_stride_usize;
                    let workspace_start = workspace_end - bucket_size_usize;
                    // SAFETY: disjoint sa block + disjoint workspace sub-range per thread.
                    let sa = unsafe {
                        sa_ptr.slice_mut(omp_block_start..omp_block_start + omp_block_size)
                    };
                    let workspace = unsafe { ws_ptr.slice_mut(workspace_start..workspace_end) };
                    let count = count_and_gather_lms_suffixes_32s_2k(
                        t,
                        sa,
                        n,
                        k,
                        workspace,
                        omp_block_start as FastSint,
                        omp_block_size as FastSint,
                    );
                    state.position = (omp_block_start + omp_block_size) as FastSint;
                    state.count = count as FastSint;
                });
        });
    }

    let mut m = 0;
    for t in (0..omp_num_threads).rev() {
        m += thread_state[t].count as SaSint;
        if t + 1 != omp_num_threads && thread_state[t].count > 0 {
            let src_end =
                usize::try_from(thread_state[t].position).expect("position must be non-negative");
            let src_start = src_end
                - usize::try_from(thread_state[t].count).expect("count must be non-negative");
            let dst_start = usize::try_from(n - m).expect("destination must be non-negative");
            sa.copy_within(src_start..src_end, dst_start);
        }
    }

    let omp_num_threads = omp_num_threads - 1;
    let omp_block_stride = (bucket_size_usize / omp_num_threads) & !15usize;
    {
        let ws_ptr = SyncMutPtr::new(&mut workspace);
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_start = omp_thread_num * omp_block_stride;
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                bucket_size_usize - omp_block_start
            };
            // SAFETY: disjoint absolute write ranges via per-thread omp_block_start.
            unsafe {
                accumulate_counts_s32(
                    &ws_ptr,
                    omp_block_start,
                    omp_block_size as FastSint,
                    bucket_stride,
                    FastSint::try_from(omp_num_threads + 1)
                        .expect("thread count must fit FastSint"),
                );
            }
        });
    }

    let accumulated_start = omp_num_threads * bucket_stride_usize;
    buckets[..bucket_size_usize]
        .copy_from_slice(&workspace[accumulated_start..accumulated_start + bucket_size_usize]);
    m
}

/// Internal helper: count and gather compacted lms suffixes 32s 2k fs (OpenMP variant).
fn count_and_gather_compacted_lms_suffixes_32s_2k_fs_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    _local_buckets: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let thread_count = usize::try_from(threads).expect("threads must be non-negative");
    let bucket_size = 2 * k_usize;

    if thread_count <= 1 || n < 65_536 {
        let _ =
            count_and_gather_compacted_lms_suffixes_32s_2k(t, sa, n, k, buckets, 0, n as FastSint);
        return;
    }

    if thread_state.len() < thread_count || sa.len() < 2 * n_usize {
        let _ =
            count_and_gather_compacted_lms_suffixes_32s_2k_nofs_omp(t, sa, n, k, buckets, threads);
        return;
    }

    let omp_block_stride = (n_usize / thread_count) & !15usize;
    let free_space = if _local_buckets != 0 {
        FastSint::try_from(LIBSAIS_LOCAL_BUFFER_SIZE).expect("free space must fit FastSint")
    } else {
        FastSint::try_from(buckets.len()).expect("free space must fit FastSint")
    };
    let bucket_stride = get_bucket_stride(
        free_space,
        FastSint::try_from(bucket_size).expect("bucket size must fit FastSint"),
        FastSint::try_from(thread_count).expect("thread count must fit FastSint"),
    );
    let bucket_stride_usize =
        usize::try_from(bucket_stride).expect("bucket stride must be non-negative");
    let workspace_len =
        bucket_size + bucket_stride_usize.saturating_mul(thread_count.saturating_sub(1));
    let mut workspace = vec![0; workspace_len];

    let usable_thread_state_len = thread_count.min(thread_state.len());

    {
        let sa_ptr = SyncMutPtr::new(sa);
        let ws_ptr = SyncMutPtr::new(&mut workspace);
        let state_ptr = SyncMutPtr::new(thread_state);
        for_each_thread(thread_count, |omp_thread_num| {
            let omp_block_start = omp_thread_num * omp_block_stride;
            let omp_block_size = if omp_thread_num + 1 < thread_count {
                omp_block_stride
            } else {
                n_usize - omp_block_start
            };

            let workspace_end = workspace_len - omp_thread_num * bucket_stride_usize;
            let workspace_start = workspace_end - bucket_size;
            // SAFETY: per-thread block_start partitions sa[n_usize..] into disjoint ranges,
            // workspace[workspace_start..workspace_end] is unique per thread, and only
            // thread_state[omp_thread_num] is touched (disjoint per thread).
            let start = n_usize + omp_block_start;
            let sa = unsafe { sa_ptr.slice_mut(start..start + omp_block_size) };
            let workspace = unsafe { ws_ptr.slice_mut(workspace_start..workspace_end) };
            let count = count_and_gather_compacted_lms_suffixes_32s_2k(
                t,
                sa,
                n,
                k,
                workspace,
                omp_block_start as FastSint,
                omp_block_size as FastSint,
            );

            if omp_thread_num < usable_thread_state_len {
                let state =
                    &mut unsafe { state_ptr.slice_mut(omp_thread_num..omp_thread_num + 1) }[0];
                state.position = (omp_block_start + omp_block_size) as FastSint;
                state.count = count as FastSint;
            }
        });
    }

    let mut m = 0usize;
    for omp_thread_num in (0..thread_count).rev() {
        let count = usize::try_from(thread_state[omp_thread_num].count)
            .expect("count must be non-negative");
        m += count;
        if count > 0 {
            let position = usize::try_from(thread_state[omp_thread_num].position)
                .expect("position must be non-negative");
            let src_start = n_usize + position - count;
            let src_end = n_usize + position;
            let dst_start = n_usize - m;
            sa.copy_within(src_start..src_end, dst_start);
        }
    }

    let accumulation_threads = thread_count;
    let omp_block_stride = (bucket_size / accumulation_threads) & !15usize;
    {
        let ws_ptr = SyncMutPtr::new(&mut workspace);
        for_each_thread(accumulation_threads, |omp_thread_num| {
            let omp_block_start = omp_thread_num * omp_block_stride;
            let omp_block_size = if omp_thread_num + 1 < accumulation_threads {
                omp_block_stride
            } else {
                bucket_size - omp_block_start
            };
            // SAFETY: disjoint absolute write ranges via per-thread omp_block_start.
            unsafe {
                accumulate_counts_s32(
                    &ws_ptr,
                    omp_block_start,
                    omp_block_size as FastSint,
                    bucket_stride,
                    FastSint::try_from(thread_count).expect("thread count must fit FastSint"),
                );
            }
        });
    }
    let accumulated_start = (accumulation_threads - 1) * bucket_stride_usize;
    buckets[..bucket_size]
        .copy_from_slice(&workspace[accumulated_start..accumulated_start + bucket_size]);
}

/// Internal helper: count and gather lms suffixes 32s 4k (OpenMP variant).
fn count_and_gather_lms_suffixes_32s_4k_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    local_buckets: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    // With few suffixes per symbol, allocating and merging even two
    // full private histograms costs more than one fused pass.
    if threads > 1 && n / k < 16 {
        return count_and_gather_lms_suffixes_32s_4k(t, sa, n, k, buckets, 0, n as FastSint);
    }
    let free_space = if local_buckets > 1 {
        local_buckets as FastSint
    } else if local_buckets != 0 {
        LIBSAIS_LOCAL_BUFFER_SIZE as FastSint
    } else {
        FastSint::try_from(buckets.len()).expect("bucket length must fit FastSint")
    };
    let threads_fast = threads as FastSint;
    let mut max_threads = (free_space / (((4 * k as FastSint) + 15) & -16)).min(threads_fast);

    if max_threads > 1 && n >= 65_536 && n / k >= 2 {
        let thread_cap = (n / (16 * k)) as FastSint;
        if max_threads > thread_cap {
            max_threads = thread_cap;
        }
        return count_and_gather_lms_suffixes_32s_4k_fs_omp(
            t,
            sa,
            n,
            k,
            buckets,
            local_buckets,
            max_threads.max(2) as SaSint,
            thread_state,
        );
    }

    if threads > 1 && n >= 65_536 {
        rayon::join(
            || count_lms_suffixes_32s_4k(t, n, k, buckets),
            || gather_lms_suffixes_32s(t, sa, n),
        )
        .1
    } else {
        count_and_gather_lms_suffixes_32s_4k(t, sa, n, k, buckets, 0, n as FastSint)
    }
}

/// Internal helper: count and gather lms suffixes 32s 2k (OpenMP variant).
fn count_and_gather_lms_suffixes_32s_2k_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    local_buckets: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    // With few suffixes per symbol, allocating and merging even two
    // full private histograms costs more than one fused pass.
    if threads > 1 && n / k < 8 {
        return count_and_gather_lms_suffixes_32s_2k(t, sa, n, k, buckets, 0, n as FastSint);
    }
    let free_space = if local_buckets > 1 {
        local_buckets as FastSint
    } else if local_buckets != 0 {
        LIBSAIS_LOCAL_BUFFER_SIZE as FastSint
    } else {
        FastSint::try_from(buckets.len()).expect("bucket length must fit FastSint")
    };
    let threads_fast = threads as FastSint;
    let mut max_threads = (free_space / (((2 * k as FastSint) + 15) & -16)).min(threads_fast);

    if max_threads > 1 && n >= 65_536 && n / k >= 2 {
        let thread_cap = (n / (8 * k)) as FastSint;
        if max_threads > thread_cap {
            max_threads = thread_cap;
        }
        return count_and_gather_lms_suffixes_32s_2k_fs_omp(
            t,
            sa,
            n,
            k,
            buckets,
            local_buckets,
            max_threads.max(2) as SaSint,
            thread_state,
        );
    }

    if threads > 1 && n >= 65_536 {
        rayon::join(
            || count_lms_suffixes_32s_2k(t, n, k, buckets),
            || gather_lms_suffixes_32s(t, sa, n),
        )
        .1
    } else {
        count_and_gather_lms_suffixes_32s_2k(t, sa, n, k, buckets, 0, n as FastSint)
    }
}

/// Internal helper: count and gather compacted lms suffixes 32s 2k (OpenMP variant).
fn count_and_gather_compacted_lms_suffixes_32s_2k_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    local_buckets: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    // The Rust workers allocate private histograms independently of
    // the caller's bucket slice. Bound their total size to n/4 words.
    let max_threads = threads.min((n / k) / 8);
    if local_buckets == 0 && max_threads > 1 && n >= 65_536 && sa.len() / 2 >= n as usize {
        count_and_gather_compacted_lms_suffixes_32s_2k_fs_omp(
            t,
            sa,
            n,
            k,
            buckets,
            local_buckets,
            max_threads,
            thread_state,
        );
        return;
    }

    let _ = count_and_gather_compacted_lms_suffixes_32s_2k_nofs_omp(t, sa, n, k, buckets, threads);
}

/// Internal helper: count suffixes 32s.
fn count_suffixes_32s(t: &[SaSint], n: SaSint, k: SaSint, buckets: &mut [SaSint]) {
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    buckets[..k_usize].fill(0);

    let mut i = 0usize;
    let j = n_usize.saturating_sub(7);
    while i < j {
        buckets[t[i] as usize] += 1;
        buckets[t[i + 1] as usize] += 1;
        buckets[t[i + 2] as usize] += 1;
        buckets[t[i + 3] as usize] += 1;
        buckets[t[i + 4] as usize] += 1;
        buckets[t[i + 5] as usize] += 1;
        buckets[t[i + 6] as usize] += 1;
        buckets[t[i + 7] as usize] += 1;
        i += 8;
    }

    while i < n_usize {
        buckets[t[i] as usize] += 1;
        i += 1;
    }
}

/// Internal helper: initialize buckets start and end 8u.
fn initialize_buckets_start_and_end_8u(
    buckets: &mut [SaSint],
    freq: Option<&mut [SaSint]>,
) -> SaSint {
    let start_offset = 6 * ALPHABET_SIZE;
    let end_offset = 7 * ALPHABET_SIZE;
    let mut k = -1isize;
    let mut sum = 0;

    match freq {
        Some(freq) => {
            for j in 0..ALPHABET_SIZE {
                let i = buckets_index4(j, 0);
                let total = buckets[i] + buckets[i + 1] + buckets[i + 2] + buckets[i + 3];
                buckets[start_offset + j] = sum;
                sum += total;
                buckets[end_offset + j] = sum;
                if total > 0 {
                    k = j as isize;
                }
                freq[j] = total;
            }
        }
        None => {
            for j in 0..ALPHABET_SIZE {
                let i = buckets_index4(j, 0);
                let total = buckets[i] + buckets[i + 1] + buckets[i + 2] + buckets[i + 3];
                buckets[start_offset + j] = sum;
                sum += total;
                buckets[end_offset + j] = sum;
                if total > 0 {
                    k = j as isize;
                }
            }
        }
    }

    (k + 1) as SaSint
}

/// Internal helper: initialize buckets start and end 32s 6k.
fn initialize_buckets_start_and_end_32s_6k(k: SaSint, buckets: &mut [SaSint]) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let start_offset = 4 * k_usize;
    let end_offset = 5 * k_usize;
    let mut sum = 0;
    for j in 0..k_usize {
        let i = buckets_index4(j, 0);
        buckets[start_offset + j] = sum;
        sum += buckets[i] + buckets[i + 1] + buckets[i + 2] + buckets[i + 3];
        buckets[end_offset + j] = sum;
    }
}

/// Internal helper: initialize buckets start and end 32s 4k.
fn initialize_buckets_start_and_end_32s_4k(k: SaSint, buckets: &mut [SaSint]) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let start_offset = 2 * k_usize;
    let end_offset = 3 * k_usize;
    let mut sum = 0;
    for j in 0..k_usize {
        let i = buckets_index2(j, 0);
        buckets[start_offset + j] = sum;
        sum += buckets[i] + buckets[i + 1];
        buckets[end_offset + j] = sum;
    }
}

/// Internal helper: initialize buckets end 32s 2k.
fn initialize_buckets_end_32s_2k(k: SaSint, buckets: &mut [SaSint]) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let mut sum0 = 0;
    for j in 0..k_usize {
        let i = buckets_index2(j, 0);
        sum0 += buckets[i] + buckets[i + 1];
        buckets[i] = sum0;
    }
}

/// Internal helper: initialize buckets start and end 32s 2k.
fn initialize_buckets_start_and_end_32s_2k(k: SaSint, buckets: &mut [SaSint]) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    for j in 0..k_usize {
        let i = buckets_index2(j, 0);
        buckets[j] = buckets[i];
    }
    buckets[k_usize] = 0;
    for j in 1..k_usize {
        buckets[k_usize + j] = buckets[j - 1];
    }
}

/// Internal helper: initialize buckets start 32s 1k.
fn initialize_buckets_start_32s_1k(k: SaSint, buckets: &mut [SaSint]) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let mut sum = 0;
    for bucket in buckets.iter_mut().take(k_usize) {
        let tmp = *bucket;
        *bucket = sum;
        sum += tmp;
    }
}

/// Internal helper: initialize buckets end 32s 1k.
fn initialize_buckets_end_32s_1k(k: SaSint, buckets: &mut [SaSint]) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let mut sum = 0;
    for bucket in buckets.iter_mut().take(k_usize) {
        sum += *bucket;
        *bucket = sum;
    }
}

/// Internal helper: initialize buckets for lms suffixes radix sort 8u.
fn initialize_buckets_for_lms_suffixes_radix_sort_8u(
    t: &[u8],
    buckets: &mut [SaSint],
    mut first_lms_suffix: SaSint,
) -> SaSint {
    let mut f0 = 0usize;
    let mut f1: usize;
    let mut c0 = t[first_lms_suffix as usize] as FastSint;
    let mut c1: FastSint;

    while {
        first_lms_suffix -= 1;
        first_lms_suffix >= 0
    } {
        c1 = c0;
        c0 = t[first_lms_suffix as usize] as FastSint;
        f1 = f0;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        let idx = 4 * c1 as usize + (f1 + f1 + f0);
        buckets[idx] -= 1;
    }
    buckets[4 * c0 as usize + (f0 + f0)] -= 1;

    let temp_offset = 4 * ALPHABET_SIZE;
    let mut sum = 0;
    for j in 0..ALPHABET_SIZE {
        let i = 4 * j;
        let tj = 2 * j;
        buckets[temp_offset + tj + 1] = sum;
        sum += buckets[i + 1] + buckets[i + 3];
        buckets[temp_offset + tj] = sum;
    }
    sum
}

/// Internal helper: initialize buckets for lms suffixes radix sort 32s 2k.
fn initialize_buckets_for_lms_suffixes_radix_sort_32s_2k(
    t: &[SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    first_lms_suffix: SaSint,
) {
    let _k_usize = usize::try_from(k).expect("k must be non-negative");
    buckets[buckets_index2(t[first_lms_suffix as usize] as usize, 0)] += 1;
    buckets[buckets_index2(t[first_lms_suffix as usize] as usize, 1)] -= 1;

    let mut sum0 = 0;
    let mut sum1 = 0;
    for j in 0..usize::try_from(k).unwrap() {
        let i = buckets_index2(j, 0);
        sum0 += buckets[i] + buckets[i + 1];
        sum1 += buckets[i + 1];
        buckets[i] = sum0;
        buckets[i + 1] = sum1;
    }
}

/// Internal helper: initialize buckets for lms suffixes radix sort 32s 6k.
fn initialize_buckets_for_lms_suffixes_radix_sort_32s_6k(
    t: &[SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    mut first_lms_suffix: SaSint,
) -> SaSint {
    let mut f0 = 0usize;
    let mut f1: usize;
    let mut c0 = t[first_lms_suffix as usize] as FastSint;
    let mut c1: FastSint;

    while {
        first_lms_suffix -= 1;
        first_lms_suffix >= 0
    } {
        c1 = c0;
        c0 = t[first_lms_suffix as usize] as FastSint;
        f1 = f0;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        buckets[4 * c1 as usize + (f1 + f1 + f0)] -= 1;
    }
    buckets[4 * c0 as usize + (f0 + f0)] -= 1;

    let temp_offset = 4 * usize::try_from(k).unwrap();
    let mut sum = 0;
    for j in 0..usize::try_from(k).unwrap() {
        let i = 4 * j;
        sum += buckets[i + 1] + buckets[i + 3];
        buckets[temp_offset + j] = sum;
    }
    sum
}

/// Internal helper: initialize buckets for radix and partial sorting 32s 4k.
fn initialize_buckets_for_radix_and_partial_sorting_32s_4k(
    t: &[SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    first_lms_suffix: SaSint,
) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let start_offset = 2 * k_usize;
    let end_offset = 3 * k_usize;

    buckets[buckets_index2(t[first_lms_suffix as usize] as usize, 0)] += 1;
    buckets[buckets_index2(t[first_lms_suffix as usize] as usize, 1)] -= 1;

    let mut sum0 = 0;
    let mut sum1 = 0;
    for j in 0..k_usize {
        let i = buckets_index2(j, 0);
        buckets[start_offset + j] = sum1;
        sum0 += buckets[i + 1];
        sum1 += buckets[i] + buckets[i + 1];
        buckets[i + 1] = sum0;
        buckets[end_offset + j] = sum1;
    }
}

/// Internal helper: radix sort lms suffixes 8u.
// SAFETY requirement: the caller owns the worker's output slots, and
// any inputs outside those slots have no concurrent writer.
unsafe fn radix_sort_lms_suffixes_8u(
    t: &[u8],
    sa: &SyncMutPtr<'_, SaSint>,
    induction_bucket: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    let prefetch_distance = 64 as FastSint;
    let mut i = omp_block_start + omp_block_size - 1;
    let mut j = omp_block_start + prefetch_distance + 3;

    let sa_ptr_ro = sa.as_ptr();
    let t_ptr = t.as_ptr();
    while i >= j {
        libsais_prefetchr(sa_ptr_ro.wrapping_offset(i - 2 * prefetch_distance));
        for lookahead in 0..4 {
            let idx = i - prefetch_distance - lookahead;
            if idx >= 0 {
                libsais_prefetchr(t_ptr.wrapping_offset(unsafe { sa.read(idx as usize) } as isize));
            }
        }
        let p0 = unsafe { sa.read(i as usize) };
        let idx0 = buckets_index2(t[p0 as usize] as usize, 0);
        induction_bucket[idx0] -= 1;
        unsafe { sa.write(induction_bucket[idx0] as usize, p0) };

        let p1 = unsafe { sa.read((i - 1) as usize) };
        let idx1 = buckets_index2(t[p1 as usize] as usize, 0);
        induction_bucket[idx1] -= 1;
        unsafe { sa.write(induction_bucket[idx1] as usize, p1) };

        let p2 = unsafe { sa.read((i - 2) as usize) };
        let idx2 = buckets_index2(t[p2 as usize] as usize, 0);
        induction_bucket[idx2] -= 1;
        unsafe { sa.write(induction_bucket[idx2] as usize, p2) };

        let p3 = unsafe { sa.read((i - 3) as usize) };
        let idx3 = buckets_index2(t[p3 as usize] as usize, 0);
        induction_bucket[idx3] -= 1;
        unsafe { sa.write(induction_bucket[idx3] as usize, p3) };

        i -= 4;
    }

    j -= prefetch_distance + 3;
    while i >= j {
        let p = unsafe { sa.read(i as usize) };
        let idx = buckets_index2(t[p as usize] as usize, 0);
        induction_bucket[idx] -= 1;
        unsafe { sa.write(induction_bucket[idx] as usize, p) };
        i -= 1;
    }
}

/// Internal helper: radix sort lms suffixes 8u (OpenMP variant).
fn radix_sort_lms_suffixes_8u_omp(
    t: &[u8],
    sa: &mut [SaSint],
    n: SaSint,
    m: SaSint,
    flags: SaSint,
    buckets: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    if (flags & LIBSAIS_FLAGS_GSA) != 0 {
        buckets[4 * ALPHABET_SIZE] -= 1;
    }

    let omp_num_threads = if threads > 1 && n >= 65_536 && m >= 65_536 {
        usize::try_from(threads)
            .expect("threads must be non-negative")
            .min(thread_state.len())
            .max(1)
    } else {
        1
    };

    if omp_num_threads == 1 {
        unsafe {
            radix_sort_lms_suffixes_8u(
                t,
                &SyncMutPtr::new(sa),
                &mut buckets[4 * ALPHABET_SIZE..],
                n as FastSint - m as FastSint + 1,
                m as FastSint - 1,
            )
        };
        return;
    }

    let src_bucket: &[SaSint] = &buckets[4 * ALPHABET_SIZE..];

    // Snapshot per-thread m values before the parallel region. The C version
    // computes each thread's omp_block_start from every thread's m, which is
    // an OMP shared read — the Rust port reads them into a Vec to satisfy the
    // borrow checker without changing semantics.
    let m_values: Vec<FastSint> = thread_state[..omp_num_threads]
        .iter()
        .map(|s| s.m)
        .collect();
    let m_total = m as FastSint;
    let sa_ptr = SyncMutPtr::new(sa);

    run_rayon_with_threads(omp_num_threads, || {
        thread_state[..omp_num_threads]
            .par_iter_mut()
            .enumerate()
            .for_each(|(thread_num, state)| {
                // Prefix-sum init: each thread mutates only its own state.buckets,
                // reads from the shared immutable src_bucket.
                for (i, j) in (0..=buckets_index2(ALPHABET_SIZE - 1, 0))
                    .step_by(buckets_index2(1, 0))
                    .zip((buckets_index4(0, 1)..).step_by(buckets_index4(1, 0)))
                {
                    state.buckets[i] = src_bucket[i] - state.buckets[j];
                }

                let mut omp_block_start: FastSint = 0;
                for &other_m in m_values[thread_num..omp_num_threads].iter().rev() {
                    omp_block_start += other_m;
                }

                let mut omp_block_size = m_values[thread_num];
                if omp_block_start == m_total && omp_block_size > 0 {
                    omp_block_start -= 1;
                    omp_block_size -= 1;
                }

                // SAFETY: each thread writes only to its own disjoint slice of sa,
                // determined by `n - omp_block_start` and `omp_block_size`, matching
                // the C version's omp_block partitioning.
                let sa = &sa_ptr;
                unsafe {
                    radix_sort_lms_suffixes_8u(
                        t,
                        sa,
                        &mut state.buckets,
                        n as FastSint - omp_block_start,
                        omp_block_size,
                    )
                };
            });
    });
}

/// Internal helper: radix sort lms suffixes 32s 6k.
fn radix_sort_lms_suffixes_32s_6k(
    t: &[SaSint],
    sa: &mut [SaSint],
    induction_bucket: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    let prefetch_distance = 64 as FastSint;
    let mut i = omp_block_start + omp_block_size - 1;
    let mut j = omp_block_start + 2 * prefetch_distance + 3;

    while i >= j {
        crate::libsais_prefetchw(sa.as_ptr().wrapping_offset(i - 192));
        for lane in 0..4 {
            let far = sa[(i - 128 - lane) as usize] as usize;
            crate::libsais_prefetchr(t.as_ptr().wrapping_add(far));
            let near = sa[(i - 64 - lane) as usize] as usize;
            if let Some(&symbol) = t.get(near) {
                crate::libsais_prefetchw(induction_bucket.as_ptr().wrapping_add(symbol as usize));
            }
        }
        let p0 = sa[i as usize];
        let idx0 = t[p0 as usize] as usize;
        induction_bucket[idx0] -= 1;
        sa[induction_bucket[idx0] as usize] = p0;

        let p1 = sa[(i - 1) as usize];
        let idx1 = t[p1 as usize] as usize;
        induction_bucket[idx1] -= 1;
        sa[induction_bucket[idx1] as usize] = p1;

        let p2 = sa[(i - 2) as usize];
        let idx2 = t[p2 as usize] as usize;
        induction_bucket[idx2] -= 1;
        sa[induction_bucket[idx2] as usize] = p2;

        let p3 = sa[(i - 3) as usize];
        let idx3 = t[p3 as usize] as usize;
        induction_bucket[idx3] -= 1;
        sa[induction_bucket[idx3] as usize] = p3;

        i -= 4;
    }

    j -= 2 * prefetch_distance + 3;
    while i >= j {
        let p = sa[i as usize];
        let idx = t[p as usize] as usize;
        induction_bucket[idx] -= 1;
        sa[induction_bucket[idx] as usize] = p;
        i -= 1;
    }
}

/// Internal helper: radix sort lms suffixes 32s 2k.
fn radix_sort_lms_suffixes_32s_2k(
    t: &[SaSint],
    sa: &mut [SaSint],
    induction_bucket: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    let prefetch_distance = 64 as FastSint;
    let mut i = omp_block_start + omp_block_size - 1;
    let mut j = omp_block_start + 2 * prefetch_distance + 3;

    while i >= j {
        crate::libsais_prefetchw(sa.as_ptr().wrapping_offset(i - 192));
        for lane in 0..4 {
            let far = sa[(i - 128 - lane) as usize] as usize;
            crate::libsais_prefetchr(t.as_ptr().wrapping_add(far));
            let near = sa[(i - 64 - lane) as usize] as usize;
            if let Some(&symbol) = t.get(near) {
                crate::libsais_prefetchw(
                    induction_bucket
                        .as_ptr()
                        .wrapping_add((symbol as usize).wrapping_mul(2)),
                );
            }
        }
        let p0 = sa[i as usize];
        let idx0 = buckets_index2(t[p0 as usize] as usize, 0);
        induction_bucket[idx0] -= 1;
        sa[induction_bucket[idx0] as usize] = p0;

        let p1 = sa[(i - 1) as usize];
        let idx1 = buckets_index2(t[p1 as usize] as usize, 0);
        induction_bucket[idx1] -= 1;
        sa[induction_bucket[idx1] as usize] = p1;

        let p2 = sa[(i - 2) as usize];
        let idx2 = buckets_index2(t[p2 as usize] as usize, 0);
        induction_bucket[idx2] -= 1;
        sa[induction_bucket[idx2] as usize] = p2;

        let p3 = sa[(i - 3) as usize];
        let idx3 = buckets_index2(t[p3 as usize] as usize, 0);
        induction_bucket[idx3] -= 1;
        sa[induction_bucket[idx3] as usize] = p3;

        i -= 4;
    }

    j -= 2 * prefetch_distance + 3;
    while i >= j {
        let p = sa[i as usize];
        let idx = buckets_index2(t[p as usize] as usize, 0);
        induction_bucket[idx] -= 1;
        sa[induction_bucket[idx] as usize] = p;
        i -= 1;
    }
}

/// Internal helper: radix sort lms suffixes 32s block gather.
fn radix_sort_lms_suffixes_32s_block_gather(
    t: &[SaSint],
    sa: &[SaSint],
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    let start = usize::try_from(omp_block_start).expect("block start must be non-negative");
    let mut i = omp_block_start;
    let mut j = omp_block_start + omp_block_size - 64 - 3;

    while i < j {
        for &idx in &sa[i as usize + 64..i as usize + 68] {
            libsais_prefetchr(t.as_ptr().wrapping_add(idx as usize));
        }
        libsais_prefetchw(cache.as_ptr().wrapping_add(i as usize - start + 64));
        for current in [i, i + 1, i + 2, i + 3] {
            let ci = current as usize - start;
            let index = sa[current as usize];
            cache[ci].index = index;
            cache[ci].symbol = t[index as usize];
        }
        i += 4;
    }

    j += 64 + 3;
    while i < j {
        let ci = i as usize - start;
        let index = sa[i as usize];
        cache[ci].index = index;
        cache[ci].symbol = t[index as usize];
        i += 1;
    }
}

/// Internal helper: radix sort lms suffixes 32s 6k block sort.
fn radix_sort_lms_suffixes_32s_6k_block_sort(
    induction_bucket: &mut [SaSint],
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    let start = usize::try_from(omp_block_start).expect("block start must be non-negative");
    let mut i = omp_block_start + omp_block_size - 1;
    let mut j = omp_block_start + 64 + 3;

    while i >= j {
        for current in [i, i - 1, i - 2, i - 3] {
            let ci = current as usize - start;
            let v = cache[ci].symbol as usize;
            induction_bucket[v] -= 1;
            cache[ci].symbol = induction_bucket[v];
        }
        i -= 4;
    }

    j -= 64 + 3;
    while i >= j {
        let ci = i as usize - start;
        let v = cache[ci].symbol as usize;
        induction_bucket[v] -= 1;
        cache[ci].symbol = induction_bucket[v];
        i -= 1;
    }
}

/// Internal helper: radix sort lms suffixes 32s 2k block sort.
fn radix_sort_lms_suffixes_32s_2k_block_sort(
    induction_bucket: &mut [SaSint],
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    let start = usize::try_from(omp_block_start).expect("block start must be non-negative");
    let mut i = omp_block_start + omp_block_size - 1;
    let mut j = omp_block_start + 64 + 3;

    while i >= j {
        for current in [i, i - 1, i - 2, i - 3] {
            let ci = current as usize - start;
            let v = buckets_index2(cache[ci].symbol as usize, 0);
            induction_bucket[v] -= 1;
            cache[ci].symbol = induction_bucket[v];
        }
        i -= 4;
    }

    j -= 64 + 3;
    while i >= j {
        let ci = i as usize - start;
        let v = buckets_index2(cache[ci].symbol as usize, 0);
        induction_bucket[v] -= 1;
        cache[ci].symbol = induction_bucket[v];
        i -= 1;
    }
}

/// Internal helper: radix sort lms suffixes 32s 6k block (OpenMP variant).
fn radix_sort_lms_suffixes_32s_6k_block_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    induction_bucket: &mut [SaSint],
    cache: &mut [ThreadCache],
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
) {
    if threads <= 1 || block_size < 16_384 {
        radix_sort_lms_suffixes_32s_6k(t, sa, induction_bucket, block_start, block_size);
        return;
    }

    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let threads_usize = usize::try_from(threads)
        .expect("threads must be positive")
        .min(block_size_usize.max(1));
    let omp_block_stride = (block_size_usize / threads_usize) & !15usize;

    {
        let sa_ro: &[SaSint] = sa;
        let t_ro: &[SaSint] = t;
        let cache_ptr = SyncMutPtr::new(cache);
        for_each_thread(threads_usize, |omp_thread_num| {
            let omp_block_start = omp_thread_num * omp_block_stride;
            let omp_block_size = if omp_thread_num + 1 < threads_usize {
                omp_block_stride
            } else {
                block_size_usize - omp_block_start
            };
            if omp_block_size > 0 {
                // SAFETY: disjoint cache range per thread.
                let cache = unsafe {
                    cache_ptr.slice_mut(omp_block_start..omp_block_start + omp_block_size)
                };
                radix_sort_lms_suffixes_32s_block_gather(
                    t_ro,
                    sa_ro,
                    cache,
                    block_start + omp_block_start as FastSint,
                    omp_block_size as FastSint,
                );
            }
        });
    }

    radix_sort_lms_suffixes_32s_6k_block_sort(induction_bucket, cache, block_start, block_size);

    {
        let sa_ptr = SyncMutPtr::new(sa);
        let cache_ro: &[ThreadCache] = cache;
        for_each_thread(threads_usize, |omp_thread_num| {
            let omp_block_start = omp_thread_num * omp_block_stride;
            let omp_block_size = if omp_thread_num + 1 < threads_usize {
                omp_block_stride
            } else {
                block_size_usize - omp_block_start
            };
            if omp_block_size > 0 {
                // SAFETY: per-thread sa writes go to distinct symbol-indexed positions.
                unsafe {
                    place_cached_suffixes(
                        sa_ptr,
                        &cache_ro[omp_block_start..],
                        0,
                        omp_block_size as FastSint,
                    );
                }
            }
        });
    }
}

/// Internal helper: radix sort lms suffixes 32s 2k block (OpenMP variant).
fn radix_sort_lms_suffixes_32s_2k_block_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    induction_bucket: &mut [SaSint],
    cache: &mut [ThreadCache],
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
) {
    if threads <= 1 || block_size < 16_384 {
        radix_sort_lms_suffixes_32s_2k(t, sa, induction_bucket, block_start, block_size);
        return;
    }

    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let threads_usize = usize::try_from(threads)
        .expect("threads must be positive")
        .min(block_size_usize.max(1));
    let omp_block_stride = (block_size_usize / threads_usize) & !15usize;

    {
        let sa_ro: &[SaSint] = sa;
        let t_ro: &[SaSint] = t;
        let cache_ptr = SyncMutPtr::new(cache);
        for_each_thread(threads_usize, |omp_thread_num| {
            let omp_block_start = omp_thread_num * omp_block_stride;
            let omp_block_size = if omp_thread_num + 1 < threads_usize {
                omp_block_stride
            } else {
                block_size_usize - omp_block_start
            };
            if omp_block_size > 0 {
                // SAFETY: disjoint cache range per thread.
                let cache = unsafe {
                    cache_ptr.slice_mut(omp_block_start..omp_block_start + omp_block_size)
                };
                radix_sort_lms_suffixes_32s_block_gather(
                    t_ro,
                    sa_ro,
                    cache,
                    block_start + omp_block_start as FastSint,
                    omp_block_size as FastSint,
                );
            }
        });
    }

    radix_sort_lms_suffixes_32s_2k_block_sort(induction_bucket, cache, block_start, block_size);

    {
        let sa_ptr = SyncMutPtr::new(sa);
        let cache_ro: &[ThreadCache] = cache;
        for_each_thread(threads_usize, |omp_thread_num| {
            let omp_block_start = omp_thread_num * omp_block_stride;
            let omp_block_size = if omp_thread_num + 1 < threads_usize {
                omp_block_stride
            } else {
                block_size_usize - omp_block_start
            };
            if omp_block_size > 0 {
                // SAFETY: per-thread sa writes go to distinct symbol-indexed positions.
                unsafe {
                    place_cached_suffixes(
                        sa_ptr,
                        &cache_ro[omp_block_start..],
                        0,
                        omp_block_size as FastSint,
                    );
                }
            }
        });
    }
}

/// Internal helper: radix sort lms suffixes 32s 6k (OpenMP variant).
fn radix_sort_lms_suffixes_32s_6k_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    m: SaSint,
    induction_bucket: &mut [SaSint],
    threads: SaSint,
    _thread_state: &mut [ThreadState],
) {
    if threads <= 1 || m < 65_536 {
        radix_sort_lms_suffixes_32s_6k(
            t,
            sa,
            induction_bucket,
            n as FastSint - m as FastSint + 1,
            m as FastSint - 1,
        );
        return;
    }

    let threads_usize = usize::try_from(threads).expect("threads must be positive");
    let mut cache = vec![ThreadCache::default(); threads_usize * LIBSAIS_PER_THREAD_CACHE_SIZE];
    let mut block_start = 0usize;
    let m_usize = usize::try_from(m).expect("m must be non-negative");
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let last = m_usize - 1;

    while block_start < last {
        let block_end = (block_start + threads_usize * LIBSAIS_PER_THREAD_CACHE_SIZE).min(last);
        radix_sort_lms_suffixes_32s_6k_block_omp(
            t,
            sa,
            induction_bucket,
            &mut cache,
            (n_usize - block_end) as FastSint,
            (block_end - block_start) as FastSint,
            threads,
        );
        block_start = block_end;
    }
}

/// Internal helper: radix sort lms suffixes 32s 2k (OpenMP variant).
fn radix_sort_lms_suffixes_32s_2k_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    m: SaSint,
    induction_bucket: &mut [SaSint],
    threads: SaSint,
    _thread_state: &mut [ThreadState],
) {
    if threads <= 1 || m < 65_536 {
        radix_sort_lms_suffixes_32s_2k(
            t,
            sa,
            induction_bucket,
            n as FastSint - m as FastSint + 1,
            m as FastSint - 1,
        );
        return;
    }

    let threads_usize = usize::try_from(threads).expect("threads must be positive");
    let mut cache = vec![ThreadCache::default(); threads_usize * LIBSAIS_PER_THREAD_CACHE_SIZE];
    let mut block_start = 0usize;
    let m_usize = usize::try_from(m).expect("m must be non-negative");
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let last = m_usize - 1;

    while block_start < last {
        let block_end = (block_start + threads_usize * LIBSAIS_PER_THREAD_CACHE_SIZE).min(last);
        radix_sort_lms_suffixes_32s_2k_block_omp(
            t,
            sa,
            induction_bucket,
            &mut cache,
            (n_usize - block_end) as FastSint,
            (block_end - block_start) as FastSint,
            threads,
        );
        block_start = block_end;
    }
}

/// Internal helper: radix sort lms suffixes 32s 1k.
fn radix_sort_lms_suffixes_32s_1k(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    buckets: &mut [SaSint],
) -> SaSint {
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let mut i = n as FastSint - 2;
    let mut m = 0;
    let mut f0 = 1usize;
    let mut f1: usize;
    let mut c0 = t[n_usize - 1] as FastSint;
    let mut c1: FastSint;
    let mut c2 = 0 as FastSint;

    while i >= 67 {
        crate::libsais_prefetchr(t.as_ptr().wrapping_offset(i - 128));
        for &v in &t[i as usize - 67..=i as usize - 64] {
            let symbol = (v & SAINT_MAX) as usize;
            crate::libsais_prefetchw(buckets.as_ptr().wrapping_add(symbol));
        }
        c1 = t[i as usize] as FastSint;
        f1 = usize::from(c1 > (c0 - f0 as FastSint));
        if (f1 & !f0) != 0 {
            c2 = c0;
            buckets[c2 as usize] -= 1;
            sa[buckets[c2 as usize] as usize] = (i + 1) as SaSint;
            m += 1;
        }

        c0 = t[(i - 1) as usize] as FastSint;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        if (f0 & !f1) != 0 {
            c2 = c1;
            buckets[c2 as usize] -= 1;
            sa[buckets[c2 as usize] as usize] = i as SaSint;
            m += 1;
        }

        c1 = t[(i - 2) as usize] as FastSint;
        f1 = usize::from(c1 > (c0 - f0 as FastSint));
        if (f1 & !f0) != 0 {
            c2 = c0;
            buckets[c2 as usize] -= 1;
            sa[buckets[c2 as usize] as usize] = (i - 1) as SaSint;
            m += 1;
        }

        c0 = t[(i - 3) as usize] as FastSint;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        if (f0 & !f1) != 0 {
            c2 = c1;
            buckets[c2 as usize] -= 1;
            sa[buckets[c2 as usize] as usize] = (i - 2) as SaSint;
            m += 1;
        }

        i -= 4;
    }

    while i >= 0 {
        c1 = c0;
        c0 = t[i as usize] as FastSint;
        f1 = f0;
        f0 = usize::from(c0 > (c1 - f1 as FastSint));
        if (f0 & !f1) != 0 {
            c2 = c1;
            buckets[c2 as usize] -= 1;
            sa[buckets[c2 as usize] as usize] = (i + 1) as SaSint;
            m += 1;
        }
        i -= 1;
    }

    if m > 1 {
        sa[buckets[c2 as usize] as usize] = 0;
    }

    m
}

/// Internal helper: radix sort set markers 32s 6k.
fn radix_sort_set_markers_32s_6k(
    sa: &mut [SaSint],
    induction_bucket: &[SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    let mut i = omp_block_start;
    let mut j = omp_block_start + omp_block_size - 67;

    while i < j {
        sa[induction_bucket[i as usize] as usize] |= SAINT_MIN;
        sa[induction_bucket[(i + 1) as usize] as usize] |= SAINT_MIN;
        sa[induction_bucket[(i + 2) as usize] as usize] |= SAINT_MIN;
        sa[induction_bucket[(i + 3) as usize] as usize] |= SAINT_MIN;
        i += 4;
    }

    j += 67;
    while i < j {
        sa[induction_bucket[i as usize] as usize] |= SAINT_MIN;
        i += 1;
    }
}

/// Internal helper: radix sort set markers 32s 4k.
fn radix_sort_set_markers_32s_4k(
    sa: &mut [SaSint],
    induction_bucket: &[SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    let mut i = omp_block_start;
    let mut j = omp_block_start + omp_block_size - 67;

    while i < j {
        sa[induction_bucket[buckets_index2(i as usize, 0)] as usize] |= SUFFIX_GROUP_MARKER;
        sa[induction_bucket[buckets_index2((i + 1) as usize, 0)] as usize] |= SUFFIX_GROUP_MARKER;
        sa[induction_bucket[buckets_index2((i + 2) as usize, 0)] as usize] |= SUFFIX_GROUP_MARKER;
        sa[induction_bucket[buckets_index2((i + 3) as usize, 0)] as usize] |= SUFFIX_GROUP_MARKER;
        i += 4;
    }

    j += 67;
    while i < j {
        sa[induction_bucket[buckets_index2(i as usize, 0)] as usize] |= SUFFIX_GROUP_MARKER;
        i += 1;
    }
}

/// Internal helper: radix sort set markers 32s 6k (OpenMP variant).
fn radix_sort_set_markers_32s_6k_omp(
    sa: &mut [SaSint],
    k: SaSint,
    induction_bucket: &[SaSint],
    threads: SaSint,
) {
    if k <= 1 {
        return;
    }

    if threads <= 1 || k < 65_536 {
        radix_sort_set_markers_32s_6k(sa, induction_bucket, 0, k as FastSint - 1);
        return;
    }

    let threads_usize = usize::try_from(threads).expect("threads must be positive");
    let last = usize::try_from(k - 1).expect("k must be positive");
    let stride = (last / threads_usize) & !15usize;

    {
        let sa_ptr = SyncMutPtr::new(sa);
        for_each_thread(threads_usize, |thread| {
            let start = thread * stride;
            let end = if thread + 1 == threads_usize {
                last
            } else {
                start + stride
            };
            let mut start = start;
            while start > 0 && start < end && induction_bucket[start] == induction_bucket[start - 1]
            {
                start += 1;
            }
            for bucket in start..end {
                let slot = induction_bucket[bucket] as usize;
                // SAFETY: ordered bucket starts can repeat only in contiguous runs.
                // The worker containing the first occurrence owns that destination.
                unsafe {
                    let value = sa_ptr.read(slot);
                    sa_ptr.write(slot, value | SAINT_MIN);
                }
            }
        });
    }
}

/// Internal helper: radix sort set markers 32s 4k (OpenMP variant).
fn radix_sort_set_markers_32s_4k_omp(
    sa: &mut [SaSint],
    k: SaSint,
    induction_bucket: &[SaSint],
    threads: SaSint,
) {
    if k <= 1 {
        return;
    }

    if threads <= 1 || k < 65_536 {
        radix_sort_set_markers_32s_4k(sa, induction_bucket, 0, k as FastSint - 1);
        return;
    }

    let threads_usize = usize::try_from(threads).expect("threads must be positive");
    let last = usize::try_from(k - 1).expect("k must be positive");
    let stride = (last / threads_usize) & !15usize;

    {
        let sa_ptr = SyncMutPtr::new(sa);
        for_each_thread(threads_usize, |thread| {
            let start = thread * stride;
            let end = if thread + 1 == threads_usize {
                last
            } else {
                start + stride
            };
            let mut start = start;
            while start > 0
                && start < end
                && induction_bucket[2 * start] == induction_bucket[2 * (start - 1)]
            {
                start += 1;
            }
            for bucket in start..end {
                let slot = induction_bucket[2 * bucket] as usize;
                // SAFETY: ordered bucket starts can repeat only in contiguous runs.
                // The worker containing the first occurrence owns that destination.
                unsafe {
                    let value = sa_ptr.read(slot);
                    sa_ptr.write(slot, value | SUFFIX_GROUP_MARKER);
                }
            }
        });
    }
}

/// Internal helper: initialize buckets for partial sorting 8u.
fn initialize_buckets_for_partial_sorting_8u(
    t: &[u8],
    buckets: &mut [SaSint],
    first_lms_suffix: SaSint,
    left_suffixes_count: SaSint,
) {
    let temp_offset = 4 * ALPHABET_SIZE;
    buckets[buckets_index4(t[first_lms_suffix as usize] as usize, 1)] += 1;

    let mut sum0 = left_suffixes_count + 1;
    let mut sum1 = 0;
    for j in 0..ALPHABET_SIZE {
        let i = buckets_index4(j, 0);
        let tj = buckets_index2(j, 0);
        buckets[temp_offset + tj] = sum0;
        sum0 += buckets[i] + buckets[i + 2];
        sum1 += buckets[i + 1];
        buckets[tj] = sum0;
        buckets[tj + 1] = sum1;
    }
}

/// Internal helper: initialize buckets for partial sorting 32s 6k.
fn initialize_buckets_for_partial_sorting_32s_6k(
    t: &[SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    first_lms_suffix: SaSint,
    left_suffixes_count: SaSint,
) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let temp_offset = 4 * k_usize;
    let first_symbol = t[first_lms_suffix as usize] as usize;
    let mut sum0 = left_suffixes_count + 1;
    let mut sum1 = 0;
    let mut sum2 = 0;

    for j in 0..first_symbol {
        let i = buckets_index4(j, 0);
        let tj = buckets_index2(j, 0);
        let ss = buckets[i];
        let ls = buckets[i + 1];
        let sl = buckets[i + 2];
        let ll = buckets[i + 3];

        buckets[i] = sum0;
        buckets[i + 1] = sum2;
        buckets[i + 2] = 0;
        buckets[i + 3] = 0;

        sum0 += ss + sl;
        sum1 += ls;
        sum2 += ls + ll;

        buckets[temp_offset + tj] = sum0;
        buckets[temp_offset + tj + 1] = sum1;
    }

    sum1 += 1;
    for j in first_symbol..k_usize {
        let i = buckets_index4(j, 0);
        let tj = buckets_index2(j, 0);
        let ss = buckets[i];
        let ls = buckets[i + 1];
        let sl = buckets[i + 2];
        let ll = buckets[i + 3];

        buckets[i] = sum0;
        buckets[i + 1] = sum2;
        buckets[i + 2] = 0;
        buckets[i + 3] = 0;

        sum0 += ss + sl;
        sum1 += ls;
        sum2 += ls + ll;

        buckets[temp_offset + tj] = sum0;
        buckets[temp_offset + tj + 1] = sum1;
    }
}

/// The two passes share the same marker propagation. The direction selects
/// the bucket end, the tie rule, and which way the bucket cursor moves.
#[inline(always)]
fn partial_byte_scan<const REVERSE: bool>(
    t: &[u8],
    sa: &mut [SaSint],
    buckets: &mut [SaSint],
    mut d: SaSint,
    block_start: FastSint,
    block_size: FastSint,
) -> SaSint {
    if block_size <= 0 {
        return d;
    }
    const WIDTH: usize = 2 * ALPHABET_SIZE;
    const DISTANCE: usize = 64;
    let (ends, rest) = buckets.split_at_mut(WIDTH);
    let (names, starts) = rest.split_at_mut(WIDTH);
    let cursor = if REVERSE { ends } else { &mut starts[..WIDTH] };
    let start = usize::try_from(block_start).unwrap();
    let size = block_size as usize;
    assert!(start <= sa.len() && size <= sa.len() - start);
    let index = |offset: usize| {
        if REVERSE {
            start + size - 1 - offset
        } else {
            start + offset
        }
    };
    let mut induce = |sa: &mut [SaSint], offset: usize| {
        let marked = sa[index(offset)];
        d += SaSint::from(marked < 0);
        let p = (marked & SAINT_MAX) as usize;
        let &[left, right] = t[..p].last_chunk::<2>().unwrap();
        let side = if REVERSE { left > right } else { left >= right };
        let bucket = buckets_index2(right as usize, usize::from(side));
        if REVERSE {
            cursor[bucket] -= 1;
        }
        let slot = cursor[bucket] as usize;
        sa[slot] = (p as SaSint - 1) | (SaSint::from(names[bucket] != d) << (SAINT_BIT - 1));
        if !REVERSE {
            cursor[bucket] += 1;
        }
        names[bucket] = d;
    };
    let mut offset = 0;
    while size - offset >= DISTANCE + 4 {
        let pos = index(offset);
        let ahead = if REVERSE {
            pos.wrapping_sub(2 * DISTANCE)
        } else {
            pos.wrapping_add(2 * DISTANCE)
        };
        libsais_prefetchr(sa.as_ptr().wrapping_add(ahead));
        for lane in 0..4 {
            let suffix = (sa[index(offset + DISTANCE + lane)] & SAINT_MAX) as usize;
            libsais_prefetchr(t.as_ptr().wrapping_add(suffix).wrapping_sub(1));
            libsais_prefetchr(t.as_ptr().wrapping_add(suffix).wrapping_sub(2));
        }
        // Induction can populate the following slot, so keep reads ordered.
        for lane in 0..4 {
            induce(sa, offset + lane);
        }
        offset += 4;
    }
    for tail in offset..size {
        induce(sa, tail);
    }
    d
}

/// Internal helper: partial sorting scan left to right 8u.
fn partial_sorting_scan_left_to_right_8u(
    t: &[u8],
    sa: &mut [SaSint],
    buckets: &mut [SaSint],
    d: SaSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> SaSint {
    partial_byte_scan::<false>(t, sa, buckets, d, omp_block_start, omp_block_size)
}

/// Count consecutive occupied slots from either end. Each zero is a
/// dependency boundary: workers must finish placement before crossing it.
/// Reducing 16 comparisons together lets LLVM vectorize the long runs.
#[inline]
fn occupied_run<const REVERSE: bool>(sa: &[SaSint]) -> usize {
    let mut remaining = sa;
    while remaining.len() >= 16 {
        let start = if REVERSE { remaining.len() - 16 } else { 0 };
        let chunk = &remaining[start..start + 16];
        if chunk.iter().fold(false, |found, &x| found | (x == 0)) {
            break;
        }
        remaining = if REVERSE {
            &remaining[..start]
        } else {
            &remaining[16..]
        };
    }
    let tail = if REVERSE {
        remaining.iter().rev().take_while(|&&v| v != 0).count()
    } else {
        remaining.iter().take_while(|&&v| v != 0).count()
    };
    sa.len() - remaining.len() + tail
}

/// Skip whole empty groups, leaving any short remainder to the caller.
fn empty_prefix(sa: &[SaSint]) -> usize {
    16 * sa
        .chunks_exact(16)
        .take_while(|chunk| **chunk == [0; 16])
        .count()
}

/// In final forward induction, a long occupied run can end only at an
/// unfilled bucket head. The heads are ordered by symbol.
fn forward_block_end(sa: &[SaSint], heads: &[SaSint], start: usize, limit: usize) -> usize {
    let probe = (start + 32).min(limit);
    let mut end = start + 1;
    while end < probe && sa[end] != 0 {
        end += 1;
    }
    if end == limit || sa[end] == 0 {
        return end;
    }
    let first = heads.partition_point(|&head| head < end as SaSint);
    for &head in &heads[first..] {
        let pos = head as usize;
        if pos >= limit {
            break;
        }
        if sa[pos] == 0 {
            return pos;
        }
    }
    limit
}

/// Internal helper: partial sorting scan left to right 8u (OpenMP variant).
fn partial_sorting_scan_left_to_right_8u_omp(
    t: &[u8],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    left_suffixes_count: SaSint,
    mut d: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    let v = buckets_index2(
        t[(n - 1) as usize] as usize,
        usize::from(t[(n - 2) as usize] >= t[(n - 1) as usize]),
    );
    let induction_offset = 4 * ALPHABET_SIZE;
    let distinct_offset = 2 * ALPHABET_SIZE;
    let pos = buckets[induction_offset + v] as usize;
    sa[pos] = (n - 1) | SAINT_MIN;
    buckets[induction_offset + v] += 1;
    d += 1;
    buckets[distinct_offset + v] = d;

    if threads == 1 || left_suffixes_count < 65_536 {
        return partial_sorting_scan_left_to_right_8u(
            t,
            sa,
            buckets,
            d,
            0,
            left_suffixes_count as FastSint,
        );
    }

    let mut block_start = 0usize;
    let left_suffixes_count =
        usize::try_from(left_suffixes_count).expect("left_suffixes_count must be non-negative");
    let threads_usize = usize::try_from(threads)
        .expect("threads must be non-negative")
        .min(thread_state.len())
        .max(1);
    while block_start < left_suffixes_count {
        if sa[block_start] == 0 {
            block_start += 1;
        } else {
            let mut block_max_end = block_start
                + threads_usize
                    * cache_limit(threads_usize)
                        .saturating_sub(16 * threads_usize)
                        .max(1);
            if block_max_end > left_suffixes_count {
                block_max_end = left_suffixes_count;
            }
            let block_end =
                block_start + 1 + occupied_run::<false>(&sa[block_start + 1..block_max_end]);
            let block_size = block_end - block_start;

            if block_size < 32 {
                while block_start < block_end {
                    let p = sa[block_start];
                    d += SaSint::from(p < 0);
                    let p = p & SAINT_MAX;
                    let v = buckets_index2(
                        t[(p - 1) as usize] as usize,
                        usize::from(t[(p - 2) as usize] >= t[(p - 1) as usize]),
                    );
                    let pos = buckets[induction_offset + v] as usize;
                    sa[pos] = (p - 1)
                        | (((buckets[distinct_offset + v] != d) as SaSint) << (SAINT_BIT - 1));
                    buckets[induction_offset + v] += 1;
                    buckets[distinct_offset + v] = d;
                    block_start += 1;
                }
            } else {
                d = partial_sorting_scan_left_to_right_8u_block_omp(
                    t,
                    sa,
                    k,
                    buckets,
                    d,
                    block_start as FastSint,
                    block_size as FastSint,
                    threads,
                    thread_state,
                );
                block_start = block_end;
            }
        }
    }

    d
}

// Keep each adjacent pair of symbols and the corresponding bucket head
// and marker in a single checked slice. Each step may induce the next slot.
#[inline(always)]
fn partial_sorting_step_32s_6k<const REVERSE: bool>(
    t: &[SaSint],
    sa: &mut [SaSint],
    buckets: &mut [SaSint],
    d: &mut SaSint,
    i: usize,
) {
    let index = sa[i];
    *d += SaSint::from(index < 0);
    let p = index & SAINT_MAX;
    let prev = &t[p as usize - 2..][..2];
    let flag = if REVERSE {
        prev[0] > prev[1]
    } else {
        prev[0] >= prev[1]
    };
    let v = buckets_index4(prev[1] as usize, usize::from(flag));
    let bucket = &mut buckets[v..][..3];
    let target = bucket[0] - SaSint::from(REVERSE);
    bucket[0] = target + SaSint::from(!REVERSE);
    sa[target as usize] = (p - 1) | (SaSint::from(bucket[2] != *d) << (SAINT_BIT - 1));
    bucket[2] = *d;
}

/// Internal helper: partial sorting scan left to right 32s 6k.
fn partial_sorting_scan_left_to_right_32s_6k(
    t: &[SaSint],
    sa: &mut [SaSint],
    buckets: &mut [SaSint],
    mut d: SaSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> SaSint {
    let prefetch_distance: FastSint = 24;
    // Checked once so the look-ahead reads in the loop below do not have to be.
    if omp_block_size > 0 {
        assert!(
            (omp_block_start + omp_block_size) as usize <= sa.len(),
            "block must lie inside the suffix array"
        );
    }

    let mut i = omp_block_start;
    let mut j = omp_block_start + omp_block_size - 2 * prefetch_distance - 1;
    let sa_ptr = sa.as_ptr();
    let t_ptr = t.as_ptr();
    let buckets_ptr = buckets.as_ptr();
    let prefetch_distance_us = prefetch_distance as usize;
    while i < j {
        let i_us = i as usize;
        libsais_prefetchr(sa_ptr.wrapping_add(i_us + 3 * prefetch_distance_us));
        // SAFETY: `j` stops `2 * prefetch_distance + 1` short of
        // `omp_block_start + omp_block_size`, so the largest index these four
        // reads form is `omp_block_start + omp_block_size - 1`, which the
        // assertion above puts inside `sa`. They only compute prefetch
        // addresses; the `t[..]` reads keep their checks, since their indices
        // come from the suffix array contents rather than the loop bound.
        let pa =
            (unsafe { *sa.get_unchecked(i_us + 2 * prefetch_distance_us) } & SAINT_MAX) as usize;
        libsais_prefetchr(t_ptr.wrapping_add(pa).wrapping_sub(1));
        libsais_prefetchr(t_ptr.wrapping_add(pa).wrapping_sub(2));
        let pb = (unsafe { *sa.get_unchecked(i_us + 2 * prefetch_distance_us + 1) } & SAINT_MAX)
            as usize;
        libsais_prefetchr(t_ptr.wrapping_add(pb).wrapping_sub(1));
        libsais_prefetchr(t_ptr.wrapping_add(pb).wrapping_sub(2));
        // Skip the second level of indirection for cache-resident buckets.
        if std::mem::size_of_val(buckets) > 1 << 20 {
            let pc =
                (unsafe { *sa.get_unchecked(i_us + prefetch_distance_us) } & SAINT_MAX) as usize;
            let vc = buckets_index4(t[pc - usize::from(pc > 0)] as usize, 0);
            libsais_prefetchw(buckets_ptr.wrapping_add(vc));
            let pd = (unsafe { *sa.get_unchecked(i_us + prefetch_distance_us + 1) } & SAINT_MAX)
                as usize;
            let vd = buckets_index4(t[pd - usize::from(pd > 0)] as usize, 0);
            libsais_prefetchw(buckets_ptr.wrapping_add(vd));
        }
        partial_sorting_step_32s_6k::<false>(t, sa, buckets, &mut d, i_us);
        partial_sorting_step_32s_6k::<false>(t, sa, buckets, &mut d, i_us + 1);
        i += 2;
    }

    j += 2 * prefetch_distance + 1;
    while i < j {
        partial_sorting_step_32s_6k::<false>(t, sa, buckets, &mut d, i as usize);
        i += 1;
    }

    d
}

/// Internal helper: partial sorting scan left to right 32s 4k.
fn partial_sorting_scan_left_to_right_32s_4k(
    t: &[SaSint],
    sa: &mut [SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    mut d: SaSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> SaSint {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let prefetch_distance: FastSint = 64;
    let induction_offset = 2 * k_usize;
    let mut i = omp_block_start;
    let mut j = omp_block_start + omp_block_size - 2 * prefetch_distance - 1;

    while i < j {
        let i0 = i as usize;
        let mut p0 = sa[i0];
        sa[i0] = p0 & SAINT_MAX;
        if p0 > 0 {
            sa[i0] = 0;
            d += p0 >> (SUFFIX_GROUP_BIT - 1);
            p0 &= !SUFFIX_GROUP_MARKER;
            let p0u = p0 as usize;
            let c0 = t[p0u - 1];
            let f0 = usize::from(t[p0u - 2] < c0);
            let v0 = buckets_index2(c0 as usize, f0);
            let c0u = c0 as usize;
            let pos0 = buckets[induction_offset + c0u] as usize;
            sa[pos0] = (p0 - 1)
                | ((f0 as SaSint) << (SAINT_BIT - 1))
                | (((buckets[v0] != d) as SaSint) << (SUFFIX_GROUP_BIT - 1));
            buckets[induction_offset + c0u] += 1;
            buckets[v0] = d;
        }

        let i1 = (i + 1) as usize;
        let mut p1 = sa[i1];
        sa[i1] = p1 & SAINT_MAX;
        if p1 > 0 {
            sa[i1] = 0;
            d += p1 >> (SUFFIX_GROUP_BIT - 1);
            p1 &= !SUFFIX_GROUP_MARKER;
            let p1u = p1 as usize;
            let c1 = t[p1u - 1];
            let f1 = usize::from(t[p1u - 2] < c1);
            let v1 = buckets_index2(c1 as usize, f1);
            let c1u = c1 as usize;
            let pos1 = buckets[induction_offset + c1u] as usize;
            sa[pos1] = (p1 - 1)
                | ((f1 as SaSint) << (SAINT_BIT - 1))
                | (((buckets[v1] != d) as SaSint) << (SUFFIX_GROUP_BIT - 1));
            buckets[induction_offset + c1u] += 1;
            buckets[v1] = d;
        }

        i += 2;
    }

    j += 2 * prefetch_distance + 1;
    while i < j {
        let iu = i as usize;
        let mut p = sa[iu];
        sa[iu] = p & SAINT_MAX;
        if p > 0 {
            sa[iu] = 0;
            d += p >> (SUFFIX_GROUP_BIT - 1);
            p &= !SUFFIX_GROUP_MARKER;
            let pu = p as usize;
            let c = t[pu - 1];
            let f = usize::from(t[pu - 2] < c);
            let v = buckets_index2(c as usize, f);
            let cu = c as usize;
            let pos = buckets[induction_offset + cu] as usize;
            sa[pos] = (p - 1)
                | ((f as SaSint) << (SAINT_BIT - 1))
                | (((buckets[v] != d) as SaSint) << (SUFFIX_GROUP_BIT - 1));
            buckets[induction_offset + cu] += 1;
            buckets[v] = d;
        }
        i += 1;
    }

    d
}

/// Internal helper: partial sorting scan left to right 32s 1k.
fn partial_sorting_scan_left_to_right_32s_1k(
    t: &[SaSint],
    sa: &mut [SaSint],
    induction_bucket: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    let prefetch_distance = 64 as FastSint;
    let mut i = omp_block_start;
    let mut j = omp_block_start + omp_block_size - 2 * prefetch_distance - 1;

    while i < j {
        // The text is indexed by suffix, then the bucket by symbol.
        // Fetch the two dependent cache lines one scan interval apart.
        crate::libsais_prefetchw(sa.as_ptr().wrapping_offset(i + 192));
        for lane in 0..2 {
            let far = sa[(i + 128 + lane) as usize].max(1) as usize;
            crate::libsais_prefetchr(t.as_ptr().wrapping_add(far - 1));
            let near = sa[(i + 64 + lane) as usize].max(1) as usize;
            if let Some(&symbol) = t.get(near - 1) {
                crate::libsais_prefetchw(induction_bucket.as_ptr().wrapping_add(symbol as usize));
                crate::libsais_prefetchr(t.as_ptr().wrapping_add(near).wrapping_sub(2));
            }
        }

        let p0 = sa[i as usize];
        sa[i as usize] = p0 & SAINT_MAX;
        if p0 > 0 {
            sa[i as usize] = 0;
            let c0 = t[(p0 - 1) as usize] as usize;
            let pos0 = induction_bucket[c0] as usize;
            induction_bucket[c0] += 1;
            sa[pos0] = (p0 - 1)
                | ((usize::from(t[(p0 - 2) as usize] < t[(p0 - 1) as usize]) as SaSint)
                    << (SAINT_BIT - 1));
        }

        let p1 = sa[(i + 1) as usize];
        sa[(i + 1) as usize] = p1 & SAINT_MAX;
        if p1 > 0 {
            sa[(i + 1) as usize] = 0;
            let c1 = t[(p1 - 1) as usize] as usize;
            let pos1 = induction_bucket[c1] as usize;
            induction_bucket[c1] += 1;
            sa[pos1] = (p1 - 1)
                | ((usize::from(t[(p1 - 2) as usize] < t[(p1 - 1) as usize]) as SaSint)
                    << (SAINT_BIT - 1));
        }

        i += 2;
    }

    j += 2 * prefetch_distance + 1;
    while i < j {
        let p = sa[i as usize];
        sa[i as usize] = p & SAINT_MAX;
        if p > 0 {
            sa[i as usize] = 0;
            let c = t[(p - 1) as usize] as usize;
            let pos = induction_bucket[c] as usize;
            induction_bucket[c] += 1;
            sa[pos] = (p - 1)
                | ((usize::from(t[(p - 2) as usize] < t[(p - 1) as usize]) as SaSint)
                    << (SAINT_BIT - 1));
        }
        i += 1;
    }
}

/// Internal helper: partial sorting scan left to right 32s 6k (OpenMP variant).
fn partial_sorting_scan_left_to_right_32s_6k_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    buckets: &mut [SaSint],
    left_suffixes_count: SaSint,
    mut d: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    let v = buckets_index4(
        t[(n - 1) as usize] as usize,
        usize::from(t[(n - 2) as usize] >= t[(n - 1) as usize]),
    );
    let pos = buckets[v] as usize;
    sa[pos] = (n - 1) | SAINT_MIN;
    buckets[v] += 1;
    d += 1;
    buckets[2 + v] = d;
    if threads == 1 || left_suffixes_count < 65_536 {
        return partial_sorting_scan_left_to_right_32s_6k(
            t,
            sa,
            buckets,
            d,
            0,
            left_suffixes_count as FastSint,
        );
    }
    if thread_state.is_empty() {
        return partial_sorting_scan_left_to_right_32s_6k(
            t,
            sa,
            buckets,
            d,
            0,
            left_suffixes_count as FastSint,
        );
    }

    let left_suffixes_count =
        usize::try_from(left_suffixes_count).expect("left_suffixes_count must be non-negative");
    let threads_usize = usize::try_from(threads)
        .expect("threads must be non-negative")
        .max(1);
    let mut block_start = 0usize;
    let block_span = threads_usize * PARTIAL_BLOCK_32S;
    let mut cache = vec![ThreadCache::default(); block_span];
    while block_start < left_suffixes_count {
        let mut block_end = block_start + block_span;
        if block_end > left_suffixes_count {
            block_end = left_suffixes_count;
        }

        d = partial_sorting_scan_left_to_right_32s_6k_block_omp(
            t,
            sa,
            buckets,
            d,
            &mut cache,
            block_start as FastSint,
            (block_end - block_start) as FastSint,
            threads,
        );

        block_start = block_end;
    }

    d
}

/// Internal helper: partial sorting scan left to right 32s 4k (OpenMP variant).
fn partial_sorting_scan_left_to_right_32s_4k_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    mut d: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let induction_offset = 2 * k_usize;
    let distinct_offset = 0usize;
    let symbol = t[(n - 1) as usize] as usize;
    let is_s = usize::from(t[(n - 2) as usize] < t[(n - 1) as usize]);
    let pos = buckets[induction_offset + symbol] as usize;
    sa[pos] = (n - 1) | ((is_s as SaSint) << (SAINT_BIT - 1)) | SUFFIX_GROUP_MARKER;
    buckets[induction_offset + symbol] += 1;
    d += 1;
    buckets[distinct_offset + buckets_index2(symbol, is_s)] = d;

    if threads == 1 || n < 65_536 {
        d = partial_sorting_scan_left_to_right_32s_4k(t, sa, k, buckets, d, 0, n as FastSint);
    } else {
        if thread_state.is_empty() {
            return partial_sorting_scan_left_to_right_32s_4k(
                t,
                sa,
                k,
                buckets,
                d,
                0,
                n as FastSint,
            );
        }
        let mut block_start = 0usize;
        let n_usize = usize::try_from(n).expect("n must be non-negative");
        let threads_usize = usize::try_from(threads)
            .expect("threads must be non-negative")
            .max(1);
        let chunk_capacity = threads_usize * LIBSAIS_PER_THREAD_CACHE_SIZE;
        let mut cache = vec![ThreadCache::default(); chunk_capacity];

        while block_start < n_usize {
            let mut block_end = block_start + chunk_capacity;
            if block_end > n_usize {
                block_end = n_usize;
            }

            d = partial_sorting_scan_left_to_right_32s_4k_block_omp(
                t,
                sa,
                k,
                buckets,
                d,
                &mut cache,
                block_start as FastSint,
                (block_end - block_start) as FastSint,
                threads,
            );

            block_start = block_end;
        }
    }

    d
}

/// Internal helper: partial sorting scan left to right 32s 1k (OpenMP variant).
fn partial_sorting_scan_left_to_right_32s_1k_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    buckets: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    let symbol = t[(n - 1) as usize] as usize;
    let pos = buckets[symbol] as usize;
    sa[pos] = (n - 1)
        | ((usize::from(t[(n - 2) as usize] < t[(n - 1) as usize]) as SaSint) << (SAINT_BIT - 1));
    buckets[symbol] += 1;
    if threads == 1 || n < 65_536 {
        partial_sorting_scan_left_to_right_32s_1k(t, sa, buckets, 0, n as FastSint);
    } else {
        if thread_state.is_empty() {
            partial_sorting_scan_left_to_right_32s_1k(t, sa, buckets, 0, n as FastSint);
            return;
        }
        let n_usize = usize::try_from(n).expect("n must be non-negative");
        let threads_usize = usize::try_from(threads)
            .expect("threads must be non-negative")
            .max(1);
        let mut block_start = 0usize;
        let block_span = threads_usize * LIBSAIS_PER_THREAD_CACHE_SIZE;
        let mut cache = vec![ThreadCache::default(); block_span];

        while block_start < n_usize {
            let mut block_end = block_start + block_span;
            if block_end > n_usize {
                block_end = n_usize;
            }

            partial_sorting_scan_left_to_right_32s_1k_block_omp(
                t,
                sa,
                buckets,
                &mut cache,
                block_start as FastSint,
                (block_end - block_start) as FastSint,
                threads,
            );

            block_start = block_end;
        }
    }
}

/// Internal helper: partial sorting scan left to right 8u block prepare.
fn partial_sorting_scan_left_to_right_8u_block_prepare(
    t: &[u8],
    sa: &[SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> (FastSint, FastSint) {
    assert!(cache.len() as FastSint >= omp_block_size);
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    buckets[..2 * k_usize].fill(0);
    buckets[2 * k_usize..4 * k_usize].fill(0);

    let prefetch_distance = 64usize;
    let sa_ptr = sa.as_ptr();
    let t_ptr = t.as_ptr();
    let buckets_ptr = buckets.as_mut_ptr();
    let cache_ptr = cache.as_mut_ptr();
    let mut i = omp_block_start;
    let mut j = omp_block_start + omp_block_size - (prefetch_distance as FastSint) - 1;
    let mut count = 0usize;
    let mut d: SaSint = 1;

    // SAFETY: SA positions in this block are valid suffix indexes greater than
    // one for this induction phase. Buckets cover the 2*k symbol space.
    unsafe {
        while i < j {
            let i_usize = i as usize;
            libsais_prefetchr(sa_ptr.wrapping_add(i_usize + 2 * prefetch_distance));
            let s0 = (*sa_ptr.add(i_usize + prefetch_distance) & SAINT_MAX) as usize;
            libsais_prefetchr(t_ptr.wrapping_add(s0).wrapping_sub(1));
            libsais_prefetchr(t_ptr.wrapping_add(s0).wrapping_sub(2));
            let s1 = (*sa_ptr.add(i_usize + prefetch_distance + 1) & SAINT_MAX) as usize;
            libsais_prefetchr(t_ptr.wrapping_add(s1).wrapping_sub(1));
            libsais_prefetchr(t_ptr.wrapping_add(s1).wrapping_sub(2));

            let mut p0 = *sa_ptr.add(i_usize);
            (*cache_ptr.add(count)).index = p0;
            d += SaSint::from(p0 < 0);
            p0 &= SAINT_MAX;
            let p0u = p0 as usize;
            let v0 = buckets_index2(
                *t_ptr.add(p0u - 1) as usize,
                usize::from(*t_ptr.add(p0u - 2) >= *t_ptr.add(p0u - 1)),
            );
            (*cache_ptr.add(count)).symbol = v0 as SaSint;
            count += 1;
            *buckets_ptr.add(v0) += 1;
            *buckets_ptr.add(2 * k_usize + v0) = d;

            let mut p1 = *sa_ptr.add(i_usize + 1);
            (*cache_ptr.add(count)).index = p1;
            d += SaSint::from(p1 < 0);
            p1 &= SAINT_MAX;
            let p1u = p1 as usize;
            let v1 = buckets_index2(
                *t_ptr.add(p1u - 1) as usize,
                usize::from(*t_ptr.add(p1u - 2) >= *t_ptr.add(p1u - 1)),
            );
            (*cache_ptr.add(count)).symbol = v1 as SaSint;
            count += 1;
            *buckets_ptr.add(v1) += 1;
            *buckets_ptr.add(2 * k_usize + v1) = d;

            i += 2;
        }

        j += (prefetch_distance as FastSint) + 1;
        while i < j {
            let mut p = *sa_ptr.add(i as usize);
            (*cache_ptr.add(count)).index = p;
            d += SaSint::from(p < 0);
            p &= SAINT_MAX;
            let pu = p as usize;
            let v = buckets_index2(
                *t_ptr.add(pu - 1) as usize,
                usize::from(*t_ptr.add(pu - 2) >= *t_ptr.add(pu - 1)),
            );
            (*cache_ptr.add(count)).symbol = v as SaSint;
            count += 1;
            *buckets_ptr.add(v) += 1;
            *buckets_ptr.add(2 * k_usize + v) = d;
            i += 1;
        }
    }

    (d as FastSint - 1, count as FastSint)
}

/// Internal helper: partial sorting scan left to right 8u block place.
// SAFETY requirement: bucket allocation assigns exclusive destinations to
// this worker, and every sampled index belongs to this worker.
unsafe fn partial_sorting_scan_left_to_right_8u_block_place(
    sa: &SyncMutPtr<'_, SaSint>,
    buckets: &mut [SaSint],
    k: SaSint,
    cache: &[ThreadCache],
    count: FastSint,
    mut d: SaSint,
) {
    let split = 2 * usize::try_from(k).expect("k must be non-negative");
    let (induction_bucket, distinct_names) = buckets.split_at_mut(split);

    let mut i = 0usize;
    let mut j = usize::try_from(count)
        .expect("count must be non-negative")
        .saturating_sub(1);
    while i < j {
        let p0 = cache[i].index;
        d += SaSint::from(p0 < 0);
        let v0 = cache[i].symbol as usize;
        let pos0 = induction_bucket[v0] as usize;
        unsafe {
            sa.write(
                pos0,
                (p0 - 1) | (((distinct_names[v0] != d) as SaSint) << (SAINT_BIT - 1)),
            )
        };
        induction_bucket[v0] += 1;
        distinct_names[v0] = d;

        let p1 = cache[i + 1].index;
        d += SaSint::from(p1 < 0);
        let v1 = cache[i + 1].symbol as usize;
        let pos1 = induction_bucket[v1] as usize;
        unsafe {
            sa.write(
                pos1,
                (p1 - 1) | (((distinct_names[v1] != d) as SaSint) << (SAINT_BIT - 1)),
            )
        };
        induction_bucket[v1] += 1;
        distinct_names[v1] = d;

        i += 2;
    }

    j += 1;
    while i < j {
        let p = cache[i].index;
        d += SaSint::from(p < 0);
        let v = cache[i].symbol as usize;
        let pos = induction_bucket[v] as usize;
        unsafe {
            sa.write(
                pos,
                (p - 1) | (((distinct_names[v] != d) as SaSint) << (SAINT_BIT - 1)),
            )
        };
        induction_bucket[v] += 1;
        distinct_names[v] = d;
        i += 1;
    }
}

/// Internal helper: partial sorting scan left to right 8u block (OpenMP variant).
fn partial_sorting_scan_left_to_right_8u_block_omp(
    t: &[u8],
    sa: &mut [SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    d: SaSint,
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    let mut d = d;
    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let omp_num_threads = if threads > 1 && block_size_usize >= 64 * k_usize.max(256) {
        usize::try_from(threads)
            .expect("threads must be non-negative")
            .min(thread_state.len())
            .max(1)
    } else {
        1
    };
    let omp_block_stride = (block_size_usize / omp_num_threads) & !15usize;

    if omp_num_threads == 1 {
        return partial_sorting_scan_left_to_right_8u(t, sa, buckets, d, block_start, block_size);
    }

    {
        let sa_ro: &[SaSint] = sa;
        run_rayon_with_threads(omp_num_threads, || {
            thread_state[..omp_num_threads]
                .par_iter_mut()
                .enumerate()
                .for_each(|(omp_thread_num, state)| {
                    let mut omp_block_start = omp_thread_num * omp_block_stride;
                    let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                        omp_block_stride
                    } else {
                        block_size_usize - omp_block_start
                    };
                    omp_block_start +=
                        usize::try_from(block_start).expect("block_start must be non-negative");

                    let (position, count) = partial_sorting_scan_left_to_right_8u_block_prepare(
                        t,
                        sa_ro,
                        k,
                        &mut state.buckets,
                        &mut state.cache,
                        FastSint::try_from(omp_block_start).expect("block start must fit FastSint"),
                        FastSint::try_from(omp_block_size).expect("block size must fit FastSint"),
                    );
                    state.position = position;
                    state.count = count;
                });
        });
    }

    let induction_offset = 4 * ALPHABET_SIZE;
    let distinct_offset = 2 * ALPHABET_SIZE;
    let (prefix, induction_tail) = buckets.split_at_mut(induction_offset);
    let induction_bucket = &mut induction_tail[..2 * k_usize];
    let distinct_names = &mut prefix[distinct_offset..distinct_offset + 2 * k_usize];

    for tnum in 0..omp_num_threads {
        let state = &mut thread_state[tnum];
        let (temp_induction_bucket, temp_tail) = state.buckets.split_at_mut(2 * k_usize);
        let temp_distinct_names = &mut temp_tail[..2 * k_usize];

        for c in 0..2 * k_usize {
            let a = induction_bucket[c];
            let b = temp_induction_bucket[c];
            induction_bucket[c] = a + b;
            temp_induction_bucket[c] = a;
        }

        d -= 1;
        for c in 0..2 * k_usize {
            let a = distinct_names[c];
            let b = temp_distinct_names[c];
            let next_d = b + d;
            distinct_names[c] = if b > 0 { next_d } else { a };
            temp_distinct_names[c] = a;
        }
        d += 1 + SaSint::try_from(state.position).expect("position must fit SaSint");
        state.position = FastSint::try_from(d).expect("d must fit FastSint") - state.position;
    }

    {
        let sa_ptr = SyncMutPtr::new(sa);
        run_rayon_with_threads(omp_num_threads, || {
            thread_state[..omp_num_threads]
                .par_iter_mut()
                .for_each(|state| {
                    // SAFETY: each thread writes only to sa positions selected by its own
                    // state.buckets induction values, which were partitioned in the serial
                    // merge step above so distinct threads produce distinct positions.
                    unsafe {
                        partial_sorting_scan_left_to_right_8u_block_place(
                            &sa_ptr,
                            &mut state.buckets,
                            k,
                            &state.cache,
                            state.count,
                            state.position as SaSint,
                        );
                    }
                });
        });
    }

    d
}

/// Internal helper: partial sorting shift markers 8u (OpenMP variant).
fn partial_sorting_shift_markers_8u_omp(
    sa: &mut [SaSint],
    n: SaSint,
    buckets: &[SaSint],
    threads: SaSint,
) {
    let temp_bucket = &buckets[4 * ALPHABET_SIZE..];
    let thread_count = if threads > 1 && n >= 65536 {
        usize::try_from(threads).expect("threads must be positive")
    } else {
        1
    };
    let c_step = buckets_index2(1, 0) as isize;
    let c_min = buckets_index2(1, 0) as isize;
    let c_max = buckets_index2(ALPHABET_SIZE - 1, 0) as isize;
    {
        let sa_ptr = SyncMutPtr::new(sa);
        let buckets_ref: &[SaSint] = buckets;
        let temp_bucket_ref: &[SaSint] = temp_bucket;
        for_each_thread(thread_count, |t| {
            let mut c = c_max - (t as isize * c_step);
            // SAFETY: different `c` values point to different bucket ranges; each
            // thread iterates over c values stride `c_step*thread_count` apart, so
            // sa writes are disjoint across threads.

            while c >= c_min {
                let c_usize = c as usize;
                let end = (temp_bucket_ref[c_usize] as isize) as usize;
                let start = (buckets_ref[c_usize - buckets_index2(1, 0)] as isize) as usize;
                if end <= start {
                    c -= thread_count as isize * c_step;
                    continue;
                }
                // SAFETY: bucket intervals for distinct symbols are disjoint.
                let sa = unsafe { sa_ptr.slice_mut(start..end) };
                let mut i = (end - start) as isize - 1;
                let mut j = 3;
                let mut s = SAINT_MIN;

                while i >= j {
                    let p0 = sa[i as usize];
                    let q0 = (p0 & SAINT_MIN) ^ s;
                    s ^= q0;
                    sa[i as usize] = p0 ^ q0;

                    let p1 = sa[(i - 1) as usize];
                    let q1 = (p1 & SAINT_MIN) ^ s;
                    s ^= q1;
                    sa[(i - 1) as usize] = p1 ^ q1;

                    let p2 = sa[(i - 2) as usize];
                    let q2 = (p2 & SAINT_MIN) ^ s;
                    s ^= q2;
                    sa[(i - 2) as usize] = p2 ^ q2;

                    let p3 = sa[(i - 3) as usize];
                    let q3 = (p3 & SAINT_MIN) ^ s;
                    s ^= q3;
                    sa[(i - 3) as usize] = p3 ^ q3;

                    i -= 4;
                }

                j -= 3;
                while i >= j {
                    let p = sa[i as usize];
                    let q = (p & SAINT_MIN) ^ s;
                    s ^= q;
                    sa[i as usize] = p ^ q;
                    i -= 1;
                }

                c -= c_step * thread_count as isize;
            }
        });
    }
}

/// Internal helper: partial sorting shift markers 32s 6k (OpenMP variant).
fn partial_sorting_shift_markers_32s_6k_omp(
    sa: &mut [SaSint],
    k: SaSint,
    buckets: &[SaSint],
    threads: SaSint,
) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let temp_bucket = &buckets[4 * k_usize..];
    let thread_count = if threads > 1 && k >= 65536 {
        usize::try_from(threads).expect("threads must be positive")
    } else {
        1
    };
    {
        let sa_ptr = SyncMutPtr::new(sa);
        let buckets_ref: &[SaSint] = buckets;
        let temp_bucket_ref: &[SaSint] = temp_bucket;
        for_each_thread(thread_count, |t| {
            let mut c = k_usize as isize - 1 - t as isize;
            // SAFETY: different `c` values map to different bucket-defined sa ranges.

            while c >= 1 {
                let c_usize = c as usize;
                let end = (buckets_ref[buckets_index4(c_usize, 0)] as isize) as usize;
                let start = (temp_bucket_ref[buckets_index2(c_usize - 1, 0)] as isize) as usize;
                if end <= start {
                    c -= thread_count as isize;
                    continue;
                }
                // SAFETY: bucket intervals for distinct symbols are disjoint.
                let sa = unsafe { sa_ptr.slice_mut(start..end) };
                let mut i = (end - start) as isize - 1;
                let mut j = 3;
                let mut s = SAINT_MIN;

                while i >= j {
                    let p0 = sa[i as usize];
                    let q0 = (p0 & SAINT_MIN) ^ s;
                    s ^= q0;
                    sa[i as usize] = p0 ^ q0;

                    let p1 = sa[(i - 1) as usize];
                    let q1 = (p1 & SAINT_MIN) ^ s;
                    s ^= q1;
                    sa[(i - 1) as usize] = p1 ^ q1;

                    let p2 = sa[(i - 2) as usize];
                    let q2 = (p2 & SAINT_MIN) ^ s;
                    s ^= q2;
                    sa[(i - 2) as usize] = p2 ^ q2;

                    let p3 = sa[(i - 3) as usize];
                    let q3 = (p3 & SAINT_MIN) ^ s;
                    s ^= q3;
                    sa[(i - 3) as usize] = p3 ^ q3;

                    i -= 4;
                }

                j -= 3;
                while i >= j {
                    let p = sa[i as usize];
                    let q = (p & SAINT_MIN) ^ s;
                    s ^= q;
                    sa[i as usize] = p ^ q;
                    i -= 1;
                }

                c -= thread_count as isize;
            }
        });
    }
}

/// Internal helper: partial sorting shift markers 32s 4k.
fn partial_sorting_shift_markers_32s_4k(sa: &mut [SaSint], n: SaSint) {
    let mut i = n as isize - 1;
    let mut s = SUFFIX_GROUP_MARKER;
    while i >= 3 {
        let p0 = sa[i as usize];
        let q0 =
            ((p0 & SUFFIX_GROUP_MARKER) ^ s) & (((p0 > 0) as SaSint) << (SUFFIX_GROUP_BIT - 1));
        s ^= q0;
        sa[i as usize] = p0 ^ q0;

        let p1 = sa[(i - 1) as usize];
        let q1 =
            ((p1 & SUFFIX_GROUP_MARKER) ^ s) & (((p1 > 0) as SaSint) << (SUFFIX_GROUP_BIT - 1));
        s ^= q1;
        sa[(i - 1) as usize] = p1 ^ q1;

        let p2 = sa[(i - 2) as usize];
        let q2 =
            ((p2 & SUFFIX_GROUP_MARKER) ^ s) & (((p2 > 0) as SaSint) << (SUFFIX_GROUP_BIT - 1));
        s ^= q2;
        sa[(i - 2) as usize] = p2 ^ q2;

        let p3 = sa[(i - 3) as usize];
        let q3 =
            ((p3 & SUFFIX_GROUP_MARKER) ^ s) & (((p3 > 0) as SaSint) << (SUFFIX_GROUP_BIT - 1));
        s ^= q3;
        sa[(i - 3) as usize] = p3 ^ q3;

        i -= 4;
    }

    while i >= 0 {
        let p = sa[i as usize];
        let q = ((p & SUFFIX_GROUP_MARKER) ^ s) & (((p > 0) as SaSint) << (SUFFIX_GROUP_BIT - 1));
        s ^= q;
        sa[i as usize] = p ^ q;
        i -= 1;
    }
}

/// Internal helper: partial sorting shift buckets 32s 6k.
fn partial_sorting_shift_buckets_32s_6k(k: SaSint, buckets: &mut [SaSint]) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let temp_offset = 4 * k_usize;
    for i in 0..k_usize {
        let src = buckets_index2(i, 0);
        let dst = 2 * src;
        buckets[dst] = buckets[temp_offset + src];
        buckets[dst + 1] = buckets[temp_offset + src + 1];
    }
}

/// Internal helper: partial sorting scan right to left 8u.
fn partial_sorting_scan_right_to_left_8u(
    t: &[u8],
    sa: &mut [SaSint],
    buckets: &mut [SaSint],
    d: SaSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> SaSint {
    partial_byte_scan::<true>(t, sa, buckets, d, omp_block_start, omp_block_size)
}

/// Internal helper: partial gsa scan right to left 8u.
fn partial_gsa_scan_right_to_left_8u(
    t: &[u8],
    sa: &mut [SaSint],
    buckets: &mut [SaSint],
    mut d: SaSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> SaSint {
    if omp_block_size <= 0 {
        return d;
    }

    let prefetch_distance = 64usize;
    let (induction_bucket, distinct_names_all) = buckets.split_at_mut(2 * ALPHABET_SIZE);
    let distinct_names = &mut distinct_names_all[..2 * ALPHABET_SIZE];

    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let mut i = start + size - 1;
    let mut j = start + prefetch_distance + 1;

    while i >= j {
        let mut p0 = sa[i];
        d += SaSint::from(p0 < 0);
        p0 &= SAINT_MAX;

        let p0_usize = p0 as usize;
        let v0 = buckets_index2(
            t[p0_usize - 1] as usize,
            usize::from(t[p0_usize - 2] > t[p0_usize - 1]),
        );

        if v0 != 1 {
            induction_bucket[v0] -= 1;
            let slot0 = induction_bucket[v0] as usize;
            sa[slot0] = (p0 - 1) | (((distinct_names[v0] != d) as SaSint) << (SAINT_BIT - 1));
            distinct_names[v0] = d;
        }

        let mut p1 = sa[i - 1];
        d += SaSint::from(p1 < 0);
        p1 &= SAINT_MAX;

        let p1_usize = p1 as usize;
        let v1 = buckets_index2(
            t[p1_usize - 1] as usize,
            usize::from(t[p1_usize - 2] > t[p1_usize - 1]),
        );

        if v1 != 1 {
            induction_bucket[v1] -= 1;
            let slot1 = induction_bucket[v1] as usize;
            sa[slot1] = (p1 - 1) | (((distinct_names[v1] != d) as SaSint) << (SAINT_BIT - 1));
            distinct_names[v1] = d;
        }

        i -= 2;
    }

    j = start;
    while i >= j {
        let mut p = sa[i];
        d += SaSint::from(p < 0);
        p &= SAINT_MAX;

        let p_usize = p as usize;
        let v = buckets_index2(
            t[p_usize - 1] as usize,
            usize::from(t[p_usize - 2] > t[p_usize - 1]),
        );

        if v != 1 {
            induction_bucket[v] -= 1;
            let slot = induction_bucket[v] as usize;
            sa[slot] = (p - 1) | (((distinct_names[v] != d) as SaSint) << (SAINT_BIT - 1));
            distinct_names[v] = d;
        }

        if i == 0 {
            break;
        }
        i -= 1;
    }

    d
}

/// Internal helper: partial sorting scan right to left 8u block prepare.
fn partial_sorting_scan_right_to_left_8u_block_prepare(
    t: &[u8],
    sa: &[SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> (FastSint, FastSint) {
    assert!(cache.len() as FastSint >= omp_block_size);
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let (induction_bucket, distinct_names_all) = buckets.split_at_mut(2 * k_usize);
    let distinct_names = &mut distinct_names_all[..2 * k_usize];
    induction_bucket.fill(0);
    distinct_names.fill(0);

    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    if size == 0 {
        return (0, 0);
    }
    let prefetch_distance = 64usize;
    let sa_ptr = sa.as_ptr();
    let t_ptr = t.as_ptr();
    let induction_ptr = induction_bucket.as_mut_ptr();
    let distinct_ptr = distinct_names.as_mut_ptr();
    let cache_ptr = cache.as_mut_ptr();
    let mut count = 0usize;
    let mut d = 1;

    let mut i = start + size - 1;
    let j_pf = start + prefetch_distance + 1;
    // SAFETY: SA positions in this block are valid suffix indexes greater than
    // one for this induction phase. Buckets cover the 2*k symbol space.
    unsafe {
        while i >= j_pf {
            libsais_prefetchr(sa_ptr.wrapping_add(i.wrapping_sub(2 * prefetch_distance)));
            let s0 = (*sa_ptr.add(i - prefetch_distance) & SAINT_MAX) as usize;
            libsais_prefetchr(t_ptr.wrapping_add(s0).wrapping_sub(1));
            libsais_prefetchr(t_ptr.wrapping_add(s0).wrapping_sub(2));
            let s1 = (*sa_ptr.add(i - prefetch_distance - 1) & SAINT_MAX) as usize;
            libsais_prefetchr(t_ptr.wrapping_add(s1).wrapping_sub(1));
            libsais_prefetchr(t_ptr.wrapping_add(s1).wrapping_sub(2));

            let mut p = *sa_ptr.add(i);
            (*cache_ptr.add(count)).index = p;
            d += SaSint::from(p < 0);
            p &= SAINT_MAX;

            let p_usize = p as usize;
            let v = buckets_index2(
                *t_ptr.add(p_usize - 1) as usize,
                usize::from(*t_ptr.add(p_usize - 2) > *t_ptr.add(p_usize - 1)),
            );

            (*cache_ptr.add(count)).symbol = v as SaSint;
            *induction_ptr.add(v) += 1;
            *distinct_ptr.add(v) = d;
            count += 1;

            let i1 = i - 1;
            let mut p = *sa_ptr.add(i1);
            (*cache_ptr.add(count)).index = p;
            d += SaSint::from(p < 0);
            p &= SAINT_MAX;

            let p_usize = p as usize;
            let v = buckets_index2(
                *t_ptr.add(p_usize - 1) as usize,
                usize::from(*t_ptr.add(p_usize - 2) > *t_ptr.add(p_usize - 1)),
            );

            (*cache_ptr.add(count)).symbol = v as SaSint;
            *induction_ptr.add(v) += 1;
            *distinct_ptr.add(v) = d;
            count += 1;

            i -= 2;
        }

        while i >= start {
            let mut p = *sa_ptr.add(i);
            (*cache_ptr.add(count)).index = p;
            d += SaSint::from(p < 0);
            p &= SAINT_MAX;

            let p_usize = p as usize;
            let v = buckets_index2(
                *t_ptr.add(p_usize - 1) as usize,
                usize::from(*t_ptr.add(p_usize - 2) > *t_ptr.add(p_usize - 1)),
            );

            (*cache_ptr.add(count)).symbol = v as SaSint;
            *induction_ptr.add(v) += 1;
            *distinct_ptr.add(v) = d;
            count += 1;

            if i == 0 {
                break;
            }
            i -= 1;
        }
    }

    ((d - 1) as FastSint, count as FastSint)
}

/// Internal helper: partial sorting scan right to left 8u block place.
// SAFETY requirement: bucket allocation assigns exclusive destinations to
// this worker, and every sampled index belongs to this worker.
unsafe fn partial_sorting_scan_right_to_left_8u_block_place(
    sa: &SyncMutPtr<'_, SaSint>,
    buckets: &mut [SaSint],
    k: SaSint,
    cache: &[ThreadCache],
    count: FastSint,
    mut d: SaSint,
) {
    let split = 2 * usize::try_from(k).expect("k must be non-negative");
    let (induction_bucket, distinct_names) = buckets.split_at_mut(split);

    let count = usize::try_from(count).expect("count must be non-negative");
    for entry in &cache[..count] {
        let p = entry.index;
        d += SaSint::from(p < 0);
        let v = usize::try_from(entry.symbol).expect("cache symbol must be non-negative");
        induction_bucket[v] -= 1;
        let slot = usize::try_from(induction_bucket[v]).expect("bucket slot must be non-negative");
        unsafe {
            sa.write(
                slot,
                (p - 1) | (((distinct_names[v] != d) as SaSint) << (SAINT_BIT - 1)),
            )
        };
        distinct_names[v] = d;
    }
}

/// Internal helper: partial gsa scan right to left 8u block place.
// SAFETY requirement: bucket allocation assigns exclusive destinations to
// this worker, and every sampled index belongs to this worker.
unsafe fn partial_gsa_scan_right_to_left_8u_block_place(
    sa: &SyncMutPtr<'_, SaSint>,
    buckets: &mut [SaSint],
    k: SaSint,
    cache: &[ThreadCache],
    count: FastSint,
    mut d: SaSint,
) {
    let split = 2 * usize::try_from(k).expect("k must be non-negative");
    let (induction_bucket, distinct_names) = buckets.split_at_mut(split);

    let count = usize::try_from(count).expect("count must be non-negative");
    for entry in &cache[..count] {
        let p = entry.index;
        d += SaSint::from(p < 0);
        let v = usize::try_from(entry.symbol).expect("cache symbol must be non-negative");
        if v != 1 {
            induction_bucket[v] -= 1;
            let slot =
                usize::try_from(induction_bucket[v]).expect("bucket slot must be non-negative");
            unsafe {
                sa.write(
                    slot,
                    (p - 1) | (((distinct_names[v] != d) as SaSint) << (SAINT_BIT - 1)),
                )
            };
            distinct_names[v] = d;
        }
    }
}

/// Internal helper: partial sorting scan right to left 8u block (OpenMP variant).
fn partial_sorting_scan_right_to_left_8u_block_omp(
    t: &[u8],
    sa: &mut [SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    d: SaSint,
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    let mut d = d;
    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let omp_num_threads = if threads > 1 && block_size_usize >= 64 * k_usize.max(256) {
        usize::try_from(threads)
            .expect("threads must be non-negative")
            .min(thread_state.len())
            .max(1)
    } else {
        1
    };
    let omp_block_stride = (block_size_usize / omp_num_threads) & !15usize;

    if omp_num_threads == 1 {
        return partial_sorting_scan_right_to_left_8u(t, sa, buckets, d, block_start, block_size);
    }

    {
        let sa_ro: &[SaSint] = sa;
        run_rayon_with_threads(omp_num_threads, || {
            thread_state[..omp_num_threads]
                .par_iter_mut()
                .enumerate()
                .for_each(|(omp_thread_num, state)| {
                    let mut omp_block_start = omp_thread_num * omp_block_stride;
                    let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                        omp_block_stride
                    } else {
                        block_size_usize - omp_block_start
                    };
                    omp_block_start +=
                        usize::try_from(block_start).expect("block_start must be non-negative");

                    let (position, count) = partial_sorting_scan_right_to_left_8u_block_prepare(
                        t,
                        sa_ro,
                        k,
                        &mut state.buckets,
                        &mut state.cache,
                        FastSint::try_from(omp_block_start).expect("block start must fit FastSint"),
                        FastSint::try_from(omp_block_size).expect("block size must fit FastSint"),
                    );
                    state.position = position;
                    state.count = count;
                });
        });
    }

    let distinct_offset = 2 * ALPHABET_SIZE;
    let (induction_bucket, distinct_tail) = buckets.split_at_mut(distinct_offset);
    let distinct_names = &mut distinct_tail[..2 * k_usize];

    for tnum in (0..omp_num_threads).rev() {
        let state = &mut thread_state[tnum];
        let (temp_induction_bucket, temp_tail) = state.buckets.split_at_mut(2 * k_usize);
        let temp_distinct_names = &mut temp_tail[..2 * k_usize];

        for c in 0..2 * k_usize {
            let a = induction_bucket[c];
            let b = temp_induction_bucket[c];
            induction_bucket[c] = a - b;
            temp_induction_bucket[c] = a;
        }

        d -= 1;
        for c in 0..2 * k_usize {
            let a = distinct_names[c];
            let b = temp_distinct_names[c];
            let next_d = b + d;
            distinct_names[c] = if b > 0 { next_d } else { a };
            temp_distinct_names[c] = a;
        }
        d += 1 + SaSint::try_from(state.position).expect("position must fit SaSint");
        state.position = FastSint::try_from(d).expect("d must fit FastSint") - state.position;
    }

    {
        let sa_ptr = SyncMutPtr::new(sa);
        run_rayon_with_threads(omp_num_threads, || {
            thread_state[..omp_num_threads]
                .par_iter_mut()
                .for_each(|state| {
                    // SAFETY: per-thread state.buckets induction values place each thread's
                    // writes at distinct positions in sa.
                    unsafe {
                        partial_sorting_scan_right_to_left_8u_block_place(
                            &sa_ptr,
                            &mut state.buckets,
                            k,
                            &state.cache,
                            state.count,
                            state.position as SaSint,
                        );
                    }
                });
        });
    }

    d
}

/// Internal helper: partial gsa scan right to left 8u block (OpenMP variant).
fn partial_gsa_scan_right_to_left_8u_block_omp(
    t: &[u8],
    sa: &mut [SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    d: SaSint,
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    let mut d = d;
    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let omp_num_threads = if threads > 1 && block_size_usize >= 64 * k_usize.max(256) {
        usize::try_from(threads)
            .expect("threads must be non-negative")
            .min(thread_state.len())
            .max(1)
    } else {
        1
    };
    let omp_block_stride = (block_size_usize / omp_num_threads) & !15usize;

    if omp_num_threads == 1 {
        return partial_gsa_scan_right_to_left_8u(t, sa, buckets, d, block_start, block_size);
    }

    {
        let sa_ro: &[SaSint] = sa;
        run_rayon_with_threads(omp_num_threads, || {
            thread_state[..omp_num_threads]
                .par_iter_mut()
                .enumerate()
                .for_each(|(omp_thread_num, state)| {
                    let mut omp_block_start = omp_thread_num * omp_block_stride;
                    let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                        omp_block_stride
                    } else {
                        block_size_usize - omp_block_start
                    };
                    omp_block_start +=
                        usize::try_from(block_start).expect("block_start must be non-negative");

                    let (position, count) = partial_sorting_scan_right_to_left_8u_block_prepare(
                        t,
                        sa_ro,
                        k,
                        &mut state.buckets,
                        &mut state.cache,
                        FastSint::try_from(omp_block_start).expect("block start must fit FastSint"),
                        FastSint::try_from(omp_block_size).expect("block size must fit FastSint"),
                    );
                    state.position = position;
                    state.count = count;
                });
        });
    }

    let distinct_offset = 2 * ALPHABET_SIZE;
    let (induction_bucket, distinct_tail) = buckets.split_at_mut(distinct_offset);
    let distinct_names = &mut distinct_tail[..2 * k_usize];

    for tnum in (0..omp_num_threads).rev() {
        let state = &mut thread_state[tnum];
        let (temp_induction_bucket, temp_tail) = state.buckets.split_at_mut(2 * k_usize);
        let temp_distinct_names = &mut temp_tail[..2 * k_usize];

        for c in 0..2 * k_usize {
            let a = induction_bucket[c];
            let b = temp_induction_bucket[c];
            induction_bucket[c] = a - b;
            temp_induction_bucket[c] = a;
        }

        d -= 1;
        for c in 0..2 * k_usize {
            let a = distinct_names[c];
            let b = temp_distinct_names[c];
            let next_d = b + d;
            distinct_names[c] = if b > 0 { next_d } else { a };
            temp_distinct_names[c] = a;
        }
        d += 1 + SaSint::try_from(state.position).expect("position must fit SaSint");
        state.position = FastSint::try_from(d).expect("d must fit FastSint") - state.position;
    }

    {
        let sa_ptr = SyncMutPtr::new(sa);
        run_rayon_with_threads(omp_num_threads, || {
            thread_state[..omp_num_threads]
                .par_iter_mut()
                .for_each(|state| {
                    // SAFETY: per-thread bucket-induction values point each thread's writes
                    // to distinct sa positions.
                    unsafe {
                        partial_gsa_scan_right_to_left_8u_block_place(
                            &sa_ptr,
                            &mut state.buckets,
                            k,
                            &state.cache,
                            state.count,
                            state.position as SaSint,
                        );
                    }
                });
        });
    }

    d
}

/// Internal helper: partial sorting scan right to left 8u (OpenMP variant).
fn partial_sorting_scan_right_to_left_8u_omp(
    t: &[u8],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    first_lms_suffix: SaSint,
    left_suffixes_count: SaSint,
    mut d: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    let scan_start = left_suffixes_count as FastSint + 1;
    let scan_end = n as FastSint - first_lms_suffix as FastSint;

    if threads == 1 || (scan_end - scan_start) < 65_536 {
        let _ = partial_sorting_scan_right_to_left_8u(
            t,
            sa,
            buckets,
            d,
            scan_start,
            scan_end - scan_start,
        );
        return;
    }

    let distinct_offset = 2 * ALPHABET_SIZE;

    let mut block_start = usize::try_from(scan_end - 1).expect("scan end must be positive");
    let scan_start_usize = usize::try_from(scan_start).expect("scan_start must be non-negative");
    let threads_usize = usize::try_from(threads)
        .expect("threads must be non-negative")
        .min(thread_state.len())
        .max(1);

    while block_start >= scan_start_usize {
        if sa[block_start] == 0 {
            if block_start == 0 {
                break;
            }
            block_start -= 1;
        } else {
            let mut block_max_end = block_start.saturating_sub(
                threads_usize
                    * cache_limit(threads_usize)
                        .saturating_sub(16 * threads_usize)
                        .max(1),
            );
            if block_max_end + 1 < scan_start_usize {
                block_max_end = scan_start_usize.saturating_sub(1);
            }
            let block_end =
                block_start - 1 - occupied_run::<true>(&sa[block_max_end + 1..block_start]);
            let block_size = block_start - block_end;

            if block_size < 32 {
                while block_start > block_end {
                    let p = sa[block_start];
                    d += SaSint::from(p < 0);
                    let p = p & SAINT_MAX;
                    let v = buckets_index2(
                        t[(p - 1) as usize] as usize,
                        usize::from(t[(p - 2) as usize] > t[(p - 1) as usize]),
                    );
                    buckets[v] -= 1;
                    let slot =
                        usize::try_from(buckets[v]).expect("bucket slot must be non-negative");
                    sa[slot] = (p - 1)
                        | (((buckets[distinct_offset + v] != d) as SaSint) << (SAINT_BIT - 1));
                    buckets[distinct_offset + v] = d;

                    if block_start == 0 {
                        break;
                    }
                    block_start -= 1;
                }
            } else {
                d = partial_sorting_scan_right_to_left_8u_block_omp(
                    t,
                    sa,
                    k,
                    buckets,
                    d,
                    FastSint::try_from(block_end + 1).expect("block start must fit FastSint"),
                    FastSint::try_from(block_size).expect("block size must fit FastSint"),
                    threads,
                    thread_state,
                );
                block_start = block_end;
            }
        }
    }
}

/// Internal helper: partial gsa scan right to left 8u (OpenMP variant).
fn partial_gsa_scan_right_to_left_8u_omp(
    t: &[u8],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    first_lms_suffix: SaSint,
    left_suffixes_count: SaSint,
    mut d: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    let scan_start = left_suffixes_count as FastSint + 1;
    let scan_end = n as FastSint - first_lms_suffix as FastSint;

    if threads == 1 || (scan_end - scan_start) < 65_536 {
        let _ =
            partial_gsa_scan_right_to_left_8u(t, sa, buckets, d, scan_start, scan_end - scan_start);
        return;
    }

    let distinct_offset = 2 * ALPHABET_SIZE;
    let mut block_start = usize::try_from(scan_end - 1).expect("scan end must be positive");
    let scan_start_usize = usize::try_from(scan_start).expect("scan_start must be non-negative");
    let threads_usize = usize::try_from(threads)
        .expect("threads must be non-negative")
        .min(thread_state.len())
        .max(1);

    while block_start >= scan_start_usize {
        if sa[block_start] == 0 {
            if block_start == 0 {
                break;
            }
            block_start -= 1;
        } else {
            let mut block_max_end = block_start.saturating_sub(
                threads_usize
                    * cache_limit(threads_usize)
                        .saturating_sub(16 * threads_usize)
                        .max(1),
            );
            if block_max_end + 1 < scan_start_usize {
                block_max_end = scan_start_usize.saturating_sub(1);
            }
            let block_end =
                block_start - 1 - occupied_run::<true>(&sa[block_max_end + 1..block_start]);
            let block_size = block_start - block_end;

            if block_size < 32 {
                while block_start > block_end {
                    let p = sa[block_start];
                    d += SaSint::from(p < 0);
                    let p = p & SAINT_MAX;
                    let v = buckets_index2(
                        t[(p - 1) as usize] as usize,
                        usize::from(t[(p - 2) as usize] > t[(p - 1) as usize]),
                    );
                    if v != 1 {
                        buckets[v] -= 1;
                        let slot =
                            usize::try_from(buckets[v]).expect("bucket slot must be non-negative");
                        sa[slot] = (p - 1)
                            | (((buckets[distinct_offset + v] != d) as SaSint) << (SAINT_BIT - 1));
                        buckets[distinct_offset + v] = d;
                    }

                    if block_start == 0 {
                        break;
                    }
                    block_start -= 1;
                }
            } else {
                d = partial_gsa_scan_right_to_left_8u_block_omp(
                    t,
                    sa,
                    k,
                    buckets,
                    d,
                    FastSint::try_from(block_end + 1).expect("block start must fit FastSint"),
                    FastSint::try_from(block_size).expect("block size must fit FastSint"),
                    threads,
                    thread_state,
                );
                block_start = block_end;
            }
        }
    }
}

/// Internal helper: partial sorting scan right to left 32s 6k.
fn partial_sorting_scan_right_to_left_32s_6k(
    t: &[SaSint],
    sa: &mut [SaSint],
    buckets: &mut [SaSint],
    mut d: SaSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> SaSint {
    if omp_block_size <= 0 {
        return d;
    }

    let prefetch_distance: FastSint = 24;
    // Checked once so the look-ahead reads in the loop below do not have to be.
    assert!(
        (omp_block_start + omp_block_size) as usize <= sa.len(),
        "block must lie inside the suffix array"
    );
    let mut i = omp_block_start + omp_block_size - 1;
    let mut j = omp_block_start + 2 * prefetch_distance + 1;

    let sa_ptr = sa.as_ptr();
    let t_ptr = t.as_ptr();
    let buckets_ptr = buckets.as_ptr();
    let prefetch_distance_us = prefetch_distance as usize;
    while i >= j {
        let i_us = i as usize;
        libsais_prefetchr(sa_ptr.wrapping_add(i_us.wrapping_sub(3 * prefetch_distance_us)));
        // SAFETY: scanning downwards from `omp_block_start + omp_block_size - 1`,
        // which the assertion above puts inside `sa`, with the loop condition
        // keeping `i >= omp_block_start + 2 * prefetch_distance + 1`, so the
        // smallest index these four reads form is `omp_block_start`. The
        // `t[..]` reads keep their checks: their indices come from the suffix
        // array contents rather than the loop bound.
        let pa =
            (unsafe { *sa.get_unchecked(i_us - 2 * prefetch_distance_us) } & SAINT_MAX) as usize;
        libsais_prefetchr(t_ptr.wrapping_add(pa).wrapping_sub(1));
        libsais_prefetchr(t_ptr.wrapping_add(pa).wrapping_sub(2));
        let pb = (unsafe { *sa.get_unchecked(i_us - 2 * prefetch_distance_us - 1) } & SAINT_MAX)
            as usize;
        libsais_prefetchr(t_ptr.wrapping_add(pb).wrapping_sub(1));
        libsais_prefetchr(t_ptr.wrapping_add(pb).wrapping_sub(2));
        // Skip the second level of indirection for cache-resident buckets.
        if std::mem::size_of_val(buckets) > 1 << 20 {
            let pc =
                (unsafe { *sa.get_unchecked(i_us - prefetch_distance_us) } & SAINT_MAX) as usize;
            let vc = buckets_index4(t[pc - usize::from(pc > 0)] as usize, 0);
            libsais_prefetchw(buckets_ptr.wrapping_add(vc));
            let pd = (unsafe { *sa.get_unchecked(i_us - prefetch_distance_us - 1) } & SAINT_MAX)
                as usize;
            let vd = buckets_index4(t[pd - usize::from(pd > 0)] as usize, 0);
            libsais_prefetchw(buckets_ptr.wrapping_add(vd));
        }
        partial_sorting_step_32s_6k::<true>(t, sa, buckets, &mut d, i_us);
        partial_sorting_step_32s_6k::<true>(t, sa, buckets, &mut d, i_us - 1);
        i -= 2;
    }

    j -= 2 * prefetch_distance + 1;
    while i >= j {
        partial_sorting_step_32s_6k::<true>(t, sa, buckets, &mut d, i as usize);
        i -= 1;
    }

    d
}

/// Internal helper: partial sorting scan right to left 32s 4k.
fn partial_sorting_scan_right_to_left_32s_4k(
    t: &[SaSint],
    sa: &mut [SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    mut d: SaSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> SaSint {
    if omp_block_size <= 0 {
        return d;
    }

    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let prefetch_distance: FastSint = 64;
    let induction_offset = 3 * k_usize;

    let mut i = omp_block_start + omp_block_size - 1;
    let mut j = omp_block_start + 2 * prefetch_distance + 1;

    while i >= j {
        let i0 = i as usize;
        let mut p0 = sa[i0];
        if p0 > 0 {
            sa[i0] = 0;
            d += p0 >> (SUFFIX_GROUP_BIT - 1);
            p0 &= !SUFFIX_GROUP_MARKER;

            let p0u = p0 as usize;
            let c0 = t[p0u - 1];
            let f0 = usize::from(t[p0u - 2] > c0);
            let v0 = buckets_index2(c0 as usize, f0);
            let c0u = c0 as usize;
            buckets[induction_offset + c0u] -= 1;
            let slot0 = buckets[induction_offset + c0u] as usize;
            sa[slot0] = (p0 - 1)
                | ((f0 as SaSint) << (SAINT_BIT - 1))
                | (((buckets[v0] != d) as SaSint) << (SUFFIX_GROUP_BIT - 1));
            buckets[v0] = d;
        }

        let i1 = (i - 1) as usize;
        let mut p1 = sa[i1];
        if p1 > 0 {
            sa[i1] = 0;
            d += p1 >> (SUFFIX_GROUP_BIT - 1);
            p1 &= !SUFFIX_GROUP_MARKER;

            let p1u = p1 as usize;
            let c1 = t[p1u - 1];
            let f1 = usize::from(t[p1u - 2] > c1);
            let v1 = buckets_index2(c1 as usize, f1);
            let c1u = c1 as usize;
            buckets[induction_offset + c1u] -= 1;
            let slot1 = buckets[induction_offset + c1u] as usize;
            sa[slot1] = (p1 - 1)
                | ((f1 as SaSint) << (SAINT_BIT - 1))
                | (((buckets[v1] != d) as SaSint) << (SUFFIX_GROUP_BIT - 1));
            buckets[v1] = d;
        }

        i -= 2;
    }

    j -= 2 * prefetch_distance + 1;
    while i >= j {
        let iu = i as usize;
        let mut p = sa[iu];
        if p > 0 {
            sa[iu] = 0;
            d += p >> (SUFFIX_GROUP_BIT - 1);
            p &= !SUFFIX_GROUP_MARKER;

            let pu = p as usize;
            let c = t[pu - 1];
            let f = usize::from(t[pu - 2] > c);
            let v = buckets_index2(c as usize, f);
            let cu = c as usize;
            buckets[induction_offset + cu] -= 1;
            let slot = buckets[induction_offset + cu] as usize;
            sa[slot] = (p - 1)
                | ((f as SaSint) << (SAINT_BIT - 1))
                | (((buckets[v] != d) as SaSint) << (SUFFIX_GROUP_BIT - 1));
            buckets[v] = d;
        }
        i -= 1;
    }

    d
}

/// Internal helper: partial sorting scan right to left 32s 1k.
fn partial_sorting_scan_right_to_left_32s_1k(
    t: &[SaSint],
    sa: &mut [SaSint],
    induction_bucket: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }

    let prefetch_distance = 64usize;
    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let mut i = (start + size - 1) as isize;
    let mut j = (start + 2 * prefetch_distance + 1) as isize;

    while i >= j {
        // The text is indexed by suffix, then the bucket by symbol.
        // Fetch the two dependent cache lines one scan interval apart.
        crate::libsais_prefetchw(sa.as_ptr().wrapping_offset(i - 192));
        for lane in 0..2 {
            let far = sa[(i - 128 - lane) as usize].max(1) as usize;
            crate::libsais_prefetchr(t.as_ptr().wrapping_add(far - 1));
            let near = sa[(i - 64 - lane) as usize].max(1) as usize;
            if let Some(&symbol) = t.get(near - 1) {
                crate::libsais_prefetchw(induction_bucket.as_ptr().wrapping_add(symbol as usize));
                crate::libsais_prefetchr(t.as_ptr().wrapping_add(near).wrapping_sub(2));
            }
        }

        let p0 = sa[i as usize];
        if p0 > 0 {
            sa[i as usize] = 0;
            let p0_usize = usize::try_from(p0).expect("suffix index must be non-negative");
            let bucket_index0 =
                usize::try_from(t[p0_usize - 1]).expect("bucket symbol must be non-negative");
            induction_bucket[bucket_index0] -= 1;
            let slot0 = usize::try_from(induction_bucket[bucket_index0])
                .expect("bucket slot must be non-negative");
            sa[slot0] = (p0 - 1)
                | ((usize::from(t[p0_usize - 2] > t[p0_usize - 1]) as SaSint) << (SAINT_BIT - 1));
        }
        let p1 = sa[(i - 1) as usize];
        if p1 > 0 {
            sa[(i - 1) as usize] = 0;
            let p1_usize = usize::try_from(p1).expect("suffix index must be non-negative");
            let bucket_index1 =
                usize::try_from(t[p1_usize - 1]).expect("bucket symbol must be non-negative");
            induction_bucket[bucket_index1] -= 1;
            let slot1 = usize::try_from(induction_bucket[bucket_index1])
                .expect("bucket slot must be non-negative");
            sa[slot1] = (p1 - 1)
                | ((usize::from(t[p1_usize - 2] > t[p1_usize - 1]) as SaSint) << (SAINT_BIT - 1));
        }

        i -= 2;
    }

    j -= (2 * prefetch_distance + 1) as isize;
    while i >= j {
        let p = sa[i as usize];
        if p > 0 {
            sa[i as usize] = 0;
            let p_usize = usize::try_from(p).expect("suffix index must be non-negative");
            let bucket_index =
                usize::try_from(t[p_usize - 1]).expect("bucket symbol must be non-negative");
            induction_bucket[bucket_index] -= 1;
            let slot = usize::try_from(induction_bucket[bucket_index])
                .expect("bucket slot must be non-negative");
            sa[slot] = (p - 1)
                | ((usize::from(t[p_usize - 2] > t[p_usize - 1]) as SaSint) << (SAINT_BIT - 1));
        }
        if i == 0 {
            break;
        }
        i -= 1;
    }
}

/// The next gather compares the two symbols before this suffix and
/// records its result in the corresponding worker cache slot.
#[inline(always)]
fn prefetch_gather(t: &[SaSint], cache: &[ThreadCache], slot: usize, suffix: SaSint) {
    let end = t.as_ptr().wrapping_add(suffix as usize);
    libsais_prefetchr(end.wrapping_sub(1));
    libsais_prefetchr(end.wrapping_sub(2));
    libsais_prefetchw(cache.as_ptr().wrapping_add(slot));
}

fn partial_sorting_gather_32s_6k<const REVERSE: bool>(
    t: &[SaSint],
    sa: &[SaSint],
    cache: &mut [ThreadCache],
) {
    // Both scans start with at least two text symbols. For empty SA slots
    // use the first pair and mask the result, avoiding a branch per suffix.
    let cache_ptr = cache.as_ptr();
    for (offset, (&index, entry)) in sa.iter().zip(cache).enumerate() {
        if let Some(&next) = sa.get(offset + 64) {
            let end = t.as_ptr().wrapping_add((next & SAINT_MAX) as usize);
            libsais_prefetchr(end.wrapping_sub(1));
            libsais_prefetchr(end.wrapping_sub(2));
            libsais_prefetchw(cache_ptr.wrapping_add(offset + 64));
        }
        let q = (index & SAINT_MAX) as usize;
        let base = q.saturating_sub(2);
        let b = t[base + 1];
        let a = t[base];
        let flag = if REVERSE { a > b } else { a >= b };
        let symbol = buckets_index4(b as usize, usize::from(flag));
        *entry = ThreadCache {
            index,
            symbol: if q == 0 { 0 } else { symbol as SaSint },
        };
    }
}

/// Internal helper: partial sorting scan right to left 32s 6k block gather.
fn partial_sorting_scan_right_to_left_32s_6k_block_gather(
    t: &[SaSint],
    sa: &[SaSint],
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }

    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    partial_sorting_gather_32s_6k::<true>(t, &sa[start..][..size], &mut cache[..size]);
}

/// Internal helper: partial sorting scan right to left 32s 4k block gather.
fn partial_sorting_scan_right_to_left_32s_4k_block_gather(
    t: &[SaSint],
    sa: &mut [SaSint],
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }

    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    for offset in 0..size {
        let i = start + offset;
        if offset + 64 < size {
            let lookahead = sa[i + 64];
            prefetch_gather(
                t,
                cache,
                offset + 64,
                lookahead.max(0) & !SUFFIX_GROUP_MARKER,
            );
        }
        let mut symbol = SAINT_MIN;
        let mut p = sa[i];
        if p > 0 {
            sa[i] = 0;
            cache[offset].index = p;
            p &= !SUFFIX_GROUP_MARKER;
            let p_usize = usize::try_from(p).expect("suffix index must be non-negative");
            symbol = buckets_index2(
                usize::try_from(t[p_usize - 1]).expect("bucket symbol must be non-negative"),
                usize::from(t[p_usize - 2] > t[p_usize - 1]),
            ) as SaSint;
        }
        cache[offset].symbol = symbol;
    }
}

/// Internal helper: partial sorting scan right to left 32s 1k block gather.
fn partial_sorting_scan_right_to_left_32s_1k_block_gather(
    t: &[SaSint],
    sa: &mut [SaSint],
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }
    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    for offset in 0..size {
        let i = start + offset;
        if offset + 64 < size {
            let lookahead = sa[i + 64];
            prefetch_gather(t, cache, offset + 64, lookahead.max(0));
        }
        let mut symbol = SAINT_MIN;
        let p = sa[i];
        if p > 0 {
            sa[i] = 0;
            cache[offset].index = (p - 1)
                | ((usize::from(t[p as usize - 2] > t[p as usize - 1]) as SaSint)
                    << (SAINT_BIT - 1));
            symbol = t[p as usize - 1];
        }
        cache[offset].symbol = symbol;
    }
}

/// The dependency between a bucket's cursor and its last seen name
/// requires this middle pass to run in induction order. Cache positions
/// are relative to the block, bucket positions are absolute.
fn partial_sorting_scan_32s_6k_block_sort<const REVERSE: bool>(
    t: &[SaSint],
    buckets: &mut [SaSint],
    mut d: SaSint,
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> SaSint {
    let cache = &mut cache[..omp_block_size as usize];
    let start = omp_block_start as usize;
    for offset in 0..cache.len() {
        let i = if REVERSE {
            cache.len() - 1 - offset
        } else {
            offset
        };
        let ThreadCache { symbol, index } = cache[i];
        let v = symbol as usize;
        let bucket = &mut buckets[v..v + 3];
        d += SaSint::from(index < 0);
        let target = bucket[0] - SaSint::from(REVERSE);
        bucket[0] = target + SaSint::from(!REVERSE);
        let p = (index - 1) | (SaSint::from(bucket[2] != d) << (SAINT_BIT - 1));
        bucket[2] = d;
        cache[i] = ThreadCache {
            symbol: target,
            index: p,
        };
        let dst = (target as usize).wrapping_sub(start);
        if dst < cache.len() {
            let q = (p & SAINT_MAX) as usize;
            let a = t[q - 2];
            let b = t[q - 1];
            let flag = if REVERSE { a > b } else { a >= b };
            cache[dst] = ThreadCache {
                symbol: buckets_index4(b as usize, usize::from(flag)) as SaSint,
                index: p,
            };
        }
    }
    d
}

/// Internal helper: partial sorting scan right to left 32s 4k block sort.
fn partial_sorting_scan_right_to_left_32s_4k_block_sort(
    t: &[SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    mut d: SaSint,
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> SaSint {
    if omp_block_size <= 0 {
        return d;
    }

    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let (distinct_names, tail) = buckets.split_at_mut(2 * k_usize);
    let induction_bucket = &mut tail[k_usize..2 * k_usize];

    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let mut i = size;
    while i > 0 {
        i -= 1;

        let v = cache[i].symbol;
        if v >= 0 {
            let p = cache[i].index;
            d += p >> (SUFFIX_GROUP_BIT - 1);
            let bucket_index = usize::try_from(v >> 1).expect("bucket symbol must be non-negative");
            induction_bucket[bucket_index] -= 1;
            let target = induction_bucket[bucket_index];
            cache[i].symbol = target;
            cache[i].index = (p - 1)
                | ((v & 1) << (SAINT_BIT - 1))
                | (((distinct_names
                    [usize::try_from(v).expect("bucket symbol must be non-negative")]
                    != d) as SaSint)
                    << (SUFFIX_GROUP_BIT - 1));
            distinct_names[usize::try_from(v).expect("bucket symbol must be non-negative")] = d;

            let block_end = omp_block_start as SaSint + omp_block_size as SaSint;
            if target >= omp_block_start as SaSint && target < block_end {
                let ni = usize::try_from(target - omp_block_start as SaSint)
                    .expect("cache slot must be non-negative");
                let mut np = cache[i].index;
                if np > 0 {
                    cache[i].index = 0;
                    cache[ni].index = np;
                    np &= !SUFFIX_GROUP_MARKER;
                    let np_usize = usize::try_from(np).expect("suffix index must be non-negative");
                    cache[ni].symbol = buckets_index2(
                        usize::try_from(t[np_usize - 1])
                            .expect("bucket symbol must be non-negative"),
                        usize::from(t[np_usize - 2] > t[np_usize - 1]),
                    ) as SaSint;
                }
            }
        }
    }

    d
}

/// Internal helper: partial sorting scan right to left 32s 1k block sort.
fn partial_sorting_scan_right_to_left_32s_1k_block_sort(
    t: &[SaSint],
    induction_bucket: &mut [SaSint],
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let mut offset = size;

    while offset > 0 {
        offset -= 1;
        let v = cache[offset].symbol;
        if v >= 0 {
            let bucket_index = v as usize;
            induction_bucket[bucket_index] -= 1;
            let target = induction_bucket[bucket_index];
            cache[offset].symbol = target;
            let block_end = omp_block_start as SaSint + omp_block_size as SaSint;
            if target >= omp_block_start as SaSint && target < block_end {
                let ni = usize::try_from(target - omp_block_start as SaSint)
                    .expect("cache slot must be non-negative");
                let np = cache[offset].index;
                if np > 0 {
                    cache[offset].index = 0;
                    cache[ni].index = (np - 1)
                        | ((usize::from(t[np as usize - 2] > t[np as usize - 1]) as SaSint)
                            << (SAINT_BIT - 1));
                    cache[ni].symbol = t[np as usize - 1];
                }
            }
        }
    }
}

/// Internal helper: partial sorting scan right to left 32s 6k block (OpenMP variant).
fn partial_sorting_scan_right_to_left_32s_6k_block_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    buckets: &mut [SaSint],
    mut d: SaSint,
    cache: &mut [ThreadCache],
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
) -> SaSint {
    if block_size <= 0 {
        return d;
    }
    if threads == 1 || block_size < 16_384 {
        return partial_sorting_scan_right_to_left_32s_6k(
            t,
            sa,
            buckets,
            d,
            block_start,
            block_size,
        );
    }

    let threads_usize = usize::try_from(threads)
        .expect("threads must be non-negative")
        .max(1);
    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let omp_num_threads = threads_usize.min(block_size_usize.max(1));
    let omp_block_stride = (block_size_usize / omp_num_threads) & !15usize;

    {
        let sa_ro: &[SaSint] = sa;
        let t_ro: &[SaSint] = t;
        let cache_ptr = SyncMutPtr::new(cache);
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                block_size_usize - omp_thread_num * omp_block_stride
            };
            let omp_block_start = usize::try_from(block_start)
                .expect("block_start must be non-negative")
                + omp_thread_num * omp_block_stride;
            if omp_block_size > 0 {
                // SAFETY: each thread writes to a disjoint cache slice.
                let start = omp_thread_num * omp_block_stride;
                let cache = unsafe { cache_ptr.slice_mut(start..start + omp_block_size) };
                partial_sorting_scan_right_to_left_32s_6k_block_gather(
                    t_ro,
                    sa_ro,
                    cache,
                    omp_block_start as FastSint,
                    omp_block_size as FastSint,
                );
            }
        });
    }

    d = partial_sorting_scan_32s_6k_block_sort::<true>(
        t,
        buckets,
        d,
        &mut cache[..block_size_usize],
        block_start,
        block_size,
    );

    {
        let sa_ptr = SyncMutPtr::new(sa);
        let cache_ro: &[ThreadCache] = cache;
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                block_size_usize - omp_thread_num * omp_block_stride
            };
            let cache_start = omp_thread_num * omp_block_stride;
            if omp_block_size > 0 {
                // SAFETY: place_cached_suffixes writes to sa[cache_entry.symbol] for
                // each entry in cache[cache_start..cache_start+size]; symbols were
                // computed during block_sort so threads produce disjoint sa indices.
                unsafe {
                    place_cached_suffixes(
                        sa_ptr,
                        &cache_ro[cache_start..],
                        0,
                        omp_block_size as FastSint,
                    );
                }
            }
        });
    }

    d
}

/// Internal helper: partial sorting scan right to left 32s 4k block (OpenMP variant).
fn partial_sorting_scan_right_to_left_32s_4k_block_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    mut d: SaSint,
    cache: &mut [ThreadCache],
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
) -> SaSint {
    if block_size <= 0 {
        return d;
    }
    if threads == 1 || block_size < 16_384 {
        return partial_sorting_scan_right_to_left_32s_4k(
            t,
            sa,
            k,
            buckets,
            d,
            block_start,
            block_size,
        );
    }

    let threads_usize = usize::try_from(threads)
        .expect("threads must be non-negative")
        .max(1);
    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let omp_num_threads = threads_usize.min(block_size_usize.max(1));
    let omp_block_stride = (block_size_usize / omp_num_threads) & !15usize;

    {
        let sa_ptr = SyncMutPtr::new(sa);
        let t_ro: &[SaSint] = t;
        let cache_ptr = SyncMutPtr::new(cache);
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                block_size_usize - omp_thread_num * omp_block_stride
            };
            let omp_block_start = usize::try_from(block_start)
                .expect("block_start must be non-negative")
                + omp_thread_num * omp_block_stride;
            if omp_block_size > 0 {
                // SAFETY: per-thread disjoint cache slice and disjoint
                // sa[omp_block_start..omp_block_start+omp_block_size] writes.
                let sa_start = omp_block_start;
                let cache_start = omp_thread_num * omp_block_stride;
                let sa = unsafe { sa_ptr.slice_mut(sa_start..sa_start + omp_block_size) };
                let cache =
                    unsafe { cache_ptr.slice_mut(cache_start..cache_start + omp_block_size) };
                partial_sorting_scan_right_to_left_32s_4k_block_gather(
                    t_ro,
                    sa,
                    cache,
                    0,
                    omp_block_size as FastSint,
                );
            }
        });
    }

    d = partial_sorting_scan_right_to_left_32s_4k_block_sort(
        t,
        k,
        buckets,
        d,
        &mut cache[..block_size_usize],
        block_start,
        block_size,
    );

    {
        let sa_ptr = SyncMutPtr::new(sa);
        let cache_ptr = SyncMutPtr::new(cache);
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_start = omp_thread_num * omp_block_stride;
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                block_size_usize - omp_block_start
            };
            if omp_block_size > 0 {
                // SAFETY: each thread compacts and places only within its own cache
                // sub-range; sa writes go to symbol-indexed positions which are disjoint
                // across threads by construction in block_sort.
                let end = omp_block_start + omp_block_size;
                unsafe {
                    let cache = cache_ptr.slice_mut(omp_block_start..end);
                    compact_and_place_cached_suffixes(sa_ptr, cache);
                }
            }
        });
    }

    d
}

/// Internal helper: partial sorting scan right to left 32s 1k block (OpenMP variant).
fn partial_sorting_scan_right_to_left_32s_1k_block_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    buckets: &mut [SaSint],
    cache: &mut [ThreadCache],
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
) {
    if block_size <= 0 {
        return;
    }
    if threads == 1 || block_size < 16_384 {
        partial_sorting_scan_right_to_left_32s_1k(t, sa, buckets, block_start, block_size);
        return;
    }

    let threads_usize = usize::try_from(threads)
        .expect("threads must be non-negative")
        .max(1);
    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let block_start_usize = usize::try_from(block_start).expect("block_start must be non-negative");
    let omp_num_threads = threads_usize.min(block_size_usize.max(1));
    let omp_block_stride = (block_size_usize / omp_num_threads) & !15usize;

    {
        let sa_ptr = SyncMutPtr::new(sa);
        let t_ro: &[SaSint] = t;
        let cache_ptr = SyncMutPtr::new(cache);
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                block_size_usize - omp_thread_num * omp_block_stride
            };
            let omp_block_start = block_start_usize + omp_thread_num * omp_block_stride;
            if omp_block_size > 0 {
                // SAFETY: per-thread disjoint cache slice and disjoint sa block.
                let sa_start = omp_block_start;
                let cache_start = omp_thread_num * omp_block_stride;
                let sa = unsafe { sa_ptr.slice_mut(sa_start..sa_start + omp_block_size) };
                let cache =
                    unsafe { cache_ptr.slice_mut(cache_start..cache_start + omp_block_size) };
                partial_sorting_scan_right_to_left_32s_1k_block_gather(
                    t_ro,
                    sa,
                    cache,
                    0,
                    omp_block_size as FastSint,
                );
            }
        });
    }

    let cache = &mut cache[..block_size_usize];
    partial_sorting_scan_right_to_left_32s_1k_block_sort(
        t,
        buckets,
        cache,
        block_start,
        block_size,
    );
    {
        let sa_ptr = SyncMutPtr::new(sa);
        let cache_ptr = SyncMutPtr::new(cache);
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_start = omp_thread_num * omp_block_stride;
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                block_size_usize - omp_block_start
            };
            if omp_block_size > 0 {
                // SAFETY: per-thread disjoint cache range; sa writes go to distinct
                // symbol-indexed positions established by block_sort.
                let end = omp_block_start + omp_block_size;
                unsafe {
                    let cache = cache_ptr.slice_mut(omp_block_start..end);
                    compact_and_place_cached_suffixes(sa_ptr, cache);
                }
            }
        });
    }
}

/// Internal helper: partial sorting scan left to right 32s 6k block gather.
fn partial_sorting_scan_left_to_right_32s_6k_block_gather(
    t: &[SaSint],
    sa: &mut [SaSint],
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }

    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    partial_sorting_gather_32s_6k::<false>(t, &sa[start..][..size], &mut cache[..size]);
}

/// Internal helper: partial sorting scan left to right 32s 4k block gather.
fn partial_sorting_scan_left_to_right_32s_4k_block_gather(
    t: &[SaSint],
    sa: &mut [SaSint],
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }

    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    for offset in 0..size {
        let i = start + offset;
        if offset + 64 < size {
            let lookahead = sa[i + 64];
            prefetch_gather(
                t,
                cache,
                offset + 64,
                lookahead.max(0) & !SUFFIX_GROUP_MARKER,
            );
        }
        let mut symbol = SAINT_MIN;
        let mut p = sa[i];
        if p > 0 {
            cache[offset].index = p;
            p &= !SUFFIX_GROUP_MARKER;
            let p_usize = usize::try_from(p).expect("suffix index must be non-negative");
            symbol = buckets_index2(
                usize::try_from(t[p_usize - 1]).expect("bucket symbol must be non-negative"),
                usize::from(t[p_usize - 2] < t[p_usize - 1]),
            ) as SaSint;
            p = 0;
        }
        cache[offset].symbol = symbol;
        sa[i] = p & SAINT_MAX;
    }
}

/// Internal helper: partial sorting scan left to right 32s 1k block gather.
fn partial_sorting_scan_left_to_right_32s_1k_block_gather(
    t: &[SaSint],
    sa: &mut [SaSint],
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }
    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    for offset in 0..size {
        let i = start + offset;
        if offset + 64 < size {
            let lookahead = sa[i + 64];
            prefetch_gather(t, cache, offset + 64, lookahead.max(0));
        }
        let mut symbol = SAINT_MIN;
        let mut p = sa[i];
        if p > 0 {
            cache[offset].index = (p - 1)
                | ((usize::from(t[p as usize - 2] < t[p as usize - 1]) as SaSint)
                    << (SAINT_BIT - 1));
            symbol = t[p as usize - 1];
            p = 0;
        }
        cache[offset].symbol = symbol;
        sa[i] = p & SAINT_MAX;
    }
}

/// Internal helper: partial sorting scan left to right 32s 4k block sort.
fn partial_sorting_scan_left_to_right_32s_4k_block_sort(
    t: &[SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    mut d: SaSint,
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> SaSint {
    if omp_block_size <= 0 {
        return d;
    }

    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let (distinct_names, tail) = buckets.split_at_mut(2 * k_usize);
    let induction_bucket = &mut tail[..k_usize];

    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let block_end = start + size;

    for offset in 0..size {
        let v = cache[offset].symbol;
        if v >= 0 {
            let p = cache[offset].index;
            d += p >> (SUFFIX_GROUP_BIT - 1);

            let bucket_index = usize::try_from(v >> 1).expect("bucket index must be non-negative");
            let v_usize = usize::try_from(v).expect("cache symbol must be non-negative");
            let target = induction_bucket[bucket_index];
            induction_bucket[bucket_index] += 1;

            cache[offset].symbol = target;
            cache[offset].index = (p - 1)
                | ((v & 1) << (SAINT_BIT - 1))
                | (((distinct_names[v_usize] != d) as SaSint) << (SUFFIX_GROUP_BIT - 1));
            distinct_names[v_usize] = d;

            if target >= omp_block_start as SaSint && target < block_end as SaSint {
                let ni = usize::try_from(target - omp_block_start as SaSint)
                    .expect("cache slot must be non-negative");
                let mut np = cache[offset].index;
                if np > 0 {
                    cache[ni].index = np;
                    np &= !SUFFIX_GROUP_MARKER;
                    let np_usize = usize::try_from(np).expect("suffix index must be non-negative");
                    cache[ni].symbol = buckets_index2(
                        usize::try_from(t[np_usize - 1])
                            .expect("bucket symbol must be non-negative"),
                        usize::from(t[np_usize - 2] < t[np_usize - 1]),
                    ) as SaSint;
                    np = 0;
                }
                cache[offset].index = np & SAINT_MAX;
            }
        }
    }

    d
}

/// Internal helper: partial sorting scan left to right 32s 1k block sort.
fn partial_sorting_scan_left_to_right_32s_1k_block_sort(
    t: &[SaSint],
    induction_bucket: &mut [SaSint],
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }
    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let block_end = start + size;

    for offset in 0..size {
        let v = cache[offset].symbol;
        if v >= 0 {
            let v_usize = v as usize;
            let target = induction_bucket[v_usize];
            cache[offset].symbol = target;
            induction_bucket[v_usize] += 1;
            if target >= omp_block_start as SaSint && target < block_end as SaSint {
                let ni = usize::try_from(target - omp_block_start as SaSint)
                    .expect("cache slot must be non-negative");
                let mut np = cache[offset].index;
                if np > 0 {
                    cache[ni].index = (np - 1)
                        | ((usize::from(t[np as usize - 2] < t[np as usize - 1]) as SaSint)
                            << (SAINT_BIT - 1));
                    cache[ni].symbol = t[np as usize - 1];
                    np = 0;
                }
                cache[offset].index = np & SAINT_MAX;
            }
        }
    }
}

/// Internal helper: partial sorting scan left to right 32s 6k block (OpenMP variant).
fn partial_sorting_scan_left_to_right_32s_6k_block_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    buckets: &mut [SaSint],
    d: SaSint,
    cache: &mut [ThreadCache],
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
) -> SaSint {
    if block_size <= 0 {
        return d;
    }
    if threads == 1 || block_size < 16_384 {
        return partial_sorting_scan_left_to_right_32s_6k(
            t,
            sa,
            buckets,
            d,
            block_start,
            block_size,
        );
    }

    let threads_usize = usize::try_from(threads)
        .expect("threads must be non-negative")
        .max(1);
    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let block_start_usize = usize::try_from(block_start).expect("block_start must be non-negative");
    let omp_num_threads = threads_usize.min(block_size_usize.max(1));
    let omp_block_stride = (block_size_usize / omp_num_threads) & !15usize;

    {
        let sa_ptr = SyncMutPtr::new(sa);
        let t_ro: &[SaSint] = t;
        let cache_ptr = SyncMutPtr::new(cache);
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                block_size_usize - omp_thread_num * omp_block_stride
            };
            let omp_block_start = block_start_usize + omp_thread_num * omp_block_stride;
            if omp_block_size > 0 {
                // SAFETY: disjoint cache slice and disjoint sa block per thread.
                let cache_start = omp_thread_num * omp_block_stride;
                // SAFETY: each gather worker has separate SA and cache ranges.
                let sa =
                    unsafe { sa_ptr.slice_mut(omp_block_start..omp_block_start + omp_block_size) };
                let cache =
                    unsafe { cache_ptr.slice_mut(cache_start..cache_start + omp_block_size) };
                partial_sorting_scan_left_to_right_32s_6k_block_gather(
                    t_ro,
                    sa,
                    cache,
                    0,
                    omp_block_size as FastSint,
                );
            }
        });
    }

    let d = partial_sorting_scan_32s_6k_block_sort::<false>(
        t,
        buckets,
        d,
        &mut cache[..block_size_usize],
        block_start,
        block_size,
    );

    {
        let sa_ptr = SyncMutPtr::new(sa);
        let cache_ro: &[ThreadCache] = cache;
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                block_size_usize - omp_thread_num * omp_block_stride
            };
            if omp_block_size > 0 {
                // SAFETY: per-thread sa writes go to distinct symbol-indexed positions.
                unsafe {
                    place_cached_suffixes(
                        sa_ptr,
                        &cache_ro[omp_thread_num * omp_block_stride..],
                        0,
                        omp_block_size as FastSint,
                    );
                }
            }
        });
    }
    d
}

/// Internal helper: partial sorting scan left to right 32s 4k block (OpenMP variant).
fn partial_sorting_scan_left_to_right_32s_4k_block_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    d: SaSint,
    cache: &mut [ThreadCache],
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
) -> SaSint {
    if block_size <= 0 {
        return d;
    }
    if threads == 1 || block_size < 16_384 {
        return partial_sorting_scan_left_to_right_32s_4k(
            t,
            sa,
            k,
            buckets,
            d,
            block_start,
            block_size,
        );
    }

    let threads_usize = usize::try_from(threads)
        .expect("threads must be non-negative")
        .max(1);
    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let block_start_usize = usize::try_from(block_start).expect("block_start must be non-negative");
    let omp_num_threads = threads_usize.min(block_size_usize.max(1));
    let omp_block_stride = (block_size_usize / omp_num_threads) & !15usize;

    {
        let sa_ptr = SyncMutPtr::new(sa);
        let t_ro: &[SaSint] = t;
        let cache_ptr = SyncMutPtr::new(cache);
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                block_size_usize - omp_thread_num * omp_block_stride
            };
            let omp_block_start = block_start_usize + omp_thread_num * omp_block_stride;
            if omp_block_size > 0 {
                // SAFETY: disjoint cache slice and disjoint sa block per thread.
                let sa_start = omp_block_start;
                let cache_start = omp_thread_num * omp_block_stride;
                let sa = unsafe { sa_ptr.slice_mut(sa_start..sa_start + omp_block_size) };
                let cache =
                    unsafe { cache_ptr.slice_mut(cache_start..cache_start + omp_block_size) };
                partial_sorting_scan_left_to_right_32s_4k_block_gather(
                    t_ro,
                    sa,
                    cache,
                    0,
                    omp_block_size as FastSint,
                );
            }
        });
    }

    let cache = &mut cache[..block_size_usize];
    let d = partial_sorting_scan_left_to_right_32s_4k_block_sort(
        t,
        k,
        buckets,
        d,
        cache,
        block_start,
        block_size,
    );

    {
        let sa_ptr = SyncMutPtr::new(sa);
        let cache_ptr = SyncMutPtr::new(cache);
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_start = omp_thread_num * omp_block_stride;
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                block_size_usize - omp_block_start
            };
            if omp_block_size > 0 {
                // SAFETY: disjoint cache range and sa writes to symbol-indexed positions.
                let end = omp_block_start + omp_block_size;
                unsafe {
                    let cache = cache_ptr.slice_mut(omp_block_start..end);
                    compact_and_place_cached_suffixes(sa_ptr, cache);
                }
            }
        });
    }

    d
}

/// Internal helper: partial sorting scan left to right 32s 1k block (OpenMP variant).
fn partial_sorting_scan_left_to_right_32s_1k_block_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    buckets: &mut [SaSint],
    cache: &mut [ThreadCache],
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
) {
    if block_size <= 0 {
        return;
    }
    if threads == 1 || block_size < 16_384 {
        partial_sorting_scan_left_to_right_32s_1k(t, sa, buckets, block_start, block_size);
        return;
    }

    let threads_usize = usize::try_from(threads)
        .expect("threads must be non-negative")
        .max(1);
    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let block_start_usize = usize::try_from(block_start).expect("block_start must be non-negative");
    let omp_num_threads = threads_usize.min(block_size_usize.max(1));
    let omp_block_stride = (block_size_usize / omp_num_threads) & !15usize;

    {
        let sa_ptr = SyncMutPtr::new(sa);
        let t_ro: &[SaSint] = t;
        let cache_ptr = SyncMutPtr::new(cache);
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                block_size_usize - omp_thread_num * omp_block_stride
            };
            let omp_block_start = block_start_usize + omp_thread_num * omp_block_stride;
            if omp_block_size > 0 {
                // SAFETY: disjoint cache slice and disjoint sa block per thread.
                let sa_start = omp_block_start;
                let cache_start = omp_thread_num * omp_block_stride;
                let sa = unsafe { sa_ptr.slice_mut(sa_start..sa_start + omp_block_size) };
                let cache =
                    unsafe { cache_ptr.slice_mut(cache_start..cache_start + omp_block_size) };
                partial_sorting_scan_left_to_right_32s_1k_block_gather(
                    t_ro,
                    sa,
                    cache,
                    0,
                    omp_block_size as FastSint,
                );
            }
        });
    }

    let cache = &mut cache[..block_size_usize];
    partial_sorting_scan_left_to_right_32s_1k_block_sort(
        t,
        buckets,
        cache,
        block_start,
        block_size,
    );
    {
        let sa_ptr = SyncMutPtr::new(sa);
        let cache_ptr = SyncMutPtr::new(cache);
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_start = omp_thread_num * omp_block_stride;
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                block_size_usize - omp_block_start
            };
            if omp_block_size > 0 {
                // SAFETY: disjoint cache range and sa writes to symbol-indexed positions.
                let end = omp_block_start + omp_block_size;
                unsafe {
                    let cache = cache_ptr.slice_mut(omp_block_start..end);
                    compact_and_place_cached_suffixes(sa_ptr, cache);
                }
            }
        });
    }
}

/// Internal helper: partial sorting scan right to left 32s 6k (OpenMP variant).
fn partial_sorting_scan_right_to_left_32s_6k_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    buckets: &mut [SaSint],
    first_lms_suffix: SaSint,
    left_suffixes_count: SaSint,
    mut d: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    let scan_start = left_suffixes_count as FastSint + 1;
    let scan_end = n as FastSint - first_lms_suffix as FastSint;
    if threads == 1 || (scan_end - scan_start) < 65_536 {
        return partial_sorting_scan_right_to_left_32s_6k(
            t,
            sa,
            buckets,
            d,
            scan_start,
            scan_end - scan_start,
        );
    }
    if thread_state.is_empty() {
        return partial_sorting_scan_right_to_left_32s_6k(
            t,
            sa,
            buckets,
            d,
            scan_start,
            scan_end - scan_start,
        );
    }

    let threads_usize = usize::try_from(threads)
        .expect("threads must be non-negative")
        .max(1);
    let mut cache = vec![ThreadCache::default(); threads_usize * PARTIAL_BLOCK_32S];
    let mut block_start = scan_end - 1;
    let block_span = FastSint::try_from(threads_usize * PARTIAL_BLOCK_32S)
        .expect("block span must fit FastSint");
    while block_start >= scan_start {
        let mut block_end = block_start - block_span;
        if block_end < scan_start {
            block_end = scan_start - 1;
        }

        d = partial_sorting_scan_right_to_left_32s_6k_block_omp(
            t,
            sa,
            buckets,
            d,
            &mut cache,
            block_end + 1,
            block_start - block_end,
            threads,
        );

        if block_end < scan_start {
            break;
        }
        block_start = block_end;
    }

    d
}

/// Internal helper: partial sorting scan right to left 32s 4k (OpenMP variant).
fn partial_sorting_scan_right_to_left_32s_4k_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    mut d: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    if threads == 1 || n < 65_536 {
        return partial_sorting_scan_right_to_left_32s_4k(t, sa, k, buckets, d, 0, n as FastSint);
    }
    if thread_state.is_empty() {
        return partial_sorting_scan_right_to_left_32s_4k(t, sa, k, buckets, d, 0, n as FastSint);
    }
    let threads_usize = usize::try_from(threads)
        .expect("threads must be non-negative")
        .max(1);
    let mut cache = vec![ThreadCache::default(); threads_usize * LIBSAIS_PER_THREAD_CACHE_SIZE];
    let mut block_start = FastSint::try_from(n).expect("n must fit FastSint") - 1;
    let block_span = FastSint::try_from(threads_usize * LIBSAIS_PER_THREAD_CACHE_SIZE)
        .expect("block span must fit FastSint");
    while block_start >= 0 {
        let mut block_end = block_start - block_span;
        if block_end < 0 {
            block_end = -1;
        }

        d = partial_sorting_scan_right_to_left_32s_4k_block_omp(
            t,
            sa,
            k,
            buckets,
            d,
            &mut cache,
            block_end + 1,
            block_start - block_end,
            threads,
        );

        if block_end < 0 {
            break;
        }
        block_start = block_end;
    }

    d
}

/// Internal helper: partial sorting scan right to left 32s 1k (OpenMP variant).
fn partial_sorting_scan_right_to_left_32s_1k_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    buckets: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    if threads == 1 || n < 65_536 {
        partial_sorting_scan_right_to_left_32s_1k(t, sa, buckets, 0, n as FastSint);
        return;
    }
    if thread_state.is_empty() {
        partial_sorting_scan_right_to_left_32s_1k(t, sa, buckets, 0, n as FastSint);
        return;
    }

    let threads_usize = usize::try_from(threads)
        .expect("threads must be non-negative")
        .max(1);
    let mut cache = vec![ThreadCache::default(); threads_usize * LIBSAIS_PER_THREAD_CACHE_SIZE];
    let mut block_start = FastSint::try_from(n).expect("n must fit FastSint") - 1;
    let block_span = FastSint::try_from(threads_usize * LIBSAIS_PER_THREAD_CACHE_SIZE)
        .expect("block span must fit FastSint");
    while block_start >= 0 {
        let mut block_end = block_start - block_span;
        if block_end < 0 {
            block_end = -1;
        }

        partial_sorting_scan_right_to_left_32s_1k_block_omp(
            t,
            sa,
            buckets,
            &mut cache,
            block_end + 1,
            block_start - block_end,
            threads,
        );

        if block_end < 0 {
            break;
        }
        block_start = block_end;
    }
}

/// Internal helper: partial sorting gather lms suffixes 32s 4k.
fn partial_sorting_gather_lms_suffixes_32s_4k(
    sa: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> FastSint {
    if omp_block_size <= 0 {
        return omp_block_start;
    }

    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let mut l = start;

    for i in start..start + size {
        let s = sa[i] as SaUint;
        sa[l] = ((s.wrapping_sub(SUFFIX_GROUP_MARKER as SaUint)) & !(SUFFIX_GROUP_MARKER as SaUint))
            as SaSint;
        l += usize::from((s as SaSint) < 0);
    }

    l as FastSint
}

/// Internal helper: partial sorting gather lms suffixes 32s 1k.
fn partial_sorting_gather_lms_suffixes_32s_1k(
    sa: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> FastSint {
    if omp_block_size <= 0 {
        return omp_block_start;
    }

    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let mut l = start;

    for i in start..start + size {
        let s = sa[i];
        sa[l] = s & SAINT_MAX;
        l += usize::from(s < 0);
    }

    l as FastSint
}

/// Internal helper: partial sorting gather lms suffixes 32s 4k (OpenMP variant).
fn partial_sorting_gather_lms_suffixes_32s_4k_omp(
    sa: &mut [SaSint],
    n: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let omp_num_threads = if threads > 1 && n >= 65_536 {
        usize::try_from(threads)
            .expect("threads must be non-negative")
            .min(thread_state.len())
            .max(1)
    } else {
        1
    };

    if omp_num_threads == 1 {
        let _ = partial_sorting_gather_lms_suffixes_32s_4k(sa, 0, n as FastSint);
        return;
    }

    let omp_block_stride = (n_usize / omp_num_threads) & !15usize;
    for (thread_num, state) in thread_state.iter_mut().take(omp_num_threads).enumerate() {
        let block_start = thread_num * omp_block_stride;
        let block_size = if thread_num + 1 < omp_num_threads {
            omp_block_stride
        } else {
            n_usize - block_start
        };
        state.position = block_start as FastSint;
        state.count = partial_sorting_gather_lms_suffixes_32s_4k(
            sa,
            block_start as FastSint,
            block_size as FastSint,
        ) - block_start as FastSint;
    }

    let mut position = 0usize;
    for (thread_num, state) in thread_state.iter().take(omp_num_threads).enumerate() {
        let count = usize::try_from(state.count).expect("count must be non-negative");
        let src = usize::try_from(state.position).expect("position must be non-negative");
        if thread_num > 0 && count > 0 {
            sa.copy_within(src..src + count, position);
        }
        position += count;
    }
}

/// Internal helper: partial sorting gather lms suffixes 32s 1k (OpenMP variant).
fn partial_sorting_gather_lms_suffixes_32s_1k_omp(
    sa: &mut [SaSint],
    n: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let omp_num_threads = if threads > 1 && n >= 65_536 {
        usize::try_from(threads)
            .expect("threads must be non-negative")
            .min(thread_state.len())
            .max(1)
    } else {
        1
    };

    if omp_num_threads == 1 {
        let _ = partial_sorting_gather_lms_suffixes_32s_1k(sa, 0, n as FastSint);
        return;
    }

    let omp_block_stride = (n_usize / omp_num_threads) & !15usize;
    for (thread_num, state) in thread_state.iter_mut().take(omp_num_threads).enumerate() {
        let block_start = thread_num * omp_block_stride;
        let block_size = if thread_num + 1 < omp_num_threads {
            omp_block_stride
        } else {
            n_usize - block_start
        };
        state.position = block_start as FastSint;
        state.count = partial_sorting_gather_lms_suffixes_32s_1k(
            sa,
            block_start as FastSint,
            block_size as FastSint,
        ) - block_start as FastSint;
    }

    let mut position = 0usize;
    for (thread_num, state) in thread_state.iter().take(omp_num_threads).enumerate() {
        let count = usize::try_from(state.count).expect("count must be non-negative");
        let src = usize::try_from(state.position).expect("position must be non-negative");
        if thread_num > 0 && count > 0 {
            sa.copy_within(src..src + count, position);
        }
        position += count;
    }
}

/// Internal helper: induce partial order 8u (OpenMP variant).
fn induce_partial_order_8u_omp(
    t: &[u8],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    flags: SaSint,
    buckets: &mut [SaSint],
    first_lms_suffix: SaSint,
    left_suffixes_count: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    buckets[2 * ALPHABET_SIZE..4 * ALPHABET_SIZE].fill(0);

    if (flags & LIBSAIS_FLAGS_GSA) != 0 {
        let left = 4 * ALPHABET_SIZE + buckets_index2(0, 1);
        let right = 4 * ALPHABET_SIZE + buckets_index2(1, 1);
        buckets[left] = buckets[right] - 1;
        flip_suffix_markers_omp(sa, buckets[left], threads);
    }

    let d = partial_sorting_scan_left_to_right_8u_omp(
        t,
        sa,
        n,
        k,
        buckets,
        left_suffixes_count,
        0,
        threads,
        thread_state,
    );
    partial_sorting_shift_markers_8u_omp(sa, n, buckets, threads);

    if (flags & LIBSAIS_FLAGS_GSA) != 0 {
        partial_gsa_scan_right_to_left_8u_omp(
            t,
            sa,
            n,
            k,
            buckets,
            first_lms_suffix,
            left_suffixes_count,
            d,
            threads,
            thread_state,
        );

        if t[usize::try_from(first_lms_suffix).expect("first_lms_suffix must be non-negative")] == 0
        {
            let count = usize::try_from(buckets[buckets_index2(1, 1)] - 1)
                .expect("count must be non-negative");
            sa.copy_within(0..count, 1);
            sa[0] = first_lms_suffix | SAINT_MIN;
        }

        buckets[buckets_index2(0, 1)] = 0;
    } else {
        partial_sorting_scan_right_to_left_8u_omp(
            t,
            sa,
            n,
            k,
            buckets,
            first_lms_suffix,
            left_suffixes_count,
            d,
            threads,
            thread_state,
        );
    }
}

/// Internal helper: induce partial order 32s 6k (OpenMP variant).
fn induce_partial_order_32s_6k_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    first_lms_suffix: SaSint,
    left_suffixes_count: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    let d = partial_sorting_scan_left_to_right_32s_6k_omp(
        t,
        sa,
        n,
        buckets,
        left_suffixes_count,
        0,
        threads,
        thread_state,
    );
    partial_sorting_shift_markers_32s_6k_omp(sa, k, buckets, threads);
    partial_sorting_shift_buckets_32s_6k(k, buckets);
    let _ = partial_sorting_scan_right_to_left_32s_6k_omp(
        t,
        sa,
        n,
        buckets,
        first_lms_suffix,
        left_suffixes_count,
        d,
        threads,
        thread_state,
    );
}

/// Internal helper: induce partial order 32s 4k (OpenMP variant).
fn induce_partial_order_32s_4k_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    let zero_len = 2 * usize::try_from(k).expect("k must be non-negative");
    buckets[..zero_len].fill(0);

    let d = partial_sorting_scan_left_to_right_32s_4k_omp(
        t,
        sa,
        n,
        k,
        buckets,
        0,
        threads,
        thread_state,
    );
    partial_sorting_shift_markers_32s_4k(sa, n);
    let _ = partial_sorting_scan_right_to_left_32s_4k_omp(
        t,
        sa,
        n,
        k,
        buckets,
        d,
        threads,
        thread_state,
    );
    partial_sorting_gather_lms_suffixes_32s_4k_omp(sa, n, threads, thread_state);
}

/// Internal helper: induce partial order 32s 2k (OpenMP variant).
fn induce_partial_order_32s_2k_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let (left, right) = buckets.split_at_mut(k_usize);
    partial_sorting_scan_left_to_right_32s_1k_omp(t, sa, n, right, threads, thread_state);
    partial_sorting_scan_right_to_left_32s_1k_omp(t, sa, n, left, threads, thread_state);
    partial_sorting_gather_lms_suffixes_32s_1k_omp(sa, n, threads, thread_state);
}

/// Internal helper: induce partial order 32s 1k (OpenMP variant).
fn induce_partial_order_32s_1k_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    count_suffixes_32s(t, n, k, buckets);
    initialize_buckets_start_32s_1k(k, buckets);
    partial_sorting_scan_left_to_right_32s_1k_omp(t, sa, n, buckets, threads, thread_state);

    count_suffixes_32s(t, n, k, buckets);
    initialize_buckets_end_32s_1k(k, buckets);
    partial_sorting_scan_right_to_left_32s_1k_omp(t, sa, n, buckets, threads, thread_state);

    partial_sorting_gather_lms_suffixes_32s_1k_omp(sa, n, threads, thread_state);
}

/// Internal helper: renumber lms suffixes 8u.
// SAFETY requirement: the caller owns the worker's output slots, and
// any inputs outside those slots have no concurrent writer.
unsafe fn renumber_lms_suffixes_8u(
    sa: &SyncMutPtr<'_, SaSint>,
    m: SaSint,
    mut name: SaSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> SaSint {
    if omp_block_size <= 0 {
        return name;
    }

    let m_usize = usize::try_from(m).expect("m must be non-negative");
    // The look-ahead below reads `sa_head[i0 + prefetch_distance + lookahead]`
    // with `lookahead` in `0..4`, so the unrolled loop must stop
    // `prefetch_distance + 3` short of the end of the block. Deriving that guard
    // from `prefetch_distance` keeps the two in step: while the distance was
    // spelled out as a literal in the bound, raising it panicked with an
    // out-of-bounds index instead of just prefetching further ahead.
    let prefetch_distance = 64usize;
    let prefetch_guard = prefetch_distance as FastSint + 3;
    let mut i = omp_block_start;
    let mut j = omp_block_start + omp_block_size - prefetch_guard;

    let sa_head_ptr = sa.as_ptr();
    let sam_ptr = sa.as_ptr().wrapping_add(m_usize);
    while i < j {
        let i0 = i as usize;
        libsais_prefetchr(sa_head_ptr.wrapping_add(i0 + 2 * prefetch_distance));
        for lookahead in 0..4 {
            let slot = (unsafe { sa.read(i0 + prefetch_distance + lookahead) } & SAINT_MAX) >> 1;
            libsais_prefetchw(sam_ptr.wrapping_add(slot as usize));
        }
        let p0 = unsafe { sa.read(i0) };
        let d0 = ((p0 & SAINT_MAX) >> 1) as usize;
        unsafe { sa.write(m_usize + d0, name | SAINT_MIN) };
        name += SaSint::from(p0 < 0);

        let p1 = unsafe { sa.read(i0 + 1) };
        let d1 = ((p1 & SAINT_MAX) >> 1) as usize;
        unsafe { sa.write(m_usize + d1, name | SAINT_MIN) };
        name += SaSint::from(p1 < 0);

        let p2 = unsafe { sa.read(i0 + 2) };
        let d2 = ((p2 & SAINT_MAX) >> 1) as usize;
        unsafe { sa.write(m_usize + d2, name | SAINT_MIN) };
        name += SaSint::from(p2 < 0);

        let p3 = unsafe { sa.read(i0 + 3) };
        let d3 = ((p3 & SAINT_MAX) >> 1) as usize;
        unsafe { sa.write(m_usize + d3, name | SAINT_MIN) };
        name += SaSint::from(p3 < 0);

        i += 4;
    }

    j += prefetch_guard;
    while i < j {
        let p = unsafe { sa.read(i as usize) };
        let d = ((p & SAINT_MAX) >> 1) as usize;
        unsafe { sa.write(m_usize + d, name | SAINT_MIN) };
        name += SaSint::from(p < 0);
        i += 1;
    }

    name
}

/// Internal helper: gather marked lms suffixes.
// SAFETY requirement: the caller owns the worker's output slots, and
// any inputs outside those slots have no concurrent writer.
unsafe fn gather_marked_lms_suffixes(
    sa: &SyncMutPtr<'_, SaSint>,
    m: SaSint,
    l: FastSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> FastSint {
    if omp_block_size <= 0 {
        return l;
    }

    let mut l = l - 1;
    let mut i = m as FastSint + omp_block_start + omp_block_size - 1;
    let mut j = m as FastSint + omp_block_start + 3;

    let prefetch_distance = 64isize;
    let sa_ptr_ro = sa.as_ptr();
    while i >= j {
        libsais_prefetchr(sa_ptr_ro.wrapping_offset(i - prefetch_distance));
        let i0 = i as usize;
        let s0 = unsafe { sa.read(i0) };
        unsafe { sa.write(l as usize, s0 & SAINT_MAX) };
        l -= FastSint::from(s0 < 0);

        let s1 = unsafe { sa.read(i0 - 1) };
        unsafe { sa.write(l as usize, s1 & SAINT_MAX) };
        l -= FastSint::from(s1 < 0);

        let s2 = unsafe { sa.read(i0 - 2) };
        unsafe { sa.write(l as usize, s2 & SAINT_MAX) };
        l -= FastSint::from(s2 < 0);

        let s3 = unsafe { sa.read(i0 - 3) };
        unsafe { sa.write(l as usize, s3 & SAINT_MAX) };
        l -= FastSint::from(s3 < 0);

        i -= 4;
    }

    j -= 3;
    while i >= j {
        let s = unsafe { sa.read(i as usize) };
        unsafe { sa.write(l as usize, s & SAINT_MAX) };
        l -= FastSint::from(s < 0);
        i -= 1;
    }

    l + 1
}

/// Internal helper: renumber lms suffixes 8u (OpenMP variant).
fn renumber_lms_suffixes_8u_omp(
    sa: &mut [SaSint],
    m: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    let omp_num_threads = if threads > 1 && m >= 65_536 {
        usize::try_from(threads)
            .expect("threads must be non-negative")
            .min(thread_state.len())
            .max(1)
    } else {
        1
    };
    let omp_block_stride = (m as FastSint / omp_num_threads as FastSint) & !15;

    let name = if omp_num_threads == 1 {
        unsafe { renumber_lms_suffixes_8u(&SyncMutPtr::new(sa), m, 0, 0, m as FastSint) }
    } else {
        {
            let sa_ro: &[SaSint] = sa;
            run_rayon_with_threads(omp_num_threads, || {
                thread_state[..omp_num_threads]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(omp_thread_num, state)| {
                        let omp_block_start = omp_thread_num as FastSint * omp_block_stride;
                        let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                            omp_block_stride
                        } else {
                            m as FastSint - omp_block_start
                        };
                        state.count =
                            count_negative_marked_suffixes(sa_ro, omp_block_start, omp_block_size)
                                as FastSint;
                    });
            });
        }

        let counts: Vec<FastSint> = thread_state[..omp_num_threads]
            .iter()
            .map(|s| s.count)
            .collect();
        let name = counts.iter().sum::<FastSint>() as SaSint;

        {
            let sa_ptr = SyncMutPtr::new(sa);
            let counts_ref: &[FastSint] = &counts;
            for_each_thread(omp_num_threads, |omp_thread_num| {
                let omp_block_start = omp_thread_num as FastSint * omp_block_stride;
                let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                    omp_block_stride
                } else {
                    m as FastSint - omp_block_start
                };

                let mut count: FastSint = 0;
                for t in 0..omp_thread_num {
                    count += counts_ref[t];
                }

                // SAFETY: each thread writes only to sa[omp_block_start..+omp_block_size].
                let sa = &sa_ptr;
                let _ = unsafe {
                    renumber_lms_suffixes_8u(
                        sa,
                        m,
                        count as SaSint,
                        omp_block_start,
                        omp_block_size,
                    )
                };
            });
        }
        name
    };

    name
}

/// Compact the marks directly into their final ranges when they are
/// disjoint from the source. Negative entries are unique ranks, positive
/// entries are one-based names, and zeros are empty slots. In the byte
/// sorter all names are marked negative and the second range is empty.
fn pack_lms_names(marks: &[SaSint], output: &mut [SaSint], unique: usize, workers: usize) {
    let stride = marks.len().div_ceil(workers);
    let counts: Vec<_> = marks
        .par_chunks(stride)
        .map(|block| {
            let negative = block.iter().filter(|&&value| value < 0).count();
            let positive = if unique == output.len() {
                0
            } else {
                block.iter().filter(|&&value| value > 0).count()
            };
            (negative, positive)
        })
        .collect();
    let mut jobs = Vec::with_capacity(counts.len());
    let (mut left, mut right) = output.split_at_mut(unique);
    for (src, (negative, positive)) in marks.chunks(stride).zip(counts) {
        let (a, l) = left.split_at_mut(negative);
        let (b, r) = right.split_at_mut(positive);
        left = l;
        right = r;
        jobs.push((src, a, b));
    }
    assert!(left.is_empty() && right.is_empty());
    jobs.into_par_iter().for_each(|(src, a, b)| {
        let (mut i, mut j) = (0, 0);
        // Overwrite a tentative value until its sign matches the stream.
        // Each stream may finish early, including empty worker ranges.
        for &value in src {
            if let Some(slot) = a.get_mut(i) {
                *slot = value & SAINT_MAX;
                i += usize::from(value < 0);
            }
            if let Some(slot) = b.get_mut(j) {
                *slot = value.wrapping_sub(1);
                j += usize::from(value > 0);
            }
        }
    });
}

/// Internal helper: gather marked lms suffixes (OpenMP variant).
fn gather_marked_lms_suffixes_omp(
    sa: &mut [SaSint],
    n: SaSint,
    m: SaSint,
    fs: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    let n_fast = n as FastSint;
    let m_fast = m as FastSint;
    let omp_num_threads = if threads > 1 && n >= 131_072 {
        usize::try_from(threads)
            .expect("threads must be non-negative")
            .min(thread_state.len())
            .max(1)
    } else {
        1
    };
    // With enough workspace we can compact straight to the final tail.
    // Counting sign bits first avoids a serial copy of all worker results.
    let half = n as usize / 2;
    let end = n as usize + fs as usize;
    let m_usize = m as usize;
    if omp_num_threads > 1 && m_usize > 0 && end - m_usize >= m_usize + half {
        let (prefix, output) = sa[..end].split_at_mut(end - m_usize);
        let marks = &prefix[m_usize..m_usize + half];
        pack_lms_names(marks, output, m_usize, omp_num_threads);
        return;
    }
    let omp_block_stride = ((n_fast >> 1) / omp_num_threads as FastSint) & !15;

    if omp_num_threads == 1 {
        let _ = unsafe {
            gather_marked_lms_suffixes(
                &SyncMutPtr::new(sa),
                m,
                n_fast + fs as FastSint,
                0,
                n_fast >> 1,
            )
        };
    } else {
        {
            let sa_ptr = SyncMutPtr::new(sa);
            run_rayon_with_threads(omp_num_threads, || {
                thread_state[..omp_num_threads]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(omp_thread_num, state)| {
                        let omp_block_start = omp_thread_num as FastSint * omp_block_stride;
                        let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                            omp_block_stride
                        } else {
                            (n_fast >> 1) - omp_block_start
                        };

                        // SAFETY: per-thread disjoint sa block.
                        let sa = &sa_ptr;
                        if omp_thread_num < omp_num_threads - 1 {
                            state.position = unsafe {
                                gather_marked_lms_suffixes(
                                    sa,
                                    m,
                                    m_fast + omp_block_start + omp_block_size,
                                    omp_block_start,
                                    omp_block_size,
                                )
                            };
                            state.count =
                                m_fast + omp_block_start + omp_block_size - state.position;
                        } else {
                            state.position = unsafe {
                                gather_marked_lms_suffixes(
                                    sa,
                                    m,
                                    n_fast + fs as FastSint,
                                    omp_block_start,
                                    omp_block_size,
                                )
                            };
                            state.count = n_fast + fs as FastSint - state.position;
                        }
                    });
            });
        }

        let mut position = n_fast + fs as FastSint;
        for t in (0..omp_num_threads).rev() {
            position -= thread_state[t].count;
            if t + 1 != omp_num_threads && thread_state[t].count > 0 {
                let src = usize::try_from(thread_state[t].position)
                    .expect("position must be non-negative");
                let len =
                    usize::try_from(thread_state[t].count).expect("count must be non-negative");
                let dst = usize::try_from(position).expect("position must be non-negative");
                sa.copy_within(src..src + len, dst);
            }
        }
    }
}

#[inline]
fn lms_slot(p: SaSint) -> usize {
    ((p & SAINT_MAX) >> 1) as usize
}

/// Compare beyond a shared first name. Charge for long gaps as well as
/// names so a repetitive input cannot cause unbounded rescanning.
fn sort_lms_group(
    group: &mut [SaSint],
    slots: &[SaSint],
    work: &mut [SaSint],
    budget: &mut usize,
) -> Option<()> {
    let mut next = |pos: &mut usize| -> Option<SaSint> {
        *budget = budget.checked_sub(1)?;
        *pos += 1;
        while *pos < slots.len() && slots[*pos] == 0 {
            *pos += 1;
            if *pos & 15 == 0 {
                *budget = budget.checked_sub(1)?;
            }
        }
        Some(slots.get(*pos).map_or(-1, |x| x & SAINT_MAX))
    };
    if group.len() == 2 {
        let mut a = lms_slot(group[0]);
        let mut b = lms_slot(group[1]);
        loop {
            let (x, y) = (next(&mut a)?, next(&mut b)?);
            if x != y {
                if x > y {
                    group.swap(0, 1);
                }
                return Some(());
            }
        }
    }

    // Sort larger groups by one more name at a time. Pending ranges
    // are disjoint and each has at least two members, so the stack
    // needs at most one word per suffix.
    let (keys, stack) = work
        .get_mut(..4 * group.len())?
        .split_at_mut(3 * group.len());
    let keys = keys.as_chunks_mut::<3>().0;
    for (entry, &p) in keys.iter_mut().zip(group.iter()) {
        *entry = [p, lms_slot(p) as SaSint, 0];
    }
    stack[0] = 0;
    stack[1] = group.len() as SaSint;
    let mut top = 2;
    while top > 0 {
        top -= 2;
        let lo = stack[top] as usize;
        let hi = stack[top + 1] as usize;
        for entry in &mut keys[lo..hi] {
            let mut cursor = entry[1] as usize;
            entry[2] = next(&mut cursor)?;
            entry[1] = cursor as SaSint;
        }
        keys[lo..hi].sort_unstable_by_key(|entry| entry[2]);
        let mut i = lo;
        while i < hi {
            let mut j = i + 1;
            while j < hi && keys[i][2] == keys[j][2] {
                j += 1;
            }
            if j - i > 1 {
                stack[top] = i as SaSint;
                stack[top + 1] = j as SaSint;
                top += 2;
            }
            i = j;
        }
    }
    for (p, key) in group.iter_mut().zip(keys) {
        *p = key[0];
    }
    Some(())
}

/// Resolve complete groups independently. Split only between different names
/// and keep records in suffix order for the deferred ranking pass.
fn resolve_lms_groups(
    suffixes: &mut [SaSint],
    slots: &[SaSint],
    scratch: &mut [SaSint],
    base: usize,
    threads: usize,
) -> Option<(usize, usize, bool)> {
    let count = suffixes.len();
    if threads > 1 && count >= 131_072 {
        let middle = count / 2;
        let key = slots[lms_slot(suffixes[middle])] & SAINT_MAX;
        let split =
            middle + suffixes[middle..].partition_point(|&p| slots[lms_slot(p)] & SAINT_MAX == key);
        if split < count {
            let half = scratch.len() / 2;
            let (left, right) = suffixes.split_at_mut(split);
            let (a, b) = scratch.split_at_mut(half);
            let (first, second) = rayon::join(
                || resolve_lms_groups(left, slots, a, base, threads / 2),
                || resolve_lms_groups(right, slots, b, base + split, threads - threads / 2),
            );
            let (l, lb, ld) = first?;
            let (r, rb, rd) = second?;
            scratch.copy_within(half..half + r, l);
            return Some((l + r, lb + rb, ld || rd));
        }
    }
    let mut used = 0;
    let mut budget = 4 * count;
    let mut deferred = false;
    let mut start = 0;
    while start < count {
        if let Some(&p) = suffixes.get(start + 48) {
            libsais_prefetchr(slots.as_ptr().wrapping_add(lms_slot(p)));
        }
        let key = slots[lms_slot(suffixes[start])] & SAINT_MAX;
        let mut end = start + 1;
        while end < count && slots[lms_slot(suffixes[end])] & SAINT_MAX == key {
            end += 1;
        }
        let size = end - start;
        if size > 1 {
            if used + 2 > scratch.len() || budget == 0 {
                return None;
            }
            let allowance = (16 * size).min(budget);
            let mut left = allowance;
            let resolved = sort_lms_group(
                &mut suffixes[start..end],
                slots,
                &mut scratch[used + 2..],
                &mut left,
            )
            .is_some();
            budget -= allowance - left;
            deferred |= !resolved;
            scratch[used] = (base + start) as SaSint;
            scratch[used + 1] = if resolved {
                size as SaSint
            } else {
                -(size as SaSint)
            };
            used += 2;
        }
        start = end;
    }
    Some((used, budget, deferred))
}

/// Resolve sparse LMS ties as in upstream 2.12. Keep group records in
/// the unused SA tail and use negative lengths for deferred groups.
fn resolve_nonunique_lms_suffixes(
    sa: &mut [SaSint],
    n: SaSint,
    m: SaSint,
    names: SaSint,
    marked: bool,
    threads: SaSint,
) -> SaSint {
    let ties = m - names;
    if ties <= 0 || ties > (m >> 3) + (m >> 4) {
        return names;
    }
    let count = m as usize;
    let (suffixes, tail) = sa[..n as usize].split_at_mut(count);
    let (slots, scratch) = tail.split_at_mut(n as usize / 2);
    let Some((used, mut budget, deferred)) =
        resolve_lms_groups(suffixes, slots, scratch, 0, threads as usize)
    else {
        return names;
    };
    if !deferred {
        return m;
    }
    // Rank resolved suffixes individually. A later comparison can now
    // stop on a resolved rank instead of walking a long common prefix.
    let (records, work) = scratch.split_at_mut(used);
    let records = records.as_chunks::<2>().0;
    let mut pos = 0;
    for r in records.iter().filter(|r| r[1] < 0) {
        let start = r[0] as usize;
        while pos < start {
            slots[lms_slot(suffixes[pos])] = (pos as SaSint + 1) | SAINT_MIN;
            pos += 1;
        }
        while pos < start + (-r[1]) as usize {
            slots[lms_slot(suffixes[pos])] = (r[0] + 1) | SAINT_MIN;
            pos += 1;
        }
    }
    while pos < count {
        slots[lms_slot(suffixes[pos])] = (pos as SaSint + 1) | SAINT_MIN;
        pos += 1;
    }
    for r in records.iter().filter(|r| r[1] < 0) {
        let start = r[0] as usize;
        let group = &mut suffixes[start..start + (-r[1]) as usize];
        if sort_lms_group(group, slots, work, &mut budget).is_none() {
            // Recover the original dense names for ordinary SA-IS.
            let mut records = records.iter().peekable();
            let mut pos = 0;
            let mut name = SaSint::from(!marked);
            while pos < count {
                let size = if records.peek().is_some_and(|r| r[0] as usize == pos) {
                    records.next().unwrap()[1].unsigned_abs() as usize
                } else {
                    1
                };
                let value = if marked || size == 1 {
                    name | SAINT_MIN
                } else {
                    name
                };
                for &p in &suffixes[pos..pos + size] {
                    slots[lms_slot(p)] = value;
                }
                pos += size;
                name += 1;
            }
            return names;
        }
        for (i, &p) in group.iter().enumerate() {
            slots[lms_slot(p)] = ((start + i + 1) as SaSint) | SAINT_MIN;
        }
    }
    m
}

fn clear_workspace(marks: &mut [SaSint], threads: SaSint) {
    if threads > 1 && marks.len() >= 262144 {
        marks.par_chunks_mut(65536).for_each(|chunk| chunk.fill(0));
    } else {
        marks.fill(0);
    }
}

/// Internal helper: renumber and gather lms suffixes (OpenMP variant).
fn renumber_and_gather_lms_suffixes_omp(
    sa: &mut [SaSint],
    n: SaSint,
    m: SaSint,
    fs: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    let m_usize = usize::try_from(m).expect("m must be non-negative");
    let half_n = usize::try_from(n >> 1).expect("n must be non-negative");
    clear_workspace(&mut sa[m_usize..m_usize + half_n], threads);

    let name = renumber_lms_suffixes_8u_omp(sa, m, threads, thread_state);
    let name = resolve_nonunique_lms_suffixes(sa, n, m, name, true, threads);
    if name < m {
        gather_marked_lms_suffixes_omp(sa, n, m, fs, threads, thread_state);
    } else {
        let mut i = 0;
        while i < m_usize {
            sa[i] &= SAINT_MAX;
            i += 1;
        }
    }

    name
}

/// Internal helper: renumber distinct lms suffixes 32s 4k.
// SAFETY requirement: the caller owns the worker's output slots, and
// any inputs outside those slots have no concurrent writer.
unsafe fn renumber_distinct_lms_suffixes_32s_4k(
    sa: &SyncMutPtr<'_, SaSint>,
    m: SaSint,
    mut name: SaSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> SaSint {
    if omp_block_size <= 0 {
        return name;
    }

    let prefetch_distance = 64usize;
    let m_usize = usize::try_from(m).expect("m must be non-negative");
    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let mut i = start;
    let mut j = start
        .saturating_add(size)
        .saturating_sub(prefetch_distance + 3);
    let mut p0;
    let mut p1;
    let mut p2;
    let mut p3 = 0;

    let sa_head_ptr = sa.as_ptr();
    let sam_ptr = sa.as_ptr().wrapping_add(m_usize);
    while i < j {
        libsais_prefetchw(sa_head_ptr.wrapping_add(i + 2 * prefetch_distance));
        for lookahead in 0..4 {
            let v = (unsafe { sa.read(i + prefetch_distance + lookahead) } & SAINT_MAX) >> 1;
            libsais_prefetchw(sam_ptr.wrapping_add(v as usize));
        }
        p0 = unsafe { sa.read(i) };
        unsafe { sa.write(i, p0 & SAINT_MAX) };
        unsafe {
            sa.write(
                m_usize + (sa.read(i) >> 1) as usize,
                name | (p0 & p3 & SAINT_MIN),
            )
        };
        name += SaSint::from(p0 < 0);

        p1 = unsafe { sa.read(i + 1) };
        unsafe { sa.write(i + 1, p1 & SAINT_MAX) };
        unsafe {
            sa.write(
                m_usize + (sa.read(i + 1) >> 1) as usize,
                name | (p1 & p0 & SAINT_MIN),
            )
        };
        name += SaSint::from(p1 < 0);

        p2 = unsafe { sa.read(i + 2) };
        unsafe { sa.write(i + 2, p2 & SAINT_MAX) };
        unsafe {
            sa.write(
                m_usize + (sa.read(i + 2) >> 1) as usize,
                name | (p2 & p1 & SAINT_MIN),
            )
        };
        name += SaSint::from(p2 < 0);

        p3 = unsafe { sa.read(i + 3) };
        unsafe { sa.write(i + 3, p3 & SAINT_MAX) };
        unsafe {
            sa.write(
                m_usize + (sa.read(i + 3) >> 1) as usize,
                name | (p3 & p2 & SAINT_MIN),
            )
        };
        name += SaSint::from(p3 < 0);

        i += 4;
    }

    j = start + size;
    while i < j {
        p2 = p3;
        p3 = unsafe { sa.read(i) };
        unsafe { sa.write(i, p3 & SAINT_MAX) };
        unsafe {
            sa.write(
                m_usize + (sa.read(i) >> 1) as usize,
                name | (p3 & p2 & SAINT_MIN),
            )
        };
        name += SaSint::from(p3 < 0);
        i += 1;
    }

    name
}

/// Internal helper: mark distinct lms suffixes 32s.
fn mark_distinct_lms_suffixes_32s(
    sa: &mut [SaSint],
    m: SaSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }

    let m_usize = usize::try_from(m).expect("m must be non-negative");
    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let mut i = m_usize + start;
    let mut j = m_usize + start + size.saturating_sub(3);
    let mut p3 = 0;

    while i < j {
        let mut p0 = sa[i];
        sa[i] = p0 & (p3 | SAINT_MAX);
        p0 = if p0 == 0 { p3 } else { p0 };

        let mut p1 = sa[i + 1];
        sa[i + 1] = p1 & (p0 | SAINT_MAX);
        p1 = if p1 == 0 { p0 } else { p1 };

        let mut p2 = sa[i + 2];
        sa[i + 2] = p2 & (p1 | SAINT_MAX);
        p2 = if p2 == 0 { p1 } else { p2 };

        p3 = sa[i + 3];
        sa[i + 3] = p3 & (p2 | SAINT_MAX);
        p3 = if p3 == 0 { p2 } else { p3 };

        i += 4;
    }

    j = m_usize + start + size;
    while i < j {
        let p2 = p3;
        p3 = sa[i];
        sa[i] = p3 & (p2 | SAINT_MAX);
        p3 = if p3 == 0 { p2 } else { p3 };
        i += 1;
    }
}

/// Internal helper: clamp lms suffixes length 32s.
fn clamp_lms_suffixes_length_32s(
    sa: &mut [SaSint],
    m: SaSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }

    let m_usize = usize::try_from(m).expect("m must be non-negative");
    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let mut i = m_usize + start;
    let mut j = m_usize + start + size.saturating_sub(3);

    while i < j {
        let s0 = sa[i];
        sa[i] = if s0 < 0 { s0 } else { 0 } & SAINT_MAX;

        let s1 = sa[i + 1];
        sa[i + 1] = if s1 < 0 { s1 } else { 0 } & SAINT_MAX;

        let s2 = sa[i + 2];
        sa[i + 2] = if s2 < 0 { s2 } else { 0 } & SAINT_MAX;

        let s3 = sa[i + 3];
        sa[i + 3] = if s3 < 0 { s3 } else { 0 } & SAINT_MAX;

        i += 4;
    }

    j = m_usize + start + size;
    while i < j {
        let s = sa[i];
        sa[i] = if s < 0 { s } else { 0 } & SAINT_MAX;
        i += 1;
    }
}

/// Internal helper: renumber distinct lms suffixes 32s 4k (OpenMP variant).
fn renumber_distinct_lms_suffixes_32s_4k_omp(
    sa: &mut [SaSint],
    m: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    let m_usize = usize::try_from(m).expect("m must be non-negative");
    let omp_num_threads = if threads > 1 && m >= 65_536 {
        usize::try_from(threads)
            .expect("threads must be non-negative")
            .min(thread_state.len())
            .max(1)
    } else {
        1
    };
    let omp_block_stride = (m_usize / omp_num_threads) & !15usize;

    let name = if omp_num_threads == 1 {
        let omp_block_start = 0usize;
        let omp_block_size = m_usize - omp_block_start;
        unsafe {
            renumber_distinct_lms_suffixes_32s_4k(
                &SyncMutPtr::new(sa),
                m,
                1,
                omp_block_start as FastSint,
                omp_block_size as FastSint,
            )
        }
    } else {
        {
            let sa_ro: &[SaSint] = sa;
            run_rayon_with_threads(omp_num_threads, || {
                thread_state[..omp_num_threads]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(omp_thread_num, state)| {
                        let omp_block_start = omp_thread_num * omp_block_stride;
                        let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                            omp_block_stride
                        } else {
                            m_usize - omp_block_start
                        };
                        state.count = count_negative_marked_suffixes(
                            sa_ro,
                            omp_block_start as FastSint,
                            omp_block_size as FastSint,
                        ) as FastSint;
                    });
            });
        }

        let counts: Vec<FastSint> = thread_state[..omp_num_threads]
            .iter()
            .map(|s| s.count)
            .collect();
        let name = (1 + counts.iter().sum::<FastSint>()) as SaSint;

        {
            let sa_ptr = SyncMutPtr::new(sa);
            let counts_ref: &[FastSint] = &counts;
            for_each_thread(omp_num_threads, |omp_thread_num| {
                let omp_block_start = omp_thread_num * omp_block_stride;
                let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                    omp_block_stride
                } else {
                    m_usize - omp_block_start
                };

                let mut count: FastSint = 1;
                for t in 0..omp_thread_num {
                    count += counts_ref[t];
                }

                // SAFETY: per-thread disjoint sa block.
                let sa = &sa_ptr;
                let _ = unsafe {
                    renumber_distinct_lms_suffixes_32s_4k(
                        sa,
                        m,
                        count as SaSint,
                        omp_block_start as FastSint,
                        omp_block_size as FastSint,
                    )
                };
            });
        }
        name
    };

    name - 1
}

/// Internal helper: mark distinct lms suffixes 32s (OpenMP variant).
fn mark_distinct_lms_suffixes_32s_omp(sa: &mut [SaSint], n: SaSint, m: SaSint, threads: SaSint) {
    let half_n = usize::try_from(n >> 1).expect("n must be non-negative");
    let omp_num_threads = if threads > 1 && n >= 131_072 {
        usize::try_from(threads)
            .expect("threads must be non-negative")
            .max(1)
    } else {
        1
    };
    let omp_block_stride = (half_n / omp_num_threads) & !15usize;

    {
        let sa_ptr = SyncMutPtr::new(sa);
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_start = omp_thread_num * omp_block_stride;
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                half_n - omp_block_start
            };
            // SAFETY: per-thread disjoint sa block.
            let start = m as usize + omp_block_start;
            let sa = unsafe { sa_ptr.slice_mut(start..start + omp_block_size) };
            mark_distinct_lms_suffixes_32s(sa, 0, 0, omp_block_size as FastSint);
        });
    }
}

/// Internal helper: clamp lms suffixes length 32s (OpenMP variant).
fn clamp_lms_suffixes_length_32s_omp(sa: &mut [SaSint], n: SaSint, m: SaSint, threads: SaSint) {
    let half_n = usize::try_from(n >> 1).expect("n must be non-negative");
    let omp_num_threads = if threads > 1 && n >= 131_072 {
        usize::try_from(threads)
            .expect("threads must be non-negative")
            .max(1)
    } else {
        1
    };
    let omp_block_stride = (half_n / omp_num_threads) & !15usize;

    {
        let sa_ptr = SyncMutPtr::new(sa);
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_start = omp_thread_num * omp_block_stride;
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                half_n - omp_block_start
            };
            // SAFETY: per-thread disjoint sa block.
            let start = m as usize + omp_block_start;
            let sa = unsafe { sa_ptr.slice_mut(start..start + omp_block_size) };
            clamp_lms_suffixes_length_32s(sa, 0, 0, omp_block_size as FastSint);
        });
    }
}

/// Internal helper: renumber and mark distinct lms suffixes 32s 4k (OpenMP variant).
fn renumber_and_mark_distinct_lms_suffixes_32s_4k_omp(
    sa: &mut [SaSint],
    n: SaSint,
    m: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    let m_usize = usize::try_from(m).expect("m must be non-negative");
    let half_n = usize::try_from(n >> 1).expect("n must be non-negative");
    clear_workspace(&mut sa[m_usize..m_usize + half_n], threads);

    let name = renumber_distinct_lms_suffixes_32s_4k_omp(sa, m, threads, thread_state);
    let name = resolve_nonunique_lms_suffixes(sa, n, m, name, false, threads);
    if name < m {
        mark_distinct_lms_suffixes_32s_omp(sa, n, m, threads);
    }

    name
}

/// Internal helper: renumber and mark distinct lms suffixes 32s 1k (OpenMP variant).
fn renumber_and_mark_distinct_lms_suffixes_32s_1k_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    m: SaSint,
    threads: SaSint,
) -> SaSint {
    let m_usize = usize::try_from(m).expect("m must be non-negative");
    let n_usize = usize::try_from(n).expect("n must be non-negative");

    let _ = gather_lms_suffixes_32s(t, sa, n);

    let zero_len = n_usize
        .checked_sub(m_usize)
        .and_then(|v| v.checked_sub(m_usize))
        .expect("n must be at least 2*m");
    sa[m_usize..m_usize + zero_len].fill(0);

    {
        let prefetch_distance: FastSint = 64;
        let mut i = n as FastSint - m as FastSint;
        let mut j = n as FastSint - 1 - prefetch_distance - 3;

        while i < j {
            let iu = i as usize;
            let s0 = (sa[iu] as SaUint >> 1) as usize;
            let s1 = (sa[iu + 1] as SaUint >> 1) as usize;
            let s2 = (sa[iu + 2] as SaUint >> 1) as usize;
            let s3 = (sa[iu + 3] as SaUint >> 1) as usize;

            sa[m_usize + s0] = sa[iu + 1] - sa[iu] + 1 + SAINT_MIN;
            sa[m_usize + s1] = sa[iu + 2] - sa[iu + 1] + 1 + SAINT_MIN;
            sa[m_usize + s2] = sa[iu + 3] - sa[iu + 2] + 1 + SAINT_MIN;
            sa[m_usize + s3] = sa[iu + 4] - sa[iu + 3] + 1 + SAINT_MIN;
            i += 4;
        }

        j += prefetch_distance + 3;
        while i < j {
            let iu = i as usize;
            let s = (sa[iu] as SaUint >> 1) as usize;
            sa[m_usize + s] = sa[iu + 1] - sa[iu] + 1 + SAINT_MIN;
            i += 1;
        }

        let tail = (sa[n_usize - 1] as SaUint >> 1) as usize;
        sa[m_usize + tail] = 1 + SAINT_MIN;
    }

    clamp_lms_suffixes_length_32s_omp(sa, n, m, threads);

    let mut name = 1;
    if m_usize > 0 {
        let (sa_head, sam) = sa.split_at_mut(m_usize);
        let mut i = 1usize;
        let prefetch_distance = 64usize;
        let mut j = m_usize.saturating_sub(prefetch_distance + 1);
        let mut p = usize::try_from(sa_head[0]).expect("suffix index must be non-negative");
        let mut plen = sam[p >> 1];
        let mut pdiff = SAINT_MIN;

        while i < j {
            for lane in 0..2 {
                let suffix = sa_head[i + prefetch_distance + lane] as usize;
                crate::libsais_prefetchr(t.as_ptr().wrapping_add(suffix));
                crate::libsais_prefetchw(sam.as_ptr().wrapping_add(suffix >> 1));
            }
            let q = usize::try_from(sa_head[i]).expect("suffix index must be non-negative");
            let qlen = sam[q >> 1];
            let mut qdiff = SAINT_MIN;
            if plen == qlen {
                let mut l = 0usize;
                while l < qlen as usize {
                    if t[p + l] != t[q + l] {
                        break;
                    }
                    l += 1;
                }
                qdiff = ((l as SaSint) - qlen) & SAINT_MIN;
            }
            sam[p >> 1] = name | (pdiff & qdiff);
            name += SaSint::from(qdiff < 0);

            p = usize::try_from(sa_head[i + 1]).expect("suffix index must be non-negative");
            plen = sam[p >> 1];
            pdiff = SAINT_MIN;
            if qlen == plen {
                let mut l = 0usize;
                while l < plen as usize {
                    if t[q + l] != t[p + l] {
                        break;
                    }
                    l += 1;
                }
                pdiff = ((l as SaSint) - plen) & SAINT_MIN;
            }
            sam[q >> 1] = name | (qdiff & pdiff);
            name += SaSint::from(pdiff < 0);
            i += 2;
        }

        j = m_usize;
        while i < j {
            let q = usize::try_from(sa_head[i]).expect("suffix index must be non-negative");
            let qlen = sam[q >> 1];
            let mut qdiff = SAINT_MIN;
            if plen == qlen {
                let mut l = 0usize;
                while l < plen as usize {
                    if t[p + l] != t[q + l] {
                        break;
                    }
                    l += 1;
                }
                qdiff = ((l as SaSint) - plen) & SAINT_MIN;
            }
            sam[p >> 1] = name | (pdiff & qdiff);
            name += SaSint::from(qdiff < 0);

            p = q;
            plen = qlen;
            pdiff = qdiff;
            i += 1;
        }

        sam[p >> 1] = name | pdiff;
        name += 1;
    }

    let name = resolve_nonunique_lms_suffixes(sa, n, m, name - 1, false, threads) + 1;
    if name <= m {
        mark_distinct_lms_suffixes_32s_omp(sa, n, m, threads);
    }

    name - 1
}

/// Internal helper: reconstruct lms suffixes.
fn reconstruct_lms_suffixes(sa: &mut [SaSint], source: &[SaSint]) {
    let prefetch_distance: FastSint = 64;
    // Checked once so the look-ahead reads in the loop below do not have to be.
    let mut i = 0;
    let mut j = sa.len() as FastSint - prefetch_distance - 3;

    let sa_ptr_ro = sa.as_ptr();
    let source_ptr = source.as_ptr();
    while i < j {
        libsais_prefetchw(sa_ptr_ro.wrapping_offset(i + 2 * prefetch_distance));
        for lookahead in 0..4 {
            // SAFETY: `j` stops `prefetch_distance + 3` short of
            // `sa.len() as FastSint` and `lookahead` is at most 3,
            // so the largest index formed here is
            // `sa.len() as FastSint - 1`, which the assertion above
            // puts inside `sa`. The read only computes a prefetch address.
            let v =
                unsafe { *sa.get_unchecked((i + prefetch_distance + lookahead) as usize) } as isize;
            libsais_prefetchr(source_ptr.wrapping_offset(v));
        }
        let iu = i as usize;
        let s0 = sa[iu] as usize;
        let s1 = sa[iu + 1] as usize;
        let s2 = sa[iu + 2] as usize;
        let s3 = sa[iu + 3] as usize;
        sa[iu] = source[s0];
        sa[iu + 1] = source[s1];
        sa[iu + 2] = source[s2];
        sa[iu + 3] = source[s3];
        i += 4;
    }

    j += prefetch_distance + 3;
    while i < j {
        let iu = i as usize;
        let s = sa[iu] as usize;
        sa[iu] = source[s];
        i += 1;
    }
}

/// Internal helper: reconstruct lms suffixes (OpenMP variant).
fn reconstruct_lms_suffixes_omp(sa: &mut [SaSint], n: SaSint, m: SaSint, threads: SaSint) {
    let count = usize::try_from(m).expect("m must be non-negative");
    let source_start = usize::try_from(n - m).expect("source start must be non-negative");
    let (destination, source) = sa.split_at_mut(source_start);
    let destination = &mut destination[..count];
    if threads <= 1 || count < 65_536 {
        reconstruct_lms_suffixes(destination, source);
        return;
    }

    let chunk_size = ((count / threads as usize) & !15).max(16);
    destination.par_chunks_mut(chunk_size).for_each(|chunk| {
        reconstruct_lms_suffixes(chunk, source);
    });
}

/// Internal helper: place lms suffixes interval 8u.
fn place_lms_suffixes_interval_8u(
    sa: &mut [SaSint],
    n: SaSint,
    mut m: SaSint,
    flags: SaSint,
    buckets: &mut [SaSint],
) {
    let bucket_end_base = 7 * ALPHABET_SIZE;
    if (flags & LIBSAIS_FLAGS_GSA) != 0 {
        buckets[bucket_end_base] -= 1;
    }

    let mut j = usize::try_from(n).expect("n must be non-negative");
    for c in (0..ALPHABET_SIZE - 1).rev() {
        let l = usize::try_from(
            buckets[buckets_index2(c, 1) + buckets_index2(1, 0)] - buckets[buckets_index2(c, 1)],
        )
        .expect("interval length must be non-negative");
        if l > 0 {
            let i = usize::try_from(buckets[bucket_end_base + c])
                .expect("bucket end must be non-negative");
            if j > i {
                sa[i..j].fill(0);
            }

            let new_j = i - l;
            let src_end = usize::try_from(m).expect("m must be non-negative");
            let src_start = src_end - l;
            sa.copy_within(src_start..src_end, new_j);
            m -= l as SaSint;
            j = new_j;
        }
    }

    sa[..j].fill(0);

    if (flags & LIBSAIS_FLAGS_GSA) != 0 {
        buckets[bucket_end_base] += 1;
    }
}

/// Internal helper: place lms suffixes interval 32s 4k.
fn place_lms_suffixes_interval_32s_4k(
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    mut m: SaSint,
    buckets: &[SaSint],
) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let bucket_end = &buckets[3 * k_usize..4 * k_usize];

    let mut j = usize::try_from(n).expect("n must be non-negative");
    for c in (0..k_usize - 1).rev() {
        let l = usize::try_from(
            buckets[buckets_index2(c, 1) + buckets_index2(1, 0)] - buckets[buckets_index2(c, 1)],
        )
        .expect("interval length must be non-negative");
        if l > 0 {
            let i = usize::try_from(bucket_end[c]).expect("bucket end must be non-negative");
            if j > i {
                sa[i..j].fill(0);
            }

            let new_j = i - l;
            let src_end = usize::try_from(m).expect("m must be non-negative");
            let src_start = src_end - l;
            sa.copy_within(src_start..src_end, new_j);
            m -= l as SaSint;
            j = new_j;
        }
    }

    sa[..j].fill(0);
}

/// Internal helper: place lms suffixes interval 32s 2k.
fn place_lms_suffixes_interval_32s_2k(
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    mut m: SaSint,
    buckets: &[SaSint],
) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let mut j = usize::try_from(n).expect("n must be non-negative");

    if k_usize > 1 {
        let mut c = buckets_index2(k_usize - 2, 0) as isize;
        while c >= buckets_index2(0, 0) as isize {
            let c_usize = c as usize;
            let l = usize::try_from(
                buckets[c_usize + buckets_index2(1, 1)] - buckets[c_usize + buckets_index2(0, 1)],
            )
            .expect("interval length must be non-negative");
            if l > 0 {
                let i =
                    usize::try_from(buckets[c_usize]).expect("bucket start must be non-negative");
                if j > i {
                    sa[i..j].fill(0);
                }

                let new_j = i - l;
                let src_end = usize::try_from(m).expect("m must be non-negative");
                let src_start = src_end - l;
                sa.copy_within(src_start..src_end, new_j);
                m -= l as SaSint;
                j = new_j;
            }
            c -= buckets_index2(1, 0) as isize;
        }
    }

    sa[..j].fill(0);
}

/// Internal helper: place lms suffixes interval 32s 1k.
fn place_lms_suffixes_interval_32s_1k(
    t: &[SaSint],
    sa: &mut [SaSint],
    k: SaSint,
    m: SaSint,
    buckets: &[SaSint],
) {
    let mut c = k - 1;
    let c_usize = usize::try_from(c).expect("k must be positive");
    let mut l = usize::try_from(buckets[c_usize]).expect("bucket end must be non-negative");

    let m_usize = usize::try_from(m).expect("m must be non-negative");
    for i in (0..m_usize).rev() {
        let p = usize::try_from(sa[i]).expect("suffix index must be non-negative");
        let tp = t[p];
        if tp != c {
            c = tp;
            let bucket = usize::try_from(c).expect("bucket index must be non-negative");
            let bucket_pos =
                usize::try_from(buckets[bucket]).expect("bucket end must be non-negative");
            if l > bucket_pos {
                sa[bucket_pos..l].fill(0);
            }
            l = bucket_pos;
        }
        l -= 1;
        sa[l] = p as SaSint;
    }

    sa[..l].fill(0);
}

/// Internal helper: place lms suffixes histogram 32s 6k.
fn place_lms_suffixes_histogram_32s_6k(
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    mut m: SaSint,
    buckets: &[SaSint],
) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let bucket_end = &buckets[5 * k_usize..6 * k_usize];

    let mut j = usize::try_from(n).expect("n must be non-negative");
    for c in (0..k_usize - 1).rev() {
        let l = usize::try_from(buckets[buckets_index4(c, 1)])
            .expect("histogram length must be non-negative");
        if l > 0 {
            let i = usize::try_from(bucket_end[c]).expect("bucket end must be non-negative");
            if j > i {
                sa[i..j].fill(0);
            }

            let new_j = i - l;
            let src_end = usize::try_from(m).expect("m must be non-negative");
            let src_start = src_end - l;
            sa.copy_within(src_start..src_end, new_j);
            m -= l as SaSint;
            j = new_j;
        }
    }

    sa[..j].fill(0);
}

/// Internal helper: place lms suffixes histogram 32s 4k.
fn place_lms_suffixes_histogram_32s_4k(
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    mut m: SaSint,
    buckets: &[SaSint],
) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let bucket_end = &buckets[3 * k_usize..4 * k_usize];

    let mut j = usize::try_from(n).expect("n must be non-negative");
    for c in (0..k_usize - 1).rev() {
        let l = usize::try_from(buckets[buckets_index2(c, 1)])
            .expect("histogram length must be non-negative");
        if l > 0 {
            let i = usize::try_from(bucket_end[c]).expect("bucket end must be non-negative");
            if j > i {
                sa[i..j].fill(0);
            }

            let new_j = i - l;
            let src_end = usize::try_from(m).expect("m must be non-negative");
            let src_start = src_end - l;
            sa.copy_within(src_start..src_end, new_j);
            m -= l as SaSint;
            j = new_j;
        }
    }

    sa[..j].fill(0);
}

/// Internal helper: place lms suffixes histogram 32s 2k.
fn place_lms_suffixes_histogram_32s_2k(
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    mut m: SaSint,
    buckets: &[SaSint],
) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let mut j = usize::try_from(n).expect("n must be non-negative");

    if k_usize > 1 {
        let mut c = buckets_index2(k_usize - 2, 0) as isize;
        while c >= buckets_index2(0, 0) as isize {
            let c_usize = c as usize;
            let l = usize::try_from(buckets[c_usize + buckets_index2(0, 1)])
                .expect("histogram length must be non-negative");
            if l > 0 {
                let i =
                    usize::try_from(buckets[c_usize]).expect("bucket start must be non-negative");
                if j > i {
                    sa[i..j].fill(0);
                }

                let new_j = i - l;
                let src_end = usize::try_from(m).expect("m must be non-negative");
                let src_start = src_end - l;
                sa.copy_within(src_start..src_end, new_j);
                m -= l as SaSint;
                j = new_j;
            }
            c -= buckets_index2(1, 0) as isize;
        }
    }

    sa[..j].fill(0);
}

/// Internal helper: final bwt scan left to right 8u.
fn final_bwt_scan_left_to_right_8u(
    t: &[u8],
    sa: &mut [SaSint],
    induction_bucket: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }

    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    for i in start..start + size {
        let mut p = sa[i];
        sa[i] = p & SAINT_MAX;
        if p > 0 {
            p -= 1;
            let p_usize = usize::try_from(p).expect("suffix index must be non-negative");
            sa[i] = t[p_usize] as SaSint | SAINT_MIN;
            let bucket = t[p_usize] as usize;
            let slot = usize::try_from(induction_bucket[bucket])
                .expect("bucket slot must be non-negative");
            sa[slot] = p
                | ((usize::from(t[p_usize - usize::from(p > 0)] < t[p_usize]) as SaSint)
                    << (SAINT_BIT - 1));
            induction_bucket[bucket] += 1;
        }
    }
}

/// Internal helper: final bwt aux scan left to right 8u.
fn final_bwt_aux_scan_left_to_right_8u(
    t: &[u8],
    sa: &mut [SaSint],
    rm: SaSint,
    i_out: &mut [SaSint],
    induction_bucket: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }

    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    for i in start..start + size {
        let mut p = sa[i];
        sa[i] = p & SAINT_MAX;
        if p > 0 {
            p -= 1;
            let p_usize = usize::try_from(p).expect("suffix index must be non-negative");
            sa[i] = t[p_usize] as SaSint | SAINT_MIN;
            let bucket = t[p_usize] as usize;
            let slot = usize::try_from(induction_bucket[bucket])
                .expect("bucket slot must be non-negative");
            sa[slot] = p
                | ((usize::from(t[p_usize - usize::from(p > 0)] < t[p_usize]) as SaSint)
                    << (SAINT_BIT - 1));
            induction_bucket[bucket] += 1;
            if (p & rm) == 0 {
                let out_idx =
                    usize::try_from(p / (rm + 1)).expect("sample index must be non-negative");
                i_out[out_idx] = induction_bucket[bucket];
            }
        }
    }
}

/// Internal helper: final sorting scan left to right 8u.
fn final_sorting_scan_left_to_right_8u(
    t: &[u8],
    sa: &mut [SaSint],
    induction_bucket: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }

    let prefetch_distance = 64usize;
    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");

    // Checked once so the look-ahead reads in the loop below do not have to be.
    assert!(
        start + size <= sa.len(),
        "block must lie inside the suffix array"
    );

    let mut i = start;
    let mut j = if size > prefetch_distance + 3 {
        start + size - (prefetch_distance + 3)
    } else {
        start
    };
    let sa_ptr = sa.as_ptr();
    let t_ptr = t.as_ptr();
    while i < j {
        libsais_prefetchw(sa_ptr.wrapping_add(i + 2 * prefetch_distance));
        // Look ahead four positions, then induce in order. Each write
        // can change the suffix read by the very next lane.
        for lane in 0..4 {
            let suffix = sa[i + prefetch_distance + lane].max(2) as usize;
            libsais_prefetchr(t_ptr.wrapping_add(suffix - 1));
            libsais_prefetchr(t_ptr.wrapping_add(suffix - 2));
        }
        for lane in 0..4 {
            let mut p = sa[i + lane];
            sa[i + lane] = p ^ SAINT_MIN;
            if p > 0 {
                p -= 1;
                let p_usize = p as usize;
                let bucket = t[p_usize] as usize;
                let slot = induction_bucket[bucket] as usize;
                sa[slot] = p
                    | ((usize::from(t[p_usize - usize::from(p > 0)] < t[p_usize]) as SaSint)
                        << (SAINT_BIT - 1));
                induction_bucket[bucket] += 1;
            }
        }
        i += 4;
    }

    j = start + size;
    while i < j {
        let mut p = sa[i];
        sa[i] = p ^ SAINT_MIN;
        if p > 0 {
            p -= 1;
            let p_usize = p as usize;
            let bucket = t[p_usize] as usize;
            let slot = induction_bucket[bucket] as usize;
            sa[slot] = p
                | ((usize::from(t[p_usize - usize::from(p > 0)] < t[p_usize]) as SaSint)
                    << (SAINT_BIT - 1));
            induction_bucket[bucket] += 1;
        }
        i += 1;
    }
}

/// Internal helper: final sorting scan left to right 32s.
fn final_sorting_scan_left_to_right_32s(
    t: &[SaSint],
    sa: &mut [SaSint],
    induction_bucket: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }

    let prefetch_distance: FastSint = 64;
    // Checked once so the look-ahead reads in the loop below do not have to be.
    assert!(
        (omp_block_start + omp_block_size) as usize <= sa.len(),
        "block must lie inside the suffix array"
    );
    let mut i = omp_block_start;
    let mut j = omp_block_start + omp_block_size - 2 * prefetch_distance - 3;

    let sa_ptr = sa.as_ptr();
    let t_ptr = t.as_ptr();
    let prefetch_distance_us = prefetch_distance as usize;
    while i < j {
        let i_us = i as usize;
        libsais_prefetchw(sa_ptr.wrapping_add(i_us + 3 * prefetch_distance_us));
        // Fetch the text first, then its corresponding bucket one
        // prefetch interval later. Empty slots use a fixed text address.
        for lane in 0..4 {
            let far = sa[i_us + 2 * prefetch_distance_us + lane].max(1) as usize;
            libsais_prefetchr(t_ptr.wrapping_add(far - 1));
            let near = sa[i_us + prefetch_distance_us + lane].max(1) as usize;
            if let Some(&symbol) = t.get(near - 1) {
                libsais_prefetchw(induction_bucket.as_ptr().wrapping_add(symbol as usize));
                libsais_prefetchr(t_ptr.wrapping_add(near).wrapping_sub(2));
            }
        }
        for lane in 0..4 {
            let iu = i_us + lane;
            let mut p = sa[iu];
            sa[iu] = p ^ SAINT_MIN;
            if p > 0 {
                p -= 1;
                let pu = p as usize;
                let bucket = t[pu] as usize;
                let slot = induction_bucket[bucket] as usize;
                sa[slot] = p
                    | ((usize::from(t[pu - usize::from(p > 0)] < t[pu]) as SaSint)
                        << (SAINT_BIT - 1));
                induction_bucket[bucket] += 1;
            }
        }
        i += 4;
    }

    j += 2 * prefetch_distance + 3;
    while i < j {
        let iu = i as usize;
        let mut p = sa[iu];
        sa[iu] = p ^ SAINT_MIN;
        if p > 0 {
            p -= 1;
            let pu = p as usize;
            let bucket = t[pu] as usize;
            let slot = induction_bucket[bucket] as usize;
            sa[slot] = p
                | ((usize::from(t[pu - usize::from(p > 0)] < t[pu]) as SaSint) << (SAINT_BIT - 1));
            induction_bucket[bucket] += 1;
        }
        i += 1;
    }
}

/// Internal helper: final bwt scan left to right 8u block prepare.
fn final_bwt_scan_left_to_right_8u_block_prepare(
    t: &[u8],
    sa: &mut [SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> FastSint {
    if omp_block_size <= 0 {
        return 0;
    }

    let k_usize = usize::try_from(k).expect("k must be non-negative");
    buckets[..k_usize].fill(0);

    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let mut count = 0usize;
    for i in start..start + size {
        let mut p = sa[i];
        sa[i] = p & SAINT_MAX;
        if p > 0 {
            p -= 1;
            let p_usize = usize::try_from(p).expect("suffix index must be non-negative");
            let symbol = t[p_usize] as usize;
            sa[i] = t[p_usize] as SaSint | SAINT_MIN;
            buckets[symbol] += 1;
            cache[count].symbol = symbol as SaSint;
            cache[count].index = p
                | ((usize::from(t[p_usize - usize::from(p > 0)] < t[p_usize]) as SaSint)
                    << (SAINT_BIT - 1));
            count += 1;
        }
    }

    count as FastSint
}

/// Internal helper: final sorting scan left to right 8u block prepare.
fn final_sorting_scan_left_to_right_8u_block_prepare(
    t: &[u8],
    sa: &mut [SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> FastSint {
    assert!(cache.len() as FastSint >= omp_block_size);
    if omp_block_size <= 0 {
        return 0;
    }

    let k_usize = usize::try_from(k).expect("k must be non-negative");
    buckets[..k_usize].fill(0);

    let prefetch_distance = 64usize;
    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let mut count = 0usize;
    let mut i = start;
    let end = start + size;
    let unroll_end = if size > prefetch_distance + 1 {
        end - (prefetch_distance + 1)
    } else {
        start
    };
    let sa_ptr = sa.as_mut_ptr();
    let t_ptr = t.as_ptr();
    let buckets_ptr = buckets.as_mut_ptr();
    let cache_ptr = cache.as_mut_ptr();

    // SAFETY: The suffix-array algorithm only stores positive suffix positions
    // within T for entries processed here. Buckets are indexed by byte symbols
    // below k, and cache has at least one entry per block position.
    unsafe {
        while i < unroll_end {
            libsais_prefetchw(sa_ptr.wrapping_add(i + 2 * prefetch_distance));
            let s0 = *sa_ptr.add(i + prefetch_distance);
            let ts0 = if s0 > 0 { s0 as usize } else { 2 };
            libsais_prefetchr(t_ptr.wrapping_add(ts0).wrapping_sub(1));
            libsais_prefetchr(t_ptr.wrapping_add(ts0).wrapping_sub(2));
            let s1 = *sa_ptr.add(i + prefetch_distance + 1);
            let ts1 = if s1 > 0 { s1 as usize } else { 2 };
            libsais_prefetchr(t_ptr.wrapping_add(ts1).wrapping_sub(1));
            libsais_prefetchr(t_ptr.wrapping_add(ts1).wrapping_sub(2));

            let mut p0 = *sa_ptr.add(i);
            *sa_ptr.add(i) = p0 ^ SAINT_MIN;
            if p0 > 0 {
                p0 -= 1;
                let p0u = p0 as usize;
                let symbol = *t_ptr.add(p0u) as usize;
                *buckets_ptr.add(symbol) += 1;
                let entry = cache_ptr.add(count);
                (*entry).symbol = symbol as SaSint;
                (*entry).index = p0
                    | ((usize::from(*t_ptr.add(p0u - usize::from(p0 > 0)) < *t_ptr.add(p0u))
                        as SaSint)
                        << (SAINT_BIT - 1));
                count += 1;
            }
            let mut p1 = *sa_ptr.add(i + 1);
            *sa_ptr.add(i + 1) = p1 ^ SAINT_MIN;
            if p1 > 0 {
                p1 -= 1;
                let p1u = p1 as usize;
                let symbol = *t_ptr.add(p1u) as usize;
                *buckets_ptr.add(symbol) += 1;
                let entry = cache_ptr.add(count);
                (*entry).symbol = symbol as SaSint;
                (*entry).index = p1
                    | ((usize::from(*t_ptr.add(p1u - usize::from(p1 > 0)) < *t_ptr.add(p1u))
                        as SaSint)
                        << (SAINT_BIT - 1));
                count += 1;
            }
            i += 2;
        }
        while i < end {
            let mut p = *sa_ptr.add(i);
            *sa_ptr.add(i) = p ^ SAINT_MIN;
            if p > 0 {
                p -= 1;
                let p_usize = p as usize;
                let symbol = *t_ptr.add(p_usize) as usize;
                *buckets_ptr.add(symbol) += 1;
                let entry = cache_ptr.add(count);
                (*entry).symbol = symbol as SaSint;
                (*entry).index = p
                    | ((usize::from(*t_ptr.add(p_usize - usize::from(p > 0)) < *t_ptr.add(p_usize))
                        as SaSint)
                        << (SAINT_BIT - 1));
                count += 1;
            }
            i += 1;
        }
    }

    count as FastSint
}

/// Internal helper: final order scan left to right 8u block place.
// SAFETY requirement: bucket allocation assigns exclusive destinations to
// this worker, and every sampled index belongs to this worker.
unsafe fn final_order_scan_left_to_right_8u_block_place(
    sa: &SyncMutPtr<'_, SaSint>,
    buckets: &mut [SaSint],
    cache: &[ThreadCache],
    count: FastSint,
) {
    if count <= 0 {
        return;
    }

    let count_usize = usize::try_from(count).expect("count must be non-negative");
    for entry in &cache[..count_usize] {
        let symbol = usize::try_from(entry.symbol).expect("cache symbol must be non-negative");
        let slot = usize::try_from(buckets[symbol]).expect("bucket slot must be non-negative");
        unsafe { sa.write(slot, entry.index) };
        buckets[symbol] += 1;
    }
}

/// Internal helper: final bwt aux scan left to right 8u block place.
// SAFETY requirement: bucket allocation assigns exclusive destinations to
// this worker, and every sampled index belongs to this worker.
unsafe fn final_bwt_aux_scan_left_to_right_8u_block_place(
    sa: &SyncMutPtr<'_, SaSint>,
    rm: SaSint,
    i_out: &SyncMutPtr<'_, SaSint>,
    buckets: &mut [SaSint],
    cache: &[ThreadCache],
    count: FastSint,
) {
    if count <= 0 {
        return;
    }

    let count_usize = usize::try_from(count).expect("count must be non-negative");
    for entry in &cache[..count_usize] {
        let symbol = usize::try_from(entry.symbol).expect("cache symbol must be non-negative");
        let slot = usize::try_from(buckets[symbol]).expect("bucket slot must be non-negative");
        unsafe { sa.write(slot, entry.index) };
        buckets[symbol] += 1;
        if (entry.index & rm) == 0 {
            let sample_index = usize::try_from((entry.index & SAINT_MAX) / (rm + 1))
                .expect("sample index must be non-negative");
            unsafe { i_out.write(sample_index, buckets[symbol]) };
        }
    }
}

/// Gather the previous symbol and its type without branching on the marker.
/// Inactive slots use t[0] as a safe placeholder and are excluded by symbol.
fn final_sorting_scan_32s_block_gather<const REVERSE: bool>(
    t: &[SaSint],
    sa: &mut [SaSint],
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }
    const DISTANCE: usize = 64;
    let start = omp_block_start as usize;
    let size = omp_block_size as usize;
    let sa = &mut sa[start..][..size];
    let cache = &mut cache[..size];
    let gather = |slot: &mut SaSint, entry: &mut ThreadCache| {
        let p = *slot;
        *slot = if REVERSE {
            p & SAINT_MAX
        } else {
            p ^ SAINT_MIN
        };
        let j = (p.max(1) - 1) as usize;
        let symbol = t[j];
        let left = t[j.saturating_sub(1)];
        let mark = if REVERSE {
            left > symbol
        } else {
            left < symbol
        };
        entry.symbol = if p > 0 { symbol } else { SAINT_MIN };
        entry.index = j as SaSint | ((mark as SaSint) << (SAINT_BIT - 1));
    };
    let mut i = 0;
    while size - i >= DISTANCE + 4 {
        for lane in 0..4 {
            let suffix = sa[i + DISTANCE + lane].max(2) as usize;
            libsais_prefetchr(t.as_ptr().wrapping_add(suffix - 1));
            libsais_prefetchr(t.as_ptr().wrapping_add(suffix - 2));
        }
        for lane in 0..4 {
            gather(&mut sa[i + lane], &mut cache[i + lane]);
        }
        i += 4;
    }
    for j in i..size {
        gather(&mut sa[j], &mut cache[j]);
    }
}

/// Bit i marks an entry with a nonnegative symbol.
#[inline]
fn active_cache_mask(group: &[ThreadCache]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if group.len() == 64 {
        use std::arch::x86_64::*;
        let mut negative = 0u64;
        for i in (0..64).step_by(4) {
            // SAFETY: SSE2 is baseline on x86-64. ThreadCache is a C-layout
            // pair of i32s. Both unaligned loads fit in these four entries.
            unsafe {
                let p = group.as_ptr().add(i);
                let a = _mm_castsi128_ps(_mm_loadu_si128(p.cast()));
                let b = _mm_castsi128_ps(_mm_loadu_si128(p.add(2).cast()));
                let symbols = _mm_shuffle_ps::<0x88>(a, b);
                negative |= (_mm_movemask_ps(symbols) as u64) << i;
            }
        }
        return !negative;
    }
    group.iter().enumerate().fold(0, |mask, (i, entry)| {
        mask | (u64::from(entry.symbol >= 0) << i)
    })
}

/// The final pass never reads the compacted cache. Scatter directly from
/// the active entries after the serial walk has assigned unique destinations.
///
/// # Safety
/// Every nonnegative symbol must designate a distinct destination in sa.
unsafe fn place_final_32s(sa: &mut [SaSint], cache: &[ThreadCache], stride: usize) {
    let output = SyncMutPtr::new(sa);
    cache.par_chunks(stride).for_each(|chunk| {
        for group in chunk.chunks(64) {
            let mut active = active_cache_mask(group);
            while active != 0 {
                let entry = group[active.trailing_zeros() as usize];
                active &= active - 1;
                // SAFETY: the serial bucket walk reserves a distinct SA slot
                // for each active entry, including entries induced in-block.
                unsafe { output.write(entry.symbol as usize, entry.index) };
            }
        }
    });
}

/// Walk active cache entries in induction order. Compute each mask just
/// before use so earlier groups' writes to later groups are already visible.
fn final_sorting_scan_32s_block_walk<const REVERSE: bool>(
    t: &[SaSint],
    buckets: &mut [SaSint],
    cache: &mut [ThreadCache],
    block_start: FastSint,
    block_size: FastSint,
) {
    let cache = &mut cache[..block_size as usize];
    let groups = cache.len().div_ceil(64);
    for step in 0..groups {
        let base = 64 * if REVERSE { groups - 1 - step } else { step };
        let end = (base + 64).min(cache.len());
        let mut mask = active_cache_mask(&cache[base..end]);
        while mask != 0 {
            let bit = if REVERSE {
                63 - mask.leading_zeros()
            } else {
                mask.trailing_zeros()
            };
            mask &= !(1u64 << bit);
            let i = base + bit as usize;
            let slot = &mut buckets[cache[i].symbol as usize];
            if REVERSE {
                *slot -= 1;
            }
            let dest = *slot;
            if !REVERSE {
                *slot += 1;
            }
            cache[i].symbol = dest;
            let d = (dest as usize).wrapping_sub(block_start as usize);
            if d < cache.len() {
                let p = cache[i].index;
                cache[i].index = if REVERSE {
                    p & SAINT_MAX
                } else {
                    p ^ SAINT_MIN
                };
                if p > 0 {
                    let j = (p - 1) as usize;
                    let a = t[j.saturating_sub(1)];
                    let b = t[j];
                    let mark = if REVERSE { a > b } else { a < b };
                    cache[d].index = (p - 1) | ((mark as SaSint) << (SAINT_BIT - 1));
                    cache[d].symbol = b;
                    if d / 64 == base / 64 {
                        mask |= 1u64 << (d % 64);
                    }
                }
            }
        }
    }
}

/// Internal helper: final bwt scan left to right 8u block (OpenMP variant).
fn final_bwt_scan_left_to_right_8u_block_omp(
    t: &[u8],
    sa: &mut [SaSint],
    k: SaSint,
    induction_bucket: &mut [SaSint],
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    if block_size <= 0 {
        return;
    }

    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let omp_num_threads = if threads > 1 && block_size_usize >= 64 * k_usize.max(256) {
        usize::try_from(threads)
            .expect("threads must be non-negative")
            .min(thread_state.len())
            .max(1)
    } else {
        1
    };

    if omp_num_threads == 1 {
        final_bwt_scan_left_to_right_8u(t, sa, induction_bucket, block_start, block_size);
        return;
    }

    let block_start_usize = usize::try_from(block_start).expect("block_start must be non-negative");
    let omp_block_stride = (block_size_usize / omp_num_threads) & !15usize;
    {
        let sa_ptr = SyncMutPtr::new(sa);
        run_rayon_with_threads(omp_num_threads, || {
            thread_state[..omp_num_threads]
                .par_iter_mut()
                .enumerate()
                .for_each(|(thread_num, state)| {
                    let relative_start = thread_num * omp_block_stride;
                    let size = if thread_num + 1 < omp_num_threads {
                        omp_block_stride
                    } else {
                        block_size_usize - relative_start
                    };
                    // SAFETY: each thread's prepare pass reads and writes only
                    // sa within its own sub-block, and those ranges are disjoint
                    // by construction of omp_block_stride. This is the invariant
                    // the C original relies on inside `#pragma omp parallel`.
                    let start = block_start_usize + relative_start;
                    let sa = unsafe { sa_ptr.slice_mut(start..start + size) };
                    state.count = final_bwt_scan_left_to_right_8u_block_prepare(
                        t,
                        sa,
                        k,
                        &mut state.buckets,
                        &mut state.cache,
                        0,
                        size as FastSint,
                    );
                });
        });
    }

    for state in thread_state.iter_mut().take(omp_num_threads) {
        for (c, bucket) in induction_bucket.iter_mut().take(k_usize).enumerate() {
            let a = *bucket;
            let b = state.buckets[c];
            *bucket = a + b;
            state.buckets[c] = a;
        }
    }

    {
        let sa_ptr = SyncMutPtr::new(sa);
        run_rayon_with_threads(omp_num_threads, || {
            thread_state[..omp_num_threads]
                .par_iter_mut()
                .for_each(|state| {
                    // SAFETY: each thread writes only to sa positions drawn from
                    // its own state.buckets, which the serial merge above
                    // partitioned so distinct threads produce disjoint positions.
                    unsafe {
                        final_order_scan_left_to_right_8u_block_place(
                            &sa_ptr,
                            &mut state.buckets,
                            &state.cache,
                            state.count,
                        );
                    }
                });
        });
    }
}

/// Internal helper: final bwt aux scan left to right 8u block (OpenMP variant).
fn final_bwt_aux_scan_left_to_right_8u_block_omp(
    t: &[u8],
    sa: &mut [SaSint],
    k: SaSint,
    rm: SaSint,
    i_out: &mut [SaSint],
    induction_bucket: &mut [SaSint],
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    if block_size <= 0 {
        return;
    }

    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let omp_num_threads = if threads > 1 && block_size_usize >= 64 * k_usize.max(256) {
        usize::try_from(threads)
            .expect("threads must be non-negative")
            .min(thread_state.len())
            .max(1)
    } else {
        1
    };

    if omp_num_threads == 1 {
        final_bwt_aux_scan_left_to_right_8u(
            t,
            sa,
            rm,
            i_out,
            induction_bucket,
            block_start,
            block_size,
        );
        return;
    }

    let block_start_usize = usize::try_from(block_start).expect("block_start must be non-negative");
    let omp_block_stride = (block_size_usize / omp_num_threads) & !15usize;
    {
        let sa_ptr = SyncMutPtr::new(sa);
        run_rayon_with_threads(omp_num_threads, || {
            thread_state[..omp_num_threads]
                .par_iter_mut()
                .enumerate()
                .for_each(|(thread_num, state)| {
                    let relative_start = thread_num * omp_block_stride;
                    let size = if thread_num + 1 < omp_num_threads {
                        omp_block_stride
                    } else {
                        block_size_usize - relative_start
                    };
                    // SAFETY: each thread's prepare pass reads and writes only
                    // sa within its own sub-block, and those ranges are disjoint
                    // by construction of omp_block_stride. This is the invariant
                    // the C original relies on inside `#pragma omp parallel`.
                    let start = block_start_usize + relative_start;
                    let sa = unsafe { sa_ptr.slice_mut(start..start + size) };
                    state.count = final_bwt_scan_left_to_right_8u_block_prepare(
                        t,
                        sa,
                        k,
                        &mut state.buckets,
                        &mut state.cache,
                        0,
                        size as FastSint,
                    );
                });
        });
    }

    for state in thread_state.iter_mut().take(omp_num_threads) {
        for (c, bucket) in induction_bucket.iter_mut().take(k_usize).enumerate() {
            let a = *bucket;
            let b = state.buckets[c];
            *bucket = a + b;
            state.buckets[c] = a;
        }
    }

    {
        let sa_ptr = SyncMutPtr::new(sa);
        let i_out_ptr = SyncMutPtr::new(i_out);
        run_rayon_with_threads(omp_num_threads, || {
            thread_state[..omp_num_threads]
                .par_iter_mut()
                .for_each(|state| {
                    // SAFETY: each thread writes only to sa positions drawn from
                    // its own state.buckets, which the serial merge above
                    // partitioned so distinct threads produce disjoint positions.
                    // i_out is written only at index p / (rm + 1) for
                    // suffix positions p distinct across threads.
                    unsafe {
                        final_bwt_aux_scan_left_to_right_8u_block_place(
                            &sa_ptr,
                            rm,
                            &i_out_ptr,
                            &mut state.buckets,
                            &state.cache,
                            state.count,
                        );
                    }
                });
        });
    }
}

/// Internal helper: final sorting scan left to right 8u block (OpenMP variant).
fn final_sorting_scan_left_to_right_8u_block_omp(
    t: &[u8],
    sa: &mut [SaSint],
    k: SaSint,
    induction_bucket: &mut [SaSint],
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    if block_size <= 0 {
        return;
    }

    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let omp_num_threads = if threads > 1 && block_size_usize >= 64 * k_usize.max(256) {
        usize::try_from(threads)
            .expect("threads must be non-negative")
            .min(thread_state.len())
            .max(1)
    } else {
        1
    };

    if omp_num_threads == 1 {
        final_sorting_scan_left_to_right_8u(t, sa, induction_bucket, block_start, block_size);
        return;
    }

    let omp_block_stride = (block_size_usize / omp_num_threads) & !15usize;
    {
        let sa_ptr = SyncMutPtr::new(sa);
        let state_ptr = SyncMutPtr::new(thread_state);
        for_each_thread(omp_num_threads, |thread_num| {
            let relative_start = thread_num * omp_block_stride;
            let size = if thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                block_size_usize - relative_start
            };
            // SAFETY: each worker mutates one ThreadState slot and its
            // matching SA subrange, following the upstream OpenMP
            // block partitioning.
            let start = block_start as usize + relative_start;
            let sa = unsafe { sa_ptr.slice_mut(start..start + size) };
            // SAFETY: this worker owns the corresponding thread state.
            let state = &mut unsafe { state_ptr.slice_mut(thread_num..thread_num + 1) }[0];
            state.count = final_sorting_scan_left_to_right_8u_block_prepare(
                t,
                sa,
                k,
                &mut state.buckets,
                &mut state.cache,
                0,
                size as FastSint,
            );
        });
    }

    for state in thread_state.iter_mut().take(omp_num_threads) {
        for (c, bucket) in induction_bucket.iter_mut().take(k_usize).enumerate() {
            let a = *bucket;
            let b = state.buckets[c];
            *bucket = a + b;
            state.buckets[c] = a;
        }
    }

    {
        let sa_ptr = SyncMutPtr::new(sa);
        let state_ptr = SyncMutPtr::new(thread_state);
        for_each_thread(omp_num_threads, |thread_num| {
            // SAFETY: bucket prefixing assigns disjoint SA slots to
            // each thread's cache entries, matching the C OpenMP
            // barrier before placement.
            // SAFETY: this worker owns the corresponding thread state.
            let state = &mut unsafe { state_ptr.slice_mut(thread_num..thread_num + 1) }[0];
            // SAFETY: serial bucket merging assigns exclusive SA destinations.
            unsafe {
                final_order_scan_left_to_right_8u_block_place(
                    &sa_ptr,
                    &mut state.buckets,
                    &state.cache,
                    state.count,
                );
            }
        });
    }
}

/// Internal helper: final sorting scan left to right 32s block (OpenMP variant).
fn final_sorting_scan_left_to_right_32s_block_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    buckets: &mut [SaSint],
    cache: &mut [ThreadCache],
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
) {
    if threads <= 1 || block_size < 16_384 {
        final_sorting_scan_left_to_right_32s(t, sa, buckets, block_start, block_size);
        return;
    }

    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let threads_usize = usize::try_from(threads.max(1)).expect("threads must be positive");
    let omp_num_threads = threads_usize.min(block_size_usize);
    let omp_block_stride = (block_size_usize / omp_num_threads) & !15usize;
    if omp_num_threads <= 1 || omp_block_stride == 0 {
        final_sorting_scan_left_to_right_32s(t, sa, buckets, block_start, block_size);
        return;
    }
    {
        let sa_ptr = SyncMutPtr::new(sa);
        let cache_ptr = SyncMutPtr::new(cache);
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_start = omp_thread_num * omp_block_stride;
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                block_size_usize - omp_block_start
            };
            // SAFETY: each worker gathers a disjoint SA range into the
            // matching disjoint cache range. The full cache remains
            // block-relative for the later serial sort stage.
            let sa_start = block_start as usize + omp_block_start;
            let sa = unsafe { sa_ptr.slice_mut(sa_start..sa_start + omp_block_size) };
            let cache =
                unsafe { cache_ptr.slice_mut(omp_block_start..omp_block_start + omp_block_size) };
            final_sorting_scan_32s_block_gather::<false>(
                t,
                sa,
                cache,
                0,
                omp_block_size as FastSint,
            );
        });
    }
    final_sorting_scan_32s_block_walk::<false>(t, buckets, cache, block_start, block_size);
    // SAFETY: the serial walk assigned each active entry a distinct slot
    // using non-overlapping bucket ranges.
    unsafe { place_final_32s(sa, &cache[..block_size_usize], omp_block_stride) };
}

/// Internal helper: final bwt scan left to right 8u (OpenMP variant).
fn final_bwt_scan_left_to_right_8u_omp(
    t: &[u8],
    sa: &mut [SaSint],
    n: FastSint,
    k: SaSint,
    induction_bucket: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let last = n_usize - 1;
    let bucket = t[last] as usize;
    let slot = usize::try_from(induction_bucket[bucket]).expect("bucket slot must be non-negative");
    sa[slot] =
        (n as SaSint - 1) | ((usize::from(t[last - 1] < t[last]) as SaSint) << (SAINT_BIT - 1));
    induction_bucket[bucket] += 1;

    if threads == 1 || n < 65_536 {
        final_bwt_scan_left_to_right_8u(t, sa, induction_bucket, 0, n);
        return;
    }

    let mut block_start = 0usize;
    while block_start < n_usize {
        if sa[block_start] == 0 {
            block_start += 1;
            block_start += empty_prefix(&sa[block_start..n_usize]);
        } else {
            let threads_usize = usize::try_from(threads)
                .expect("threads must be non-negative")
                .min(thread_state.len())
                .max(1);
            let max_span = threads_usize
                * cache_limit(threads_usize)
                    .saturating_sub(16 * threads_usize)
                    .max(1);
            let block_max_end = (block_start + max_span).min(n_usize);
            let block_end = forward_block_end(
                sa,
                &induction_bucket[..k as usize],
                block_start,
                block_max_end,
            );
            let size = block_end - block_start;

            if size < 32 {
                final_bwt_scan_left_to_right_8u(
                    t,
                    sa,
                    induction_bucket,
                    block_start as FastSint,
                    size as FastSint,
                );
            } else {
                final_bwt_scan_left_to_right_8u_block_omp(
                    t,
                    sa,
                    k,
                    induction_bucket,
                    block_start as FastSint,
                    size as FastSint,
                    threads,
                    thread_state,
                );
            }
            block_start = block_end;
        }
    }
}

/// Internal helper: final bwt aux scan left to right 8u (OpenMP variant).
fn final_bwt_aux_scan_left_to_right_8u_omp(
    t: &[u8],
    sa: &mut [SaSint],
    n: FastSint,
    k: SaSint,
    rm: SaSint,
    i_out: &mut [SaSint],
    induction_bucket: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let last = n_usize - 1;
    let bucket = t[last] as usize;
    let slot = usize::try_from(induction_bucket[bucket]).expect("bucket slot must be non-negative");
    sa[slot] =
        (n as SaSint - 1) | ((usize::from(t[last - 1] < t[last]) as SaSint) << (SAINT_BIT - 1));
    induction_bucket[bucket] += 1;
    if (((n as SaSint) - 1) & rm) == 0 {
        i_out[last / usize::try_from(rm + 1).expect("rm must allow positive step")] =
            induction_bucket[bucket];
    }

    if threads == 1 || n < 65_536 {
        final_bwt_aux_scan_left_to_right_8u(t, sa, rm, i_out, induction_bucket, 0, n);
        return;
    }

    let mut block_start = 0usize;
    while block_start < n_usize {
        if sa[block_start] == 0 {
            block_start += 1;
            block_start += empty_prefix(&sa[block_start..n_usize]);
        } else {
            let threads_usize = usize::try_from(threads)
                .expect("threads must be non-negative")
                .min(thread_state.len())
                .max(1);
            let max_span = threads_usize
                * cache_limit(threads_usize)
                    .saturating_sub(16 * threads_usize)
                    .max(1);
            let block_max_end = (block_start + max_span).min(n_usize);
            let block_end = forward_block_end(
                sa,
                &induction_bucket[..k as usize],
                block_start,
                block_max_end,
            );
            let size = block_end - block_start;

            if size < 32 {
                final_bwt_aux_scan_left_to_right_8u(
                    t,
                    sa,
                    rm,
                    i_out,
                    induction_bucket,
                    block_start as FastSint,
                    size as FastSint,
                );
            } else {
                final_bwt_aux_scan_left_to_right_8u_block_omp(
                    t,
                    sa,
                    k,
                    rm,
                    i_out,
                    induction_bucket,
                    block_start as FastSint,
                    size as FastSint,
                    threads,
                    thread_state,
                );
            }
            block_start = block_end;
        }
    }
}

/// Internal helper: final sorting scan left to right 8u (OpenMP variant).
fn final_sorting_scan_left_to_right_8u_omp(
    t: &[u8],
    sa: &mut [SaSint],
    n: FastSint,
    k: SaSint,
    induction_bucket: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let last = n_usize - 1;
    let bucket = t[last] as usize;
    let slot = usize::try_from(induction_bucket[bucket]).expect("bucket slot must be non-negative");
    sa[slot] =
        (n as SaSint - 1) | ((usize::from(t[last - 1] < t[last]) as SaSint) << (SAINT_BIT - 1));
    induction_bucket[bucket] += 1;

    if threads == 1 || n < 65_536 {
        final_sorting_scan_left_to_right_8u(t, sa, induction_bucket, 0, n);
        return;
    }

    let mut block_start = 0usize;
    while block_start < n_usize {
        if sa[block_start] == 0 {
            block_start += 1;
            block_start += empty_prefix(&sa[block_start..n_usize]);
        } else {
            let threads_usize = usize::try_from(threads)
                .expect("threads must be non-negative")
                .min(thread_state.len())
                .max(1);
            let max_span = threads_usize
                * cache_limit(threads_usize)
                    .saturating_sub(16 * threads_usize)
                    .max(1);
            let block_max_end = (block_start + max_span).min(n_usize);
            let block_end = forward_block_end(
                sa,
                &induction_bucket[..k as usize],
                block_start,
                block_max_end,
            );
            let size = block_end - block_start;

            if size < 32 {
                final_sorting_scan_left_to_right_8u(
                    t,
                    sa,
                    induction_bucket,
                    block_start as FastSint,
                    size as FastSint,
                );
            } else {
                final_sorting_scan_left_to_right_8u_block_omp(
                    t,
                    sa,
                    k,
                    induction_bucket,
                    block_start as FastSint,
                    size as FastSint,
                    threads,
                    thread_state,
                );
            }
            block_start = block_end;
        }
    }
}

/// Internal helper: final sorting scan left to right 32s (OpenMP variant).
fn final_sorting_scan_left_to_right_32s_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    induction_bucket: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let last = n_usize - 1;
    let bucket = usize::try_from(t[last]).expect("bucket symbol must be non-negative");
    let slot = usize::try_from(induction_bucket[bucket]).expect("bucket slot must be non-negative");
    sa[slot] = (n - 1) | ((usize::from(t[last - 1] < t[last]) as SaSint) << (SAINT_BIT - 1));
    induction_bucket[bucket] += 1;

    if threads == 1 || n < 65_536 {
        final_sorting_scan_left_to_right_32s(t, sa, induction_bucket, 0, n as FastSint);
        return;
    }

    if thread_state.is_empty() {
        final_sorting_scan_left_to_right_32s(t, sa, induction_bucket, 0, n as FastSint);
        return;
    }

    let threads_usize = usize::try_from(threads)
        .expect("threads must be non-negative")
        .max(1);
    let mut cache = vec![ThreadCache::default(); threads_usize * FINAL_BLOCK_32S];
    let mut block_start = 0usize;
    while block_start < n_usize {
        let block_end = (block_start + threads_usize * FINAL_BLOCK_32S).min(n_usize);
        final_sorting_scan_left_to_right_32s_block_omp(
            t,
            sa,
            induction_bucket,
            &mut cache,
            block_start as FastSint,
            (block_end - block_start) as FastSint,
            threads,
        );
        block_start = block_end;
    }
}

/// Internal helper: final bwt scan right to left 8u.
fn final_bwt_scan_right_to_left_8u(
    t: &[u8],
    sa: &mut [SaSint],
    induction_bucket: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> SaSint {
    if omp_block_size <= 0 {
        return -1;
    }

    let mut index = -1;

    let start =
        usize::try_from(omp_block_start).expect("omp_block_start must be non-negative") as FastSint;
    let mut i = omp_block_start + omp_block_size - 1;
    let mut j = start + 1;
    while i >= j {
        let i0 = usize::try_from(i).expect("loop index must be non-negative");
        let i1 = usize::try_from(i - 1).expect("loop index must be non-negative");

        let mut p0 = sa[i0];
        if p0 == 0 {
            index = i0 as SaSint;
        }
        sa[i0] = p0 & SAINT_MAX;
        if p0 > 0 {
            p0 -= 1;
            let p0_usize = usize::try_from(p0).expect("suffix index must be non-negative");
            let c0 = t[p0_usize - usize::from(p0 > 0)] as SaSint;
            let c1 = t[p0_usize] as SaSint;
            sa[i0] = c1;
            induction_bucket[c1 as usize] -= 1;
            let slot = usize::try_from(induction_bucket[c1 as usize])
                .expect("bucket slot must be non-negative");
            let marked = c0 | SAINT_MIN;
            sa[slot] = if c0 <= c1 { p0 } else { marked };
        }

        let mut p1 = sa[i1];
        if p1 == 0 {
            index = i1 as SaSint;
        }
        sa[i1] = p1 & SAINT_MAX;
        if p1 > 0 {
            p1 -= 1;
            let p1_usize = usize::try_from(p1).expect("suffix index must be non-negative");
            let c0 = t[p1_usize - usize::from(p1 > 0)] as SaSint;
            let c1 = t[p1_usize] as SaSint;
            sa[i1] = c1;
            induction_bucket[c1 as usize] -= 1;
            let slot = usize::try_from(induction_bucket[c1 as usize])
                .expect("bucket slot must be non-negative");
            let marked = c0 | SAINT_MIN;
            sa[slot] = if c0 <= c1 { p1 } else { marked };
        }

        i -= 2;
    }

    j -= 1;
    while i >= j {
        let idx = usize::try_from(i).expect("loop index must be non-negative");
        let mut p = sa[idx];
        if p == 0 {
            index = idx as SaSint;
        }
        sa[idx] = p & SAINT_MAX;
        if p > 0 {
            p -= 1;
            let p_usize = usize::try_from(p).expect("suffix index must be non-negative");
            let c0 = t[p_usize - usize::from(p > 0)] as SaSint;
            let c1 = t[p_usize] as SaSint;
            sa[idx] = c1;
            induction_bucket[c1 as usize] -= 1;
            let slot = usize::try_from(induction_bucket[c1 as usize])
                .expect("bucket slot must be non-negative");
            let marked = c0 | SAINT_MIN;
            sa[slot] = if c0 <= c1 { p } else { marked };
        }

        i -= 1;
    }

    index
}

/// Internal helper: final bwt aux scan right to left 8u.
fn final_bwt_aux_scan_right_to_left_8u(
    t: &[u8],
    sa: &mut [SaSint],
    rm: SaSint,
    i_out: &mut [SaSint],
    induction_bucket: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }

    let start =
        usize::try_from(omp_block_start).expect("omp_block_start must be non-negative") as FastSint;
    let mut i = omp_block_start + omp_block_size - 1;
    let mut j = start + 1;
    while i >= j {
        let i0 = usize::try_from(i).expect("loop index must be non-negative");
        let i1 = usize::try_from(i - 1).expect("loop index must be non-negative");

        let mut p0 = sa[i0];
        sa[i0] = p0 & SAINT_MAX;
        if p0 > 0 {
            p0 -= 1;
            let p0_usize = usize::try_from(p0).expect("suffix index must be non-negative");
            let c0 = t[p0_usize - usize::from(p0 > 0)] as SaSint;
            let c1 = t[p0_usize] as SaSint;
            sa[i0] = c1;
            induction_bucket[c1 as usize] -= 1;
            let slot = usize::try_from(induction_bucket[c1 as usize])
                .expect("bucket slot must be non-negative");
            let marked = c0 | SAINT_MIN;
            sa[slot] = if c0 <= c1 { p0 } else { marked };
            if (p0 & rm) == 0 {
                let out_idx =
                    usize::try_from(p0 / (rm + 1)).expect("sample index must be non-negative");
                i_out[out_idx] = induction_bucket[t[p0_usize] as usize] + 1;
            }
        }

        let mut p1 = sa[i1];
        sa[i1] = p1 & SAINT_MAX;
        if p1 > 0 {
            p1 -= 1;
            let p1_usize = usize::try_from(p1).expect("suffix index must be non-negative");
            let c0 = t[p1_usize - usize::from(p1 > 0)] as SaSint;
            let c1 = t[p1_usize] as SaSint;
            sa[i1] = c1;
            induction_bucket[c1 as usize] -= 1;
            let slot = usize::try_from(induction_bucket[c1 as usize])
                .expect("bucket slot must be non-negative");
            let marked = c0 | SAINT_MIN;
            sa[slot] = if c0 <= c1 { p1 } else { marked };
            if (p1 & rm) == 0 {
                let out_idx =
                    usize::try_from(p1 / (rm + 1)).expect("sample index must be non-negative");
                i_out[out_idx] = induction_bucket[t[p1_usize] as usize] + 1;
            }
        }

        i -= 2;
    }

    j -= 1;
    while i >= j {
        let idx = usize::try_from(i).expect("loop index must be non-negative");
        let mut p = sa[idx];
        sa[idx] = p & SAINT_MAX;
        if p > 0 {
            p -= 1;
            let p_usize = usize::try_from(p).expect("suffix index must be non-negative");
            let c0 = t[p_usize - usize::from(p > 0)] as SaSint;
            let c1 = t[p_usize] as SaSint;
            sa[idx] = c1;
            induction_bucket[c1 as usize] -= 1;
            let slot = usize::try_from(induction_bucket[c1 as usize])
                .expect("bucket slot must be non-negative");
            let marked = c0 | SAINT_MIN;
            sa[slot] = if c0 <= c1 { p } else { marked };
            if (p & rm) == 0 {
                let out_idx =
                    usize::try_from(p / (rm + 1)).expect("sample index must be non-negative");
                i_out[out_idx] = induction_bucket[t[p_usize] as usize] + 1;
            }
        }

        i -= 1;
    }
}

/// Internal helper: final sorting scan right to left 8u.
fn final_sorting_scan_right_to_left_8u(
    t: &[u8],
    sa: &mut [SaSint],
    induction_bucket: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }

    let prefetch_distance = 64usize;
    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    // Checked once so the look-ahead reads in the loop below do not have to be.
    assert!(
        start + size <= sa.len(),
        "block must lie inside the suffix array"
    );
    let mut i = start + size - 1;
    let mut j = start + prefetch_distance + 3;

    let sa_ptr = sa.as_ptr();
    let t_ptr = t.as_ptr();
    while i >= j {
        libsais_prefetchw(sa_ptr.wrapping_add(i.wrapping_sub(2 * prefetch_distance)));
        // Look ahead four positions, then induce in order. Each write
        // can change the suffix read by the very next lane.
        for lane in 0..4 {
            let suffix = sa[i - prefetch_distance - lane].max(2) as usize;
            libsais_prefetchr(t_ptr.wrapping_add(suffix - 1));
            libsais_prefetchr(t_ptr.wrapping_add(suffix - 2));
        }
        for lane in 0..4 {
            let mut p = sa[i - lane];
            sa[i - lane] = p & SAINT_MAX;
            if p > 0 {
                p -= 1;
                let p_usize = p as usize;
                let bucket = t[p_usize] as usize;
                induction_bucket[bucket] -= 1;
                let slot = induction_bucket[bucket] as usize;
                sa[slot] = p
                    | ((usize::from(t[p_usize - usize::from(p > 0)] > t[p_usize]) as SaSint)
                        << (SAINT_BIT - 1));
            }
        }
        i -= 4;
    }

    j -= prefetch_distance + 3;
    while i >= j {
        let mut p = sa[i];
        sa[i] = p & SAINT_MAX;
        if p > 0 {
            p -= 1;
            let p_usize = p as usize;
            let bucket = t[p_usize] as usize;
            induction_bucket[bucket] -= 1;
            let slot = induction_bucket[bucket] as usize;
            sa[slot] = p
                | ((usize::from(t[p_usize - usize::from(p > 0)] > t[p_usize]) as SaSint)
                    << (SAINT_BIT - 1));
        }

        if i == 0 {
            break;
        }
        i -= 1;
    }
}

/// Internal helper: final gsa scan right to left 8u.
fn final_gsa_scan_right_to_left_8u(
    t: &[u8],
    sa: &mut [SaSint],
    induction_bucket: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }

    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let mut i = start + size;
    while i > start {
        i -= 1;
        let mut p = sa[i];
        sa[i] = p & SAINT_MAX;
        if p > 0 {
            let p_usize = usize::try_from(p).expect("suffix index must be non-negative");
            if t[p_usize - 1] > 0 {
                p -= 1;
                let bucket =
                    t[usize::try_from(p).expect("suffix index must be non-negative")] as usize;
                induction_bucket[bucket] -= 1;
                let slot = usize::try_from(induction_bucket[bucket])
                    .expect("bucket slot must be non-negative");
                let p_usize = usize::try_from(p).expect("suffix index must be non-negative");
                sa[slot] = p
                    | ((usize::from(t[p_usize - usize::from(p > 0)] > t[p_usize]) as SaSint)
                        << (SAINT_BIT - 1));
            }
        }
    }
}

/// Internal helper: final sorting scan right to left 32s.
fn final_sorting_scan_right_to_left_32s(
    t: &[SaSint],
    sa: &mut [SaSint],
    induction_bucket: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }

    let prefetch_distance: FastSint = 64;
    // Checked once so the look-ahead reads in the loop below do not have to be.
    assert!(
        (omp_block_start + omp_block_size) as usize <= sa.len(),
        "block must lie inside the suffix array"
    );
    let mut i = omp_block_start + omp_block_size - 1;
    let mut j = omp_block_start + 2 * prefetch_distance + 3;

    let sa_ptr = sa.as_ptr();
    let t_ptr = t.as_ptr();
    let prefetch_distance_us = prefetch_distance as usize;
    while i >= j {
        let i_us = i as usize;
        libsais_prefetchw(sa_ptr.wrapping_add(i_us.wrapping_sub(3 * prefetch_distance_us)));
        // Fetch the text first, then its corresponding bucket one
        // prefetch interval later. Empty slots use a fixed text address.
        for lane in 0..4 {
            let far = sa[i_us - 2 * prefetch_distance_us - lane].max(1) as usize;
            libsais_prefetchr(t_ptr.wrapping_add(far - 1));
            let near = sa[i_us - prefetch_distance_us - lane].max(1) as usize;
            if let Some(&symbol) = t.get(near - 1) {
                libsais_prefetchw(induction_bucket.as_ptr().wrapping_add(symbol as usize));
                libsais_prefetchr(t_ptr.wrapping_add(near).wrapping_sub(2));
            }
        }
        for lane in 0..4 {
            let iu = i_us - lane;
            let mut p = sa[iu];
            sa[iu] = p & SAINT_MAX;
            if p > 0 {
                p -= 1;
                let pu = p as usize;
                let bucket = t[pu] as usize;
                induction_bucket[bucket] -= 1;
                let slot = induction_bucket[bucket] as usize;
                sa[slot] = p
                    | ((usize::from(t[pu - usize::from(p > 0)] > t[pu]) as SaSint)
                        << (SAINT_BIT - 1));
            }
        }
        i -= 4;
    }

    j -= 2 * prefetch_distance + 3;
    while i >= j {
        let iu = i as usize;
        let mut p = sa[iu];
        sa[iu] = p & SAINT_MAX;
        if p > 0 {
            p -= 1;
            let pu = p as usize;
            let bucket = t[pu] as usize;
            induction_bucket[bucket] -= 1;
            let slot = induction_bucket[bucket] as usize;
            sa[slot] = p
                | ((usize::from(t[pu - usize::from(p > 0)] > t[pu]) as SaSint) << (SAINT_BIT - 1));
        }
        i -= 1;
    }
}

/// Internal helper: final bwt scan right to left 8u block prepare.
fn final_bwt_scan_right_to_left_8u_block_prepare(
    t: &[u8],
    sa: &mut [SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> FastSint {
    if omp_block_size <= 0 {
        return 0;
    }
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    buckets[..k_usize].fill(0);
    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let mut count = 0usize;
    let mut i = start + size;
    while i > start {
        i -= 1;
        let mut p = sa[i];
        sa[i] = p & SAINT_MAX;
        if p > 0 {
            p -= 1;
            let p_usize = usize::try_from(p).expect("suffix index must be non-negative");
            let c0 = t[p_usize - usize::from(p > 0)] as SaSint;
            let c1 = t[p_usize] as SaSint;
            sa[i] = c1;
            buckets[c1 as usize] += 1;
            cache[count].symbol = c1;
            cache[count].index = if c0 <= c1 { p } else { c0 | SAINT_MIN };
            count += 1;
        }
    }
    count as FastSint
}

/// Internal helper: final bwt aux scan right to left 8u block prepare.
fn final_bwt_aux_scan_right_to_left_8u_block_prepare(
    t: &[u8],
    sa: &mut [SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> FastSint {
    if omp_block_size <= 0 {
        return 0;
    }
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    buckets[..k_usize].fill(0);
    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let mut count = 0usize;
    let mut i = start + size;
    while i > start {
        i -= 1;
        let mut p = sa[i];
        sa[i] = p & SAINT_MAX;
        if p > 0 {
            p -= 1;
            let p_usize = usize::try_from(p).expect("suffix index must be non-negative");
            let c0 = t[p_usize - usize::from(p > 0)] as SaSint;
            let c1 = t[p_usize] as SaSint;
            sa[i] = c1;
            buckets[c1 as usize] += 1;
            cache[count].symbol = c1;
            cache[count].index = if c0 <= c1 { p } else { c0 | SAINT_MIN };
            cache[count + 1].index = p;
            count += 2;
        }
    }
    count as FastSint
}

/// Internal helper: final sorting scan right to left 8u block prepare.
fn final_sorting_scan_right_to_left_8u_block_prepare(
    t: &[u8],
    sa: &mut [SaSint],
    k: SaSint,
    buckets: &mut [SaSint],
    cache: &mut [ThreadCache],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> FastSint {
    assert!(cache.len() as FastSint >= omp_block_size);
    if omp_block_size <= 0 {
        return 0;
    }

    let k_usize = usize::try_from(k).expect("k must be non-negative");
    buckets[..k_usize].fill(0);

    let prefetch_distance = 64usize;
    let start =
        usize::try_from(omp_block_start).expect("omp_block_start must be non-negative") as FastSint;
    let start_us = start as usize;
    let mut i = omp_block_start + omp_block_size - 1;
    let mut count = 0usize;

    let sa_ptr = sa.as_mut_ptr();
    let t_ptr = t.as_ptr();
    let buckets_ptr = buckets.as_mut_ptr();
    let cache_ptr = cache.as_mut_ptr();
    let j_pf = (start_us + prefetch_distance + 1) as FastSint;
    // SAFETY: The suffix-array algorithm only stores positive suffix positions
    // within T for entries processed here. Buckets are indexed by byte symbols
    // below k, and cache has at least one entry per block position.
    unsafe {
        while i >= j_pf {
            let i0 = i as usize;
            let i1 = (i - 1) as usize;

            libsais_prefetchw(sa_ptr.wrapping_add(i0.wrapping_sub(2 * prefetch_distance)));
            let s0 = *sa_ptr.add(i0 - prefetch_distance);
            let ts0 = if s0 > 0 { s0 as usize } else { 2 };
            libsais_prefetchr(t_ptr.wrapping_add(ts0).wrapping_sub(1));
            libsais_prefetchr(t_ptr.wrapping_add(ts0).wrapping_sub(2));
            let s1 = *sa_ptr.add(i0 - prefetch_distance - 1);
            let ts1 = if s1 > 0 { s1 as usize } else { 2 };
            libsais_prefetchr(t_ptr.wrapping_add(ts1).wrapping_sub(1));
            libsais_prefetchr(t_ptr.wrapping_add(ts1).wrapping_sub(2));

            let mut p0 = *sa_ptr.add(i0);
            *sa_ptr.add(i0) = p0 & SAINT_MAX;
            if p0 > 0 {
                p0 -= 1;
                let p0_usize = p0 as usize;
                let c0 = *t_ptr.add(p0_usize) as SaSint;
                *buckets_ptr.add(c0 as usize) += 1;
                let entry = cache_ptr.add(count);
                (*entry).symbol = c0;
                (*entry).index = p0
                    | ((usize::from(
                        *t_ptr.add(p0_usize - usize::from(p0 > 0)) > *t_ptr.add(p0_usize),
                    ) as SaSint)
                        << (SAINT_BIT - 1));
                count += 1;
            }

            let mut p1 = *sa_ptr.add(i1);
            *sa_ptr.add(i1) = p1 & SAINT_MAX;
            if p1 > 0 {
                p1 -= 1;
                let p1_usize = p1 as usize;
                let c1 = *t_ptr.add(p1_usize) as SaSint;
                *buckets_ptr.add(c1 as usize) += 1;
                let entry = cache_ptr.add(count);
                (*entry).symbol = c1;
                (*entry).index = p1
                    | ((usize::from(
                        *t_ptr.add(p1_usize - usize::from(p1 > 0)) > *t_ptr.add(p1_usize),
                    ) as SaSint)
                        << (SAINT_BIT - 1));
                count += 1;
            }

            i -= 2;
        }

        while i >= start {
            let idx = i as usize;
            let mut p = *sa_ptr.add(idx);
            *sa_ptr.add(idx) = p & SAINT_MAX;
            if p > 0 {
                p -= 1;
                let p_usize = p as usize;
                let c = *t_ptr.add(p_usize) as SaSint;
                *buckets_ptr.add(c as usize) += 1;
                let entry = cache_ptr.add(count);
                (*entry).symbol = c;
                (*entry).index = p
                    | ((usize::from(*t_ptr.add(p_usize - usize::from(p > 0)) > *t_ptr.add(p_usize))
                        as SaSint)
                        << (SAINT_BIT - 1));
                count += 1;
            }

            if i == 0 {
                break;
            }
            i -= 1;
        }
    }

    count as FastSint
}

/// Internal helper: final order scan right to left 8u block place.
// SAFETY requirement: bucket offsets assign valid, exclusive destinations.
unsafe fn final_order_scan_right_to_left_8u_block_place(
    sa: &SyncMutPtr<'_, SaSint>,
    buckets: &mut [SaSint],
    cache: &[ThreadCache],
    count: FastSint,
) {
    if count <= 0 {
        return;
    }
    let count_usize = usize::try_from(count).expect("count must be non-negative");
    // A worker can have only one or two live entries even in a large
    // block. Only the counted prefix belongs to this placement pass.
    for entry in &cache[..count_usize] {
        let end = &mut buckets[entry.symbol as usize];
        *end -= 1;
        // SAFETY: the reverse prefix sum reserves exactly this worker's
        // count for each symbol. Each decrement consumes one such slot.
        unsafe { sa.write(*end as usize, entry.index) };
    }
}

/// Internal helper: final gsa scan right to left 8u block place.
// SAFETY requirement: bucket allocation assigns exclusive destinations to
// this worker, and every sampled index belongs to this worker.
unsafe fn final_gsa_scan_right_to_left_8u_block_place(
    sa: &SyncMutPtr<'_, SaSint>,
    buckets: &mut [SaSint],
    cache: &[ThreadCache],
    count: FastSint,
) {
    if count <= 0 {
        return;
    }
    let count_usize = usize::try_from(count).expect("count must be non-negative");
    for entry in &cache[..count_usize] {
        if entry.symbol > 0 {
            let symbol = usize::try_from(entry.symbol).expect("cache symbol must be non-negative");
            buckets[symbol] -= 1;
            let slot = usize::try_from(buckets[symbol]).expect("bucket slot must be non-negative");
            unsafe { sa.write(slot, entry.index) };
        }
    }
}

/// Internal helper: final bwt aux scan right to left 8u block place.
// SAFETY requirement: bucket allocation assigns exclusive destinations to
// this worker, and every sampled index belongs to this worker.
unsafe fn final_bwt_aux_scan_right_to_left_8u_block_place(
    sa: &SyncMutPtr<'_, SaSint>,
    rm: SaSint,
    i_out: &SyncMutPtr<'_, SaSint>,
    buckets: &mut [SaSint],
    cache: &[ThreadCache],
    count: FastSint,
) {
    if count <= 0 {
        return;
    }
    let count_usize = usize::try_from(count).expect("count must be non-negative");
    let mut i = 0usize;
    while i < count_usize {
        let symbol = usize::try_from(cache[i].symbol).expect("cache symbol must be non-negative");
        buckets[symbol] -= 1;
        let slot = usize::try_from(buckets[symbol]).expect("bucket slot must be non-negative");
        unsafe { sa.write(slot, cache[i].index) };
        if (cache[i + 1].index & rm) == 0 {
            let sample_index = usize::try_from((cache[i + 1].index & SAINT_MAX) / (rm + 1))
                .expect("sample index must be non-negative");
            unsafe { i_out.write(sample_index, buckets[symbol] + 1) };
        }
        i += 2;
    }
}

/// Internal helper: final bwt scan right to left 8u block (OpenMP variant).
fn final_bwt_scan_right_to_left_8u_block_omp(
    t: &[u8],
    sa: &mut [SaSint],
    k: SaSint,
    induction_bucket: &mut [SaSint],
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    if block_size <= 0 {
        return;
    }
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let threads_usize = usize::try_from(threads.max(1)).expect("threads must be positive");
    let omp_num_threads = threads_usize.min(thread_state.len()).min(block_size_usize);
    if omp_num_threads <= 1 || block_size < 64 * k.max(256) as FastSint {
        let _ = final_bwt_scan_right_to_left_8u(t, sa, induction_bucket, block_start, block_size);
        return;
    }

    let omp_block_stride = (block_size_usize / omp_num_threads) & !15usize;
    for (omp_thread_num, state) in thread_state.iter_mut().take(omp_num_threads).enumerate() {
        let omp_block_start = omp_thread_num * omp_block_stride;
        let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
            omp_block_stride
        } else {
            block_size_usize - omp_block_start
        };
        state.count = final_bwt_scan_right_to_left_8u_block_prepare(
            t,
            sa,
            k,
            &mut state.buckets,
            &mut state.cache,
            block_start + omp_block_start as FastSint,
            omp_block_size as FastSint,
        );
    }
    for state in thread_state.iter_mut().take(omp_num_threads).rev() {
        for c in 0..k_usize {
            let a = induction_bucket[c];
            let b = state.buckets[c];
            induction_bucket[c] = a - b;
            state.buckets[c] = a;
        }
    }
    {
        let sa_ptr = SyncMutPtr::new(sa);
        let state_ptr = SyncMutPtr::new(thread_state);
        for_each_thread(omp_num_threads, |thread_num| {
            // SAFETY: bucket prefixing assigns disjoint SA slots to
            // each thread's cache entries, matching the C OpenMP
            // barrier before placement.
            // SAFETY: this worker owns the corresponding thread state.
            let state = &mut unsafe { state_ptr.slice_mut(thread_num..thread_num + 1) }[0];
            // SAFETY: serial bucket merging assigns exclusive SA destinations.
            unsafe {
                final_order_scan_right_to_left_8u_block_place(
                    &sa_ptr,
                    &mut state.buckets,
                    &state.cache,
                    state.count,
                );
            }
        });
    }
}

/// Internal helper: final bwt aux scan right to left 8u block (OpenMP variant).
fn final_bwt_aux_scan_right_to_left_8u_block_omp(
    t: &[u8],
    sa: &mut [SaSint],
    k: SaSint,
    rm: SaSint,
    i_out: &mut [SaSint],
    induction_bucket: &mut [SaSint],
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    if block_size <= 0 {
        return;
    }
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let threads_usize = usize::try_from(threads.max(1)).expect("threads must be positive");
    let omp_num_threads = threads_usize.min(thread_state.len()).min(block_size_usize);
    if omp_num_threads <= 1 || block_size < 64 * k.max(256) as FastSint {
        final_bwt_aux_scan_right_to_left_8u(
            t,
            sa,
            rm,
            i_out,
            induction_bucket,
            block_start,
            block_size,
        );
        return;
    }

    let omp_block_stride = (block_size_usize / omp_num_threads) & !15usize;
    {
        let sa_ptr = SyncMutPtr::new(sa);
        run_rayon_with_threads(omp_num_threads, || {
            thread_state[..omp_num_threads]
                .par_iter_mut()
                .enumerate()
                .for_each(|(omp_thread_num, state)| {
                    let omp_block_start = omp_thread_num * omp_block_stride;
                    let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                        omp_block_stride
                    } else {
                        block_size_usize - omp_block_start
                    };
                    // SAFETY: each thread's prepare pass reads and writes only
                    // sa within its own sub-block, and those ranges are disjoint
                    // by construction of omp_block_stride. This is the invariant
                    // the C original relies on inside `#pragma omp parallel`.
                    let start = block_start as usize + omp_block_start;
                    let sa = unsafe { sa_ptr.slice_mut(start..start + omp_block_size) };
                    state.count = final_bwt_aux_scan_right_to_left_8u_block_prepare(
                        t,
                        sa,
                        k,
                        &mut state.buckets,
                        &mut state.cache,
                        0,
                        omp_block_size as FastSint,
                    );
                });
        });
    }
    for state in thread_state.iter_mut().take(omp_num_threads).rev() {
        for c in 0..k_usize {
            let a = induction_bucket[c];
            let b = state.buckets[c];
            induction_bucket[c] = a - b;
            state.buckets[c] = a;
        }
    }
    {
        let sa_ptr = SyncMutPtr::new(sa);
        let i_out_ptr = SyncMutPtr::new(i_out);
        run_rayon_with_threads(omp_num_threads, || {
            thread_state[..omp_num_threads]
                .par_iter_mut()
                .for_each(|state| {
                    // SAFETY: each thread writes only to sa positions drawn from
                    // its own state.buckets, which the serial merge above
                    // partitioned so distinct threads produce disjoint positions.
                    // i_out is written only at index p / (rm + 1) for
                    // suffix positions p distinct across threads.
                    unsafe {
                        final_bwt_aux_scan_right_to_left_8u_block_place(
                            &sa_ptr,
                            rm,
                            &i_out_ptr,
                            &mut state.buckets,
                            &state.cache,
                            state.count,
                        );
                    }
                });
        });
    }
}

/// Internal helper: final sorting scan right to left 8u block (OpenMP variant).
fn final_sorting_scan_right_to_left_8u_block_omp(
    t: &[u8],
    sa: &mut [SaSint],
    k: SaSint,
    induction_bucket: &mut [SaSint],
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    if block_size <= 0 {
        return;
    }
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let threads_usize = usize::try_from(threads.max(1)).expect("threads must be positive");
    let omp_num_threads = threads_usize.min(thread_state.len()).min(block_size_usize);
    if omp_num_threads <= 1 || block_size < 64 * k.max(256) as FastSint {
        final_sorting_scan_right_to_left_8u(t, sa, induction_bucket, block_start, block_size);
        return;
    }

    let omp_block_stride = (block_size_usize / omp_num_threads) & !15usize;
    {
        let sa_ptr = SyncMutPtr::new(sa);
        let state_ptr = SyncMutPtr::new(thread_state);
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_start = omp_thread_num * omp_block_stride;
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                block_size_usize - omp_block_start
            };
            // SAFETY: each worker mutates one ThreadState slot and its
            // matching SA subrange, following the upstream OpenMP
            // block partitioning.
            let start = block_start as usize + omp_block_start;
            let sa = unsafe { sa_ptr.slice_mut(start..start + omp_block_size) };
            // SAFETY: this worker owns the corresponding thread state.
            let state = &mut unsafe { state_ptr.slice_mut(omp_thread_num..omp_thread_num + 1) }[0];
            state.count = final_sorting_scan_right_to_left_8u_block_prepare(
                t,
                sa,
                k,
                &mut state.buckets,
                &mut state.cache,
                0,
                omp_block_size as FastSint,
            );
        });
    }
    for state in thread_state.iter_mut().take(omp_num_threads).rev() {
        for c in 0..k_usize {
            let a = induction_bucket[c];
            let b = state.buckets[c];
            induction_bucket[c] = a - b;
            state.buckets[c] = a;
        }
    }
    let sa_ptr = SyncMutPtr::new(sa);
    thread_state[..omp_num_threads]
        .par_iter_mut()
        .for_each(|state| {
            // SAFETY: the reverse prefix sum above gave every worker a
            // disjoint interval in each bucket before any placement starts.
            unsafe {
                final_order_scan_right_to_left_8u_block_place(
                    &sa_ptr,
                    &mut state.buckets,
                    &state.cache,
                    state.count,
                );
            }
        });
}

/// Internal helper: final gsa scan right to left 8u block (OpenMP variant).
fn final_gsa_scan_right_to_left_8u_block_omp(
    t: &[u8],
    sa: &mut [SaSint],
    k: SaSint,
    induction_bucket: &mut [SaSint],
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    if block_size <= 0 {
        return;
    }
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let threads_usize = usize::try_from(threads.max(1)).expect("threads must be positive");
    let omp_num_threads = threads_usize.min(thread_state.len()).min(block_size_usize);
    if omp_num_threads <= 1 || block_size < 64 * k.max(256) as FastSint {
        final_gsa_scan_right_to_left_8u(t, sa, induction_bucket, block_start, block_size);
        return;
    }

    let omp_block_stride = (block_size_usize / omp_num_threads) & !15usize;
    {
        let sa_ptr = SyncMutPtr::new(sa);
        run_rayon_with_threads(omp_num_threads, || {
            thread_state[..omp_num_threads]
                .par_iter_mut()
                .enumerate()
                .for_each(|(omp_thread_num, state)| {
                    let omp_block_start = omp_thread_num * omp_block_stride;
                    let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                        omp_block_stride
                    } else {
                        block_size_usize - omp_block_start
                    };
                    // SAFETY: each thread's prepare pass reads and writes only
                    // sa within its own sub-block, and those ranges are disjoint
                    // by construction of omp_block_stride. This is the invariant
                    // the C original relies on inside `#pragma omp parallel`.
                    let start = block_start as usize + omp_block_start;
                    let sa = unsafe { sa_ptr.slice_mut(start..start + omp_block_size) };
                    state.count = final_sorting_scan_right_to_left_8u_block_prepare(
                        t,
                        sa,
                        k,
                        &mut state.buckets,
                        &mut state.cache,
                        0,
                        omp_block_size as FastSint,
                    );
                });
        });
    }
    for state in thread_state.iter_mut().take(omp_num_threads).rev() {
        for c in 0..k_usize {
            let a = induction_bucket[c];
            let b = state.buckets[c];
            induction_bucket[c] = a - b;
            state.buckets[c] = a;
        }
    }
    {
        let sa_ptr = SyncMutPtr::new(sa);
        run_rayon_with_threads(omp_num_threads, || {
            thread_state[..omp_num_threads]
                .par_iter_mut()
                .for_each(|state| {
                    // SAFETY: each thread writes only to sa positions drawn from
                    // its own state.buckets, which the serial merge above
                    // partitioned so distinct threads produce disjoint positions.
                    unsafe {
                        final_gsa_scan_right_to_left_8u_block_place(
                            &sa_ptr,
                            &mut state.buckets,
                            &state.cache,
                            state.count,
                        );
                    }
                });
        });
    }
}

/// Internal helper: final sorting scan right to left 32s block (OpenMP variant).
fn final_sorting_scan_right_to_left_32s_block_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    buckets: &mut [SaSint],
    cache: &mut [ThreadCache],
    block_start: FastSint,
    block_size: FastSint,
    threads: SaSint,
) {
    if threads <= 1 || block_size < 16_384 {
        final_sorting_scan_right_to_left_32s(t, sa, buckets, block_start, block_size);
        return;
    }

    let block_size_usize = usize::try_from(block_size).expect("block_size must be non-negative");
    let threads_usize = usize::try_from(threads.max(1)).expect("threads must be positive");
    let omp_num_threads = threads_usize.min(block_size_usize);
    let omp_block_stride = (block_size_usize / omp_num_threads) & !15usize;
    if omp_num_threads <= 1 || omp_block_stride == 0 {
        final_sorting_scan_right_to_left_32s(t, sa, buckets, block_start, block_size);
        return;
    }
    {
        let sa_ptr = SyncMutPtr::new(sa);
        let cache_ptr = SyncMutPtr::new(cache);
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_start = omp_thread_num * omp_block_stride;
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                block_size_usize - omp_block_start
            };
            // SAFETY: each worker gathers a disjoint SA range into the
            // matching disjoint cache range. The full cache remains
            // block-relative for the later serial sort stage.
            let sa_start = block_start as usize + omp_block_start;
            let sa = unsafe { sa_ptr.slice_mut(sa_start..sa_start + omp_block_size) };
            let cache =
                unsafe { cache_ptr.slice_mut(omp_block_start..omp_block_start + omp_block_size) };
            final_sorting_scan_32s_block_gather::<true>(
                t,
                sa,
                cache,
                0,
                omp_block_size as FastSint,
            );
        });
    }
    final_sorting_scan_32s_block_walk::<true>(t, buckets, cache, block_start, block_size);
    // SAFETY: the serial walk assigned each active entry a distinct slot
    // using non-overlapping bucket ranges.
    unsafe { place_final_32s(sa, &cache[..block_size_usize], omp_block_stride) };
}

/// Internal helper: final bwt scan right to left 8u (OpenMP variant).
fn final_bwt_scan_right_to_left_8u_omp(
    t: &[u8],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    induction_bucket: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    if threads == 1 || n < 65_536 {
        return final_bwt_scan_right_to_left_8u(t, sa, induction_bucket, 0, n as FastSint);
    }
    let mut index = -1;
    let mut block_start = usize::try_from(n).expect("n must be non-negative");
    while block_start > 0 {
        block_start -= 1;
        if sa[block_start] == 0 {
            index = block_start as SaSint;
        } else {
            let threads_usize = usize::try_from(threads)
                .expect("threads must be non-negative")
                .min(thread_state.len())
                .max(1);
            let max_back =
                threads_usize * cache_limit(threads_usize).saturating_sub(16 * threads_usize);
            let block_max_end = block_start.saturating_sub(max_back);
            let block_end = block_start - occupied_run::<true>(&sa[block_max_end..block_start]);
            let size = block_start - block_end + 1;
            if size < 32 {
                let res = final_bwt_scan_right_to_left_8u(
                    t,
                    sa,
                    induction_bucket,
                    block_end as FastSint,
                    size as FastSint,
                );
                if res >= 0 {
                    index = res;
                }
            } else {
                final_bwt_scan_right_to_left_8u_block_omp(
                    t,
                    sa,
                    k,
                    induction_bucket,
                    block_end as FastSint,
                    size as FastSint,
                    threads,
                    thread_state,
                );
            }
            block_start = block_end;
        }
    }
    index
}

/// Internal helper: final bwt aux scan right to left 8u (OpenMP variant).
fn final_bwt_aux_scan_right_to_left_8u_omp(
    t: &[u8],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    rm: SaSint,
    i_out: &mut [SaSint],
    induction_bucket: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    if threads == 1 || n < 65_536 {
        final_bwt_aux_scan_right_to_left_8u(t, sa, rm, i_out, induction_bucket, 0, n as FastSint);
        return;
    }
    let mut block_start = usize::try_from(n).expect("n must be non-negative");
    while block_start > 0 {
        block_start -= 1;
        if sa[block_start] != 0 {
            let threads_usize = usize::try_from(threads)
                .expect("threads must be non-negative")
                .min(thread_state.len())
                .max(1);
            let max_back =
                threads_usize * (cache_limit(threads_usize).saturating_sub(32 * threads_usize) / 2);
            let block_max_end = block_start.saturating_sub(max_back);
            let block_end = block_start - occupied_run::<true>(&sa[block_max_end..block_start]);
            let size = block_start - block_end + 1;
            if size < 32 {
                final_bwt_aux_scan_right_to_left_8u(
                    t,
                    sa,
                    rm,
                    i_out,
                    induction_bucket,
                    block_end as FastSint,
                    size as FastSint,
                );
            } else {
                final_bwt_aux_scan_right_to_left_8u_block_omp(
                    t,
                    sa,
                    k,
                    rm,
                    i_out,
                    induction_bucket,
                    block_end as FastSint,
                    size as FastSint,
                    threads,
                    thread_state,
                );
            }
            block_start = block_end;
        }
    }
}

/// Internal helper: final sorting scan right to left 8u (OpenMP variant).
fn final_sorting_scan_right_to_left_8u_omp(
    t: &[u8],
    sa: &mut [SaSint],
    heads: &[SaSint],
    n: FastSint,
    k: SaSint,
    induction_bucket: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    if threads == 1 || n < 65_536 {
        final_sorting_scan_right_to_left_8u(t, sa, induction_bucket, 0, n);
        return;
    }
    let workers = (threads as usize).min(thread_state.len()).max(1);
    let span = workers * cache_limit(workers).saturating_sub(16 * workers);
    let mut end = n as usize;
    let mut symbols = k as usize;
    // Forward induction has filled the L suffixes up to heads[c]. Reverse
    // induction fills the S suffixes down from induction_bucket[c]. The
    // unfilled slots in each bucket therefore form a single interval.
    // Stop at the highest such interval instead of zeroing and rescanning
    // the whole SA. Filled buckets remain filled as we move to the left.
    while end != 0 {
        while symbols != 0 && induction_bucket[symbols - 1] == heads[symbols - 1] {
            symbols -= 1;
        }
        let filled = if symbols == 0 {
            0
        } else {
            induction_bucket[symbols - 1] as usize
        };
        let start = filled.max(end.saturating_sub(span));
        // Long equal-symbol runs can expose just one new suffix per step.
        // The serial kernel reads in order, so it can safely cross an unfilled
        // interval that its own preceding writes populate.
        if end.saturating_sub(start) < 16_384 {
            let from = end.saturating_sub(16_384);
            final_sorting_scan_right_to_left_8u(
                t,
                sa,
                induction_bucket,
                from as FastSint,
                (end - from) as FastSint,
            );
            end = from;
            continue;
        }
        final_sorting_scan_right_to_left_8u_block_omp(
            t,
            sa,
            k,
            induction_bucket,
            start as FastSint,
            (end - start) as FastSint,
            threads,
            thread_state,
        );
        end = start;
    }
}

/// Internal helper: final gsa scan right to left 8u (OpenMP variant).
fn final_gsa_scan_right_to_left_8u_omp(
    t: &[u8],
    sa: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
    k: SaSint,
    induction_bucket: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    if threads == 1 || omp_block_size < 65_536 {
        final_gsa_scan_right_to_left_8u(t, sa, induction_bucket, omp_block_start, omp_block_size);
        return;
    }
    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let mut block_start = start + size;
    while block_start > start {
        block_start -= 1;
        if sa[block_start] != 0 {
            let threads_usize = usize::try_from(threads)
                .expect("threads must be non-negative")
                .min(thread_state.len())
                .max(1);
            let max_back =
                threads_usize * cache_limit(threads_usize).saturating_sub(16 * threads_usize);
            let block_max_end = block_start.saturating_sub(max_back).max(start);
            let block_end = block_start - occupied_run::<true>(&sa[block_max_end..block_start]);
            let span = block_start - block_end + 1;
            if span < 32 {
                final_gsa_scan_right_to_left_8u(
                    t,
                    sa,
                    induction_bucket,
                    block_end as FastSint,
                    span as FastSint,
                );
            } else {
                final_gsa_scan_right_to_left_8u_block_omp(
                    t,
                    sa,
                    k,
                    induction_bucket,
                    block_end as FastSint,
                    span as FastSint,
                    threads,
                    thread_state,
                );
            }
            block_start = block_end;
        }
    }
}

/// Internal helper: final sorting scan right to left 32s (OpenMP variant).
fn final_sorting_scan_right_to_left_32s_omp(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    induction_bucket: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    if threads == 1 || n < 65_536 {
        final_sorting_scan_right_to_left_32s(t, sa, induction_bucket, 0, n as FastSint);
        return;
    }
    if thread_state.is_empty() {
        final_sorting_scan_right_to_left_32s(t, sa, induction_bucket, 0, n as FastSint);
        return;
    }
    let threads_usize = usize::try_from(threads)
        .expect("threads must be non-negative")
        .max(1);
    let mut cache = vec![ThreadCache::default(); threads_usize * FINAL_BLOCK_32S];
    let mut block_start = isize::try_from(n).expect("n must fit isize") - 1;
    while block_start >= 0 {
        let block_end = (block_start
            - isize::try_from(threads_usize * FINAL_BLOCK_32S).expect("block span must fit isize"))
        .max(-1);
        final_sorting_scan_right_to_left_32s_block_omp(
            t,
            sa,
            induction_bucket,
            &mut cache,
            (block_end + 1) as FastSint,
            (block_start - block_end) as FastSint,
            threads,
        );
        block_start = block_end;
    }
}

/// Internal helper: clear lms suffixes (OpenMP variant).
fn clear_lms_suffixes_omp(
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    bucket_start: &[SaSint],
    bucket_end: &[SaSint],
    threads: SaSint,
) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let thread_count = if threads > 1 && n >= 65536 {
        usize::try_from(threads).expect("threads must be positive")
    } else {
        1
    };
    {
        let sa_ptr = SyncMutPtr::new(sa);
        let bucket_start_ref: &[SaSint] = bucket_start;
        let bucket_end_ref: &[SaSint] = bucket_end;
        for_each_thread(thread_count, |t| {
            let mut c = t;
            // SAFETY: each c maps to a disjoint sa[bucket_start[c]..bucket_end[c]]
            // range; threads iterate c with stride thread_count.

            while c < k_usize {
                if bucket_end_ref[c] > bucket_start_ref[c] {
                    let start = usize::try_from(bucket_start_ref[c])
                        .expect("bucket start must be non-negative");
                    let end = usize::try_from(bucket_end_ref[c])
                        .expect("bucket end must be non-negative");
                    unsafe { sa_ptr.slice_mut(start..end) }.fill(0);
                }
                c += thread_count;
            }
        });
    }
}

/// Internal helper: induce final order 8u (OpenMP variant).
fn induce_final_order_8u_omp(
    t: &[u8],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    flags: SaSint,
    r: SaSint,
    i_out: Option<&mut [SaSint]>,
    buckets: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    if (flags & LIBSAIS_FLAGS_BWT) == 0 {
        if (flags & LIBSAIS_FLAGS_GSA) != 0 {
            buckets[6 * ALPHABET_SIZE] = buckets[7 * ALPHABET_SIZE] - 1;
        }

        let (left_buckets, right_tail) = buckets.split_at_mut(7 * ALPHABET_SIZE);
        let bucket_start = &mut left_buckets[6 * ALPHABET_SIZE..7 * ALPHABET_SIZE];
        let bucket_end = &mut right_tail[..ALPHABET_SIZE];

        final_sorting_scan_left_to_right_8u_omp(
            t,
            sa,
            n as FastSint,
            k,
            bucket_start,
            threads,
            thread_state,
        );
        if (flags & LIBSAIS_FLAGS_GSA) != 0 && threads > 1 && n >= 65_536 {
            clear_lms_suffixes_omp(
                sa,
                n,
                ALPHABET_SIZE as SaSint,
                bucket_start,
                bucket_end,
                threads,
            );
        }

        if (flags & LIBSAIS_FLAGS_GSA) != 0 {
            flip_suffix_markers_omp(sa, bucket_end[0], threads);
            final_gsa_scan_right_to_left_8u_omp(
                t,
                sa,
                bucket_end[0] as FastSint,
                n as FastSint - bucket_end[0] as FastSint,
                k,
                bucket_end,
                1,
                thread_state,
            );
        } else {
            final_sorting_scan_right_to_left_8u_omp(
                t,
                sa,
                bucket_start,
                n as FastSint,
                k,
                bucket_end,
                threads,
                thread_state,
            );
        }

        0
    } else if let Some(i_out) = i_out {
        let (left_buckets, right_tail) = buckets.split_at_mut(7 * ALPHABET_SIZE);
        let bucket_start = &mut left_buckets[6 * ALPHABET_SIZE..7 * ALPHABET_SIZE];
        let bucket_end = &mut right_tail[..ALPHABET_SIZE];

        final_bwt_aux_scan_left_to_right_8u_omp(
            t,
            sa,
            n as FastSint,
            k,
            r - 1,
            i_out,
            bucket_start,
            threads,
            thread_state,
        );
        if threads > 1 && n >= 65_536 {
            clear_lms_suffixes_omp(
                sa,
                n,
                ALPHABET_SIZE as SaSint,
                bucket_start,
                bucket_end,
                threads,
            );
        }
        final_bwt_aux_scan_right_to_left_8u_omp(
            t,
            sa,
            n,
            k,
            r - 1,
            i_out,
            bucket_end,
            threads,
            thread_state,
        );
        0
    } else {
        let (left_buckets, right_tail) = buckets.split_at_mut(7 * ALPHABET_SIZE);
        let bucket_start = &mut left_buckets[6 * ALPHABET_SIZE..7 * ALPHABET_SIZE];
        let bucket_end = &mut right_tail[..ALPHABET_SIZE];

        final_bwt_scan_left_to_right_8u_omp(
            t,
            sa,
            n as FastSint,
            k,
            bucket_start,
            threads,
            thread_state,
        );
        if threads > 1 && n >= 65_536 {
            clear_lms_suffixes_omp(
                sa,
                n,
                ALPHABET_SIZE as SaSint,
                bucket_start,
                bucket_end,
                threads,
            );
        }
        final_bwt_scan_right_to_left_8u_omp(t, sa, n, k, bucket_end, threads, thread_state)
    }
}

/// Internal helper: induce final order 32s 6k.
fn induce_final_order_32s_6k(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let (_head, tail) = buckets.split_at_mut(4 * k_usize);
    let (left, right) = tail.split_at_mut(k_usize);
    final_sorting_scan_left_to_right_32s_omp(t, sa, n, left, threads, thread_state);
    final_sorting_scan_right_to_left_32s_omp(t, sa, n, right, threads, thread_state);
}

/// Internal helper: induce final order 32s 4k.
fn induce_final_order_32s_4k(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let (_head, tail) = buckets.split_at_mut(2 * k_usize);
    let (left, right) = tail.split_at_mut(k_usize);
    final_sorting_scan_left_to_right_32s_omp(t, sa, n, left, threads, thread_state);
    final_sorting_scan_right_to_left_32s_omp(t, sa, n, right, threads, thread_state);
}

/// Internal helper: induce final order 32s 2k.
fn induce_final_order_32s_2k(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    let k_usize = usize::try_from(k).expect("k must be non-negative");
    let (right, left) = buckets.split_at_mut(k_usize);
    final_sorting_scan_left_to_right_32s_omp(t, sa, n, left, threads, thread_state);
    final_sorting_scan_right_to_left_32s_omp(t, sa, n, right, threads, thread_state);
}

/// Internal helper: induce final order 32s 1k.
fn induce_final_order_32s_1k(
    t: &[SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    buckets: &mut [SaSint],
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    count_suffixes_32s(t, n, k, buckets);
    initialize_buckets_start_32s_1k(k, buckets);
    final_sorting_scan_left_to_right_32s_omp(t, sa, n, buckets, threads, thread_state);

    count_suffixes_32s(t, n, k, buckets);
    initialize_buckets_end_32s_1k(k, buckets);
    final_sorting_scan_right_to_left_32s_omp(t, sa, n, buckets, threads, thread_state);
}

/// Internal helper: renumber unique and nonunique lms suffixes 32s.
// SAFETY requirement: the caller owns the worker's output slots, and
// any inputs outside those slots have no concurrent writer.
unsafe fn renumber_unique_and_nonunique_lms_suffixes_32s(
    t: &SyncMutPtr<'_, SaSint>,
    sa: &SyncMutPtr<'_, SaSint>,
    m: SaSint,
    mut f: SaSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> SaSint {
    if omp_block_size <= 0 {
        return f;
    }

    let prefetch_distance = 64 as SaSint;
    let m_usize = usize::try_from(m).expect("m must be non-negative");
    let mut i = omp_block_start as SaSint;
    let mut j = omp_block_start as SaSint + omp_block_size as SaSint - 2 * prefetch_distance - 3;

    let sa_head_ptr = sa.as_ptr();
    let sam_ptr = sa.as_ptr().wrapping_add(m_usize);
    while i < j {
        libsais_prefetchr(sa_head_ptr.wrapping_offset((i + 3 * prefetch_distance) as isize));
        for lookahead in 0..4 {
            let v =
                unsafe { sa.read((i + 2 * prefetch_distance + lookahead) as usize) } as SaUint >> 1;
            libsais_prefetchw(sam_ptr.wrapping_add(v as usize));
        }
        // A unique name also marks its text position. The previous
        // prefetch brought the name here one interval earlier.
        for lane in 0..4 {
            // SAFETY: the loop guard keeps all four reads in this worker's
            // range. Its LMS positions have distinct, exclusively owned slots.
            let q = unsafe { sa.read((i + prefetch_distance + lane) as usize) } as usize;
            let name = unsafe { sa.read(m_usize + (q >> 1)) };
            let target = if name < 0 {
                t.as_ptr().wrapping_add(q)
            } else {
                sam_ptr.wrapping_add(q >> 1)
            };
            libsais_prefetchw(target);
        }
        let p0 = unsafe { sa.read(i as usize) } as SaUint;
        let p0_half = (p0 >> 1) as usize;
        let mut s0 = unsafe { sa.read(m_usize + p0_half) };
        if s0 < 0 {
            unsafe { t.write(p0 as usize, t.read(p0 as usize) | SAINT_MIN) };
            f += 1;
            s0 = i + SAINT_MIN + f;
        }
        unsafe { sa.write(m_usize + p0_half, s0 - f) };

        let p1 = unsafe { sa.read((i + 1) as usize) } as SaUint;
        let p1_half = (p1 >> 1) as usize;
        let mut s1 = unsafe { sa.read(m_usize + p1_half) };
        if s1 < 0 {
            unsafe { t.write(p1 as usize, t.read(p1 as usize) | SAINT_MIN) };
            f += 1;
            s1 = i + 1 + SAINT_MIN + f;
        }
        unsafe { sa.write(m_usize + p1_half, s1 - f) };

        let p2 = unsafe { sa.read((i + 2) as usize) } as SaUint;
        let p2_half = (p2 >> 1) as usize;
        let mut s2 = unsafe { sa.read(m_usize + p2_half) };
        if s2 < 0 {
            unsafe { t.write(p2 as usize, t.read(p2 as usize) | SAINT_MIN) };
            f += 1;
            s2 = i + 2 + SAINT_MIN + f;
        }
        unsafe { sa.write(m_usize + p2_half, s2 - f) };

        let p3 = unsafe { sa.read((i + 3) as usize) } as SaUint;
        let p3_half = (p3 >> 1) as usize;
        let mut s3 = unsafe { sa.read(m_usize + p3_half) };
        if s3 < 0 {
            unsafe { t.write(p3 as usize, t.read(p3 as usize) | SAINT_MIN) };
            f += 1;
            s3 = i + 3 + SAINT_MIN + f;
        }
        unsafe { sa.write(m_usize + p3_half, s3 - f) };

        i += 4;
    }

    j += 2 * prefetch_distance + 3;
    while i < j {
        let p = unsafe { sa.read(i as usize) } as SaUint;
        let p_half = (p >> 1) as usize;
        let mut s = unsafe { sa.read(m_usize + p_half) };
        if s < 0 {
            unsafe { t.write(p as usize, t.read(p as usize) | SAINT_MIN) };
            f += 1;
            s = i + SAINT_MIN + f;
        }
        unsafe { sa.write(m_usize + p_half, s - f) };
        i += 1;
    }

    f
}

/// The marks start at m and end no later than the end of SA. Reading
/// backwards keeps the high output cursor at or above the source cursor.
/// The low cursor writes entirely before the marks.
fn compact_unique_and_nonunique_lms_suffixes_32s(
    sa: &mut [SaSint],
    m: usize,
    half: usize,
) -> (usize, usize) {
    let mut l = m;
    let mut r = sa.len();
    for i in (m..m + half).rev() {
        let p = sa[i];
        if l > 0 {
            sa[l - 1] = p & SAINT_MAX;
            l -= usize::from(p < 0);
        }
        sa[r - 1] = p.wrapping_sub(1);
        r -= usize::from(p > 0);
    }
    (l, r)
}

/// Internal helper: count unique suffixes.
fn count_unique_suffixes(
    sa: &[SaSint],
    m: SaSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> SaSint {
    if omp_block_size <= 0 {
        return 0;
    }

    let m_usize = usize::try_from(m).expect("m must be non-negative");
    let sam = &sa[m_usize..];
    let mut i = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let block_end =
        i + usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let j = block_end.saturating_sub(67);
    let mut f0 = 0;
    let mut f1 = 0;
    let mut f2 = 0;
    let mut f3 = 0;

    while i < j {
        for &p in &sa[i + 64..i + 68] {
            libsais_prefetchr(sam.as_ptr().wrapping_add((p as SaUint >> 1) as usize));
        }
        f0 += SaSint::from(
            sam[usize::try_from((sa[i] as SaUint) >> 1).expect("name slot must fit usize")] < 0,
        );
        f1 += SaSint::from(
            sam[usize::try_from((sa[i + 1] as SaUint) >> 1).expect("name slot must fit usize")] < 0,
        );
        f2 += SaSint::from(
            sam[usize::try_from((sa[i + 2] as SaUint) >> 1).expect("name slot must fit usize")] < 0,
        );
        f3 += SaSint::from(
            sam[usize::try_from((sa[i + 3] as SaUint) >> 1).expect("name slot must fit usize")] < 0,
        );
        i += 4;
    }

    while i < block_end {
        f0 += SaSint::from(
            sam[usize::try_from((sa[i] as SaUint) >> 1).expect("name slot must fit usize")] < 0,
        );
        i += 1;
    }

    f0 + f1 + f2 + f3
}

/// Internal helper: renumber unique and nonunique lms suffixes 32s (OpenMP variant).
fn renumber_unique_and_nonunique_lms_suffixes_32s_omp(
    t: &mut [SaSint],
    sa: &mut [SaSint],
    m: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    let f = if threads == 1 || m < 65_536 {
        unsafe {
            renumber_unique_and_nonunique_lms_suffixes_32s(
                &SyncMutPtr::new(t),
                &SyncMutPtr::new(sa),
                m,
                0,
                0,
                m as FastSint,
            )
        }
    } else {
        let threads_usize = usize::try_from(threads)
            .expect("threads must be non-negative")
            .max(1);
        let m_usize = usize::try_from(m).expect("m must be non-negative");
        let omp_num_threads = threads_usize.min(m_usize.max(1));
        let omp_block_stride = (m_usize / omp_num_threads) & !15usize;

        {
            let sa_ro: &[SaSint] = sa;
            run_rayon_with_threads(omp_num_threads, || {
                thread_state[..omp_num_threads]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(omp_thread_num, state)| {
                        let omp_block_start = omp_thread_num * omp_block_stride;
                        let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                            omp_block_stride
                        } else {
                            m_usize - omp_block_start
                        };
                        state.count = count_unique_suffixes(
                            sa_ro,
                            m,
                            omp_block_start as FastSint,
                            omp_block_size as FastSint,
                        ) as FastSint;
                    });
            });
        }

        let counts: Vec<FastSint> = thread_state[..omp_num_threads]
            .iter()
            .map(|s| s.count)
            .collect();
        let f = counts.iter().sum::<FastSint>() as SaSint;

        {
            let sa_ptr = SyncMutPtr::new(sa);
            let t_ptr = SyncMutPtr::new(t);
            let counts_ref: &[FastSint] = &counts;
            for_each_thread(omp_num_threads, |omp_thread_num| {
                let omp_block_start = omp_thread_num * omp_block_stride;
                let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                    omp_block_stride
                } else {
                    m_usize - omp_block_start
                };

                let mut count: FastSint = 0;
                for tt in 0..omp_thread_num {
                    count += counts_ref[tt];
                }

                // SAFETY: per-thread disjoint sa and t blocks (block_start..+block_size).
                let sa = &sa_ptr;
                let t = &t_ptr;
                unsafe {
                    renumber_unique_and_nonunique_lms_suffixes_32s(
                        t,
                        sa,
                        m,
                        count as SaSint,
                        omp_block_start as FastSint,
                        omp_block_size as FastSint,
                    )
                };
            });
        }
        f
    };

    f
}

/// Internal helper: compact unique and nonunique lms suffixes 32s (OpenMP variant).
fn compact_unique_and_nonunique_lms_suffixes_32s_omp(
    sa: &mut [SaSint],
    n: SaSint,
    m: SaSint,
    fs: SaSint,
    f: SaSint,
    threads: SaSint,
) {
    let half = n as usize / 2;
    let m = m as usize;
    let f = f as usize;
    let sa = &mut sa[..n as usize + fs as usize];
    let dst = sa.len() - m;
    if threads > 1 && n >= 131_072 && dst >= m + half {
        let (prefix, output) = sa.split_at_mut(dst);
        pack_lms_names(&prefix[m..m + half], output, f, threads as usize);
    } else {
        compact_unique_and_nonunique_lms_suffixes_32s(sa, m, half);
        sa.copy_within(m - f..m, dst);
    }
}

/// Internal helper: compact lms suffixes 32s (OpenMP variant).
fn compact_lms_suffixes_32s_omp(
    t: &mut [SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    m: SaSint,
    fs: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    let f = renumber_unique_and_nonunique_lms_suffixes_32s_omp(t, sa, m, threads, thread_state);
    compact_unique_and_nonunique_lms_suffixes_32s_omp(sa, n, m, fs, f, threads);
    f
}

/// Extract the marker bits of eight adjacent suffixes in text order.
#[inline(always)]
fn negative_mask(values: &[i32; 8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::*;
        // SAFETY: two unaligned SSE2 loads cover exactly eight i32s.
        unsafe {
            let p = values.as_ptr();
            let lo = _mm_castsi128_ps(_mm_loadu_si128(p.cast()));
            let hi = _mm_castsi128_ps(_mm_loadu_si128(p.add(4).cast()));
            (_mm_movemask_ps(lo) | (_mm_movemask_ps(hi) << 4)) as u32
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        values
            .iter()
            .enumerate()
            .fold(0, |mask, (i, &v)| mask | (u32::from(v < 0) << i))
    }
}

/// Internal helper: merge unique lms suffixes 32s.
// SAFETY requirement: the caller owns the worker's output slots, and
// any inputs outside those slots have no concurrent writer.
unsafe fn merge_unique_lms_suffixes_32s(
    t: &SyncMutPtr<'_, SaSint>,
    sa: &SyncMutPtr<'_, SaSint>,
    n: SaSint,
    m: SaSint,
    l: FastSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }

    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let m_usize = usize::try_from(m).expect("m must be non-negative");
    let mut src_index = n_usize - m_usize - 1 + usize::try_from(l).expect("l must be non-negative");
    let mut i = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let block_end =
        i + usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    // SAFETY: workers own disjoint text ranges. Each mark consumes one
    // target from this worker's run of unique suffixes, in text order.
    let text = unsafe { t.slice_mut(i..block_end) };
    let mut emit = |position: usize| {
        let target = unsafe { sa.read(src_index) };
        src_index += 1;
        unsafe { sa.write(target as usize, position as SaSint) };
    };

    let mut chunks = text.chunks_exact_mut(8);
    for chunk in &mut chunks {
        let mut mask = negative_mask((&*chunk).try_into().unwrap());
        if mask != 0 {
            for value in chunk {
                *value &= SAINT_MAX;
            }
            while mask != 0 {
                emit(i + mask.trailing_zeros() as usize);
                mask &= mask - 1;
            }
        }
        i += 8;
    }
    for value in chunks.into_remainder() {
        if *value < 0 {
            *value &= SAINT_MAX;
            emit(i);
        }
        i += 1;
    }
}

/// Internal helper: merge nonunique lms suffixes 32s.
// SAFETY requirement: the caller owns the worker's output slots, and
// any inputs outside those slots have no concurrent writer.
unsafe fn merge_nonunique_lms_suffixes_32s(
    sa: &SyncMutPtr<'_, SaSint>,
    n: SaSint,
    m: SaSint,
    l: FastSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    if omp_block_size <= 0 {
        return;
    }

    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let m_usize = usize::try_from(m).expect("m must be non-negative");
    let mut src_index = n_usize - m_usize - 1 + usize::try_from(l).expect("l must be non-negative");
    let mut tmp = unsafe { sa.read(src_index) };
    src_index += 1;

    let mut i = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let block_end =
        i + usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let j = block_end.saturating_sub(3);
    let prefetch_distance = 64usize;
    let sa_ptr_ro = sa.as_ptr();
    while i < j {
        libsais_prefetchr(sa_ptr_ro.wrapping_add(i + prefetch_distance));
        if unsafe { sa.read(i) } == 0 {
            unsafe { sa.write(i, tmp) };
            tmp = unsafe { sa.read(src_index) };
            src_index += 1;
        }
        if unsafe { sa.read(i + 1) } == 0 {
            unsafe { sa.write(i + 1, tmp) };
            tmp = unsafe { sa.read(src_index) };
            src_index += 1;
        }
        if unsafe { sa.read(i + 2) } == 0 {
            unsafe { sa.write(i + 2, tmp) };
            tmp = unsafe { sa.read(src_index) };
            src_index += 1;
        }
        if unsafe { sa.read(i + 3) } == 0 {
            unsafe { sa.write(i + 3, tmp) };
            tmp = unsafe { sa.read(src_index) };
            src_index += 1;
        }
        i += 4;
    }

    while i < block_end {
        if unsafe { sa.read(i) } == 0 {
            unsafe { sa.write(i, tmp) };
            tmp = unsafe { sa.read(src_index) };
            src_index += 1;
        }
        i += 1;
    }
}

/// Internal helper: merge unique lms suffixes 32s (OpenMP variant).
fn merge_unique_lms_suffixes_32s_omp(
    t: &mut [SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    m: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    if threads == 1 || n < 65_536 {
        unsafe {
            merge_unique_lms_suffixes_32s(
                &SyncMutPtr::new(t),
                &SyncMutPtr::new(sa),
                n,
                m,
                0,
                0,
                n as FastSint,
            )
        };
        return;
    }

    let threads_usize = usize::try_from(threads)
        .expect("threads must be non-negative")
        .max(1);
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let omp_num_threads = threads_usize.min(n_usize.max(1));
    let omp_block_stride = (n_usize / omp_num_threads) & !15usize;

    {
        let t_ro: &[SaSint] = t;
        run_rayon_with_threads(omp_num_threads, || {
            thread_state[..omp_num_threads]
                .par_iter_mut()
                .enumerate()
                .for_each(|(omp_thread_num, state)| {
                    let omp_block_start = omp_thread_num * omp_block_stride;
                    let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                        omp_block_stride
                    } else {
                        n_usize - omp_block_start
                    };
                    state.count = count_negative_marked_suffixes(
                        t_ro,
                        omp_block_start as FastSint,
                        omp_block_size as FastSint,
                    ) as FastSint;
                });
        });
    }

    let counts: Vec<FastSint> = thread_state[..omp_num_threads]
        .iter()
        .map(|s| s.count)
        .collect();

    {
        let sa_ptr = SyncMutPtr::new(sa);
        let t_ptr = SyncMutPtr::new(t);
        let counts_ref: &[FastSint] = &counts;
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_start = omp_thread_num * omp_block_stride;
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                n_usize - omp_block_start
            };

            let mut count: FastSint = 0;
            for tt in 0..omp_thread_num {
                count += counts_ref[tt];
            }

            // SAFETY: per-thread disjoint block in both t (write) and sa.
            let sa = &sa_ptr;
            let t = &t_ptr;
            unsafe {
                merge_unique_lms_suffixes_32s(
                    t,
                    sa,
                    n,
                    m,
                    count,
                    omp_block_start as FastSint,
                    omp_block_size as FastSint,
                )
            };
        });
    }
}

/// Internal helper: merge nonunique lms suffixes 32s (OpenMP variant).
fn merge_nonunique_lms_suffixes_32s_omp(
    sa: &mut [SaSint],
    n: SaSint,
    m: SaSint,
    f: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    if threads == 1 || m < 65_536 {
        unsafe {
            merge_nonunique_lms_suffixes_32s(
                &SyncMutPtr::new(sa),
                n,
                m,
                f as FastSint,
                0,
                m as FastSint,
            )
        };
        return;
    }

    let threads_usize = usize::try_from(threads)
        .expect("threads must be non-negative")
        .max(1);
    let m_usize = usize::try_from(m).expect("m must be non-negative");
    let omp_num_threads = threads_usize.min(m_usize.max(1));
    let omp_block_stride = (m_usize / omp_num_threads) & !15usize;

    {
        let sa_ro: &[SaSint] = sa;
        run_rayon_with_threads(omp_num_threads, || {
            thread_state[..omp_num_threads]
                .par_iter_mut()
                .enumerate()
                .for_each(|(omp_thread_num, state)| {
                    let omp_block_start = omp_thread_num * omp_block_stride;
                    let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                        omp_block_stride
                    } else {
                        m_usize - omp_block_start
                    };
                    state.count = count_zero_marked_suffixes(
                        sa_ro,
                        omp_block_start as FastSint,
                        omp_block_size as FastSint,
                    ) as FastSint;
                });
        });
    }

    let counts: Vec<FastSint> = thread_state[..omp_num_threads]
        .iter()
        .map(|s| s.count)
        .collect();

    {
        let sa_ptr = SyncMutPtr::new(sa);
        let counts_ref: &[FastSint] = &counts;
        for_each_thread(omp_num_threads, |omp_thread_num| {
            let omp_block_start = omp_thread_num * omp_block_stride;
            let omp_block_size = if omp_thread_num + 1 < omp_num_threads {
                omp_block_stride
            } else {
                m_usize - omp_block_start
            };

            let mut count: FastSint = f as FastSint;
            for tt in 0..omp_thread_num {
                count += counts_ref[tt];
            }

            // SAFETY: per-thread disjoint sa block.
            let sa = &sa_ptr;
            unsafe {
                merge_nonunique_lms_suffixes_32s(
                    sa,
                    n,
                    m,
                    count,
                    omp_block_start as FastSint,
                    omp_block_size as FastSint,
                )
            };
        });
    }
}

/// Internal helper: merge compacted lms suffixes 32s (OpenMP variant).
fn merge_compacted_lms_suffixes_32s_omp(
    t: &mut [SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    m: SaSint,
    f: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    merge_unique_lms_suffixes_32s_omp(t, sa, n, m, threads, thread_state);
    merge_nonunique_lms_suffixes_32s_omp(sa, n, m, f, threads, thread_state);
}

// Copy the unique LMS suffixes before borrowing the workspace prefix and
// buckets separately. The source may occupy storage reused by the buckets.
pub(crate) fn move_unique_lms_suffixes<T: Copy>(
    sa: &mut [T],
    n: impl Into<i64>,
    m: impl Into<i64>,
    fs: impl Into<i64>,
    f: impl Into<i64>,
) {
    let (n, m, fs, f) = (n.into(), m.into(), fs.into(), f.into());
    if f > 0 {
        let start = (n + fs - m) as usize;
        sa.copy_within(start..start + f as usize, (n - m - 1) as usize);
    }
}

/// Internal helper: reconstruct compacted lms suffixes 32s 2k (OpenMP variant).
fn reconstruct_compacted_lms_suffixes_32s_2k_omp(
    t: &mut [SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    m: SaSint,
    f: SaSint,
    buckets: &mut [SaSint],
    local_buckets: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    if f > 0 {
        count_and_gather_compacted_lms_suffixes_32s_2k_omp(
            t,
            sa,
            n,
            k,
            buckets,
            local_buckets,
            threads,
            thread_state,
        );
        reconstruct_lms_suffixes_omp(sa, n, m - f, threads);

        let src_copy = 0usize;
        let dst_copy = usize::try_from(n - m - 1 + f).expect("destination must be non-negative");
        let copy_len = usize::try_from(m - f).expect("copy length must be non-negative");
        sa.copy_within(src_copy..src_copy + copy_len, dst_copy);
        clear_workspace(
            &mut sa[..usize::try_from(m).expect("m must be non-negative")],
            threads,
        );

        merge_compacted_lms_suffixes_32s_omp(t, sa, n, m, f, threads, thread_state);
    } else {
        let _ = count_and_gather_lms_suffixes_32s_2k(t, sa, n, k, buckets, 0, n as FastSint);
        reconstruct_lms_suffixes_omp(sa, n, m, threads);
    }
}

/// Internal helper: reconstruct compacted lms suffixes 32s 1k (OpenMP variant).
fn reconstruct_compacted_lms_suffixes_32s_1k_omp(
    t: &mut [SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    m: SaSint,
    fs: SaSint,
    f: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) {
    if f > 0 {
        let dst = usize::try_from(n - m - 1).expect("destination must be non-negative");
        let src = usize::try_from(n + fs - m).expect("source must be non-negative");
        let len = usize::try_from(f).expect("length must be non-negative");
        sa.copy_within(src..src + len, dst);

        let _ = gather_compacted_lms_suffixes_32s(t, sa, n);
        reconstruct_lms_suffixes_omp(sa, n, m - f, threads);

        let dst_copy = usize::try_from(n - m - 1 + f).expect("destination must be non-negative");
        let copy_len = usize::try_from(m - f).expect("copy length must be non-negative");
        sa.copy_within(0..copy_len, dst_copy);
        clear_workspace(
            &mut sa[..usize::try_from(m).expect("m must be non-negative")],
            threads,
        );

        merge_compacted_lms_suffixes_32s_omp(t, sa, n, m, f, threads, thread_state);
    } else {
        let _ = gather_lms_suffixes_32s(t, sa, n);
        reconstruct_lms_suffixes_omp(sa, n, m, threads);
    }
}

fn normalize_omp_threads(threads: SaSint) -> SaSint {
    if threads > 0 {
        threads.min(crate::worker_limit() as SaSint)
    } else {
        std::thread::available_parallelism()
            .map(|value| value.get() as SaSint)
            .unwrap_or(1)
            .max(1)
    }
}

fn libsais_main_32s_recursion(
    t_ptr: *mut SaSint,
    sa_ptr: *mut SaSint,
    sa_capacity: usize,
    n: SaSint,
    k: SaSint,
    fs: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
    local_buffer_ptr: *mut SaSint,
) -> SaSint {
    // A wide reduced alphabet leaves very few suffixes per bucket.
    // Avoid the scatter caches and per-worker histograms at this depth.
    let naming_threads = threads;
    let threads = if k > 0 && n / k < 8 { 1 } else { threads };

    // Keep a single raw-pointer provenance for the shared local buffer across
    // recursion. Reborrowing it as &mut would invalidate the parent's retained
    // buckets_ptr when a deeper call writes to the buffer.
    let fs = fs.min(SAINT_MAX - n);
    let local_buffer_size = SaSint::try_from(LIBSAIS_LOCAL_BUFFER_SIZE).expect("fits");
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let fs_usize = usize::try_from(fs).expect("fs must be non-negative");
    let total_len = n_usize + fs_usize;
    assert!(total_len <= sa_capacity);

    if k > 0 && ((fs / k) >= 6 || (local_buffer_size / k) >= 6) {
        let k_usize = usize::try_from(k).expect("k must be non-negative");
        let alignment = if fs >= 1024 && ((fs - 1024) / k) >= 6 {
            1024usize
        } else {
            16usize
        };
        let need = 6 * k_usize;
        let use_local_buffer = local_buffer_size > fs;
        let mut bucket_free_space = SaSint::from(use_local_buffer);
        // An in-array bucket allocation leaves the prefix up to its start
        // available as SA workspace during phases that use the buckets.
        let (buckets_ptr, sa_prefix_len) = if use_local_buffer {
            (local_buffer_ptr, total_len)
        } else {
            unsafe {
                let start =
                    if fs_usize >= need + alignment && ((fs_usize - alignment) / k_usize) >= 6 {
                        let byte_ptr = sa_ptr.add(total_len - need - alignment) as usize;
                        let aligned = align_up(byte_ptr, alignment * mem::size_of::<SaSint>());
                        (aligned - sa_ptr as usize) / mem::size_of::<SaSint>()
                    } else {
                        total_len - need
                    };
                bucket_free_space =
                    SaSint::try_from(start - n_usize).expect("bucket free space must fit SaSint");
                (sa_ptr.add(start), start)
            }
        };

        // Preserve the two categories needed for final placement if the
        // alphabet is wide and there is room between SA and the 6k buckets.
        // On a leaf this replaces a second random histogram pass over T.
        let keep_counts =
            n >= 65_536 && k <= n && n / k < 8 && sa_prefix_len - n_usize >= 2 * k_usize;
        let m = unsafe {
            let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
            let sa = std::slice::from_raw_parts_mut(sa_ptr, sa_prefix_len);
            let buckets = std::slice::from_raw_parts_mut(buckets_ptr, need);
            let count = count_and_gather_lms_suffixes_32s_4k_omp(
                t,
                sa,
                n,
                k,
                buckets,
                bucket_free_space,
                threads,
                thread_state,
            );
            if keep_counts && count > 1 {
                // In the four-way histogram, only category 1 is LMS.
                let saved = &mut sa[n_usize..n_usize + 2 * k_usize];
                for (dst, src) in saved.chunks_exact_mut(2).zip(buckets.chunks_exact(4)) {
                    dst[0] = src[0] + src[2] + src[3];
                    dst[1] = src[1];
                }
            }
            count
        };
        if m > 1 {
            let m_usize = usize::try_from(m).expect("m must be non-negative");
            unsafe {
                let sa = std::slice::from_raw_parts_mut(sa_ptr, total_len);
                clear_workspace(&mut sa[..n_usize - m_usize], threads);
            }

            let first_lms_suffix = unsafe {
                let sa = std::slice::from_raw_parts_mut(sa_ptr, total_len);
                sa[n_usize - m_usize]
            };
            let left_suffixes_count = unsafe {
                let buckets = std::slice::from_raw_parts_mut(buckets_ptr, need);
                initialize_buckets_for_lms_suffixes_radix_sort_32s_6k(
                    std::slice::from_raw_parts_mut(t_ptr, n_usize),
                    k,
                    buckets,
                    first_lms_suffix,
                )
            };

            unsafe {
                let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                let sa = std::slice::from_raw_parts_mut(sa_ptr, sa_prefix_len);
                let buckets = std::slice::from_raw_parts_mut(buckets_ptr, need);
                let (_, induction_bucket) = buckets.split_at_mut(4 * k_usize);
                radix_sort_lms_suffixes_32s_6k_omp(
                    t,
                    sa,
                    n,
                    m,
                    induction_bucket,
                    threads,
                    thread_state,
                );
                if (n / 8192) < k {
                    radix_sort_set_markers_32s_6k_omp(sa, k, induction_bucket, threads);
                }
                if threads > 1 && n >= 65_536 {
                    clear_workspace(&mut sa[n_usize - m_usize..n_usize], threads);
                }
                initialize_buckets_for_partial_sorting_32s_6k(
                    t,
                    k,
                    buckets,
                    first_lms_suffix,
                    left_suffixes_count,
                );
                induce_partial_order_32s_6k_omp(
                    t,
                    sa,
                    n,
                    k,
                    buckets,
                    first_lms_suffix,
                    left_suffixes_count,
                    threads,
                    thread_state,
                );
            }

            let names = unsafe {
                let sa = std::slice::from_raw_parts_mut(sa_ptr, total_len);
                if (n / 8192) < k {
                    renumber_and_mark_distinct_lms_suffixes_32s_4k_omp(
                        &mut sa[..n_usize],
                        n,
                        m,
                        naming_threads,
                        thread_state,
                    )
                } else {
                    renumber_and_gather_lms_suffixes_omp(sa, n, m, fs, naming_threads, thread_state)
                }
            };

            if names < m {
                let f = if (n / 8192) < k {
                    unsafe {
                        let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                        let sa = std::slice::from_raw_parts_mut(sa_ptr, total_len);
                        compact_lms_suffixes_32s_omp(t, sa, n, m, fs, threads, thread_state)
                    }
                } else {
                    0
                };

                let new_t_start =
                    total_len - usize::try_from(m - f).expect("m - f must be non-negative");
                let recursive_n = m - f;
                let recursive_fs = fs + n - 2 * m + f;
                if libsais_main_32s_recursion(
                    unsafe { sa_ptr.add(new_t_start) },
                    sa_ptr,
                    new_t_start,
                    recursive_n,
                    names - f,
                    recursive_fs,
                    threads,
                    thread_state,
                    local_buffer_ptr,
                ) != 0
                {
                    return -2;
                }

                unsafe {
                    let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                    crate::move_unique_lms_suffixes(
                        std::slice::from_raw_parts_mut(sa_ptr, total_len),
                        n,
                        m,
                        fs,
                        f,
                    );
                    let sa = std::slice::from_raw_parts_mut(sa_ptr, sa_prefix_len);
                    let buckets = std::slice::from_raw_parts_mut(buckets_ptr, need);
                    reconstruct_compacted_lms_suffixes_32s_2k_omp(
                        t,
                        sa,
                        n,
                        k,
                        m,
                        f,
                        buckets,
                        SaSint::from(use_local_buffer),
                        threads,
                        thread_state,
                    );
                }
            } else {
                unsafe {
                    let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                    let buckets = std::slice::from_raw_parts_mut(buckets_ptr, need);
                    if keep_counts {
                        let sa = std::slice::from_raw_parts(sa_ptr, sa_prefix_len);
                        buckets[..2 * k_usize].copy_from_slice(&sa[n_usize..n_usize + 2 * k_usize]);
                    } else {
                        count_lms_suffixes_32s_2k(t, n, k, buckets);
                    }
                }
            }

            unsafe {
                let buckets = std::slice::from_raw_parts_mut(buckets_ptr, need);
                initialize_buckets_start_and_end_32s_4k(k, buckets);
                let sa = std::slice::from_raw_parts_mut(sa_ptr, sa_prefix_len);
                place_lms_suffixes_histogram_32s_4k(sa, n, k, m, buckets);
                let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                induce_final_order_32s_4k(t, sa, n, k, buckets, threads, thread_state);
            }
        } else {
            unsafe {
                let sa = std::slice::from_raw_parts_mut(sa_ptr, total_len);
                sa[0] = sa[n_usize - 1];
            }

            unsafe {
                let buckets = std::slice::from_raw_parts_mut(buckets_ptr, need);
                initialize_buckets_start_and_end_32s_6k(k, buckets);
                let sa = std::slice::from_raw_parts_mut(sa_ptr, sa_prefix_len);
                place_lms_suffixes_histogram_32s_6k(sa, n, k, m, buckets);
                let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                induce_final_order_32s_6k(t, sa, n, k, buckets, threads, thread_state);
            }
        }

        0
    } else if k > 0 && n <= SAINT_MAX / 2 && ((fs / k) >= 4 || (local_buffer_size / k) >= 4) {
        let k_usize = usize::try_from(k).expect("k must be non-negative");
        let alignment = if fs >= 1024 && ((fs - 1024) / k) >= 4 {
            1024usize
        } else {
            16usize
        };
        let need = 4 * k_usize;
        let use_local_buffer = local_buffer_size > fs;
        let mut bucket_free_space = SaSint::from(use_local_buffer);
        // An in-array bucket allocation leaves the prefix up to its start
        // available as SA workspace during phases that use the buckets.
        let (buckets_ptr, sa_prefix_len) = if use_local_buffer {
            (local_buffer_ptr, total_len)
        } else {
            unsafe {
                let start =
                    if fs_usize >= need + alignment && ((fs_usize - alignment) / k_usize) >= 4 {
                        let byte_ptr = sa_ptr.add(total_len - need - alignment) as usize;
                        let aligned = align_up(byte_ptr, alignment * mem::size_of::<SaSint>());
                        (aligned - sa_ptr as usize) / mem::size_of::<SaSint>()
                    } else {
                        total_len - need
                    };
                bucket_free_space =
                    SaSint::try_from(start - n_usize).expect("bucket free space must fit SaSint");
                (sa_ptr.add(start), start)
            }
        };

        let m = unsafe {
            let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
            let sa = std::slice::from_raw_parts_mut(sa_ptr, sa_prefix_len);
            let buckets = std::slice::from_raw_parts_mut(buckets_ptr, need);
            count_and_gather_lms_suffixes_32s_2k_omp(
                t,
                sa,
                n,
                k,
                buckets,
                bucket_free_space,
                threads,
                thread_state,
            )
        };
        if m > 1 {
            let m_usize = usize::try_from(m).expect("m must be non-negative");
            unsafe {
                let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                let buckets = std::slice::from_raw_parts_mut(buckets_ptr, need);
                let sa = std::slice::from_raw_parts_mut(sa_ptr, sa_prefix_len);
                initialize_buckets_for_radix_and_partial_sorting_32s_4k(
                    t,
                    k,
                    buckets,
                    sa[n_usize - m_usize],
                );
                let (_, induction_bucket) = buckets.split_at_mut(1);
                radix_sort_lms_suffixes_32s_2k_omp(
                    t,
                    sa,
                    n,
                    m,
                    induction_bucket,
                    threads,
                    thread_state,
                );
                radix_sort_set_markers_32s_4k_omp(sa, k, induction_bucket, threads);
                place_lms_suffixes_interval_32s_4k(sa, n, k, m - 1, buckets);
                induce_partial_order_32s_4k_omp(t, sa, n, k, buckets, threads, thread_state);
            }

            let names = unsafe {
                let sa = std::slice::from_raw_parts_mut(sa_ptr, total_len);
                renumber_and_mark_distinct_lms_suffixes_32s_4k_omp(sa, n, m, threads, thread_state)
            };
            if names < m {
                let f = unsafe {
                    let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                    let sa = std::slice::from_raw_parts_mut(sa_ptr, total_len);
                    compact_lms_suffixes_32s_omp(t, sa, n, m, fs, threads, thread_state)
                };

                let new_t_start =
                    total_len - usize::try_from(m - f).expect("m - f must be non-negative");
                if libsais_main_32s_recursion(
                    unsafe { sa_ptr.add(new_t_start) },
                    sa_ptr,
                    new_t_start,
                    m - f,
                    names - f,
                    fs + n - 2 * m + f,
                    threads,
                    thread_state,
                    local_buffer_ptr,
                ) != 0
                {
                    return -2;
                }

                unsafe {
                    let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                    crate::move_unique_lms_suffixes(
                        std::slice::from_raw_parts_mut(sa_ptr, total_len),
                        n,
                        m,
                        fs,
                        f,
                    );
                    let sa = std::slice::from_raw_parts_mut(sa_ptr, sa_prefix_len);
                    let buckets = std::slice::from_raw_parts_mut(buckets_ptr, need);
                    reconstruct_compacted_lms_suffixes_32s_2k_omp(
                        t,
                        sa,
                        n,
                        k,
                        m,
                        f,
                        buckets,
                        SaSint::from(use_local_buffer),
                        threads,
                        thread_state,
                    );
                }
            } else {
                unsafe {
                    let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                    let buckets = std::slice::from_raw_parts_mut(buckets_ptr, need);
                    count_lms_suffixes_32s_2k(t, n, k, buckets);
                }
            }
        } else {
            unsafe {
                let sa = std::slice::from_raw_parts_mut(sa_ptr, total_len);
                sa[0] = sa[n_usize - 1];
            }
        }

        unsafe {
            let buckets = std::slice::from_raw_parts_mut(buckets_ptr, need);
            initialize_buckets_start_and_end_32s_4k(k, buckets);
            let sa = std::slice::from_raw_parts_mut(sa_ptr, sa_prefix_len);
            place_lms_suffixes_histogram_32s_4k(sa, n, k, m, buckets);
            let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
            induce_final_order_32s_4k(t, sa, n, k, buckets, threads, thread_state);
        }

        0
    } else if k > 0 && ((fs / k) >= 2 || (local_buffer_size / k) >= 2) {
        let k_usize = usize::try_from(k).expect("k must be non-negative");
        let alignment = if fs >= 1024 && ((fs - 1024) / k) >= 2 {
            1024usize
        } else {
            16usize
        };
        let need = 2 * k_usize;
        let use_local_buffer = local_buffer_size > fs;
        let mut bucket_free_space = SaSint::from(use_local_buffer);
        // An in-array bucket allocation leaves the prefix up to its start
        // available as SA workspace during phases that use the buckets.
        let (buckets_ptr, sa_prefix_len) = if use_local_buffer {
            (local_buffer_ptr, total_len)
        } else {
            unsafe {
                let start =
                    if fs_usize >= need + alignment && ((fs_usize - alignment) / k_usize) >= 2 {
                        let byte_ptr = sa_ptr.add(total_len - need - alignment) as usize;
                        let aligned = align_up(byte_ptr, alignment * mem::size_of::<SaSint>());
                        (aligned - sa_ptr as usize) / mem::size_of::<SaSint>()
                    } else {
                        total_len - need
                    };
                bucket_free_space =
                    SaSint::try_from(start - n_usize).expect("bucket free space must fit SaSint");
                (sa_ptr.add(start), start)
            }
        };

        let m = unsafe {
            let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
            let sa = std::slice::from_raw_parts_mut(sa_ptr, sa_prefix_len);
            let buckets = std::slice::from_raw_parts_mut(buckets_ptr, need);
            count_and_gather_lms_suffixes_32s_2k_omp(
                t,
                sa,
                n,
                k,
                buckets,
                bucket_free_space,
                threads,
                thread_state,
            )
        };
        if m > 1 {
            let m_usize = usize::try_from(m).expect("m must be non-negative");
            unsafe {
                let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                let buckets = std::slice::from_raw_parts_mut(buckets_ptr, need);
                let sa = std::slice::from_raw_parts_mut(sa_ptr, sa_prefix_len);
                initialize_buckets_for_lms_suffixes_radix_sort_32s_2k(
                    t,
                    k,
                    buckets,
                    sa[n_usize - m_usize],
                );
                let (_, induction_bucket) = buckets.split_at_mut(1);
                radix_sort_lms_suffixes_32s_2k_omp(
                    t,
                    sa,
                    n,
                    m,
                    induction_bucket,
                    threads,
                    thread_state,
                );
                place_lms_suffixes_interval_32s_2k(sa, n, k, m - 1, buckets);
            }

            unsafe {
                let buckets = std::slice::from_raw_parts_mut(buckets_ptr, need);
                initialize_buckets_start_and_end_32s_2k(k, buckets);
                let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                let sa = std::slice::from_raw_parts_mut(sa_ptr, sa_prefix_len);
                induce_partial_order_32s_2k_omp(t, sa, n, k, buckets, threads, thread_state);
            }

            let names = unsafe {
                let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                let sa = std::slice::from_raw_parts_mut(sa_ptr, total_len);
                renumber_and_mark_distinct_lms_suffixes_32s_1k_omp(t, sa, n, m, threads)
            };
            if names < m {
                let f = unsafe {
                    let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                    let sa = std::slice::from_raw_parts_mut(sa_ptr, total_len);
                    compact_lms_suffixes_32s_omp(t, sa, n, m, fs, threads, thread_state)
                };

                let new_t_start =
                    total_len - usize::try_from(m - f).expect("m - f must be non-negative");
                if libsais_main_32s_recursion(
                    unsafe { sa_ptr.add(new_t_start) },
                    sa_ptr,
                    new_t_start,
                    m - f,
                    names - f,
                    fs + n - 2 * m + f,
                    threads,
                    thread_state,
                    local_buffer_ptr,
                ) != 0
                {
                    return -2;
                }

                unsafe {
                    let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                    crate::move_unique_lms_suffixes(
                        std::slice::from_raw_parts_mut(sa_ptr, total_len),
                        n,
                        m,
                        fs,
                        f,
                    );
                    let sa = std::slice::from_raw_parts_mut(sa_ptr, sa_prefix_len);
                    let buckets = std::slice::from_raw_parts_mut(buckets_ptr, need);
                    reconstruct_compacted_lms_suffixes_32s_2k_omp(
                        t,
                        sa,
                        n,
                        k,
                        m,
                        f,
                        buckets,
                        SaSint::from(use_local_buffer),
                        threads,
                        thread_state,
                    );
                }
            } else {
                unsafe {
                    let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                    let buckets = std::slice::from_raw_parts_mut(buckets_ptr, need);
                    count_lms_suffixes_32s_2k(t, n, k, buckets);
                }
            }
        } else {
            unsafe {
                let sa = std::slice::from_raw_parts_mut(sa_ptr, total_len);
                sa[0] = sa[n_usize - 1];
            }
        }

        unsafe {
            let buckets = std::slice::from_raw_parts_mut(buckets_ptr, need);
            initialize_buckets_end_32s_2k(k, buckets);
            let sa = std::slice::from_raw_parts_mut(sa_ptr, sa_prefix_len);
            place_lms_suffixes_histogram_32s_2k(sa, n, k, m, buckets);
        }

        unsafe {
            let buckets = std::slice::from_raw_parts_mut(buckets_ptr, need);
            initialize_buckets_start_and_end_32s_2k(k, buckets);
            let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
            let sa = std::slice::from_raw_parts_mut(sa_ptr, sa_prefix_len);
            induce_final_order_32s_2k(t, sa, n, k, buckets, threads, thread_state);
        }

        0
    } else {
        let k_usize = usize::try_from(k).expect("k must be non-negative");
        let mut heap_buckets = if fs < k { Some(vec![0; k_usize]) } else { None };
        let alignment = if fs >= 1024 && (fs - 1024) >= k {
            1024usize
        } else {
            16usize
        };
        let (mut buckets_ptr, sa_prefix_len) = if let Some(ref mut heap) = heap_buckets {
            (heap.as_mut_ptr(), total_len)
        } else {
            unsafe {
                let start = if fs_usize >= k_usize + alignment {
                    let byte_ptr = sa_ptr.add(total_len - k_usize - alignment) as usize;
                    let aligned = align_up(byte_ptr, alignment * mem::size_of::<SaSint>());
                    (aligned - sa_ptr as usize) / mem::size_of::<SaSint>()
                } else {
                    total_len - k_usize
                };
                (sa_ptr.add(start), start)
            }
        };

        if buckets_ptr.is_null() {
            return -2;
        }

        unsafe {
            let sa = std::slice::from_raw_parts_mut(sa_ptr, total_len);
            sa[..n_usize].fill(0);
        }

        unsafe {
            let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
            let buckets = std::slice::from_raw_parts_mut(buckets_ptr, k_usize);
            count_suffixes_32s(t, n, k, buckets);
        }
        unsafe {
            let buckets = std::slice::from_raw_parts_mut(buckets_ptr, k_usize);
            initialize_buckets_end_32s_1k(k, buckets);
        }

        let m = unsafe {
            let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
            let sa = std::slice::from_raw_parts_mut(sa_ptr, sa_prefix_len);
            let buckets = std::slice::from_raw_parts_mut(buckets_ptr, k_usize);
            radix_sort_lms_suffixes_32s_1k(t, sa, n, buckets)
        };
        if m > 1 {
            unsafe {
                let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                let sa = std::slice::from_raw_parts_mut(sa_ptr, sa_prefix_len);
                let buckets = std::slice::from_raw_parts_mut(buckets_ptr, k_usize);
                induce_partial_order_32s_1k_omp(t, sa, n, k, buckets, threads, thread_state);
            }

            let names = unsafe {
                let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                let sa = std::slice::from_raw_parts_mut(sa_ptr, total_len);
                renumber_and_mark_distinct_lms_suffixes_32s_1k_omp(t, sa, n, m, threads)
            };
            if names < m {
                if heap_buckets.is_some() {
                    let _ = heap_buckets.take();
                    buckets_ptr = std::ptr::null_mut();
                }

                let f = unsafe {
                    let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                    let sa = std::slice::from_raw_parts_mut(sa_ptr, total_len);
                    compact_lms_suffixes_32s_omp(t, sa, n, m, fs, threads, thread_state)
                };

                let new_t_start =
                    total_len - usize::try_from(m - f).expect("m - f must be non-negative");
                if libsais_main_32s_recursion(
                    unsafe { sa_ptr.add(new_t_start) },
                    sa_ptr,
                    new_t_start,
                    m - f,
                    names - f,
                    fs + n - 2 * m + f,
                    threads,
                    thread_state,
                    local_buffer_ptr,
                ) != 0
                {
                    return -2;
                }

                unsafe {
                    let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                    let sa = std::slice::from_raw_parts_mut(sa_ptr, total_len);
                    reconstruct_compacted_lms_suffixes_32s_1k_omp(
                        t,
                        sa,
                        n,
                        m,
                        fs,
                        f,
                        threads,
                        thread_state,
                    );
                }

                if buckets_ptr.is_null() {
                    heap_buckets = Some(vec![0; k_usize]);
                    buckets_ptr = heap_buckets
                        .as_mut()
                        .expect("heap buckets must exist")
                        .as_mut_ptr();
                    if buckets_ptr.is_null() {
                        return -2;
                    }
                }
            }

            unsafe {
                let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                let buckets = std::slice::from_raw_parts_mut(buckets_ptr, k_usize);
                count_suffixes_32s(t, n, k, buckets);
            }
            unsafe {
                let buckets = std::slice::from_raw_parts_mut(buckets_ptr, k_usize);
                initialize_buckets_end_32s_1k(k, buckets);
            }
            unsafe {
                let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
                let sa = std::slice::from_raw_parts_mut(sa_ptr, sa_prefix_len);
                let buckets = std::slice::from_raw_parts_mut(buckets_ptr, k_usize);
                place_lms_suffixes_interval_32s_1k(t, sa, k, m, buckets);
            }
        }

        unsafe {
            let t = std::slice::from_raw_parts_mut(t_ptr, n_usize);
            let sa = std::slice::from_raw_parts_mut(sa_ptr, sa_prefix_len);
            let buckets = std::slice::from_raw_parts_mut(buckets_ptr, k_usize);
            induce_final_order_32s_1k(t, sa, n, k, buckets, threads, thread_state);
        }

        0
    }
}

fn libsais_main_32s_entry(
    t: &mut [SaSint],
    sa: &mut [SaSint],
    n: SaSint,
    k: SaSint,
    fs: SaSint,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    let mut local_buffer = [0; 2 * LIBSAIS_LOCAL_BUFFER_SIZE];
    libsais_main_32s_recursion(
        t.as_mut_ptr(),
        sa.as_mut_ptr(),
        sa.len(),
        n,
        k,
        fs,
        threads,
        thread_state,
        local_buffer[LIBSAIS_LOCAL_BUFFER_SIZE..].as_mut_ptr(),
    )
}

/// Sort the reduced text of a 16-bit input. Upstream has its own copy of the
/// integer functions in each file; here the modules share one.
pub(crate) fn sort_reduced_text(
    t: &mut [SaSint],
    sa: &mut [SaSint],
    k: SaSint,
    fs: SaSint,
    threads: SaSint,
) -> SaSint {
    let mut thread_state = if threads > 1 {
        match alloc_for_input(threads, t.len(), 1) {
            Some(thread_state) => thread_state,
            None => return -2,
        }
    } else {
        Vec::new()
    };
    let n = t.len() as SaSint;
    libsais_main_32s_entry(t, sa, n, k, fs, threads, &mut thread_state)
}

fn libsais_main_8u(
    t: &[u8],
    sa: &mut [SaSint],
    buckets: &mut [SaSint],
    flags: SaSint,
    r: SaSint,
    i: Option<&mut [SaSint]>,
    fs: SaSint,
    freq: Option<&mut [SaSint]>,
    threads: SaSint,
    thread_state: &mut [ThreadState],
) -> SaSint {
    let n = SaSint::try_from(t.len()).expect("input length must fit SaSint");
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let fs = fs.min(SAINT_MAX - n);

    let m = {
        let _g = crate::profile::scope(crate::profile::Phase::CountAndGatherLms);
        count_and_gather_lms_suffixes_8u_omp(t, sa, n, buckets, threads, thread_state)
    };
    let k = initialize_buckets_start_and_end_8u(buckets, freq);

    if (flags & LIBSAIS_FLAGS_GSA) != 0 && (buckets[0] != 0 || buckets[2] != 0 || buckets[3] != 1) {
        return -1;
    }

    if m > 0 {
        let m_usize = usize::try_from(m).expect("m must be non-negative");
        let first_lms_suffix = sa[n_usize - m_usize];
        let left_suffixes_count =
            initialize_buckets_for_lms_suffixes_radix_sort_8u(t, buckets, first_lms_suffix);

        {
            let _g = crate::profile::scope(crate::profile::Phase::RadixSortLms);
            radix_sort_lms_suffixes_8u_omp(t, sa, n, m, flags, buckets, threads, thread_state);
            if threads > 1 && n >= 65_536 {
                clear_workspace(&mut sa[n_usize - m_usize..n_usize], threads);
            }
        }

        initialize_buckets_for_partial_sorting_8u(
            t,
            buckets,
            first_lms_suffix,
            left_suffixes_count,
        );
        {
            let _g = crate::profile::scope(crate::profile::Phase::InducePartialOrder);
            induce_partial_order_8u_omp(
                t,
                sa,
                n,
                k,
                flags,
                buckets,
                first_lms_suffix,
                left_suffixes_count,
                threads,
                thread_state,
            );
        }

        let names = {
            let _g = crate::profile::scope(crate::profile::Phase::RenumberAndGatherLms);
            renumber_and_gather_lms_suffixes_omp(sa, n, m, fs, threads, thread_state)
        };
        if names < m {
            let recursive_text_start =
                n_usize + usize::try_from(fs).expect("fs must be non-negative") - m_usize;
            let recursive_fs = fs + n - 2 * m;

            let index = {
                let _g = crate::profile::scope(crate::profile::Phase::Recursion);
                // The recursive workspace ends where its input begins:
                // m + recursive_fs == recursive_text_start. Keep the two
                // mutable slices disjoint, including their unused capacity.
                let (recursive_sa, recursive_text) = sa.split_at_mut(recursive_text_start);
                libsais_main_32s_entry(
                    &mut recursive_text[..m_usize],
                    recursive_sa,
                    m,
                    names,
                    recursive_fs,
                    threads,
                    thread_state,
                )
            };

            if index != 0 {
                return -2;
            }

            let _g = crate::profile::scope(crate::profile::Phase::GatherAndReconstructLms);
            gather_lms_suffixes_8u_omp(t, sa, n, threads, thread_state);
            reconstruct_lms_suffixes_omp(sa, n, m, threads);
        }

        place_lms_suffixes_interval_8u(sa, n, m, flags, buckets);
    } else {
        sa[..n_usize].fill(0);
    }

    let _g = crate::profile::scope(crate::profile::Phase::InduceFinalOrder);
    induce_final_order_8u_omp(t, sa, n, k, flags, r, i, buckets, threads, thread_state)
}

fn libsais_main(
    t: &[u8],
    sa: &mut [SaSint],
    flags: SaSint,
    r: SaSint,
    i: Option<&mut [SaSint]>,
    fs: SaSint,
    freq: Option<&mut [SaSint]>,
    threads: SaSint,
) -> SaSint {
    let threads = normalize_omp_threads(threads);
    if threads > 1 {
        let mut thread_state =
            match alloc_for_input(threads, t.len(), if i.is_some() { 2 } else { 1 }) {
                Some(thread_state) => thread_state,
                None => return -2,
            };
        let mut buckets = vec![0; 8 * ALPHABET_SIZE];

        install_pool(threads as usize, || {
            libsais_main_8u(
                t,
                sa,
                &mut buckets,
                flags,
                r,
                i,
                fs,
                freq,
                threads,
                &mut thread_state,
            )
        })
    } else {
        let mut thread_state = [];
        let mut buckets = [0; 8 * ALPHABET_SIZE];

        libsais_main_8u(
            t,
            sa,
            &mut buckets,
            flags,
            r,
            i,
            fs,
            freq,
            threads,
            &mut thread_state,
        )
    }
}

pub(crate) fn libsais_main_int(
    t: &mut [SaSint],
    sa: &mut [SaSint],
    k: SaSint,
    fs: SaSint,
    threads: SaSint,
) -> SaSint {
    if let Some((mut ranks, alphabet)) = crate::compact_sparse_alphabet(t, k) {
        return libsais_main_int(&mut ranks, sa, alphabet, fs, threads);
    }

    let threads = normalize_omp_threads(threads);
    let mut thread_state = if threads > 1 {
        match alloc_for_input(threads, t.len(), 1) {
            Some(thread_state) => thread_state,
            None => return -2,
        }
    } else {
        Vec::new()
    };

    install_pool(threads.max(1) as usize, || {
        libsais_main_32s_entry(
            t,
            sa,
            SaSint::try_from(t.len()).expect("input length must fit SaSint"),
            k,
            fs,
            threads,
            &mut thread_state,
        )
    })
}

fn libsais_main_ctx(
    ctx: &mut Context,
    t: &[u8],
    sa: &mut [SaSint],
    flags: SaSint,
    r: SaSint,
    i: Option<&mut [SaSint]>,
    fs: SaSint,
    freq: Option<&mut [SaSint]>,
) -> SaSint {
    if ctx.threads <= 0 || ctx.buckets.len() != 8 * ALPHABET_SIZE {
        return -2;
    }

    let threads = ctx.threads as SaSint;
    let mut empty_thread_state = [];
    let thread_state = if ctx.threads > 1 {
        match ctx.thread_state.as_deref_mut() {
            Some(thread_state) if thread_state.len() >= ctx.threads as usize => thread_state,
            None => return -2,
            Some(_) => return -2,
        }
    } else {
        &mut empty_thread_state
    };
    let buckets = &mut ctx.buckets;

    install_pool(threads.max(1) as usize, || {
        libsais_main_8u(t, sa, buckets, flags, r, i, fs, freq, threads, thread_state)
    })
}

#[cfg(feature = "upstream-c")]
unsafe extern "C" {
    fn probe_public_libsais_freq(
        t: *const u8,
        sa: *mut SaSint,
        n: SaSint,
        fs: SaSint,
        freq: *mut SaSint,
    ) -> SaSint;

    fn probe_public_libsais_omp_freq(
        t: *const u8,
        sa: *mut SaSint,
        n: SaSint,
        fs: SaSint,
        freq: *mut SaSint,
        threads: SaSint,
    ) -> SaSint;
}

/// Wrapper around the bundled upstream C `libsais` implementation.
///
/// Available only with the `upstream-c` feature. Provides the same semantics as the Rust [`libsais`] function but defers all work to the C library; intended for the differential test suite and benchmarks.
///
/// - `t` (`[0..n-1]`): the input string.
/// - `sa` (`[0..n-1+fs]`): the output array of suffixes.
/// - `fs`: extra space available at the end of `sa`.
/// - `freq` (`[0..255]`): optional output symbol frequency table.
///
/// Returns 0 on success, -1 or -2 on error.
#[cfg(feature = "upstream-c")]
pub fn libsais_upstream_c(
    t: &[u8],
    sa: &mut [SaSint],
    fs: SaSint,
    freq: Option<&mut [SaSint]>,
) -> SaSint {
    if fs < 0
        || t.len() > SaSint::MAX as usize
        || sa.len()
            < t.len()
                .saturating_add(usize::try_from(fs).unwrap_or(usize::MAX))
    {
        return -1;
    }
    if let Some(freq) = freq.as_ref() {
        if freq.len() < ALPHABET_SIZE {
            return -1;
        }
    }

    let n = t.len() as SaSint;
    let freq_ptr = freq.map_or(std::ptr::null_mut(), |freq| freq.as_mut_ptr());
    unsafe { probe_public_libsais_freq(t.as_ptr(), sa.as_mut_ptr(), n, fs, freq_ptr) }
}

/// Wrapper around the bundled upstream C `libsais_omp` implementation.
///
/// Available only with the `upstream-c` feature. Same semantics as the Rust [`libsais_omp`] function but defers all work to the C library; intended for the differential test suite and benchmarks.
///
/// - `t` (`[0..n-1]`): the input string.
/// - `sa` (`[0..n-1+fs]`): the output array of suffixes.
/// - `fs`: extra space available at the end of `sa`.
/// - `freq` (`[0..255]`): optional output symbol frequency table.
/// - `threads`: number of worker threads (can be 0 for the implementation default).
///
/// Returns 0 on success, -1 or -2 on error.
#[cfg(feature = "upstream-c")]
pub fn libsais_upstream_c_omp(
    t: &[u8],
    sa: &mut [SaSint],
    fs: SaSint,
    freq: Option<&mut [SaSint]>,
    threads: SaSint,
) -> SaSint {
    if threads < 0 {
        return -1;
    }
    if fs < 0
        || t.len() > SaSint::MAX as usize
        || sa.len()
            < t.len()
                .saturating_add(usize::try_from(fs).unwrap_or(usize::MAX))
    {
        return -1;
    }
    if let Some(freq) = freq.as_ref() {
        if freq.len() < ALPHABET_SIZE {
            return -1;
        }
    }

    let n = t.len() as SaSint;
    let freq_ptr = freq.map_or(std::ptr::null_mut(), |freq| freq.as_mut_ptr());
    unsafe {
        probe_public_libsais_omp_freq(t.as_ptr(), sa.as_mut_ptr(), n, fs, freq_ptr, threads.max(1))
    }
}

/// Constructs the suffix array of a given string.
///
/// # Arguments
/// - `T`: [0..n-1] The input string.
/// - `SA`: [0..n-1+fs] The output array of suffixes.
/// - `n`: The length of the given string.
/// - `fs`: The extra space available at the end of SA array (0 should be enough for most cases).
/// - `freq`: [0..255] The output symbol frequency table (can be NULL).
///
/// # Returns
/// 0 if no error occurred, -1 or -2 otherwise.
pub fn libsais(t: &[u8], sa: &mut [SaSint], fs: SaSint, freq: Option<&mut [SaSint]>) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    if fs < 0
        || sa.len()
            < t.len()
                .saturating_add(usize::try_from(fs).unwrap_or(usize::MAX))
    {
        return -1;
    }
    if let Some(freq) = freq.as_ref() {
        if freq.len() < ALPHABET_SIZE {
            return -1;
        }
    }

    let n = t.len();
    if n <= 1 {
        if let Some(freq) = freq {
            freq[..ALPHABET_SIZE].fill(0);
            if n == 1 {
                freq[t[0] as usize] += 1;
            }
        }
        if n == 1 {
            sa[0] = 0;
        }
        return 0;
    }

    libsais_main(t, sa, LIBSAIS_FLAGS_NONE, 0, None, fs, freq, 1)
}

/// Constructs the generalized suffix array (GSA) of given string set.
///
/// # Arguments
/// - `T`: [0..n-1] The input string set using 0 as separators (T[n-1] must be 0).
/// - `SA`: [0..n-1+fs] The output array of suffixes.
/// - `n`: The length of the given string set.
/// - `fs`: The extra space available at the end of SA array (0 should be enough for most cases).
/// - `freq`: [0..255] The output symbol frequency table (can be NULL).
///
/// # Returns
/// 0 if no error occurred, -1 or -2 otherwise.
pub fn libsais_gsa(t: &[u8], sa: &mut [SaSint], fs: SaSint, freq: Option<&mut [SaSint]>) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    if fs < 0
        || sa.len()
            < t.len()
                .saturating_add(usize::try_from(fs).unwrap_or(usize::MAX))
    {
        return -1;
    }
    if let Some(freq) = freq.as_ref() {
        if freq.len() < ALPHABET_SIZE {
            return -1;
        }
    }

    let n = t.len();
    if n > 0 && t[n - 1] != 0 {
        return -1;
    }

    if n <= 1 {
        if let Some(freq) = freq {
            freq[..ALPHABET_SIZE].fill(0);
            if n == 1 {
                freq[t[0] as usize] += 1;
            }
        }
        if n == 1 {
            sa[0] = 0;
        }
        return 0;
    }

    libsais_main(t, sa, LIBSAIS_FLAGS_GSA, 0, None, fs, freq, 1)
}

/// Constructs the suffix array of a given integer array.
/// Note, during construction input array will be modified, but restored at the end if no errors occurred.
///
/// # Arguments
/// - `T`: [0..n-1] The input integer array.
/// - `SA`: [0..n-1+fs] The output array of suffixes.
/// - `n`: The length of the integer array.
/// - `k`: The alphabet size of the input integer array.
/// - `fs`: Extra space available at the end of SA array (can be 0, but 4k or better 6k is recommended for optimal performance).
///
/// # Returns
/// 0 if no error occurred, -1 or -2 otherwise.
pub fn libsais_int(t: &mut [SaSint], sa: &mut [SaSint], k: SaSint, fs: SaSint) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    if t.len() > 1 && (k <= 0 || !crate::symbols_are_below(t, k)) {
        return -1;
    }
    if fs < 0
        || sa.len()
            < t.len()
                .saturating_add(usize::try_from(fs).unwrap_or(usize::MAX))
    {
        return -1;
    }

    if t.len() <= 1 {
        if t.len() == 1 {
            sa[0] = 0;
        }
        return 0;
    }

    libsais_main_int(t, sa, k, fs, 1)
}

/// Constructs the suffix array of a given string using libsais context.
///
/// # Arguments
/// - `ctx`: The libsais context.
/// - `T`: [0..n-1] The input string.
/// - `SA`: [0..n-1+fs] The output array of suffixes.
/// - `n`: The length of the given string.
/// - `fs`: The extra space available at the end of SA array (0 should be enough for most cases).
/// - `freq`: [0..255] The output symbol frequency table (can be NULL).
///
/// # Returns
/// 0 if no error occurred, -1 or -2 otherwise.
pub fn libsais_ctx(
    ctx: &mut Context,
    t: &[u8],
    sa: &mut [SaSint],
    fs: SaSint,
    freq: Option<&mut [SaSint]>,
) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    if fs < 0
        || sa.len()
            < t.len()
                .saturating_add(usize::try_from(fs).unwrap_or(usize::MAX))
    {
        return -1;
    }
    if let Some(freq) = freq.as_ref() {
        if freq.len() < ALPHABET_SIZE {
            return -1;
        }
    }

    let n = t.len();
    if n <= 1 {
        if let Some(freq) = freq {
            freq[..ALPHABET_SIZE].fill(0);
            if n == 1 {
                freq[t[0] as usize] += 1;
            }
        }
        if n == 1 {
            sa[0] = 0;
        }
        return 0;
    }

    libsais_main_ctx(ctx, t, sa, LIBSAIS_FLAGS_NONE, 0, None, fs, freq)
}

/// Constructs the generalized suffix array (GSA) of given string set using libsais context.
///
/// # Arguments
/// - `ctx`: The libsais context.
/// - `T`: [0..n-1] The input string set using 0 as separators (T[n-1] must be 0).
/// - `SA`: [0..n-1+fs] The output array of suffixes.
/// - `n`: The length of the given string set.
/// - `fs`: The extra space available at the end of SA array (0 should be enough for most cases).
/// - `freq`: [0..255] The output symbol frequency table (can be NULL).
///
/// # Returns
/// 0 if no error occurred, -1 or -2 otherwise.
pub fn libsais_gsa_ctx(
    ctx: &mut Context,
    t: &[u8],
    sa: &mut [SaSint],
    fs: SaSint,
    freq: Option<&mut [SaSint]>,
) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    if fs < 0
        || sa.len()
            < t.len()
                .saturating_add(usize::try_from(fs).unwrap_or(usize::MAX))
    {
        return -1;
    }
    if let Some(freq) = freq.as_ref() {
        if freq.len() < ALPHABET_SIZE {
            return -1;
        }
    }

    let n = t.len();
    if n > 0 && t[n - 1] != 0 {
        return -1;
    }

    if n <= 1 {
        if let Some(freq) = freq {
            freq[..ALPHABET_SIZE].fill(0);
            if n == 1 {
                freq[t[0] as usize] += 1;
            }
        }
        if n == 1 {
            sa[0] = 0;
        }
        return 0;
    }

    libsais_main_ctx(ctx, t, sa, LIBSAIS_FLAGS_GSA, 0, None, fs, freq)
}

/// Sorts cyclic rotations without a sentinel. Returns the zero-based primary
/// row or a negative status. Scratch space must hold `t.len() + fs` entries.
pub fn libsais_bwt_cyclic(
    t: &[u8],
    u: &mut [u8],
    a: &mut [SaSint],
    fs: SaSint,
    freq: Option<&mut [SaSint]>,
) -> SaSint {
    crate::cyclic::forward(t, u, a, fs, |rotated, sa| libsais(rotated, sa, fs, freq))
        .unwrap_or_else(|status| status)
}

/// Reverses a cyclic BWT with a zero-based primary row. The rank walk is
/// serial and uses the first `t.len()` entries of caller-provided scratch.
pub fn libsais_unbwt_cyclic(
    t: &[u8],
    u: &mut [u8],
    a: &mut [SaSint],
    freq: Option<&[SaSint]>,
    index: SaSint,
) -> SaSint {
    crate::cyclic::inverse(t, u, a, freq, index).unwrap_or_else(|status| status)
}

/// Sorts cyclic rotations without a sentinel. Returns the zero-based primary
/// row or a negative status. Scratch space must hold `t.len() + fs` entries.
pub fn libsais_bwt_cyclic_omp(
    t: &[u8],
    u: &mut [u8],
    a: &mut [SaSint],
    fs: SaSint,
    freq: Option<&mut [SaSint]>,
    threads: SaSint,
) -> SaSint {
    crate::cyclic::forward(t, u, a, fs, |rotated, sa| {
        libsais_omp(rotated, sa, fs, freq, threads)
    })
    .unwrap_or_else(|status| status)
}

/// Reverses a cyclic BWT with a zero-based primary row. The rank walk is
/// serial and uses the first `t.len()` entries of caller-provided scratch.
pub fn libsais_unbwt_cyclic_omp(
    t: &[u8],
    u: &mut [u8],
    a: &mut [SaSint],
    freq: Option<&[SaSint]>,
    index: SaSint,
    threads: SaSint,
) -> SaSint {
    if threads < 0 {
        return -1;
    }
    crate::cyclic::inverse(t, u, a, freq, index).unwrap_or_else(|status| status)
}

/// Sorts cyclic rotations without a sentinel. Returns the zero-based primary
/// row or a negative status. Scratch space must hold `t.len() + fs` entries.
pub fn libsais_bwt_cyclic_ctx(
    ctx: &mut Context,
    t: &[u8],
    u: &mut [u8],
    a: &mut [SaSint],
    fs: SaSint,
    freq: Option<&mut [SaSint]>,
) -> SaSint {
    crate::cyclic::forward(t, u, a, fs, |rotated, sa| {
        libsais_ctx(ctx, rotated, sa, fs, freq)
    })
    .unwrap_or_else(|status| status)
}

/// Reverses a cyclic BWT with a zero-based primary row. The rank walk is
/// serial and uses the first `t.len()` entries of caller-provided scratch.
pub fn libsais_unbwt_cyclic_ctx(
    _ctx: &mut UnbwtContext,
    t: &[u8],
    u: &mut [u8],
    a: &mut [SaSint],
    freq: Option<&[SaSint]>,
    index: SaSint,
) -> SaSint {
    crate::cyclic::inverse(t, u, a, freq, index).unwrap_or_else(|status| status)
}

/// Constructs the burrows-wheeler transformed string (BWT) of a given string.
///
/// # Arguments
/// - `T`: [0..n-1] The input string.
/// - `U`: [0..n-1] The output string.
/// - `A`: [0..n-1+fs] The temporary array.
/// - `n`: The length of the given string.
/// - `fs`: The extra space available at the end of A array (0 should be enough for most cases).
/// - `freq`: [0..255] The output symbol frequency table (can be NULL).
///
/// # Returns
/// The primary index if no error occurred, -1 or -2 otherwise.
pub fn libsais_bwt(
    t: &[u8],
    u: &mut [u8],
    a: &mut [SaSint],
    fs: SaSint,
    freq: Option<&mut [SaSint]>,
) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    if fs < 0
        || u.len() < t.len()
        || a.len()
            < t.len()
                .saturating_add(usize::try_from(fs).unwrap_or(usize::MAX))
    {
        return -1;
    }
    if let Some(freq) = freq.as_ref() {
        if freq.len() < ALPHABET_SIZE {
            return -1;
        }
    }

    let n = t.len();
    if n <= 1 {
        if let Some(freq) = freq {
            freq[..ALPHABET_SIZE].fill(0);
            if n == 1 {
                u[0] = t[0];
                freq[t[0] as usize] += 1;
            }
        } else if n == 1 {
            u[0] = t[0];
        }
        return n as SaSint;
    }

    let mut index = libsais_main(t, a, LIBSAIS_FLAGS_BWT, 0, None, fs, freq, 1);
    if index >= 0 {
        index += 1;
        let split = usize::try_from(index).expect("index must be non-negative");
        u[0] = t[n - 1];
        bwt_copy_8u_omp(&mut u[1..split], &a[..split - 1], index - 1, 1);
        bwt_copy_8u_omp(
            &mut u[split..n],
            &a[split..n],
            SaSint::try_from(n - split).expect("fits"),
            1,
        );
    }
    index
}

/// Constructs the burrows-wheeler transformed string (BWT) of a given string with auxiliary indexes.
///
/// # Arguments
/// - `T`: [0..n-1] The input string.
/// - `U`: [0..n-1] The output string.
/// - `A`: [0..n-1+fs] The temporary array.
/// - `n`: The length of the given string.
/// - `fs`: The extra space available at the end of A array (0 should be enough for most cases).
/// - `freq`: [0..255] The output symbol frequency table (can be NULL).
/// - `r`: The sampling rate for auxiliary indexes (must be power of 2).
/// - `I`: [0..(n-1)/r] The output auxiliary indexes.
///
/// # Returns
/// 0 if no error occurred, -1 or -2 otherwise.
pub fn libsais_bwt_aux(
    t: &[u8],
    u: &mut [u8],
    a: &mut [SaSint],
    fs: SaSint,
    freq: Option<&mut [SaSint]>,
    r: SaSint,
    i: &mut [SaSint],
) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    let n = t.len();
    if fs < 0
        || r < 2
        || (r & (r - 1)) != 0
        || u.len() < n
        || a.len() < n.saturating_add(usize::try_from(fs).unwrap_or(usize::MAX))
        || freq.as_ref().is_some_and(|freq| freq.len() < ALPHABET_SIZE)
    {
        return -1;
    }
    let sample_count = if n == 0 {
        1
    } else {
        usize::try_from((SaSint::try_from(n).expect("input length must fit SaSint") - 1) / r)
            .expect("sample count must be non-negative")
            + 1
    };
    if i.len() < sample_count {
        return -1;
    }

    if n <= 1 {
        if let Some(freq) = freq {
            freq[..ALPHABET_SIZE].fill(0);
            if n == 1 {
                u[0] = t[0];
                freq[t[0] as usize] += 1;
            }
        } else if n == 1 {
            u[0] = t[0];
        }
        i[0] = n as SaSint;
        return 0;
    }

    let index = libsais_main(t, a, LIBSAIS_FLAGS_BWT, r, Some(i), fs, freq, 1);
    if index == 0 {
        let split = usize::try_from(i[0]).expect("primary index must be non-negative");
        u[0] = t[n - 1];
        bwt_copy_8u_omp(&mut u[1..split], &a[..split - 1], i[0] - 1, 1);
        bwt_copy_8u_omp(
            &mut u[split..n],
            &a[split..n],
            SaSint::try_from(n - split).expect("fits"),
            1,
        );
    }
    index
}

/// Constructs the burrows-wheeler transformed string (BWT) of a given string using libsais context.
///
/// # Arguments
/// - `ctx`: The libsais context.
/// - `T`: [0..n-1] The input string.
/// - `U`: [0..n-1] The output string.
/// - `A`: [0..n-1+fs] The temporary array.
/// - `n`: The length of the given string.
/// - `fs`: The extra space available at the end of A array (0 should be enough for most cases).
/// - `freq`: [0..255] The output symbol frequency table (can be NULL).
///
/// # Returns
/// The primary index if no error occurred, -1 or -2 otherwise.
pub fn libsais_bwt_ctx(
    ctx: &mut Context,
    t: &[u8],
    u: &mut [u8],
    a: &mut [SaSint],
    fs: SaSint,
    freq: Option<&mut [SaSint]>,
) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    if fs < 0
        || u.len() < t.len()
        || a.len()
            < t.len()
                .saturating_add(usize::try_from(fs).unwrap_or(usize::MAX))
    {
        return -1;
    }
    if let Some(freq) = freq.as_ref() {
        if freq.len() < ALPHABET_SIZE {
            return -1;
        }
    }

    let n = t.len();
    if n <= 1 {
        if let Some(freq) = freq {
            freq[..ALPHABET_SIZE].fill(0);
            if n == 1 {
                u[0] = t[0];
                freq[t[0] as usize] += 1;
            }
        } else if n == 1 {
            u[0] = t[0];
        }
        return n as SaSint;
    }

    let mut index = libsais_main_ctx(ctx, t, a, LIBSAIS_FLAGS_BWT, 0, None, fs, freq);
    if index >= 0 {
        index += 1;
        let split = usize::try_from(index).expect("index must be non-negative");
        u[0] = t[n - 1];
        bwt_copy_8u_omp(
            &mut u[1..split],
            &a[..split - 1],
            index - 1,
            ctx.threads as SaSint,
        );
        bwt_copy_8u_omp(
            &mut u[split..n],
            &a[split..n],
            SaSint::try_from(n - split).expect("fits"),
            ctx.threads as SaSint,
        );
    }
    index
}

/// Constructs the burrows-wheeler transformed string (BWT) of a given string with auxiliary indexes using libsais context.
///
/// # Arguments
/// - `ctx`: The libsais context.
/// - `T`: [0..n-1] The input string.
/// - `U`: [0..n-1] The output string.
/// - `A`: [0..n-1+fs] The temporary array.
/// - `n`: The length of the given string.
/// - `fs`: The extra space available at the end of A array (0 should be enough for most cases).
/// - `freq`: [0..255] The output symbol frequency table (can be NULL).
/// - `r`: The sampling rate for auxiliary indexes (must be power of 2).
/// - `I`: [0..(n-1)/r] The output auxiliary indexes.
///
/// # Returns
/// 0 if no error occurred, -1 or -2 otherwise.
pub fn libsais_bwt_aux_ctx(
    ctx: &mut Context,
    t: &[u8],
    u: &mut [u8],
    a: &mut [SaSint],
    fs: SaSint,
    freq: Option<&mut [SaSint]>,
    r: SaSint,
    i: &mut [SaSint],
) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    let n = t.len();
    if fs < 0
        || r < 2
        || (r & (r - 1)) != 0
        || u.len() < n
        || a.len() < n.saturating_add(usize::try_from(fs).unwrap_or(usize::MAX))
    {
        return -1;
    }
    if let Some(freq) = freq.as_ref() {
        if freq.len() < ALPHABET_SIZE {
            return -1;
        }
    }
    let sample_count = if n == 0 {
        1
    } else {
        usize::try_from((SaSint::try_from(n).expect("input length must fit SaSint") - 1) / r)
            .expect("sample count must be non-negative")
            + 1
    };
    if i.len() < sample_count {
        return -1;
    }

    if n <= 1 {
        if let Some(freq) = freq {
            freq[..ALPHABET_SIZE].fill(0);
            if n == 1 {
                u[0] = t[0];
                freq[t[0] as usize] += 1;
            }
        } else if n == 1 {
            u[0] = t[0];
        }
        i[0] = n as SaSint;
        return 0;
    }

    let index = libsais_main_ctx(ctx, t, a, LIBSAIS_FLAGS_BWT, r, Some(i), fs, freq);
    if index == 0 {
        let split = usize::try_from(i[0]).expect("primary index must be non-negative");
        u[0] = t[n - 1];
        bwt_copy_8u_omp(
            &mut u[1..split],
            &a[..split - 1],
            i[0] - 1,
            ctx.threads as SaSint,
        );
        bwt_copy_8u_omp(
            &mut u[split..n],
            &a[split..n],
            SaSint::try_from(n - split).expect("fits"),
            ctx.threads as SaSint,
        );
    }
    index
}

/// Creates the libsais context that allows reusing allocated memory with each parallel libsais operation using OpenMP.
/// In multi-threaded environments, use one context per thread for parallel executions.
///
/// # Arguments
/// - `threads`: The number of OpenMP threads to use (can be 0 for OpenMP default).
///
/// # Returns
/// the libsais context, NULL otherwise.
pub fn create_ctx_omp(threads: SaSint) -> Option<Context> {
    if threads < 0 {
        return None;
    }

    create_ctx_main(normalize_omp_threads(threads))
}

/// Constructs the suffix array of a given string in parallel using OpenMP.
///
/// # Arguments
/// - `T`: [0..n-1] The input string.
/// - `SA`: [0..n-1+fs] The output array of suffixes.
/// - `n`: The length of the given string.
/// - `fs`: The extra space available at the end of SA array (0 should be enough for most cases).
/// - `freq`: [0..255] The output symbol frequency table (can be NULL).
/// - `threads`: The number of OpenMP threads to use (can be 0 for OpenMP default).
///
/// # Returns
/// 0 if no error occurred, -1 or -2 otherwise.
pub fn libsais_omp(
    t: &[u8],
    sa: &mut [SaSint],
    fs: SaSint,
    freq: Option<&mut [SaSint]>,
    threads: SaSint,
) -> SaSint {
    if fs < 0 || sa.len() < t.len().saturating_add(fs as usize) || t.len() > SaSint::MAX as usize {
        return -1;
    }
    if threads < 0 {
        return -1;
    }
    if let Some(freq) = freq.as_ref() {
        if freq.len() < ALPHABET_SIZE {
            return -1;
        }
    }
    let n = t.len();
    if n <= 1 {
        if let Some(freq) = freq {
            freq[..ALPHABET_SIZE].fill(0);
            if n == 1 {
                sa[0] = 0;
                freq[t[0] as usize] += 1;
            }
        } else if n == 1 {
            sa[0] = 0;
        }
        return 0;
    }

    let threads = normalize_omp_threads(threads);
    run_rayon_with_threads(threads as usize, || {
        libsais_main(t, sa, LIBSAIS_FLAGS_NONE, 0, None, fs, freq, threads)
    })
}

/// Constructs the generalized suffix array (GSA) of given string set in parallel using OpenMP.
///
/// # Arguments
/// - `T`: [0..n-1] The input string set using 0 as separators (T[n-1] must be 0).
/// - `SA`: [0..n-1+fs] The output array of suffixes.
/// - `n`: The length of the given string set.
/// - `fs`: The extra space available at the end of SA array (0 should be enough for most cases).
/// - `freq`: [0..255] The output symbol frequency table (can be NULL).
/// - `threads`: The number of OpenMP threads to use (can be 0 for OpenMP default).
///
/// # Returns
/// 0 if no error occurred, -1 or -2 otherwise.
pub fn libsais_gsa_omp(
    t: &[u8],
    sa: &mut [SaSint],
    fs: SaSint,
    freq: Option<&mut [SaSint]>,
    threads: SaSint,
) -> SaSint {
    if fs < 0 || sa.len() < t.len().saturating_add(fs as usize) || t.len() > SaSint::MAX as usize {
        return -1;
    }
    if threads < 0 || t.last().copied().unwrap_or(0) != 0 {
        return -1;
    }
    if let Some(freq) = freq.as_ref() {
        if freq.len() < ALPHABET_SIZE {
            return -1;
        }
    }
    let n = t.len();
    if n <= 1 {
        if let Some(freq) = freq {
            freq[..ALPHABET_SIZE].fill(0);
            if n == 1 {
                sa[0] = 0;
                freq[t[0] as usize] += 1;
            }
        } else if n == 1 {
            sa[0] = 0;
        }
        return 0;
    }

    libsais_main(
        t,
        sa,
        LIBSAIS_FLAGS_GSA,
        0,
        None,
        fs,
        freq,
        normalize_omp_threads(threads),
    )
}

/// Constructs the suffix array of a given integer array in parallel using OpenMP.
/// Note, during construction input array will be modified, but restored at the end if no errors occurred.
///
/// # Arguments
/// - `T`: [0..n-1] The input integer array.
/// - `SA`: [0..n-1+fs] The output array of suffixes.
/// - `n`: The length of the integer array.
/// - `k`: The alphabet size of the input integer array.
/// - `fs`: Extra space available at the end of SA array (can be 0, but 4k or better 6k is recommended for optimal performance).
/// - `threads`: The number of OpenMP threads to use (can be 0 for OpenMP default).
///
/// # Returns
/// 0 if no error occurred, -1 or -2 otherwise.
pub fn libsais_int_omp(
    t: &mut [SaSint],
    sa: &mut [SaSint],
    k: SaSint,
    fs: SaSint,
    threads: SaSint,
) -> SaSint {
    if fs < 0 || sa.len() < t.len().saturating_add(fs as usize) || t.len() > SaSint::MAX as usize {
        return -1;
    }
    if t.len() > 1 && (k <= 0 || !crate::symbols_are_below(t, k)) {
        return -1;
    }
    if threads < 0 {
        return -1;
    }
    if t.len() <= 1 {
        if t.len() == 1 {
            sa[0] = 0;
        }
        return 0;
    }

    libsais_main_int(t, sa, k, fs, normalize_omp_threads(threads))
}

/// Constructs the burrows-wheeler transformed string (BWT) of a given string in parallel using OpenMP.
///
/// # Arguments
/// - `T`: [0..n-1] The input string.
/// - `U`: [0..n-1] The output string.
/// - `A`: [0..n-1+fs] The temporary array.
/// - `n`: The length of the given string.
/// - `fs`: The extra space available at the end of A array (0 should be enough for most cases).
/// - `freq`: [0..255] The output symbol frequency table (can be NULL).
/// - `threads`: The number of OpenMP threads to use (can be 0 for OpenMP default).
///
/// # Returns
/// The primary index if no error occurred, -1 or -2 otherwise.
pub fn libsais_bwt_omp(
    t: &[u8],
    u: &mut [u8],
    a: &mut [SaSint],
    fs: SaSint,
    freq: Option<&mut [SaSint]>,
    threads: SaSint,
) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    let n = t.len();
    if threads < 0
        || fs < 0
        || u.len() < n
        || a.len() < n.saturating_add(usize::try_from(fs).unwrap_or(usize::MAX))
        || freq.as_ref().is_some_and(|freq| freq.len() < ALPHABET_SIZE)
    {
        return -1;
    }

    if n <= 1 {
        if let Some(freq) = freq {
            freq[..ALPHABET_SIZE].fill(0);
            if n == 1 {
                u[0] = t[0];
                freq[t[0] as usize] += 1;
            }
        } else if n == 1 {
            u[0] = t[0];
        }
        return n as SaSint;
    }

    let threads = normalize_omp_threads(threads);
    let mut index = libsais_main(t, a, LIBSAIS_FLAGS_BWT, 0, None, fs, freq, threads);
    if index >= 0 {
        index += 1;
        let index_usize = usize::try_from(index).expect("index must be non-negative");
        u[0] = t[n - 1];
        bwt_copy_8u_omp(
            &mut u[1..index_usize],
            &a[..index_usize - 1],
            index - 1,
            threads,
        );
        bwt_copy_8u_omp(
            &mut u[index_usize..n],
            &a[index_usize..n],
            SaSint::try_from(n - index_usize).expect("fits"),
            threads,
        );
    }
    index
}

/// Constructs the burrows-wheeler transformed string (BWT) of a given string with auxiliary indexes in parallel using OpenMP.
///
/// # Arguments
/// - `T`: [0..n-1] The input string.
/// - `U`: [0..n-1] The output string.
/// - `A`: [0..n-1+fs] The temporary array.
/// - `n`: The length of the given string.
/// - `fs`: The extra space available at the end of A array (0 should be enough for most cases).
/// - `freq`: [0..255] The output symbol frequency table (can be NULL).
/// - `r`: The sampling rate for auxiliary indexes (must be power of 2).
/// - `I`: [0..(n-1)/r] The output auxiliary indexes.
/// - `threads`: The number of OpenMP threads to use (can be 0 for OpenMP default).
///
/// # Returns
/// 0 if no error occurred, -1 or -2 otherwise.
pub fn libsais_bwt_aux_omp(
    t: &[u8],
    u: &mut [u8],
    a: &mut [SaSint],
    fs: SaSint,
    freq: Option<&mut [SaSint]>,
    r: SaSint,
    i: &mut [SaSint],
    threads: SaSint,
) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    let n = t.len();
    if threads < 0
        || fs < 0
        || r < 2
        || (r & (r - 1)) != 0
        || u.len() < n
        || a.len() < n.saturating_add(usize::try_from(fs).unwrap_or(usize::MAX))
    {
        return -1;
    }
    if let Some(freq) = freq.as_ref() {
        if freq.len() < ALPHABET_SIZE {
            return -1;
        }
    }
    let sample_count = if n == 0 {
        1
    } else {
        usize::try_from((SaSint::try_from(n).expect("input length must fit SaSint") - 1) / r)
            .expect("sample count must be non-negative")
            + 1
    };
    if i.len() < sample_count {
        return -1;
    }
    if n <= 1 {
        if let Some(freq) = freq {
            freq[..ALPHABET_SIZE].fill(0);
            if n == 1 {
                u[0] = t[0];
                freq[t[0] as usize] += 1;
            }
        } else if n == 1 {
            u[0] = t[0];
        }
        i[0] = n as SaSint;
        return 0;
    }

    let threads = normalize_omp_threads(threads);
    let index = libsais_main(t, a, LIBSAIS_FLAGS_BWT, r, Some(i), fs, freq, threads);
    if index == 0 {
        let split = usize::try_from(i[0]).expect("primary index must be non-negative");
        u[0] = t[n - 1];
        bwt_copy_8u_omp(&mut u[1..split], &a[..split - 1], i[0] - 1, threads);
        bwt_copy_8u_omp(
            &mut u[split..n],
            &a[split..n],
            SaSint::try_from(n - split).expect("fits"),
            threads,
        );
    }
    index
}

/// Internal helper: compute phi.
fn compute_phi(
    sa: &[SaSint],
    plcp: &mut [SaSint],
    n: SaSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> bool {
    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let end = start + size;
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let mut i = start;
    let mut k = if omp_block_start > 0 {
        sa[start - 1]
    } else {
        n
    };

    let fast_end = omp_block_start + omp_block_size - 64 - 3;
    while (i as FastSint) < fast_end {
        let Some(slot) = usize::try_from(sa[i])
            .ok()
            .and_then(|index| plcp.get_mut(index))
        else {
            return false;
        };
        *slot = k;
        k = sa[i];
        let Some(slot) = usize::try_from(sa[i + 1])
            .ok()
            .and_then(|index| plcp.get_mut(index))
        else {
            return false;
        };
        *slot = k;
        k = sa[i + 1];
        let Some(slot) = usize::try_from(sa[i + 2])
            .ok()
            .and_then(|index| plcp.get_mut(index))
        else {
            return false;
        };
        *slot = k;
        k = sa[i + 2];
        let Some(slot) = usize::try_from(sa[i + 3])
            .ok()
            .and_then(|index| plcp.get_mut(index))
        else {
            return false;
        };
        *slot = k;
        k = sa[i + 3];
        i += 4;
    }

    while i < end.min(n_usize) {
        let Some(slot) = usize::try_from(sa[i])
            .ok()
            .and_then(|index| plcp.get_mut(index))
        else {
            return false;
        };
        *slot = k;
        k = sa[i];
        i += 1;
    }
    true
}

/// Internal helper: compute phi (OpenMP variant). False if a suffix is out of
/// range. The stores are relaxed atomics, which cost the same as plain ones, so
/// that an array holding a suffix twice cannot cause a data race.
fn compute_phi_omp(sa: &[SaSint], plcp: &mut [SaSint], n: SaSint, threads: SaSint) -> bool {
    use std::sync::atomic::{AtomicBool, AtomicI32, Ordering::Relaxed};

    // The alignments differ on some 32-bit targets.
    let same_layout = std::mem::align_of::<AtomicI32>() == std::mem::align_of::<SaSint>();
    if threads == 1 || n < 65_536 || !same_layout {
        return compute_phi(sa, plcp, n, 0, n as FastSint);
    }

    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let threads_usize = usize::try_from(threads).expect("threads must be non-negative");
    let block_stride = (n_usize / threads_usize) & !15;
    let sa = &sa[..n_usize];
    let plcp = &mut plcp[..n_usize];
    // SAFETY: same size and alignment, and the exclusive borrow is held for as
    // long as the shared view of it.
    let plcp = unsafe { &*(std::ptr::from_mut(plcp) as *const [AtomicI32]) };
    let valid = AtomicBool::new(true);

    crate::install_pool(threads_usize, || {
        for_each_thread(threads_usize, |thread| {
            let start = thread * block_stride;
            let end = if thread + 1 < threads_usize {
                start + block_stride
            } else {
                n_usize
            };
            let mut k = if start > 0 { sa[start - 1] } else { n };
            for &suffix in &sa[start..end] {
                let Some(slot) = usize::try_from(suffix)
                    .ok()
                    .and_then(|index| plcp.get(index))
                else {
                    valid.store(false, Relaxed);
                    return;
                };
                slot.store(k, Relaxed);
                k = suffix;
            }
        })
    });
    valid.into_inner()
}

/// Internal helper: compute plcp.
fn compute_plcp(
    t: &[u8],
    plcp: &mut [SaSint],
    n: FastSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> bool {
    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let end = start + size;
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let mut l = 0usize;

    for i in start..end.min(n_usize) {
        // Negative if no suffix led here: the array was not a permutation.
        let Ok(k) = usize::try_from(plcp[i]) else {
            return false;
        };
        let m = n_usize - i.max(k);
        l = crate::extend_prefix::<_, false>(t, i, k, l, m);
        plcp[i] = SaSint::try_from(l).expect("LCP length must fit SaSint");
        l = l.saturating_sub(1);
    }
    true
}

/// Internal helper: compute plcp (OpenMP variant).
fn compute_plcp_omp(t: &[u8], plcp: &mut [SaSint], n: SaSint, threads: SaSint) -> bool {
    if threads == 1 || n < 65_536 {
        return compute_plcp(t, plcp, n as FastSint, 0, n as FastSint);
    }

    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let threads_usize = usize::try_from(threads).expect("threads must be non-negative");
    let chunk_size = ((n_usize / threads_usize) & !15usize).max(16);
    crate::install_pool(threads_usize, || {
        plcp[..n_usize]
            .par_chunks_mut(chunk_size)
            .enumerate()
            .try_for_each(|(chunk_index, chunk)| {
                let start = chunk_index * chunk_size;
                let mut l = 0usize;
                for (offset, value) in chunk.iter_mut().enumerate() {
                    let i = start + offset;
                    let k = usize::try_from(*value).ok()?;
                    let m = n_usize - i.max(k);
                    l = crate::extend_prefix::<_, false>(t, i, k, l, m);
                    *value = SaSint::try_from(l).expect("LCP length must fit SaSint");
                    l = l.saturating_sub(1);
                }
                Some(())
            })
    })
    .is_some()
}

/// Internal helper: compute plcp gsa.
fn compute_plcp_gsa(
    t: &[u8],
    plcp: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> bool {
    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let end = start + size;
    let mut l = 0usize;

    for i in start..end.min(t.len()) {
        // Negative if no suffix led here: the array was not a permutation.
        let Ok(k) = usize::try_from(plcp[i]) else {
            return false;
        };
        l = crate::extend_prefix::<_, true>(t, i, k, l, t.len() - i.max(k));
        plcp[i] = SaSint::try_from(l).expect("LCP length must fit SaSint");
        l = l.saturating_sub(1);
    }
    true
}

/// Internal helper: compute plcp gsa (OpenMP variant).
fn compute_plcp_gsa_omp(t: &[u8], plcp: &mut [SaSint], n: SaSint, threads: SaSint) -> bool {
    if threads == 1 || n < 65_536 {
        return compute_plcp_gsa(t, plcp, 0, n as FastSint);
    }

    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let threads_usize = usize::try_from(threads).expect("threads must be non-negative");
    let chunk_size = ((n_usize / threads_usize) & !15usize).max(16);
    crate::install_pool(threads_usize, || {
        plcp[..n_usize]
            .par_chunks_mut(chunk_size)
            .enumerate()
            .try_for_each(|(chunk_index, chunk)| {
                let start = chunk_index * chunk_size;
                let mut l = 0usize;
                for (offset, value) in chunk.iter_mut().enumerate() {
                    let i = start + offset;
                    let k = usize::try_from(*value).ok()?;
                    l = crate::extend_prefix::<_, true>(t, i, k, l, t.len() - i.max(k));
                    *value = SaSint::try_from(l).expect("LCP length must fit SaSint");
                    l = l.saturating_sub(1);
                }
                Some(())
            })
    })
    .is_some()
}

/// Internal helper: compute plcp int.
fn compute_plcp_int(
    t: &[SaSint],
    plcp: &mut [SaSint],
    n: FastSint,
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> bool {
    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let end = start + size;
    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let mut l = 0usize;

    for i in start..end.min(n_usize) {
        // Negative if no suffix led here: the array was not a permutation.
        let Ok(k) = usize::try_from(plcp[i]) else {
            return false;
        };
        let m = n_usize - i.max(k);
        l = crate::extend_prefix::<_, false>(t, i, k, l, m);
        plcp[i] = SaSint::try_from(l).expect("LCP length must fit SaSint");
        l = l.saturating_sub(1);
    }
    true
}

/// Internal helper: compute plcp int (OpenMP variant).
fn compute_plcp_int_omp(t: &[SaSint], plcp: &mut [SaSint], n: SaSint, threads: SaSint) -> bool {
    if threads == 1 || n < 65_536 {
        return compute_plcp_int(t, plcp, n as FastSint, 0, n as FastSint);
    }

    let n_usize = usize::try_from(n).expect("n must be non-negative");
    let threads_usize = usize::try_from(threads).expect("threads must be non-negative");
    let chunk_size = ((n_usize / threads_usize) & !15usize).max(16);
    crate::install_pool(threads_usize, || {
        plcp[..n_usize]
            .par_chunks_mut(chunk_size)
            .enumerate()
            .try_for_each(|(chunk_index, chunk)| {
                let start = chunk_index * chunk_size;
                let mut l = 0usize;
                for (offset, value) in chunk.iter_mut().enumerate() {
                    let i = start + offset;
                    let k = usize::try_from(*value).ok()?;
                    let m = n_usize - i.max(k);
                    l = crate::extend_prefix::<_, false>(t, i, k, l, m);
                    *value = SaSint::try_from(l).expect("LCP length must fit SaSint");
                    l = l.saturating_sub(1);
                }
                Some(())
            })
    })
    .is_some()
}

/// Internal helper: compute lcp.
fn compute_lcp(
    plcp: &[SaSint],
    sa: &[SaSint],
    lcp: &mut [SaSint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) -> bool {
    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let size = usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    let end = start + size;

    for i in start..end.min(sa.len()) {
        let Some(value) = usize::try_from(sa[i])
            .ok()
            .and_then(|index| plcp.get(index))
        else {
            return false;
        };
        lcp[i] = *value;
    }
    true
}

/// Internal helper: compute lcp (OpenMP variant).
#[doc(hidden)]
pub fn compute_lcp_omp(
    plcp: &[SaSint],
    sa: &[SaSint],
    lcp: &mut [SaSint],
    n: SaSint,
    threads: SaSint,
) {
    lcp_in_blocks(plcp, sa, lcp, n, threads);
}

fn lcp_in_blocks(
    plcp: &[SaSint],
    sa: &[SaSint],
    lcp: &mut [SaSint],
    n: SaSint,
    threads: SaSint,
) -> bool {
    if threads <= 0
        || usize::try_from(n).map_or(true, |size| size > sa.len().min(plcp.len()).min(lcp.len()))
        || usize::try_from(threads).is_err()
    {
        return false;
    }
    if threads == 1 || n < 65_536 {
        return compute_lcp(plcp, sa, lcp, 0, n as FastSint);
    }

    let n_usize = usize::try_from(n).expect("n must be non-negative");
    assert!(plcp.len() >= n_usize);
    assert!(sa.len() >= n_usize);
    assert!(lcp.len() >= n_usize);
    let threads_usize = usize::try_from(threads).expect("threads must be non-negative");
    let chunk_size = ((n_usize / threads_usize) & !15usize).max(16);
    crate::install_pool(threads_usize, || {
        lcp[..n_usize]
            .par_chunks_mut(chunk_size)
            .enumerate()
            .try_for_each(|(chunk_index, chunk)| {
                let start = chunk_index * chunk_size;
                for (out, &suffix) in chunk.iter_mut().zip(&sa[start..]) {
                    *out = *plcp.get(usize::try_from(suffix).ok()?)?;
                }
                Some(())
            })
    })
    .is_some()
}

/// Constructs the permuted longest common prefix array (PLCP) of a given string and a suffix array.
///
/// # Arguments
/// - `T`: [0..n-1] The input string.
/// - `SA`: [0..n-1] The input suffix array.
/// - `PLCP`: [0..n-1] The output permuted longest common prefix array.
/// - `n`: The length of the string and the suffix array.
///
/// # Returns
/// 0 if no error occurred, -1 otherwise.
pub fn libsais_plcp(t: &[u8], sa: &[SaSint], plcp: &mut [SaSint]) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    if sa.len() != t.len() || plcp.len() != t.len() {
        return -1;
    }
    if t.len() <= 1 {
        if t.len() == 1 {
            if sa[0] != 0 {
                return -1;
            }
            plcp[0] = 0;
        }
        return 0;
    }

    let n = SaSint::try_from(t.len()).expect("input length must fit SaSint");
    // A suffix that occurs twice leaves a hole, which the next step finds.
    plcp.fill(-1);
    if !compute_phi(sa, plcp, n, 0, n as FastSint) {
        return -1;
    }
    if compute_plcp_omp(t, plcp, n, 1) {
        0
    } else {
        -1
    }
}

/// Constructs the permuted longest common prefix array (PLCP) of a given string set and a generalized suffix array (GSA).
///
/// # Arguments
/// - `T`: [0..n-1] The input string set using 0 as separators (T[n-1] must be 0).
/// - `SA`: [0..n-1] The input generalized suffix array.
/// - `PLCP`: [0..n-1] The output permuted longest common prefix array.
/// - `n`: The length of the string set and the generalized suffix array.
///
/// # Returns
/// 0 if no error occurred, -1 otherwise.
pub fn libsais_plcp_gsa(t: &[u8], sa: &[SaSint], plcp: &mut [SaSint]) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    if t.last().copied().unwrap_or(0) != 0 {
        return -1;
    }
    if sa.len() != t.len() || plcp.len() != t.len() {
        return -1;
    }
    if t.len() <= 1 {
        if t.len() == 1 {
            if sa[0] != 0 {
                return -1;
            }
            plcp[0] = 0;
        }
        return 0;
    }

    let n = SaSint::try_from(t.len()).expect("input length must fit SaSint");
    // A suffix that occurs twice leaves a hole, which the next step finds.
    plcp.fill(-1);
    if !compute_phi(sa, plcp, n, 0, n as FastSint) {
        return -1;
    }
    if compute_plcp_gsa_omp(t, plcp, n, 1) {
        0
    } else {
        -1
    }
}

/// Constructs the permuted longest common prefix array (PLCP) of a integer array and a suffix array.
///
/// # Arguments
/// - `T`: [0..n-1] The input integer array.
/// - `SA`: [0..n-1] The input suffix array.
/// - `PLCP`: [0..n-1] The output permuted longest common prefix array.
/// - `n`: The length of the integer array and the suffix array.
///
/// # Returns
/// 0 if no error occurred, -1 otherwise.
pub fn libsais_plcp_int(t: &[SaSint], sa: &[SaSint], plcp: &mut [SaSint]) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    if sa.len() != t.len() || plcp.len() != t.len() {
        return -1;
    }
    if t.len() <= 1 {
        if t.len() == 1 {
            if sa[0] != 0 {
                return -1;
            }
            plcp[0] = 0;
        }
        return 0;
    }

    let n = SaSint::try_from(t.len()).expect("input length must fit SaSint");
    // A suffix that occurs twice leaves a hole, which the next step finds.
    plcp.fill(-1);
    if !compute_phi(sa, plcp, n, 0, n as FastSint) {
        return -1;
    }
    if compute_plcp_int_omp(t, plcp, n, 1) {
        0
    } else {
        -1
    }
}

/// Constructs the longest common prefix array (LCP) of a given permuted longest common prefix array (PLCP) and a suffix array.
///
/// # Arguments
/// - `PLCP`: [0..n-1] The input permuted longest common prefix array.
/// - `SA`: [0..n-1] The input suffix array or generalized suffix array (GSA).
/// - `LCP`: [0..n-1] The output longest common prefix array.
/// - `n`: The length of the permuted longest common prefix array and the suffix array.
///
/// # Returns
/// 0 if no error occurred, -1 otherwise.
pub fn libsais_lcp(plcp: &[SaSint], sa: &[SaSint], lcp: &mut [SaSint]) -> SaSint {
    if sa.len() > SaSint::MAX as usize {
        return -1;
    }
    if plcp.len() != sa.len() || lcp.len() != sa.len() {
        return -1;
    }
    if sa.len() <= 1 {
        if sa.len() == 1 {
            if sa[0] != 0 {
                return -1;
            }
            lcp[0] = plcp[0];
        }
        return 0;
    }

    if lcp_in_blocks(
        plcp,
        sa,
        lcp,
        SaSint::try_from(sa.len()).expect("suffix array length must fit SaSint"),
        1,
    ) {
        0
    } else {
        -1
    }
}

/// Constructs the permuted longest common prefix array (PLCP) of a given string and a suffix array in parallel using OpenMP.
///
/// # Arguments
/// - `T`: [0..n-1] The input string.
/// - `SA`: [0..n-1] The input suffix array.
/// - `PLCP`: [0..n-1] The output permuted longest common prefix array.
/// - `n`: The length of the string and the suffix array.
/// - `threads`: The number of OpenMP threads to use (can be 0 for OpenMP default).
///
/// # Returns
/// 0 if no error occurred, -1 otherwise.
pub fn libsais_plcp_omp(t: &[u8], sa: &[SaSint], plcp: &mut [SaSint], threads: SaSint) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    if threads < 0 {
        return -1;
    }
    if sa.len() != t.len() || plcp.len() != t.len() {
        return -1;
    }
    if t.len() <= 1 {
        if t.len() == 1 {
            if sa[0] != 0 {
                return -1;
            }
            plcp[0] = 0;
        }
        return 0;
    }

    let n = SaSint::try_from(t.len()).expect("input length must fit SaSint");
    let threads = normalize_omp_threads(threads);
    // A suffix that occurs twice leaves a hole, which the next step finds.
    plcp.fill(-1);
    if !compute_phi_omp(sa, plcp, n, threads) {
        return -1;
    }
    if compute_plcp_omp(t, plcp, n, threads) {
        0
    } else {
        -1
    }
}

/// Constructs the permuted longest common prefix array (PLCP) of a given string set and a generalized suffix array (GSA) in parallel using OpenMP.
///
/// # Arguments
/// - `T`: [0..n-1] The input string set using 0 as separators (T[n-1] must be 0).
/// - `SA`: [0..n-1] The input generalized suffix array.
/// - `PLCP`: [0..n-1] The output permuted longest common prefix array.
/// - `n`: The length of the string set and the generalized suffix array.
/// - `threads`: The number of OpenMP threads to use (can be 0 for OpenMP default).
///
/// # Returns
/// 0 if no error occurred, -1 otherwise.
pub fn libsais_plcp_gsa_omp(
    t: &[u8],
    sa: &[SaSint],
    plcp: &mut [SaSint],
    threads: SaSint,
) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    if threads < 0 || t.last().copied().unwrap_or(0) != 0 {
        return -1;
    }
    if sa.len() != t.len() || plcp.len() != t.len() {
        return -1;
    }
    if t.len() <= 1 {
        if t.len() == 1 {
            if sa[0] != 0 {
                return -1;
            }
            plcp[0] = 0;
        }
        return 0;
    }

    let n = SaSint::try_from(t.len()).expect("input length must fit SaSint");
    let threads = normalize_omp_threads(threads);
    // A suffix that occurs twice leaves a hole, which the next step finds.
    plcp.fill(-1);
    if !compute_phi_omp(sa, plcp, n, threads) {
        return -1;
    }
    if compute_plcp_gsa_omp(t, plcp, n, threads) {
        0
    } else {
        -1
    }
}

/// Constructs the permuted longest common prefix array (PLCP) of a given integer array and a suffix array in parallel using OpenMP.
///
/// # Arguments
/// - `T`: [0..n-1] The input integer array.
/// - `SA`: [0..n-1] The input suffix array.
/// - `PLCP`: [0..n-1] The output permuted longest common prefix array.
/// - `n`: The length of the integer array and the suffix array.
/// - `threads`: The number of OpenMP threads to use (can be 0 for OpenMP default).
///
/// # Returns
/// 0 if no error occurred, -1 otherwise.
pub fn libsais_plcp_int_omp(
    t: &[SaSint],
    sa: &[SaSint],
    plcp: &mut [SaSint],
    threads: SaSint,
) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    if threads < 0 {
        return -1;
    }
    if sa.len() != t.len() || plcp.len() != t.len() {
        return -1;
    }
    if t.len() <= 1 {
        if t.len() == 1 {
            if sa[0] != 0 {
                return -1;
            }
            plcp[0] = 0;
        }
        return 0;
    }

    let n = SaSint::try_from(t.len()).expect("input length must fit SaSint");
    let threads = normalize_omp_threads(threads);
    // A suffix that occurs twice leaves a hole, which the next step finds.
    plcp.fill(-1);
    if !compute_phi_omp(sa, plcp, n, threads) {
        return -1;
    }
    if compute_plcp_int_omp(t, plcp, n, threads) {
        0
    } else {
        -1
    }
}

/// Constructs the longest common prefix array (LCP) of a given permuted longest common prefix array (PLCP) and a suffix array in parallel using OpenMP.
///
/// # Arguments
/// - `PLCP`: [0..n-1] The input permuted longest common prefix array.
/// - `SA`: [0..n-1] The input suffix array or generalized suffix array (GSA).
/// - `LCP`: [0..n-1] The output longest common prefix array.
/// - `n`: The length of the permuted longest common prefix array and the suffix array.
/// - `threads`: The number of OpenMP threads to use (can be 0 for OpenMP default).
///
/// # Returns
/// 0 if no error occurred, -1 otherwise.
pub fn libsais_lcp_omp(
    plcp: &[SaSint],
    sa: &[SaSint],
    lcp: &mut [SaSint],
    threads: SaSint,
) -> SaSint {
    if sa.len() > SaSint::MAX as usize {
        return -1;
    }
    if threads < 0 {
        return -1;
    }
    if plcp.len() != sa.len() || lcp.len() != sa.len() {
        return -1;
    }
    if sa.len() <= 1 {
        if sa.len() == 1 {
            if sa[0] != 0 {
                return -1;
            }
            lcp[0] = plcp[0];
        }
        return 0;
    }

    if lcp_in_blocks(
        plcp,
        sa,
        lcp,
        SaSint::try_from(sa.len()).expect("suffix array length must fit SaSint"),
        normalize_omp_threads(threads),
    ) {
        0
    } else {
        -1
    }
}

/// Internal helper: unbwt compute histogram.
fn unbwt_compute_histogram(t: &[u8], n: FastSint, count: &mut [SaUint]) {
    let n = usize::try_from(n).expect("n must be non-negative");
    assert!(count.len() >= ALPHABET_SIZE);
    for &byte in &t[..n] {
        count[byte as usize] += 1;
    }
}

/// Internal helper: unbwt transpose bucket2.
fn unbwt_transpose_bucket2(bucket2: &mut [SaUint]) {
    assert!(bucket2.len() >= ALPHABET_SIZE * ALPHABET_SIZE);
    for x in 0..ALPHABET_SIZE {
        for y in x + 1..ALPHABET_SIZE {
            bucket2.swap((y << 8) + x, (x << 8) + y);
        }
    }
}

/// Internal helper: unbwt compute bigram histogram single.
fn unbwt_compute_bigram_histogram_single(
    t: &[u8],
    bucket1: &mut [SaUint],
    bucket2: &mut [SaUint],
    index: FastUint,
) {
    let mut sum = 1usize;
    for c in 0..ALPHABET_SIZE {
        let prev = sum;
        sum += bucket1[c] as usize;
        bucket1[c] = prev as SaUint;
        if prev != sum {
            let bucket2_p = &mut bucket2[c << 8..(c + 1) << 8];

            let hi = sum.min(index);
            if hi > prev {
                unbwt_compute_histogram(&t[prev..], (hi - prev) as FastSint, bucket2_p);
            }

            let lo = prev.max(index + 1);
            if sum > lo {
                unbwt_compute_histogram(&t[lo - 1..], (sum - lo) as FastSint, bucket2_p);
            }
        }
    }

    unbwt_transpose_bucket2(bucket2);
}

/// Internal helper: unbwt calculate fastbits.
fn unbwt_calculate_fastbits(
    bucket2: &mut [SaUint],
    fastbits: &mut [u16],
    lastc: FastUint,
    shift: FastUint,
) {
    let mut v = 0usize;
    let mut w = 0usize;
    let mut sum = 1usize;

    for c in 0..ALPHABET_SIZE {
        if c == lastc {
            sum += 1;
        }

        for _d in 0..ALPHABET_SIZE {
            let prev = sum;
            sum += bucket2[w] as usize;
            bucket2[w] = prev as SaUint;
            if prev != sum {
                while v <= ((sum - 1) >> shift) {
                    fastbits[v] = w as u16;
                    v += 1;
                }
            }
            w += 1;
        }
    }
}

/// Internal helper: unbwt calculate bi psi.
fn unbwt_calculate_bi_psi(
    t: &[u8],
    p: &mut [SaUint],
    bucket1: &mut [SaUint],
    bucket2: &mut [SaUint],
    index: FastUint,
    omp_block_start: FastSint,
    omp_block_end: FastSint,
) {
    let mut i = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let mut j = index;
    let block_end = usize::try_from(omp_block_end).expect("omp_block_end must be non-negative");
    if block_end < j {
        j = block_end;
    }
    while i < j {
        let c = t[i] as usize;
        let pidx = bucket1[c] as usize;
        bucket1[c] += 1;
        let tidx = index as isize - pidx as isize;
        if tidx != 0 {
            let src =
                pidx.wrapping_add((tidx >> ((std::mem::size_of::<FastSint>() * 8) - 1)) as usize);
            let w = ((t[src] as usize) << 8) + c;
            let dst = bucket2[w] as usize;
            p[dst] = i as SaUint;
            bucket2[w] += 1;
        }
        i += 1;
    }

    let mut i = index;
    if usize::try_from(omp_block_start).expect("omp_block_start must be non-negative") > i {
        i = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    }
    i += 1;
    while i <= block_end {
        let c = t[i - 1] as usize;
        let pidx = bucket1[c] as usize;
        bucket1[c] += 1;
        let tidx = index as isize - pidx as isize;
        if tidx != 0 {
            let src =
                pidx.wrapping_add((tidx >> ((std::mem::size_of::<FastSint>() * 8) - 1)) as usize);
            let w = ((t[src] as usize) << 8) + c;
            let dst = bucket2[w] as usize;
            p[dst] = i as SaUint;
            bucket2[w] += 1;
        }
        i += 1;
    }
}

/// Internal helper: unbwt calculate biPSI.
#[allow(dead_code, non_snake_case)]
fn unbwt_calculate_biPSI(
    t: &[u8],
    p: &mut [SaUint],
    bucket1: &mut [SaUint],
    bucket2: &mut [SaUint],
    index: FastUint,
    omp_block_start: FastSint,
    omp_block_end: FastSint,
) {
    unbwt_calculate_bi_psi(
        t,
        p,
        bucket1,
        bucket2,
        index,
        omp_block_start,
        omp_block_end,
    );
}

/// Internal helper: unbwt init single.
fn unbwt_init_single(
    t: &[u8],
    p: &mut [SaUint],
    n: SaSint,
    freq: Option<&[SaSint]>,
    i: &[SaUint],
    bucket2: &mut [SaUint],
    fastbits: &mut [u16],
) {
    let mut bucket1 = vec![0u32; ALPHABET_SIZE];
    let index = i[0] as usize;
    let lastc = t[0] as usize;
    let mut shift = 0usize;
    while (usize::try_from(n).expect("n must be non-negative") >> shift)
        > (1usize << UNBWT_FASTBITS)
    {
        shift += 1;
    }

    if let Some(freq) = freq {
        for c in 0..ALPHABET_SIZE {
            bucket1[c] = freq[c] as SaUint;
        }
    } else {
        unbwt_compute_histogram(t, n as FastSint, &mut bucket1);
    }

    bucket2.fill(0);
    unbwt_compute_bigram_histogram_single(t, &mut bucket1, bucket2, index);
    unbwt_calculate_fastbits(bucket2, fastbits, lastc, shift);
    unbwt_calculate_bi_psi(t, p, &mut bucket1, bucket2, index, 0, n as FastSint);
}

/// Internal helper: unbwt compute bigram histogram parallel.
fn unbwt_compute_bigram_histogram_parallel(
    t: &[u8],
    index: FastUint,
    bucket1: &mut [SaUint],
    bucket2: &mut [SaUint],
    omp_block_start: FastSint,
    omp_block_size: FastSint,
) {
    let start = usize::try_from(omp_block_start).expect("omp_block_start must be non-negative");
    let end = start + usize::try_from(omp_block_size).expect("omp_block_size must be non-negative");
    for &c_u8 in &t[start..end] {
        let c = c_u8 as usize;
        let p = bucket1[c] as usize;
        bucket1[c] += 1;
        let tidx = index as isize - p as isize;
        if tidx != 0 {
            let src =
                p.wrapping_add((tidx >> ((std::mem::size_of::<FastSint>() * 8) - 1)) as usize);
            let w = ((t[src] as usize) << 8) + c;
            bucket2[w] += 1;
        }
    }
}

/// Internal helper: unbwt init parallel.
fn unbwt_init_parallel(
    t: &[u8],
    p: &mut [SaUint],
    n: SaSint,
    freq: Option<&[SaSint]>,
    i: &[SaUint],
    bucket2: &mut [SaUint],
    fastbits: &mut [u16],
    buckets: Option<&mut [SaUint]>,
    threads: SaSint,
) {
    let num_threads = usize::try_from(threads.max(1)).expect("threads must be non-negative");
    if num_threads <= 1 || usize::try_from(n).expect("n must be non-negative") < 65_536 {
        unbwt_init_single(t, p, n, freq, i, bucket2, fastbits);
        return;
    }

    let buckets = match buckets {
        Some(buckets) => buckets,
        None => {
            unbwt_init_single(t, p, n, freq, i, bucket2, fastbits);
            return;
        }
    };

    let segment_len = ALPHABET_SIZE + ALPHABET_SIZE * ALPHABET_SIZE;
    assert!(buckets.len() >= num_threads * segment_len);

    let index = i[0] as usize;
    let lastc = t[0] as usize;
    let mut shift = 0usize;
    while (usize::try_from(n).expect("n must be non-negative") >> shift)
        > (1usize << UNBWT_FASTBITS)
    {
        shift += 1;
    }

    let mut bucket1 = vec![0u32; ALPHABET_SIZE];
    bucket2.fill(0);

    let n_fast = n as FastSint;
    let block_stride = (n_fast / num_threads as FastSint) & (-16);
    let mut block_starts = vec![0usize; num_threads];
    let mut block_sizes = vec![0usize; num_threads];

    for thread in 0..num_threads {
        let start = usize::try_from(thread as FastSint * block_stride)
            .expect("block start must be non-negative");
        let size = if thread + 1 < num_threads {
            usize::try_from(block_stride).expect("block stride must be non-negative")
        } else {
            usize::try_from(n_fast - thread as FastSint * block_stride)
                .expect("block size must be non-negative")
        };
        block_starts[thread] = start;
        block_sizes[thread] = size;

        let segment = &mut buckets[thread * segment_len..(thread + 1) * segment_len];
        let (bucket1_local, _) = segment.split_at_mut(ALPHABET_SIZE);
        bucket1_local.fill(0);
        unbwt_compute_histogram(&t[start..], size as FastSint, bucket1_local);
    }

    for thread in 0..num_threads {
        let segment = &mut buckets[thread * segment_len..(thread + 1) * segment_len];
        let (bucket1_temp, _) = segment.split_at_mut(ALPHABET_SIZE);
        for c in 0..ALPHABET_SIZE {
            let a = bucket1[c];
            let b = bucket1_temp[c];
            bucket1[c] = a + b;
            bucket1_temp[c] = a;
        }
    }

    let mut sum = 1usize;
    for c in 0..ALPHABET_SIZE {
        let prev = sum;
        sum += bucket1[c] as usize;
        bucket1[c] = prev as SaUint;
    }

    for thread in 0..num_threads {
        let start = block_starts[thread];
        let size = block_sizes[thread];
        let segment = &mut buckets[thread * segment_len..(thread + 1) * segment_len];
        let (bucket1_local, bucket2_local) = segment.split_at_mut(ALPHABET_SIZE);
        for c in 0..ALPHABET_SIZE {
            bucket1_local[c] += bucket1[c];
        }
        bucket2_local.fill(0);
        unbwt_compute_bigram_histogram_parallel(
            t,
            index,
            bucket1_local,
            bucket2_local,
            start as FastSint,
            size as FastSint,
        );
    }

    for thread in 0..num_threads {
        let segment = &mut buckets[thread * segment_len..(thread + 1) * segment_len];
        let (_, bucket2_temp) = segment.split_at_mut(ALPHABET_SIZE);
        for c in 0..ALPHABET_SIZE * ALPHABET_SIZE {
            let a = bucket2[c];
            let b = bucket2_temp[c];
            bucket2[c] = a + b;
            bucket2_temp[c] = a;
        }
    }

    unbwt_calculate_fastbits(bucket2, fastbits, lastc, shift);

    for thread in (1..num_threads).rev() {
        let src_start = (thread - 1) * segment_len;
        let dst_start = thread * segment_len;
        let (head, tail) = buckets.split_at_mut(dst_start);
        let src = &head[src_start..src_start + ALPHABET_SIZE];
        let dst = &mut tail[..ALPHABET_SIZE];
        dst.copy_from_slice(src);
    }
    buckets[..ALPHABET_SIZE].copy_from_slice(&bucket1);

    for thread in 0..num_threads {
        let start = block_starts[thread];
        let size = block_sizes[thread];
        let segment = &mut buckets[thread * segment_len..(thread + 1) * segment_len];
        let (bucket1_local, bucket2_local) = segment.split_at_mut(ALPHABET_SIZE);
        for c in 0..ALPHABET_SIZE * ALPHABET_SIZE {
            bucket2_local[c] += bucket2[c];
        }
        unbwt_calculate_bi_psi(
            t,
            p,
            bucket1_local,
            bucket2_local,
            index,
            start as FastSint,
            (start + size) as FastSint,
        );
    }

    let last_segment = &buckets[(num_threads - 1) * segment_len..num_threads * segment_len];
    let (_, last_bucket2) = last_segment.split_at(ALPHABET_SIZE);
    bucket2.copy_from_slice(last_bucket2);
}

fn unbwt_resolve_symbol(bucket2: &[SaUint], fastbits: &[u16], shift: FastUint, p: SaUint) -> u16 {
    let mut c = fastbits[(p as usize) >> shift];
    while bucket2[c as usize] <= p {
        c += 1;
    }
    c
}

/// Internal helper: unbwt decode 1.
fn unbwt_decode_1(
    u: &mut [u8],
    p: &[SaUint],
    bucket2: &[SaUint],
    fastbits: &[u16],
    shift: FastUint,
    i0: &mut FastUint,
    k: FastUint,
) {
    let words = &mut u[..2 * k];
    let mut p0 = *i0 as SaUint;

    for i in 0..k {
        let c0 = unbwt_resolve_symbol(bucket2, fastbits, shift, p0);
        p0 = p[p0 as usize];
        let bytes = c0.to_be_bytes();
        words[2 * i] = bytes[0];
        words[2 * i + 1] = bytes[1];
    }

    *i0 = p0 as FastUint;
}

/// Internal helper: unbwt decode 2.
fn unbwt_decode_2(
    u: &mut [u8],
    p: &[SaUint],
    bucket2: &[SaUint],
    fastbits: &[u16],
    shift: FastUint,
    r: FastUint,
    i0: &mut FastUint,
    i1: &mut FastUint,
    k: FastUint,
) {
    let width = 2 * k;
    unbwt_decode_1(&mut u[0..width], p, bucket2, fastbits, shift, i0, k);
    unbwt_decode_1(&mut u[r..r + width], p, bucket2, fastbits, shift, i1, k);
}

/// Internal helper: unbwt decode 3.
fn unbwt_decode_3(
    u: &mut [u8],
    p: &[SaUint],
    bucket2: &[SaUint],
    fastbits: &[u16],
    shift: FastUint,
    r: FastUint,
    i0: &mut FastUint,
    i1: &mut FastUint,
    i2: &mut FastUint,
    k: FastUint,
) {
    let width = 2 * k;
    unbwt_decode_1(&mut u[0..width], p, bucket2, fastbits, shift, i0, k);
    unbwt_decode_1(&mut u[r..r + width], p, bucket2, fastbits, shift, i1, k);
    unbwt_decode_1(
        &mut u[2 * r..2 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i2,
        k,
    );
}

/// Internal helper: unbwt decode 4.
fn unbwt_decode_4(
    u: &mut [u8],
    p: &[SaUint],
    bucket2: &[SaUint],
    fastbits: &[u16],
    shift: FastUint,
    r: FastUint,
    i0: &mut FastUint,
    i1: &mut FastUint,
    i2: &mut FastUint,
    i3: &mut FastUint,
    k: FastUint,
) {
    let width = 2 * k;
    unbwt_decode_1(&mut u[0..width], p, bucket2, fastbits, shift, i0, k);
    unbwt_decode_1(&mut u[r..r + width], p, bucket2, fastbits, shift, i1, k);
    unbwt_decode_1(
        &mut u[2 * r..2 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i2,
        k,
    );
    unbwt_decode_1(
        &mut u[3 * r..3 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i3,
        k,
    );
}

/// Internal helper: unbwt decode 5.
fn unbwt_decode_5(
    u: &mut [u8],
    p: &[SaUint],
    bucket2: &[SaUint],
    fastbits: &[u16],
    shift: FastUint,
    r: FastUint,
    i0: &mut FastUint,
    i1: &mut FastUint,
    i2: &mut FastUint,
    i3: &mut FastUint,
    i4: &mut FastUint,
    k: FastUint,
) {
    let width = 2 * k;
    unbwt_decode_1(&mut u[0..width], p, bucket2, fastbits, shift, i0, k);
    unbwt_decode_1(&mut u[r..r + width], p, bucket2, fastbits, shift, i1, k);
    unbwt_decode_1(
        &mut u[2 * r..2 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i2,
        k,
    );
    unbwt_decode_1(
        &mut u[3 * r..3 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i3,
        k,
    );
    unbwt_decode_1(
        &mut u[4 * r..4 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i4,
        k,
    );
}

/// Internal helper: unbwt decode 6.
fn unbwt_decode_6(
    u: &mut [u8],
    p: &[SaUint],
    bucket2: &[SaUint],
    fastbits: &[u16],
    shift: FastUint,
    r: FastUint,
    i0: &mut FastUint,
    i1: &mut FastUint,
    i2: &mut FastUint,
    i3: &mut FastUint,
    i4: &mut FastUint,
    i5: &mut FastUint,
    k: FastUint,
) {
    let width = 2 * k;
    unbwt_decode_1(&mut u[0..width], p, bucket2, fastbits, shift, i0, k);
    unbwt_decode_1(&mut u[r..r + width], p, bucket2, fastbits, shift, i1, k);
    unbwt_decode_1(
        &mut u[2 * r..2 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i2,
        k,
    );
    unbwt_decode_1(
        &mut u[3 * r..3 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i3,
        k,
    );
    unbwt_decode_1(
        &mut u[4 * r..4 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i4,
        k,
    );
    unbwt_decode_1(
        &mut u[5 * r..5 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i5,
        k,
    );
}

/// Internal helper: unbwt decode 7.
fn unbwt_decode_7(
    u: &mut [u8],
    p: &[SaUint],
    bucket2: &[SaUint],
    fastbits: &[u16],
    shift: FastUint,
    r: FastUint,
    i0: &mut FastUint,
    i1: &mut FastUint,
    i2: &mut FastUint,
    i3: &mut FastUint,
    i4: &mut FastUint,
    i5: &mut FastUint,
    i6: &mut FastUint,
    k: FastUint,
) {
    let width = 2 * k;
    unbwt_decode_1(&mut u[0..width], p, bucket2, fastbits, shift, i0, k);
    unbwt_decode_1(&mut u[r..r + width], p, bucket2, fastbits, shift, i1, k);
    unbwt_decode_1(
        &mut u[2 * r..2 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i2,
        k,
    );
    unbwt_decode_1(
        &mut u[3 * r..3 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i3,
        k,
    );
    unbwt_decode_1(
        &mut u[4 * r..4 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i4,
        k,
    );
    unbwt_decode_1(
        &mut u[5 * r..5 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i5,
        k,
    );
    unbwt_decode_1(
        &mut u[6 * r..6 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i6,
        k,
    );
}

/// Internal helper: unbwt decode 8.
fn unbwt_decode_8(
    u: &mut [u8],
    p: &[SaUint],
    bucket2: &[SaUint],
    fastbits: &[u16],
    shift: FastUint,
    r: FastUint,
    i0: &mut FastUint,
    i1: &mut FastUint,
    i2: &mut FastUint,
    i3: &mut FastUint,
    i4: &mut FastUint,
    i5: &mut FastUint,
    i6: &mut FastUint,
    i7: &mut FastUint,
    k: FastUint,
) {
    let width = 2 * k;
    unbwt_decode_1(&mut u[0..width], p, bucket2, fastbits, shift, i0, k);
    unbwt_decode_1(&mut u[r..r + width], p, bucket2, fastbits, shift, i1, k);
    unbwt_decode_1(
        &mut u[2 * r..2 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i2,
        k,
    );
    unbwt_decode_1(
        &mut u[3 * r..3 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i3,
        k,
    );
    unbwt_decode_1(
        &mut u[4 * r..4 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i4,
        k,
    );
    unbwt_decode_1(
        &mut u[5 * r..5 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i5,
        k,
    );
    unbwt_decode_1(
        &mut u[6 * r..6 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i6,
        k,
    );
    unbwt_decode_1(
        &mut u[7 * r..7 * r + width],
        p,
        bucket2,
        fastbits,
        shift,
        i7,
        k,
    );
}

/// Internal helper: unbwt decode.
fn unbwt_decode(
    u: &mut [u8],
    p: &[SaUint],
    n: SaSint,
    r: SaSint,
    i: &[SaUint],
    bucket2: &[SaUint],
    fastbits: &[u16],
    mut blocks: FastSint,
    remainder: FastUint,
) {
    let mut shift = 0usize;
    while (usize::try_from(n).expect("n must be non-negative") >> shift)
        > (1usize << UNBWT_FASTBITS)
    {
        shift += 1;
    }
    let mut offset = 0usize;
    let mut i_index = 0usize;
    let r_usize = usize::try_from(r).expect("r must be non-negative");

    while blocks > 8 {
        let mut i0 = i[i_index] as FastUint;
        let mut i1 = i[i_index + 1] as FastUint;
        let mut i2 = i[i_index + 2] as FastUint;
        let mut i3 = i[i_index + 3] as FastUint;
        let mut i4 = i[i_index + 4] as FastUint;
        let mut i5 = i[i_index + 5] as FastUint;
        let mut i6 = i[i_index + 6] as FastUint;
        let mut i7 = i[i_index + 7] as FastUint;
        unbwt_decode_8(
            &mut u[offset..],
            p,
            bucket2,
            fastbits,
            shift,
            r_usize,
            &mut i0,
            &mut i1,
            &mut i2,
            &mut i3,
            &mut i4,
            &mut i5,
            &mut i6,
            &mut i7,
            r_usize >> 1,
        );
        i_index += 8;
        blocks -= 8;
        offset += 8 * r_usize;
    }

    match blocks {
        1 => {
            let mut i0 = i[i_index] as FastUint;
            unbwt_decode_1(
                &mut u[offset..],
                p,
                bucket2,
                fastbits,
                shift,
                &mut i0,
                remainder >> 1,
            );
        }
        2 => {
            let mut i0 = i[i_index] as FastUint;
            let mut i1 = i[i_index + 1] as FastUint;
            unbwt_decode_2(
                &mut u[offset..],
                p,
                bucket2,
                fastbits,
                shift,
                r_usize,
                &mut i0,
                &mut i1,
                remainder >> 1,
            );
            unbwt_decode_1(
                &mut u[offset + 2 * (remainder >> 1)..],
                p,
                bucket2,
                fastbits,
                shift,
                &mut i0,
                (r_usize >> 1) - (remainder >> 1),
            );
        }
        3 => {
            let mut i0 = i[i_index] as FastUint;
            let mut i1 = i[i_index + 1] as FastUint;
            let mut i2 = i[i_index + 2] as FastUint;
            unbwt_decode_3(
                &mut u[offset..],
                p,
                bucket2,
                fastbits,
                shift,
                r_usize,
                &mut i0,
                &mut i1,
                &mut i2,
                remainder >> 1,
            );
            unbwt_decode_2(
                &mut u[offset + 2 * (remainder >> 1)..],
                p,
                bucket2,
                fastbits,
                shift,
                r_usize,
                &mut i0,
                &mut i1,
                (r_usize >> 1) - (remainder >> 1),
            );
        }
        4 => {
            let mut i0 = i[i_index] as FastUint;
            let mut i1 = i[i_index + 1] as FastUint;
            let mut i2 = i[i_index + 2] as FastUint;
            let mut i3 = i[i_index + 3] as FastUint;
            unbwt_decode_4(
                &mut u[offset..],
                p,
                bucket2,
                fastbits,
                shift,
                r_usize,
                &mut i0,
                &mut i1,
                &mut i2,
                &mut i3,
                remainder >> 1,
            );
            unbwt_decode_3(
                &mut u[offset + 2 * (remainder >> 1)..],
                p,
                bucket2,
                fastbits,
                shift,
                r_usize,
                &mut i0,
                &mut i1,
                &mut i2,
                (r_usize >> 1) - (remainder >> 1),
            );
        }
        5 => {
            let mut i0 = i[i_index] as FastUint;
            let mut i1 = i[i_index + 1] as FastUint;
            let mut i2 = i[i_index + 2] as FastUint;
            let mut i3 = i[i_index + 3] as FastUint;
            let mut i4 = i[i_index + 4] as FastUint;
            unbwt_decode_5(
                &mut u[offset..],
                p,
                bucket2,
                fastbits,
                shift,
                r_usize,
                &mut i0,
                &mut i1,
                &mut i2,
                &mut i3,
                &mut i4,
                remainder >> 1,
            );
            unbwt_decode_4(
                &mut u[offset + 2 * (remainder >> 1)..],
                p,
                bucket2,
                fastbits,
                shift,
                r_usize,
                &mut i0,
                &mut i1,
                &mut i2,
                &mut i3,
                (r_usize >> 1) - (remainder >> 1),
            );
        }
        6 => {
            let mut i0 = i[i_index] as FastUint;
            let mut i1 = i[i_index + 1] as FastUint;
            let mut i2 = i[i_index + 2] as FastUint;
            let mut i3 = i[i_index + 3] as FastUint;
            let mut i4 = i[i_index + 4] as FastUint;
            let mut i5 = i[i_index + 5] as FastUint;
            unbwt_decode_6(
                &mut u[offset..],
                p,
                bucket2,
                fastbits,
                shift,
                r_usize,
                &mut i0,
                &mut i1,
                &mut i2,
                &mut i3,
                &mut i4,
                &mut i5,
                remainder >> 1,
            );
            unbwt_decode_5(
                &mut u[offset + 2 * (remainder >> 1)..],
                p,
                bucket2,
                fastbits,
                shift,
                r_usize,
                &mut i0,
                &mut i1,
                &mut i2,
                &mut i3,
                &mut i4,
                (r_usize >> 1) - (remainder >> 1),
            );
        }
        7 => {
            let mut i0 = i[i_index] as FastUint;
            let mut i1 = i[i_index + 1] as FastUint;
            let mut i2 = i[i_index + 2] as FastUint;
            let mut i3 = i[i_index + 3] as FastUint;
            let mut i4 = i[i_index + 4] as FastUint;
            let mut i5 = i[i_index + 5] as FastUint;
            let mut i6 = i[i_index + 6] as FastUint;
            unbwt_decode_7(
                &mut u[offset..],
                p,
                bucket2,
                fastbits,
                shift,
                r_usize,
                &mut i0,
                &mut i1,
                &mut i2,
                &mut i3,
                &mut i4,
                &mut i5,
                &mut i6,
                remainder >> 1,
            );
            unbwt_decode_6(
                &mut u[offset + 2 * (remainder >> 1)..],
                p,
                bucket2,
                fastbits,
                shift,
                r_usize,
                &mut i0,
                &mut i1,
                &mut i2,
                &mut i3,
                &mut i4,
                &mut i5,
                (r_usize >> 1) - (remainder >> 1),
            );
        }
        8 => {
            let mut i0 = i[i_index] as FastUint;
            let mut i1 = i[i_index + 1] as FastUint;
            let mut i2 = i[i_index + 2] as FastUint;
            let mut i3 = i[i_index + 3] as FastUint;
            let mut i4 = i[i_index + 4] as FastUint;
            let mut i5 = i[i_index + 5] as FastUint;
            let mut i6 = i[i_index + 6] as FastUint;
            let mut i7 = i[i_index + 7] as FastUint;
            unbwt_decode_8(
                &mut u[offset..],
                p,
                bucket2,
                fastbits,
                shift,
                r_usize,
                &mut i0,
                &mut i1,
                &mut i2,
                &mut i3,
                &mut i4,
                &mut i5,
                &mut i6,
                &mut i7,
                remainder >> 1,
            );
            unbwt_decode_7(
                &mut u[offset + 2 * (remainder >> 1)..],
                p,
                bucket2,
                fastbits,
                shift,
                r_usize,
                &mut i0,
                &mut i1,
                &mut i2,
                &mut i3,
                &mut i4,
                &mut i5,
                &mut i6,
                (r_usize >> 1) - (remainder >> 1),
            );
        }
        _ => {}
    }
}

/// Internal helper: unbwt decode (OpenMP variant).
fn unbwt_decode_omp(
    t: &[u8],
    u: &mut [u8],
    p: &[SaUint],
    n: SaSint,
    r: SaSint,
    i: &[SaUint],
    bucket2: &[SaUint],
    fastbits: &[u16],
    threads: SaSint,
) {
    let lastc = t[0];
    let blocks = 1 + ((n as FastSint - 1) / r as FastSint);
    let remainder = usize::try_from(n).expect("n must be non-negative")
        - usize::try_from(r).expect("r must be non-negative")
            * (usize::try_from(blocks).expect("blocks") - 1);
    let max_threads = usize::try_from(blocks.min(threads.max(1) as FastSint))
        .expect("thread count must fit usize");
    let block_stride = usize::try_from(blocks).expect("blocks must be non-negative") / max_threads;
    let block_remainder =
        usize::try_from(blocks).expect("blocks must be non-negative") % max_threads;
    let r_usize = usize::try_from(r).expect("r must be non-negative");

    let u_ptr = SyncMutPtr::new(u);
    for_each_thread(max_threads, |thread| {
        let block_size = block_stride + usize::from(thread < block_remainder);
        let block_start = block_stride * thread + thread.min(block_remainder);
        let start = r_usize * block_start;
        let end = if thread + 1 == max_threads {
            n as usize
        } else {
            start + r_usize * block_size
        };
        // SAFETY: each worker borrows its own output blocks.
        let output = unsafe { u_ptr.slice_mut(start..end) };
        unbwt_decode(
            output,
            p,
            n,
            r,
            &i[block_start..],
            bucket2,
            fastbits,
            block_size as FastSint,
            if thread + 1 < max_threads {
                r_usize
            } else {
                remainder
            },
        );
    });
    u[usize::try_from(n).expect("n must be non-negative") - 1] = lastc;
}

/// Internal helper: unbwt core.
fn unbwt_core(
    t: &[u8],
    u: &mut [u8],
    p: &mut [SaUint],
    n: SaSint,
    freq: Option<&[SaSint]>,
    r: SaSint,
    i: &[SaUint],
    bucket2: &mut [SaUint],
    fastbits: &mut [u16],
    buckets: Option<&mut [SaUint]>,
    threads: SaSint,
) -> SaSint {
    if let Some(f) = freq {
        if !crate::matches_histogram(t, f, ALPHABET_SIZE) {
            return -1;
        }
    }
    if threads > 1 && n >= 262_144 {
        unbwt_init_parallel(t, p, n, freq, i, bucket2, fastbits, buckets, threads);
    } else {
        unbwt_init_single(t, p, n, freq, i, bucket2, fastbits);
    }

    unbwt_decode_omp(t, u, p, n, r, i, bucket2, fastbits, threads);
    0
}

/// Internal helper: unbwt main.
fn unbwt_main(
    t: &[u8],
    u: &mut [u8],
    p: &mut [SaUint],
    n: SaSint,
    freq: Option<&[SaSint]>,
    r: SaSint,
    i: &[SaUint],
    threads: SaSint,
) -> SaSint {
    let mut shift = 0usize;
    while (usize::try_from(n).expect("n must be non-negative") >> shift)
        > (1usize << UNBWT_FASTBITS)
    {
        shift += 1;
    }

    let mut bucket2 = vec![0u32; ALPHABET_SIZE * ALPHABET_SIZE];
    let mut fastbits =
        vec![0u16; 1 + (usize::try_from(n).expect("n must be non-negative") >> shift)];
    let mut buckets = if threads > 1 && n >= 262_144 {
        Some(vec![
            0u32;
            usize::try_from(threads)
                .expect("threads must be non-negative")
                * (ALPHABET_SIZE + ALPHABET_SIZE * ALPHABET_SIZE)
        ])
    } else {
        None
    };

    unbwt_core(
        t,
        u,
        p,
        n,
        freq,
        r,
        i,
        &mut bucket2,
        &mut fastbits,
        buckets.as_deref_mut(),
        threads,
    )
}

/// Internal helper: unbwt main ctx.
fn unbwt_main_ctx(
    ctx: &mut UnbwtContext,
    t: &[u8],
    u: &mut [u8],
    p: &mut [SaUint],
    n: SaSint,
    freq: Option<&[SaSint]>,
    r: SaSint,
    i: &[SaUint],
) -> SaSint {
    if ctx.threads <= 0 {
        return -2;
    }
    let mut shift = 0usize;
    while (usize::try_from(n).expect("n must be non-negative") >> shift)
        > (1usize << UNBWT_FASTBITS)
    {
        shift += 1;
    }
    let required_fastbits = 1 + (usize::try_from(n).expect("n must be non-negative") >> shift);
    if ctx.bucket2.len() < ALPHABET_SIZE * ALPHABET_SIZE
        || ctx.fastbits.len() < required_fastbits
        || (ctx.threads > 1 && ctx.buckets.is_none())
    {
        return -2;
    }

    // Symbols of an invalid BWT can make the decoder read the last cell, which
    // no row fills then. It must not hold a value from an earlier call.
    ctx.fastbits[required_fastbits - 1] = 0;
    unbwt_core(
        t,
        u,
        p,
        n,
        freq,
        r,
        i,
        &mut ctx.bucket2,
        &mut ctx.fastbits,
        ctx.buckets.as_deref_mut(),
        ctx.threads as SaSint,
    )
}

/// Constructs the original string from a given burrows-wheeler transformed string (BWT) with primary index.
///
/// # Arguments
/// - `T`: [0..n-1] The input string.
/// - `U`: [0..n-1] The output string.
/// - `A`: [0..n] The temporary array (NOTE, temporary array must be n + 1 size).
/// - `n`: The length of the given string.
/// - `freq`: [0..255] The input symbol frequency table (can be NULL).
/// - `i`: The primary index.
///
/// # Returns
/// 0 if no error occurred, -1 or -2 otherwise.
pub fn libsais_unbwt(
    t: &[u8],
    u: &mut [u8],
    a: &mut [SaSint],
    freq: Option<&[SaSint]>,
    i: SaSint,
) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    libsais_unbwt_aux(
        t,
        u,
        a,
        freq,
        SaSint::try_from(t.len()).expect("input length must fit SaSint"),
        &[i],
    )
}

/// Constructs the original string from a given burrows-wheeler transformed string (BWT) with primary index using libsais reverse BWT context.
///
/// # Arguments
/// - `ctx`: The libsais reverse BWT context.
/// - `T`: [0..n-1] The input string.
/// - `U`: [0..n-1] The output string.
/// - `A`: [0..n] The temporary array (NOTE, temporary array must be n + 1 size).
/// - `n`: The length of the given string.
/// - `freq`: [0..255] The input symbol frequency table (can be NULL).
/// - `i`: The primary index.
///
/// # Returns
/// 0 if no error occurred, -1 or -2 otherwise.
pub fn libsais_unbwt_ctx(
    ctx: &mut UnbwtContext,
    t: &[u8],
    u: &mut [u8],
    a: &mut [SaSint],
    freq: Option<&[SaSint]>,
    i: SaSint,
) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    libsais_unbwt_aux_ctx(
        ctx,
        t,
        u,
        a,
        freq,
        SaSint::try_from(t.len()).expect("input length must fit SaSint"),
        &[i],
    )
}

/// Constructs the original string from a given burrows-wheeler transformed string (BWT) with auxiliary indexes.
///
/// # Arguments
/// - `T`: [0..n-1] The input string.
/// - `U`: [0..n-1] The output string.
/// - `A`: [0..n] The temporary array (NOTE, temporary array must be n + 1 size).
/// - `n`: The length of the given string.
/// - `freq`: [0..255] The input symbol frequency table (can be NULL).
/// - `r`: The sampling rate for auxiliary indexes (must be power of 2).
/// - `I`: [0..(n-1)/r] The input auxiliary indexes.
///
/// # Returns
/// 0 if no error occurred, -1 or -2 otherwise.
pub fn libsais_unbwt_aux(
    t: &[u8],
    u: &mut [u8],
    a: &mut [SaSint],
    freq: Option<&[SaSint]>,
    r: SaSint,
    i: &[SaSint],
) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    let t_len = t.len();
    let n = SaSint::try_from(t_len).expect("input length must fit SaSint");
    if u.len() < t_len
        || a.len() < t_len
        || freq.is_some_and(|freq| freq.len() < ALPHABET_SIZE)
        || (r != n && (r < 2 || (r & (r - 1)) != 0))
    {
        return -1;
    }
    let sample_count = if n == 0 {
        1
    } else {
        ((n - 1) / r + 1) as usize
    };
    if i.len() < sample_count {
        return -1;
    }

    if n <= 1 {
        if i[0] != n {
            return -1;
        }
        if n == 1 {
            u[0] = t[0];
        }
        return 0;
    }

    for t in 0..sample_count {
        let sample = i[t];
        if sample <= 0 || sample > n {
            return -1;
        }
    }

    let i_u32: Vec<SaUint> = i
        .iter()
        .take(sample_count)
        .map(|&sample| SaUint::try_from(sample).expect("sample was validated positive"))
        .collect();
    let mut p = vec![0u32; t_len + 1];
    let result = unbwt_main(t, u, &mut p, n, freq, r, &i_u32, 1);
    for t in 0..t_len {
        a[t] = p[t] as SaSint;
    }
    result
}

/// Constructs the original string from a given burrows-wheeler transformed string (BWT) with auxiliary indexes using libsais reverse BWT context.
///
/// # Arguments
/// - `ctx`: The libsais reverse BWT context.
/// - `T`: [0..n-1] The input string.
/// - `U`: [0..n-1] The output string.
/// - `A`: [0..n] The temporary array (NOTE, temporary array must be n + 1 size).
/// - `n`: The length of the given string.
/// - `freq`: [0..255] The input symbol frequency table (can be NULL).
/// - `r`: The sampling rate for auxiliary indexes (must be power of 2).
/// - `I`: [0..(n-1)/r] The input auxiliary indexes.
///
/// # Returns
/// 0 if no error occurred, -1 or -2 otherwise.
pub fn libsais_unbwt_aux_ctx(
    ctx: &mut UnbwtContext,
    t: &[u8],
    u: &mut [u8],
    a: &mut [SaSint],
    freq: Option<&[SaSint]>,
    r: SaSint,
    i: &[SaSint],
) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    let t_len = t.len();
    let n = SaSint::try_from(t_len).expect("input length must fit SaSint");
    if u.len() < t_len
        || a.len() < t_len
        || freq.is_some_and(|freq| freq.len() < ALPHABET_SIZE)
        || (r != n && (r < 2 || (r & (r - 1)) != 0))
    {
        return -1;
    }
    let sample_count = if n == 0 {
        1
    } else {
        ((n - 1) / r + 1) as usize
    };
    if i.len() < sample_count {
        return -1;
    }

    if n <= 1 {
        if i[0] != n {
            return -1;
        }
        if n == 1 {
            u[0] = t[0];
        }
        return 0;
    }

    for t in 0..sample_count {
        let sample = i[t];
        if sample <= 0 || sample > n {
            return -1;
        }
    }

    let i_u32: Vec<SaUint> = i
        .iter()
        .take(sample_count)
        .map(|&sample| SaUint::try_from(sample).expect("sample was validated positive"))
        .collect();
    let mut p = vec![0u32; t_len + 1];
    let result = crate::install_pool(ctx.threads.max(1) as usize, || {
        unbwt_main_ctx(ctx, t, u, &mut p, n, freq, r, &i_u32)
    });
    for t in 0..t_len {
        a[t] = p[t] as SaSint;
    }
    result
}

/// Creates the libsais reverse BWT context that allows reusing allocated memory with each parallel libsais_unbwt_* operation using OpenMP.
/// In multi-threaded environments, use one context per thread for parallel executions.
///
/// # Arguments
/// - `threads`: The number of OpenMP threads to use (can be 0 for OpenMP default).
///
/// # Returns
/// the libsais context, NULL otherwise.
pub fn unbwt_create_ctx_omp(threads: SaSint) -> Option<UnbwtContext> {
    if threads < 0 {
        return None;
    }
    unbwt_create_ctx_main(normalize_omp_threads(threads))
}

/// Constructs the original string from a given burrows-wheeler transformed string (BWT) with primary index in parallel using OpenMP.
///
/// # Arguments
/// - `T`: [0..n-1] The input string.
/// - `U`: [0..n-1] The output string.
/// - `A`: [0..n] The temporary array (NOTE, temporary array must be n + 1 size).
/// - `n`: The length of the given string.
/// - `freq`: [0..255] The input symbol frequency table (can be NULL).
/// - `i`: The primary index.
/// - `threads`: The number of OpenMP threads to use (can be 0 for OpenMP default).
///
/// # Returns
/// 0 if no error occurred, -1 or -2 otherwise.
pub fn libsais_unbwt_omp(
    t: &[u8],
    u: &mut [u8],
    a: &mut [SaSint],
    freq: Option<&[SaSint]>,
    i: SaSint,
    threads: SaSint,
) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    libsais_unbwt_aux_omp(
        t,
        u,
        a,
        freq,
        SaSint::try_from(t.len()).expect("input length must fit SaSint"),
        &[i],
        threads,
    )
}

/// Constructs the original string from a given burrows-wheeler transformed string (BWT) with auxiliary indexes in parallel using OpenMP.
///
/// # Arguments
/// - `T`: [0..n-1] The input string.
/// - `U`: [0..n-1] The output string.
/// - `A`: [0..n] The temporary array (NOTE, temporary array must be n + 1 size).
/// - `n`: The length of the given string.
/// - `freq`: [0..255] The input symbol frequency table (can be NULL).
/// - `r`: The sampling rate for auxiliary indexes (must be power of 2).
/// - `I`: [0..(n-1)/r] The input auxiliary indexes.
/// - `threads`: The number of OpenMP threads to use (can be 0 for OpenMP default).
///
/// # Returns
/// 0 if no error occurred, -1 or -2 otherwise.
pub fn libsais_unbwt_aux_omp(
    t: &[u8],
    u: &mut [u8],
    a: &mut [SaSint],
    freq: Option<&[SaSint]>,
    r: SaSint,
    i: &[SaSint],
    threads: SaSint,
) -> SaSint {
    if t.len() > SaSint::MAX as usize {
        return -1;
    }
    let t_len = t.len();
    let n = SaSint::try_from(t_len).expect("input length must fit SaSint");
    if threads < 0
        || u.len() < t_len
        || a.len() < t_len
        || freq.is_some_and(|freq| freq.len() < ALPHABET_SIZE)
        || (r != n && (r < 2 || (r & (r - 1)) != 0))
    {
        return -1;
    }
    let sample_count = if n == 0 {
        1
    } else {
        ((n - 1) / r + 1) as usize
    };
    if i.len() < sample_count {
        return -1;
    }

    if n <= 1 {
        if i[0] != n {
            return -1;
        }
        if n == 1 {
            u[0] = t[0];
        }
        return 0;
    }

    for sample in i.iter().take(sample_count) {
        let sample = *sample;
        if sample <= 0 || sample > n {
            return -1;
        }
    }

    let threads = normalize_omp_threads(threads);
    let i_u32: Vec<SaUint> = i
        .iter()
        .take(sample_count)
        .map(|&sample| SaUint::try_from(sample).expect("sample was validated positive"))
        .collect();
    let mut p = vec![0u32; t_len + 1];
    let result = crate::install_pool(threads.max(1) as usize, || {
        unbwt_main(t, u, &mut p, n, freq, r, &i_u32, threads)
    });
    for idx in 0..t_len {
        a[idx] = p[idx] as SaSint;
    }
    result
}

/// Internal helper: bwt copy 8u.
fn bwt_copy_8u(u: &mut [u8], a: &[SaSint], n: SaSint) {
    if n <= 0 {
        return;
    }

    let n_usize = usize::try_from(n).expect("n must be non-negative");
    for i in 0..n_usize {
        u[i] = a[i] as u8;
    }
}

/// Internal helper: bwt copy 8u (OpenMP variant).
#[doc(hidden)]
pub fn bwt_copy_8u_omp(u: &mut [u8], a: &[SaSint], n: SaSint, threads: SaSint) {
    if threads <= 0
        || usize::try_from(n).map_or(true, |size| size > u.len().min(a.len()))
        || usize::try_from(threads).is_err()
    {
        return;
    }
    if threads == 1 || n < 65_536 {
        bwt_copy_8u(u, a, n);
        return;
    }

    let n_usize = usize::try_from(n).expect("n must be non-negative");
    assert!(u.len() >= n_usize);
    assert!(a.len() >= n_usize);
    let threads_usize = usize::try_from(threads).expect("threads must be non-negative");
    let chunk_size = ((n_usize / threads_usize) & !15usize).max(16);
    crate::install_pool(threads_usize, || {
        u[..n_usize]
            .par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(chunk_index, chunk)| {
                let start = chunk_index * chunk_size;
                let dst_ptr = chunk.as_mut_ptr();
                let src_ptr = unsafe { a.as_ptr().add(start) };
                for offset in 0..chunk.len() {
                    unsafe {
                        *dst_ptr.add(offset) = *src_ptr.add(offset) as u8;
                    }
                }
            });
    });
}

/// Internal helper: accumulate counts s32 2.
#[cfg(all(test, feature = "upstream-c"))]
fn accumulate_counts_s32_2(bucket00: &mut [SaSint], bucket01: &[SaSint]) {
    assert_eq!(bucket00.len(), bucket01.len());
    for (dst, src) in bucket00.iter_mut().zip(bucket01.iter()) {
        *dst += *src;
    }
}

/// Internal helper: accumulate counts s32 3.
#[cfg(all(test, feature = "upstream-c"))]
fn accumulate_counts_s32_3(bucket00: &mut [SaSint], bucket01: &[SaSint], bucket02: &[SaSint]) {
    assert_eq!(bucket00.len(), bucket01.len());
    assert_eq!(bucket00.len(), bucket02.len());
    for ((dst, src1), src2) in bucket00
        .iter_mut()
        .zip(bucket01.iter())
        .zip(bucket02.iter())
    {
        *dst += *src1 + *src2;
    }
}

/// Internal helper: accumulate counts s32 4.
#[cfg(all(test, feature = "upstream-c"))]
fn accumulate_counts_s32_4(
    bucket00: &mut [SaSint],
    bucket01: &[SaSint],
    bucket02: &[SaSint],
    bucket03: &[SaSint],
) {
    assert_eq!(bucket00.len(), bucket01.len());
    assert_eq!(bucket00.len(), bucket02.len());
    assert_eq!(bucket00.len(), bucket03.len());
    for (((dst, src1), src2), src3) in bucket00
        .iter_mut()
        .zip(bucket01.iter())
        .zip(bucket02.iter())
        .zip(bucket03.iter())
    {
        *dst += *src1 + *src2 + *src3;
    }
}

/// Internal helper: accumulate counts s32 5.
#[cfg(all(test, feature = "upstream-c"))]
fn accumulate_counts_s32_5(
    bucket00: &mut [SaSint],
    bucket01: &[SaSint],
    bucket02: &[SaSint],
    bucket03: &[SaSint],
    bucket04: &[SaSint],
) {
    assert_eq!(bucket00.len(), bucket01.len());
    assert_eq!(bucket00.len(), bucket02.len());
    assert_eq!(bucket00.len(), bucket03.len());
    assert_eq!(bucket00.len(), bucket04.len());
    for ((((dst, src1), src2), src3), src4) in bucket00
        .iter_mut()
        .zip(bucket01.iter())
        .zip(bucket02.iter())
        .zip(bucket03.iter())
        .zip(bucket04.iter())
    {
        *dst += *src1 + *src2 + *src3 + *src4;
    }
}

/// Internal helper: accumulate counts s32 6.
#[cfg(all(test, feature = "upstream-c"))]
fn accumulate_counts_s32_6(
    bucket00: &mut [SaSint],
    bucket01: &[SaSint],
    bucket02: &[SaSint],
    bucket03: &[SaSint],
    bucket04: &[SaSint],
    bucket05: &[SaSint],
) {
    assert_eq!(bucket00.len(), bucket01.len());
    assert_eq!(bucket00.len(), bucket02.len());
    assert_eq!(bucket00.len(), bucket03.len());
    assert_eq!(bucket00.len(), bucket04.len());
    assert_eq!(bucket00.len(), bucket05.len());
    for (((((dst, src1), src2), src3), src4), src5) in bucket00
        .iter_mut()
        .zip(bucket01.iter())
        .zip(bucket02.iter())
        .zip(bucket03.iter())
        .zip(bucket04.iter())
        .zip(bucket05.iter())
    {
        *dst += *src1 + *src2 + *src3 + *src4 + *src5;
    }
}

/// Internal helper: accumulate counts s32 7.
#[cfg(all(test, feature = "upstream-c"))]
fn accumulate_counts_s32_7(
    bucket00: &mut [SaSint],
    bucket01: &[SaSint],
    bucket02: &[SaSint],
    bucket03: &[SaSint],
    bucket04: &[SaSint],
    bucket05: &[SaSint],
    bucket06: &[SaSint],
) {
    assert_eq!(bucket00.len(), bucket01.len());
    assert_eq!(bucket00.len(), bucket02.len());
    assert_eq!(bucket00.len(), bucket03.len());
    assert_eq!(bucket00.len(), bucket04.len());
    assert_eq!(bucket00.len(), bucket05.len());
    assert_eq!(bucket00.len(), bucket06.len());
    for ((((((dst, src1), src2), src3), src4), src5), src6) in bucket00
        .iter_mut()
        .zip(bucket01.iter())
        .zip(bucket02.iter())
        .zip(bucket03.iter())
        .zip(bucket04.iter())
        .zip(bucket05.iter())
        .zip(bucket06.iter())
    {
        *dst += *src1 + *src2 + *src3 + *src4 + *src5 + *src6;
    }
}

/// Internal helper: accumulate counts s32 8.
#[cfg(all(test, feature = "upstream-c"))]
fn accumulate_counts_s32_8(
    bucket00: &mut [SaSint],
    bucket01: &[SaSint],
    bucket02: &[SaSint],
    bucket03: &[SaSint],
    bucket04: &[SaSint],
    bucket05: &[SaSint],
    bucket06: &[SaSint],
    bucket07: &[SaSint],
) {
    assert_eq!(bucket00.len(), bucket01.len());
    assert_eq!(bucket00.len(), bucket02.len());
    assert_eq!(bucket00.len(), bucket03.len());
    assert_eq!(bucket00.len(), bucket04.len());
    assert_eq!(bucket00.len(), bucket05.len());
    assert_eq!(bucket00.len(), bucket06.len());
    assert_eq!(bucket00.len(), bucket07.len());
    for (((((((dst, src1), src2), src3), src4), src5), src6), src7) in bucket00
        .iter_mut()
        .zip(bucket01.iter())
        .zip(bucket02.iter())
        .zip(bucket03.iter())
        .zip(bucket04.iter())
        .zip(bucket05.iter())
        .zip(bucket06.iter())
        .zip(bucket07.iter())
    {
        *dst += *src1 + *src2 + *src3 + *src4 + *src5 + *src6 + *src7;
    }
}

/// Internal helper: accumulate counts s32 9.
#[cfg(all(test, feature = "upstream-c"))]
fn accumulate_counts_s32_9(
    bucket00: &mut [SaSint],
    bucket01: &[SaSint],
    bucket02: &[SaSint],
    bucket03: &[SaSint],
    bucket04: &[SaSint],
    bucket05: &[SaSint],
    bucket06: &[SaSint],
    bucket07: &[SaSint],
    bucket08: &[SaSint],
) {
    assert_eq!(bucket00.len(), bucket01.len());
    assert_eq!(bucket00.len(), bucket02.len());
    assert_eq!(bucket00.len(), bucket03.len());
    assert_eq!(bucket00.len(), bucket04.len());
    assert_eq!(bucket00.len(), bucket05.len());
    assert_eq!(bucket00.len(), bucket06.len());
    assert_eq!(bucket00.len(), bucket07.len());
    assert_eq!(bucket00.len(), bucket08.len());
    for ((((((((dst, src1), src2), src3), src4), src5), src6), src7), src8) in bucket00
        .iter_mut()
        .zip(bucket01.iter())
        .zip(bucket02.iter())
        .zip(bucket03.iter())
        .zip(bucket04.iter())
        .zip(bucket05.iter())
        .zip(bucket06.iter())
        .zip(bucket07.iter())
        .zip(bucket08.iter())
    {
        *dst += *src1 + *src2 + *src3 + *src4 + *src5 + *src6 + *src7 + *src8;
    }
}

/// Internal helper: accumulate counts s32.
// SAFETY requirement: no other worker accesses these columns.
unsafe fn accumulate_counts_s32(
    buckets: &SyncMutPtr<'_, SaSint>,
    column: usize,
    bucket_size: FastSint,
    bucket_stride: FastSint,
    mut num_buckets: FastSint,
) {
    if num_buckets <= 1 {
        return;
    }

    let bucket_size = usize::try_from(bucket_size).expect("bucket_size must be non-negative");
    let bucket_stride = usize::try_from(bucket_stride).expect("bucket_stride must be non-negative");
    let num_buckets_usize = usize::try_from(num_buckets).expect("num_buckets must be non-negative");
    let bucket00_start = column + (num_buckets_usize - 1) * bucket_stride;

    while num_buckets >= 9 {
        let start = bucket00_start
            - usize::try_from(num_buckets - 9).expect("non-negative") * bucket_stride;
        unsafe { accumulate_counts_at(buckets, start, bucket_size, bucket_stride, 9) };
        num_buckets -= 8;
    }

    match num_buckets {
        1 => {}
        2..=8 => unsafe {
            accumulate_counts_at(
                buckets,
                bucket00_start,
                bucket_size,
                bucket_stride,
                usize::try_from(num_buckets).expect("non-negative"),
            )
        },
        _ => {}
    }
}

fn block_slice<T>(slice: &[T], block_start: FastSint, block_size: FastSint) -> &[T] {
    let start = usize::try_from(block_start).expect("block_start must be non-negative");
    let len = usize::try_from(block_size).expect("block_size must be non-negative");
    &slice[start..start + len]
}

#[allow(dead_code)]
struct SharedMutArray<'a> {
    ptr: *mut SaSint,
    len: usize,
    _marker: PhantomData<&'a mut [SaSint]>,
}

#[allow(dead_code)]
impl<'a> SharedMutArray<'a> {
    fn new(slice: &'a mut [SaSint]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
            _marker: PhantomData,
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn slice_mut(&mut self, start: usize, len: usize) -> &mut [SaSint] {
        assert!(start <= self.len);
        assert!(len <= self.len - start);
        unsafe {
            // The recursive driver aliases multiple logical views into one SA backing store.
            // This helper centralizes that checked projection so the driver can be translated
            // without pretending those regions are independent Rust slices.
            std::slice::from_raw_parts_mut(self.ptr.add(start), len)
        }
    }
}

unsafe fn accumulate_counts_at(
    buckets: &SyncMutPtr<'_, SaSint>,
    bucket00_start: usize,
    bucket_size: usize,
    bucket_stride: usize,
    count: usize,
) {
    assert!((2..=9).contains(&count));
    assert!(bucket00_start >= (count - 1) * bucket_stride);

    // Each worker owns a column range. Accumulate directly into the
    // final row, with the stride keeping every source disjoint from it.
    assert!(bucket_stride >= bucket_size);
    let sums = unsafe { buckets.slice_mut(bucket00_start..bucket00_start + bucket_size) };
    for i in 1..count {
        let start = bucket00_start - i * bucket_stride;
        let source = unsafe { buckets.slice_mut(start..start + bucket_size) };
        for (sum, value) in sums.iter_mut().zip(source.iter()) {
            *sum += *value;
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn suffix_masks_match_scalar_across_equal_runs() {
    // All possible equality-run lengths, both incoming types, and values
    // straddling the signed-byte boundary.
    for run in 0..=65 {
        for carry in [0, 1] {
            for fill in [0, 127, 128, 255] {
                let mut window = [fill; 65];
                for (i, byte) in window[..65 - run].iter_mut().enumerate() {
                    *byte = (i * 131 + i / 3) as u8;
                }
                let mut expected = 0u64;
                let mut next = carry;
                for i in (0..64).rev() {
                    next = match window[i].cmp(&window[i + 1]) {
                        std::cmp::Ordering::Equal => next,
                        std::cmp::Ordering::Greater => 1,
                        std::cmp::Ordering::Less => 0,
                    };
                    expected |= (next as u64) << (63 - i);
                }
                assert_eq!(classify_bytes(&window, carry), expected);
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn byte_pair_histograms_match_scalar() {
    // Include each possible location of a byte outside the small alphabet.
    // Position zero supplies a comparison only and has no bucket of its own.
    for outlier in 0..=65 {
        for carry in [0, 1] {
            let mut window =
                core::array::from_fn::<_, 65, _>(|i| ((i * 13 + i / 3 + i / 5) & 3) as u8);
            if outlier < 65 {
                window[outlier] = 255;
            }
            let mut expected = [17i32; 4 * ALPHABET_SIZE];
            let mut got = expected;
            let mut next = carry;
            for pair in window.windows(2).rev() {
                let current = suffix_type(pair[0], pair[1], next);
                expected[4 * pair[1] as usize + 2 * next + current] += 1;
                next = current;
            }
            count_byte_pairs(&window, classify_bytes(&window, carry), carry, &mut got);
            assert_eq!(got, expected);
        }
    }
}

#[test]
fn suffix_arrays_match_naive_at_scan_boundaries() {
    for n in [
        63, 64, 65, 66, 67, 68, 69, 127, 128, 129, 130, 131, 132, 133, 257, 513,
    ] {
        for period in [1, 2, 7, 63, 64, 65] {
            let text: Vec<_> = (0..n)
                .map(|i| if i % period == 0 { 0u8 } else { 255 })
                .collect();
            let mut expected: Vec<_> = (0..n as i32).collect();
            expected.sort_unstable_by_key(|&i| &text[i as usize..]);
            let mut sa = vec![-1; n];
            assert_eq!(libsais(&text, &mut sa, 0, None), 0);
            assert_eq!(sa, expected, "n={n}, period={period}");
        }
    }
}

#[test]
fn induction_blocks_stop_at_the_first_empty_slot() {
    for size in 1..=135 {
        let mut sa = vec![SAINT_MIN; size];
        assert_eq!(occupied_run::<false>(&sa), size);
        assert_eq!(occupied_run::<true>(&sa), size);
        for gap in 1..size {
            sa[gap] = 0;
            assert_eq!(occupied_run::<false>(&sa), gap);
            assert_eq!(occupied_run::<true>(&sa), size - gap - 1);
            let heads = [0, gap as SaSint, gap as SaSint, size as SaSint];
            assert_eq!(forward_block_end(&sa, &heads, 0, size), gap);
            assert_eq!(forward_block_end(&sa, &heads, 0, gap), gap);
            sa[gap] = SAINT_MIN;
        }
        sa.fill(0);
        assert_eq!(empty_prefix(&sa), size / 16 * 16);
    }
}

#[test]
fn reverse_placement_ignores_stale_cache_entries() {
    let cache = [
        ThreadCache {
            symbol: 0,
            index: 11,
        },
        ThreadCache {
            symbol: 0,
            index: 12,
        },
        ThreadCache {
            symbol: 0,
            index: 13,
        },
        ThreadCache {
            symbol: 0,
            index: 14,
        },
        ThreadCache {
            symbol: 0,
            index: 15,
        },
    ];
    for count in 0..=cache.len() {
        let mut sa = [-1; 6];
        let mut buckets = [6];
        // SAFETY: this test owns the full array and bucket.
        unsafe {
            final_order_scan_right_to_left_8u_block_place(
                &SyncMutPtr::new(&mut sa),
                &mut buckets,
                &cache,
                count as FastSint,
            )
        };
        assert_eq!(buckets[0], 6 - count as i32);
        for (i, &value) in sa.iter().rev().enumerate() {
            assert_eq!(value, if i < count { cache[i].index } else { -1 });
        }
    }
}

#[cfg(all(test, feature = "upstream-c"))]
mod tests {
    use super::*;

    unsafe extern "C" {
        fn probe_renumber_lms_suffixes_8u(
            sa: *mut SaSint,
            m: SaSint,
            name: SaSint,
            omp_block_start: FastSint,
            omp_block_size: FastSint,
        ) -> SaSint;

        fn probe_gather_marked_lms_suffixes(
            sa: *mut SaSint,
            m: SaSint,
            l: FastSint,
            omp_block_start: FastSint,
            omp_block_size: FastSint,
        ) -> FastSint;

        fn probe_renumber_distinct_lms_suffixes_32s_4k(
            sa: *mut SaSint,
            m: SaSint,
            name: SaSint,
            omp_block_start: FastSint,
            omp_block_size: FastSint,
        ) -> SaSint;

        fn probe_renumber_unique_and_nonunique_lms_suffixes_32s(
            t: *mut SaSint,
            sa: *mut SaSint,
            m: SaSint,
            f: SaSint,
            omp_block_start: FastSint,
            omp_block_size: FastSint,
        ) -> SaSint;

        fn probe_renumber_unique_and_nonunique_lms_suffixes_32s_omp(
            t: *mut SaSint,
            sa: *mut SaSint,
            m: SaSint,
            threads: SaSint,
        ) -> SaSint;

        fn probe_renumber_and_gather_lms_suffixes_omp(
            sa: *mut SaSint,
            n: SaSint,
            m: SaSint,
            fs: SaSint,
            threads: SaSint,
        ) -> SaSint;

        fn probe_renumber_and_mark_distinct_lms_suffixes_32s_4k_omp(
            sa: *mut SaSint,
            n: SaSint,
            m: SaSint,
            threads: SaSint,
        ) -> SaSint;

        fn probe_main_32s_entry(
            t: *mut SaSint,
            sa: *mut SaSint,
            n: SaSint,
            k: SaSint,
            fs: SaSint,
            threads: SaSint,
        ) -> SaSint;

        fn probe_public_libsais_freq(
            t: *const u8,
            sa: *mut SaSint,
            n: SaSint,
            fs: SaSint,
            freq: *mut SaSint,
        ) -> SaSint;

        fn probe_public_libsais_gsa_freq(
            t: *const u8,
            sa: *mut SaSint,
            n: SaSint,
            fs: SaSint,
            freq: *mut SaSint,
        ) -> SaSint;

        fn probe_public_libsais_bwt_freq(
            t: *const u8,
            u: *mut u8,
            a: *mut SaSint,
            n: SaSint,
            fs: SaSint,
            freq: *mut SaSint,
        ) -> SaSint;

        fn probe_public_libsais_bwt_aux_freq(
            t: *const u8,
            u: *mut u8,
            a: *mut SaSint,
            n: SaSint,
            fs: SaSint,
            freq: *mut SaSint,
            r: SaSint,
            i: *mut SaSint,
        ) -> SaSint;

        fn probe_public_libsais_unbwt_freq(
            t: *const u8,
            u: *mut u8,
            a: *mut SaSint,
            n: SaSint,
            freq: *const SaSint,
            i: SaSint,
        ) -> SaSint;

        fn probe_public_libsais_unbwt_aux_freq(
            t: *const u8,
            u: *mut u8,
            a: *mut SaSint,
            n: SaSint,
            freq: *const SaSint,
            r: SaSint,
            i: *const SaSint,
        ) -> SaSint;
    }

    fn make_recursive_main_32s_text(repeats: usize) -> Vec<SaSint> {
        let motif = [9, 4, 9, 2, 9, 4, 9, 1];
        let mut t = Vec::with_capacity(repeats * motif.len() + 1);
        for _ in 0..repeats {
            t.extend_from_slice(&motif);
        }
        t.push(0);
        t
    }

    fn make_large_main_32s_stress_text(len: usize, alphabet: SaSint) -> Vec<SaSint> {
        let mut state: u32 = 0x1357_9bdf;
        let mut t = Vec::with_capacity(len + 1);

        for i in 0..len {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let mut value = ((state >> 16) % (alphabet as u32 - 1)) as SaSint + 1;

            if i % 17 < 8 {
                value = ((i / 17) as SaSint % 11) + 1;
            }
            if i % 29 < 10 {
                value = (((i / 29) as SaSint * 3) % 19) + 1;
            }
            if i % 64 >= 48 {
                value = t[i - 48];
            }

            t.push(value);
        }

        t.push(0);
        t
    }

    fn assert_main_32s_entry_matches_upstream_c(
        t: Vec<SaSint>,
        k: SaSint,
        fs: SaSint,
        compare_full_sa: bool,
    ) {
        let mut t = t;
        let n = t.len() as SaSint;
        let n_usize = t.len();
        let threads = 1;
        let extra = usize::try_from(fs).expect("fs must be non-negative");
        let mut sa = vec![0; t.len() + extra];

        let initial_t = t.clone();
        let initial_sa = sa.clone();

        let c_result =
            unsafe { probe_main_32s_entry(t.as_mut_ptr(), sa.as_mut_ptr(), n, k, fs, threads) };
        let c_t = t.clone();
        let c_sa = sa.clone();

        t.copy_from_slice(&initial_t);
        sa.copy_from_slice(&initial_sa);

        let mut thread_state = alloc_thread_state(threads).expect("thread state");
        let rust_result =
            libsais_main_32s_entry(&mut t, &mut sa, n, k, fs, threads, &mut thread_state);

        assert_eq!(rust_result, c_result);
        assert_slice_eq_with_first_diff("T", &t, &c_t);
        if compare_full_sa {
            assert_slice_eq_with_first_diff("SA", &sa, &c_sa);
        } else {
            assert_slice_eq_with_first_diff("SA", &sa[..n_usize], &c_sa[..n_usize]);
        }
    }

    fn assert_main_32s_entry_matches_upstream_c_for_branch(k: SaSint) {
        assert_main_32s_entry_matches_upstream_c(
            vec![17, 3, 17, 9, 5, 9, 2, 11, 2, 7, 1, 7, 0],
            k,
            0,
            true,
        );
    }

    fn assert_slice_eq_with_first_diff(label: &str, left: &[SaSint], right: &[SaSint]) {
        assert_eq!(left.len(), right.len(), "{label} length mismatch");
        if let Some((idx, (l, r))) = left
            .iter()
            .zip(right.iter())
            .enumerate()
            .find(|(_, (l, r))| l != r)
        {
            panic!("{label} first diff at index {idx}: rust={l}, c={r}");
        }
    }

    #[test]
    fn align_up_matches_power_of_two_alignment() {
        assert_eq!(align_up(0, 4096), 0);
        assert_eq!(align_up(1, 4096), 4096);
        assert_eq!(align_up(4095, 4096), 4096);
        assert_eq!(align_up(4096, 4096), 4096);
        assert_eq!(align_up(4097, 4096), 8192);
        assert_eq!(align_up(65, 64), 128);
    }

    #[test]
    fn shared_mut_array_projects_mutable_spans_from_one_backing_buffer() {
        let mut backing = vec![1, 2, 3, 4, 5, 6];
        let len;
        {
            let mut shared = SharedMutArray::new(&mut backing);
            shared.slice_mut(1, 3).copy_from_slice(&[20, 30, 40]);
            shared.slice_mut(4, 2).copy_from_slice(&[50, 60]);
            len = shared.len();
        }
        assert_eq!(backing, vec![1, 20, 30, 40, 50, 60]);
        assert_eq!(len, 6);
    }

    #[test]
    fn create_ctx_main_matches_single_thread_layout() {
        let ctx = create_ctx_main(1).expect("context");
        assert_eq!(ctx.buckets.len(), 8 * ALPHABET_SIZE);
        assert_eq!(ctx.threads, 1);
        assert!(ctx.thread_state.is_none());
    }

    #[test]
    fn create_ctx_main_allocates_thread_state_for_multi_threaded_mode() {
        let ctx = create_ctx_main(3).expect("context");
        let states = ctx.thread_state.expect("thread state");
        assert_eq!(states.len(), 3);
        assert!(states
            .iter()
            .all(|state| state.buckets.len() == 4 * ALPHABET_SIZE));
        assert!(states
            .iter()
            .all(|state| state.cache.len() == LIBSAIS_PER_THREAD_CACHE_SIZE));
    }

    #[test]
    fn create_ctx_wraps_single_thread_main_context() {
        let ctx = create_ctx().expect("context");
        assert_eq!(ctx.threads, 1);
        assert_eq!(ctx.buckets.len(), 8 * ALPHABET_SIZE);
        assert!(ctx.thread_state.is_none());
    }

    #[test]
    fn free_ctx_accepts_context_value() {
        let ctx = create_ctx().expect("context");
        free_ctx(ctx);
    }

    fn brute_force_suffix_array_u8(t: &[u8]) -> Vec<SaSint> {
        let mut sa: Vec<SaSint> = (0..t.len())
            .map(|index| SaSint::try_from(index).expect("index must fit SaSint"))
            .collect();
        sa.sort_by(|&lhs, &rhs| {
            t[usize::try_from(lhs).expect("non-negative")..]
                .cmp(&t[usize::try_from(rhs).expect("non-negative")..])
        });
        sa
    }

    fn brute_force_plcp_u8(t: &[u8], sa: &[SaSint]) -> Vec<SaSint> {
        let mut rank = vec![0usize; t.len()];
        for (i, &suffix) in sa.iter().enumerate() {
            rank[usize::try_from(suffix).expect("suffix index must be non-negative")] = i;
        }

        let mut plcp = vec![0; t.len()];
        for i in 0..t.len() {
            let r = rank[i];
            let prev = if r == 0 {
                t.len()
            } else {
                usize::try_from(sa[r - 1]).expect("suffix index must be non-negative")
            };
            if prev == t.len() {
                plcp[i] = 0;
                continue;
            }

            let mut l = 0usize;
            while i + l < t.len() && prev + l < t.len() && t[i + l] == t[prev + l] {
                l += 1;
            }
            plcp[i] = l as SaSint;
        }
        plcp
    }

    fn brute_force_lcp_from_sa_u8(t: &[u8], sa: &[SaSint]) -> Vec<SaSint> {
        let mut lcp = vec![0; sa.len()];
        for i in 0..sa.len() {
            let lhs = usize::try_from(sa[i]).expect("suffix index must be non-negative");
            let rhs = if i == 0 {
                sa.len()
            } else {
                usize::try_from(sa[i - 1]).expect("suffix index must be non-negative")
            };
            if rhs == sa.len() {
                lcp[i] = 0;
                continue;
            }

            let mut l = 0usize;
            while lhs + l < t.len() && rhs + l < t.len() && t[lhs + l] == t[rhs + l] {
                l += 1;
            }
            lcp[i] = l as SaSint;
        }
        lcp
    }

    #[test]
    fn libsais_matches_bruteforce_suffix_array_for_small_text() {
        let t = b"banana";
        let mut sa = vec![0; t.len()];
        let mut freq = vec![0; ALPHABET_SIZE];

        let result = libsais(t, &mut sa, 0, Some(&mut freq));

        assert_eq!(result, 0);
        assert_eq!(sa, brute_force_suffix_array_u8(t));
        assert_eq!(freq[b'a' as usize], 3);
        assert_eq!(freq[b'b' as usize], 1);
        assert_eq!(freq[b'n' as usize], 2);
    }

    #[test]
    fn public_libsais_frequency_outputs_match_upstream_c() {
        let text = b"banana";
        let gsa_text = b"ban\0ana\0";
        let mut rust_sa = vec![0; text.len()];
        let mut c_sa = vec![0; text.len()];
        let mut rust_freq = vec![-1; ALPHABET_SIZE];
        let mut c_freq = vec![-1; ALPHABET_SIZE];

        let rust_rc = libsais(text, &mut rust_sa, 0, Some(&mut rust_freq));
        let c_rc = unsafe {
            probe_public_libsais_freq(
                text.as_ptr(),
                c_sa.as_mut_ptr(),
                text.len() as SaSint,
                0,
                c_freq.as_mut_ptr(),
            )
        };
        assert_eq!(rust_rc, c_rc);
        assert_eq!(rust_sa, c_sa);
        assert_eq!(rust_freq, c_freq);

        let mut rust_gsa = vec![0; gsa_text.len()];
        let mut c_gsa = vec![0; gsa_text.len()];
        rust_freq.fill(-1);
        c_freq.fill(-1);
        let rust_rc = libsais_gsa(gsa_text, &mut rust_gsa, 0, Some(&mut rust_freq));
        let c_rc = unsafe {
            probe_public_libsais_gsa_freq(
                gsa_text.as_ptr(),
                c_gsa.as_mut_ptr(),
                gsa_text.len() as SaSint,
                0,
                c_freq.as_mut_ptr(),
            )
        };
        assert_eq!(rust_rc, c_rc);
        assert_eq!(rust_gsa, c_gsa);
        assert_eq!(rust_freq, c_freq);

        let mut rust_u = vec![0; text.len()];
        let mut rust_a = vec![0; text.len()];
        let mut c_u = vec![0; text.len()];
        let mut c_a = vec![0; text.len()];
        rust_freq.fill(-1);
        c_freq.fill(-1);
        let rust_rc = libsais_bwt(text, &mut rust_u, &mut rust_a, 0, Some(&mut rust_freq));
        let c_rc = unsafe {
            probe_public_libsais_bwt_freq(
                text.as_ptr(),
                c_u.as_mut_ptr(),
                c_a.as_mut_ptr(),
                text.len() as SaSint,
                0,
                c_freq.as_mut_ptr(),
            )
        };
        assert_eq!(rust_rc, c_rc);
        assert_eq!(rust_u, c_u);
        assert_eq!(rust_freq, c_freq);

        let r = 4;
        let mut rust_i = vec![0; (text.len() - 1) / r as usize + 1];
        let mut c_i = vec![0; rust_i.len()];
        rust_freq.fill(-1);
        c_freq.fill(-1);
        let rust_rc = libsais_bwt_aux(
            text,
            &mut rust_u,
            &mut rust_a,
            0,
            Some(&mut rust_freq),
            r,
            &mut rust_i,
        );
        let c_rc = unsafe {
            probe_public_libsais_bwt_aux_freq(
                text.as_ptr(),
                c_u.as_mut_ptr(),
                c_a.as_mut_ptr(),
                text.len() as SaSint,
                0,
                c_freq.as_mut_ptr(),
                r,
                c_i.as_mut_ptr(),
            )
        };
        assert_eq!(rust_rc, c_rc);
        assert_eq!(rust_u, c_u);
        assert_eq!(rust_i, c_i);
        assert_eq!(rust_freq, c_freq);
    }

    #[test]
    fn public_libsais_unbwt_with_frequency_matches_upstream_c() {
        let text = b"abracadabra";
        let mut freq = vec![0; ALPHABET_SIZE];
        let mut bwt = vec![0; text.len()];
        let mut work = vec![0; text.len()];
        let primary = libsais_bwt(text, &mut bwt, &mut work, 0, Some(&mut freq));
        assert!(primary >= 0);

        let mut rust_u = vec![0; text.len()];
        let mut rust_a = vec![0; text.len() + 1];
        let mut c_u = vec![0; text.len()];
        let mut c_a = vec![0; text.len() + 1];
        let rust_rc = libsais_unbwt(&bwt, &mut rust_u, &mut rust_a, Some(&freq), primary);
        let c_rc = unsafe {
            probe_public_libsais_unbwt_freq(
                bwt.as_ptr(),
                c_u.as_mut_ptr(),
                c_a.as_mut_ptr(),
                bwt.len() as SaSint,
                freq.as_ptr(),
                primary,
            )
        };
        assert_eq!(rust_rc, c_rc);
        assert_eq!(rust_u, c_u);
        assert_eq!(rust_u, text);

        let r = 4;
        let mut aux = vec![0; (text.len() - 1) / r as usize + 1];
        let bwt_rc = libsais_bwt_aux(text, &mut bwt, &mut work, 0, Some(&mut freq), r, &mut aux);
        assert_eq!(bwt_rc, 0);

        rust_u.fill(0);
        rust_a.fill(0);
        c_u.fill(0);
        c_a.fill(0);
        let rust_rc = libsais_unbwt_aux(&bwt, &mut rust_u, &mut rust_a, Some(&freq), r, &aux);
        let c_rc = unsafe {
            probe_public_libsais_unbwt_aux_freq(
                bwt.as_ptr(),
                c_u.as_mut_ptr(),
                c_a.as_mut_ptr(),
                bwt.len() as SaSint,
                freq.as_ptr(),
                r,
                aux.as_ptr(),
            )
        };
        assert_eq!(rust_rc, c_rc);
        assert_eq!(rust_u, c_u);
        assert_eq!(rust_u, text);
    }

    #[test]
    fn libsais_omp_frequency_wrappers_match_direct_calls() {
        let text = b"banana";
        let gsa_text = b"ban\0ana\0";

        let mut direct_sa = vec![0; text.len()];
        let mut omp_sa = vec![0; text.len()];
        let mut direct_freq = vec![-1; ALPHABET_SIZE];
        let mut omp_freq = vec![-1; ALPHABET_SIZE];
        assert_eq!(libsais(text, &mut direct_sa, 0, Some(&mut direct_freq)), 0);
        assert_eq!(libsais_omp(text, &mut omp_sa, 0, Some(&mut omp_freq), 2), 0);
        assert_eq!(omp_sa, direct_sa);
        assert_eq!(omp_freq, direct_freq);

        let mut direct_gsa = vec![0; gsa_text.len()];
        let mut omp_gsa = vec![0; gsa_text.len()];
        direct_freq.fill(-1);
        omp_freq.fill(-1);
        assert_eq!(
            libsais_gsa(gsa_text, &mut direct_gsa, 0, Some(&mut direct_freq)),
            0
        );
        assert_eq!(
            libsais_gsa_omp(gsa_text, &mut omp_gsa, 0, Some(&mut omp_freq), 2),
            0
        );
        assert_eq!(omp_gsa, direct_gsa);
        assert_eq!(omp_freq, direct_freq);

        let mut direct_bwt = vec![0; text.len()];
        let mut direct_work = vec![0; text.len()];
        let mut omp_bwt = vec![0; text.len()];
        let mut omp_work = vec![0; text.len()];
        direct_freq.fill(-1);
        omp_freq.fill(-1);
        assert_eq!(
            libsais_bwt(
                text,
                &mut direct_bwt,
                &mut direct_work,
                0,
                Some(&mut direct_freq)
            ),
            libsais_bwt_omp(text, &mut omp_bwt, &mut omp_work, 0, Some(&mut omp_freq), 2)
        );
        assert_eq!(omp_bwt, direct_bwt);
        assert_eq!(omp_freq, direct_freq);

        let mut direct_aux = vec![0; 2];
        let mut omp_aux = vec![0; 2];
        direct_freq.fill(-1);
        omp_freq.fill(-1);
        assert_eq!(
            libsais_bwt_aux(
                text,
                &mut direct_bwt,
                &mut direct_work,
                0,
                Some(&mut direct_freq),
                4,
                &mut direct_aux
            ),
            libsais_bwt_aux_omp(
                text,
                &mut omp_bwt,
                &mut omp_work,
                0,
                Some(&mut omp_freq),
                4,
                &mut omp_aux,
                2
            )
        );
        assert_eq!(omp_bwt, direct_bwt);
        assert_eq!(omp_aux, direct_aux);
        assert_eq!(omp_freq, direct_freq);
    }

    #[test]
    #[ignore = "large real-data regression; requires local minibwa yeast fixture"]
    fn public_libsais_omp_handles_minibwa_yeast_two_strand_index_input() {
        let l2b_path =
            "/data/henriksson/github/claude/minibwa/.tmp/compare-yeast-now/ref.split.rust.l2b";
        let fasta_path =
            "/data/henriksson/github/claude/minibwa/.tmp/large-real/yeast/ref.sanitized.fa";
        let forward = if let Ok(bytes) = std::fs::read(l2b_path) {
            assert!(bytes.len() >= 64, "short l2b fixture: {l2b_path}");
            assert_eq!(&bytes[..4], b"L2B\x01", "bad l2b magic in {l2b_path}");
            let n_ctg = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
            let tot_len = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
            let n_ambi = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) as usize;
            let n_mask = u64::from_le_bytes(bytes[32..40].try_into().unwrap()) as usize;
            let n_pac = u64::from_le_bytes(bytes[56..64].try_into().unwrap()) as usize;
            let pac_start = 64 + 8 * n_ctg + 16 * n_ambi + 16 * n_mask;
            assert!(
                bytes.len() >= pac_start + 8 * n_pac,
                "truncated l2b pac in {l2b_path}"
            );
            let mut pac = Vec::with_capacity(n_pac);
            for chunk in bytes[pac_start..pac_start + 8 * n_pac].chunks_exact(8) {
                pac.push(u64::from_le_bytes(chunk.try_into().unwrap()));
            }
            (0..tot_len)
                .map(|i| ((pac[i >> 5] >> ((i & 31) << 1)) & 3) as u8)
                .collect::<Vec<_>>()
        } else if let Ok(fasta) = std::fs::read_to_string(fasta_path) {
            let mut rng = 11u64;
            let mut forward = Vec::new();
            for line in fasta.lines() {
                if line.starts_with('>') {
                    continue;
                }
                forward.extend(line.bytes().map(|b| {
                    let mut c = match b {
                        b'A' | b'a' => 0,
                        b'C' | b'c' => 1,
                        b'G' | b'g' => 2,
                        b'T' | b't' | b'U' | b'u' => 3,
                        _ => {
                            rng = rng.wrapping_add(0x9e3779b97f4a7c15);
                            let mut z = rng;
                            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                            4 | ((z ^ (z >> 31)) & 3) as u8
                        }
                    };
                    if b < b'A' || b > b'Z' {
                        c |= 1 << 3;
                    }
                    c & 3
                }));
            }
            forward
        } else {
            eprintln!("skipping missing fixtures: {l2b_path} and {fasta_path}");
            return;
        };
        assert!(
            forward.len() > 12_000_000,
            "fixture should exercise the minibwa yeast index workload"
        );

        let mut text = Vec::with_capacity(forward.len() * 2);
        text.extend_from_slice(&forward);
        text.extend(forward.iter().rev().map(|&c| 3 - c));

        const FS: SaSint = 10_000;
        let mut sa = vec![0; text.len() + FS as usize + 1];
        assert_eq!(libsais_omp(&text, &mut sa[1..], FS, None, 4), 0);
        if let Some((i, &value)) = sa[1..1 + text.len()]
            .iter()
            .enumerate()
            .find(|&(_, &value)| value < 0 || value as usize >= text.len())
        {
            panic!("invalid suffix-array entry at {i}: {value}");
        }
    }

    #[test]
    #[ignore = "large real-data regression; requires local minibwa yeast fixture"]
    fn public_libsais_omp_matches_plain_on_minibwa_yeast_two_strand_index_input() {
        let l2b_path =
            "/data/henriksson/github/claude/minibwa/.tmp/compare-yeast-now/ref.split.rust.l2b";
        let fasta_path =
            "/data/henriksson/github/claude/minibwa/.tmp/large-real/yeast/ref.sanitized.fa";
        let forward = if let Ok(bytes) = std::fs::read(l2b_path) {
            assert!(bytes.len() >= 64, "short l2b fixture: {l2b_path}");
            assert_eq!(&bytes[..4], b"L2B\x01", "bad l2b magic in {l2b_path}");
            let n_ctg = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
            let tot_len = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
            let n_ambi = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) as usize;
            let n_mask = u64::from_le_bytes(bytes[32..40].try_into().unwrap()) as usize;
            let n_pac = u64::from_le_bytes(bytes[56..64].try_into().unwrap()) as usize;
            let pac_start = 64 + 8 * n_ctg + 16 * n_ambi + 16 * n_mask;
            assert!(
                bytes.len() >= pac_start + 8 * n_pac,
                "truncated l2b pac in {l2b_path}"
            );
            let mut pac = Vec::with_capacity(n_pac);
            for chunk in bytes[pac_start..pac_start + 8 * n_pac].chunks_exact(8) {
                pac.push(u64::from_le_bytes(chunk.try_into().unwrap()));
            }
            (0..tot_len)
                .map(|i| ((pac[i >> 5] >> ((i & 31) << 1)) & 3) as u8)
                .collect::<Vec<_>>()
        } else if let Ok(fasta) = std::fs::read_to_string(fasta_path) {
            let mut rng = 11u64;
            let mut forward = Vec::new();
            for line in fasta.lines() {
                if line.starts_with('>') {
                    continue;
                }
                forward.extend(line.bytes().map(|b| {
                    let mut c = match b {
                        b'A' | b'a' => 0,
                        b'C' | b'c' => 1,
                        b'G' | b'g' => 2,
                        b'T' | b't' | b'U' | b'u' => 3,
                        _ => {
                            rng = rng.wrapping_add(0x9e3779b97f4a7c15);
                            let mut z = rng;
                            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                            4 | ((z ^ (z >> 31)) & 3) as u8
                        }
                    };
                    if b < b'A' || b > b'Z' {
                        c |= 1 << 3;
                    }
                    c & 3
                }));
            }
            forward
        } else {
            eprintln!("skipping missing fixtures: {l2b_path} and {fasta_path}");
            return;
        };
        assert!(
            forward.len() > 12_000_000,
            "fixture should exercise the minibwa yeast index workload"
        );

        let mut text = Vec::with_capacity(forward.len() * 2);
        text.extend_from_slice(&forward);
        text.extend(forward.iter().rev().map(|&c| 3 - c));

        const FS: SaSint = 10_000;
        let mut plain_sa = vec![0; text.len() + FS as usize + 1];
        let mut omp_sa = vec![0; text.len() + FS as usize + 1];
        assert_eq!(libsais(&text, &mut plain_sa[1..], FS, None), 0);
        assert_eq!(libsais_omp(&text, &mut omp_sa[1..], FS, None, 4), 0);
        plain_sa[0] = text.len() as SaSint;
        omp_sa[0] = text.len() as SaSint;
        if let Some(i) = plain_sa[..=text.len()]
            .iter()
            .zip(&omp_sa[..=text.len()])
            .position(|(plain, omp)| plain != omp)
        {
            panic!(
                "first suffix-array diff at {i}: plain={} omp={}",
                plain_sa[i], omp_sa[i]
            );
        }
    }

    #[test]
    fn libsais_unbwt_omp_frequency_wrappers_match_direct_calls() {
        let text = b"abracadabra";
        let mut freq = vec![0; ALPHABET_SIZE];
        let mut bwt = vec![0; text.len()];
        let mut work = vec![0; text.len()];
        let primary = libsais_bwt(text, &mut bwt, &mut work, 0, Some(&mut freq));
        assert!(primary >= 0);

        let mut direct = vec![0; text.len()];
        let mut direct_work = vec![0; text.len() + 1];
        let mut omp = vec![0; text.len()];
        let mut omp_work = vec![0; text.len() + 1];
        assert_eq!(
            libsais_unbwt(&bwt, &mut direct, &mut direct_work, Some(&freq), primary),
            libsais_unbwt_omp(&bwt, &mut omp, &mut omp_work, Some(&freq), primary, 2)
        );
        assert_eq!(omp, direct);
        assert_eq!(omp, text);

        let mut aux = vec![0; (text.len() - 1) / 4 + 1];
        assert_eq!(
            libsais_bwt_aux(text, &mut bwt, &mut work, 0, Some(&mut freq), 4, &mut aux),
            0
        );
        direct.fill(0);
        direct_work.fill(0);
        omp.fill(0);
        omp_work.fill(0);
        assert_eq!(
            libsais_unbwt_aux(&bwt, &mut direct, &mut direct_work, Some(&freq), 4, &aux),
            libsais_unbwt_aux_omp(&bwt, &mut omp, &mut omp_work, Some(&freq), 4, &aux, 2)
        );
        assert_eq!(omp, direct);
        assert_eq!(omp, text);
    }

    #[test]
    fn libsais_ctx_matches_plain_entry_point_for_small_text() {
        let t = b"mississippi";
        let mut sa_plain = vec![0; t.len()];
        let mut sa_ctx = vec![0; t.len()];
        let plain = libsais(t, &mut sa_plain, 0, None);

        let mut ctx = create_ctx().expect("context");
        let with_ctx = libsais_ctx(&mut ctx, t, &mut sa_ctx, 0, None);

        assert_eq!(plain, 0);
        assert_eq!(with_ctx, 0);
        assert_eq!(sa_ctx, sa_plain);
    }

    #[test]
    fn libsais_ctx_frequency_wrappers_match_direct_calls() {
        let text = b"banana";
        let gsa_text = b"ban\0ana\0";
        let mut ctx = create_ctx().expect("context");

        let mut direct_sa = vec![0; text.len()];
        let mut ctx_sa = vec![0; text.len()];
        let mut direct_freq = vec![-1; ALPHABET_SIZE];
        let mut ctx_freq = vec![-1; ALPHABET_SIZE];
        assert_eq!(libsais(text, &mut direct_sa, 0, Some(&mut direct_freq)), 0);
        assert_eq!(
            libsais_ctx(&mut ctx, text, &mut ctx_sa, 0, Some(&mut ctx_freq)),
            0
        );
        assert_eq!(ctx_sa, direct_sa);
        assert_eq!(ctx_freq, direct_freq);

        let mut direct_gsa = vec![0; gsa_text.len()];
        let mut ctx_gsa = vec![0; gsa_text.len()];
        direct_freq.fill(-1);
        ctx_freq.fill(-1);
        assert_eq!(
            libsais_gsa(gsa_text, &mut direct_gsa, 0, Some(&mut direct_freq)),
            0
        );
        assert_eq!(
            libsais_gsa_ctx(&mut ctx, gsa_text, &mut ctx_gsa, 0, Some(&mut ctx_freq)),
            0
        );
        assert_eq!(ctx_gsa, direct_gsa);
        assert_eq!(ctx_freq, direct_freq);

        let mut direct_bwt = vec![0; text.len()];
        let mut direct_work = vec![0; text.len()];
        let mut ctx_bwt = vec![0; text.len()];
        let mut ctx_work = vec![0; text.len()];
        direct_freq.fill(-1);
        ctx_freq.fill(-1);
        assert_eq!(
            libsais_bwt(
                text,
                &mut direct_bwt,
                &mut direct_work,
                0,
                Some(&mut direct_freq)
            ),
            libsais_bwt_ctx(
                &mut ctx,
                text,
                &mut ctx_bwt,
                &mut ctx_work,
                0,
                Some(&mut ctx_freq)
            )
        );
        assert_eq!(ctx_bwt, direct_bwt);
        assert_eq!(ctx_freq, direct_freq);

        let mut direct_aux = vec![0; 2];
        let mut ctx_aux = vec![0; 2];
        direct_freq.fill(-1);
        ctx_freq.fill(-1);
        assert_eq!(
            libsais_bwt_aux(
                text,
                &mut direct_bwt,
                &mut direct_work,
                0,
                Some(&mut direct_freq),
                4,
                &mut direct_aux
            ),
            libsais_bwt_aux_ctx(
                &mut ctx,
                text,
                &mut ctx_bwt,
                &mut ctx_work,
                0,
                Some(&mut ctx_freq),
                4,
                &mut ctx_aux
            )
        );
        assert_eq!(ctx_bwt, direct_bwt);
        assert_eq!(ctx_aux, direct_aux);
        assert_eq!(ctx_freq, direct_freq);
    }

    #[test]
    fn libsais_unbwt_ctx_frequency_wrappers_match_direct_calls() {
        let text = b"abracadabra";
        let mut freq = vec![0; ALPHABET_SIZE];
        let mut bwt = vec![0; text.len()];
        let mut work = vec![0; text.len()];
        let primary = libsais_bwt(text, &mut bwt, &mut work, 0, Some(&mut freq));
        assert!(primary >= 0);

        let mut ctx = unbwt_create_ctx().expect("unbwt context");
        let mut direct = vec![0; text.len()];
        let mut direct_work = vec![0; text.len() + 1];
        let mut via_ctx = vec![0; text.len()];
        let mut ctx_work = vec![0; text.len() + 1];
        assert_eq!(
            libsais_unbwt(&bwt, &mut direct, &mut direct_work, Some(&freq), primary),
            libsais_unbwt_ctx(
                &mut ctx,
                &bwt,
                &mut via_ctx,
                &mut ctx_work,
                Some(&freq),
                primary
            )
        );
        assert_eq!(via_ctx, direct);
        assert_eq!(via_ctx, text);

        let mut aux = vec![0; (text.len() - 1) / 4 + 1];
        assert_eq!(
            libsais_bwt_aux(text, &mut bwt, &mut work, 0, Some(&mut freq), 4, &mut aux),
            0
        );
        direct.fill(0);
        direct_work.fill(0);
        via_ctx.fill(0);
        ctx_work.fill(0);
        assert_eq!(
            libsais_unbwt_aux(&bwt, &mut direct, &mut direct_work, Some(&freq), 4, &aux),
            libsais_unbwt_aux_ctx(
                &mut ctx,
                &bwt,
                &mut via_ctx,
                &mut ctx_work,
                Some(&freq),
                4,
                &aux
            )
        );
        assert_eq!(via_ctx, direct);
        assert_eq!(via_ctx, text);
    }

    #[test]
    fn libsais_int_matches_bruteforce_suffix_array_for_small_integer_text() {
        let mut t = vec![2, 1, 3, 1, 0];
        let expected = {
            let mut sa: Vec<SaSint> = (0..t.len())
                .map(|index| SaSint::try_from(index).expect("index must fit SaSint"))
                .collect();
            sa.sort_by(|&lhs, &rhs| {
                t[usize::try_from(lhs).expect("non-negative")..]
                    .cmp(&t[usize::try_from(rhs).expect("non-negative")..])
            });
            sa
        };
        let mut sa = vec![0; t.len()];

        let result = libsais_int(&mut t, &mut sa, 4, 0);

        assert_eq!(result, 0);
        assert_eq!(sa, expected);
    }

    #[test]
    fn libsais_plcp_matches_bruteforce_for_small_text() {
        let t = b"banana";
        let sa = brute_force_suffix_array_u8(t);
        let expected = brute_force_plcp_u8(t, &sa);
        let mut plcp = vec![0; t.len()];

        let result = libsais_plcp(t, &sa, &mut plcp);

        assert_eq!(result, 0);
        assert_eq!(plcp, expected);
    }

    #[test]
    fn libsais_plcp_gsa_stops_at_separator() {
        let t = b"ab\0b\0";
        let sa = brute_force_suffix_array_u8(t);
        let mut plcp = vec![0; t.len()];

        let result = libsais_plcp_gsa(t, &sa, &mut plcp);

        assert_eq!(result, 0);
        assert_eq!(plcp[2], 0);
        assert_eq!(plcp[4], 0);
    }

    #[test]
    fn libsais_lcp_matches_bruteforce_for_small_text() {
        let t = b"banana";
        let sa = brute_force_suffix_array_u8(t);
        let plcp = brute_force_plcp_u8(t, &sa);
        let expected = brute_force_lcp_from_sa_u8(t, &sa);
        let mut lcp = vec![0; t.len()];

        let result = libsais_lcp(&plcp, &sa, &mut lcp);

        assert_eq!(result, 0);
        assert_eq!(lcp, expected);
    }

    #[test]
    fn libsais_ctx_rejects_invalid_public_arguments() {
        let text = b"banana";
        let mut ctx = create_ctx().expect("context");
        let mut short_sa = vec![0; text.len() - 1];
        let mut full_sa = vec![0; text.len()];
        let mut short_freq = vec![0; ALPHABET_SIZE - 1];
        let mut short_u = vec![0; text.len() - 1];
        let mut full_u = vec![0; text.len()];
        let mut short_a = vec![0; text.len() - 1];
        let mut full_a = vec![0; text.len()];
        let mut aux = vec![0; 2];

        assert_eq!(libsais_ctx(&mut ctx, text, &mut short_sa, 0, None), -1);
        assert_eq!(
            libsais_ctx(&mut ctx, text, &mut full_sa, 0, Some(&mut short_freq)),
            -1
        );
        assert_eq!(
            libsais_gsa_ctx(&mut ctx, b"banana", &mut full_sa, 0, None),
            -1
        );
        assert_eq!(
            libsais_gsa_ctx(&mut ctx, b"banana\0", &mut short_sa, 0, None),
            -1
        );
        assert_eq!(
            libsais_bwt_ctx(&mut ctx, text, &mut short_u, &mut full_a, 0, None),
            -1
        );
        assert_eq!(
            libsais_bwt_ctx(&mut ctx, text, &mut full_u, &mut short_a, 0, None),
            -1
        );
        assert_eq!(
            libsais_bwt_ctx(
                &mut ctx,
                text,
                &mut full_u,
                &mut full_a,
                0,
                Some(&mut short_freq)
            ),
            -1
        );
        assert_eq!(
            libsais_bwt_aux_ctx(
                &mut ctx,
                text,
                &mut full_u,
                &mut full_a,
                0,
                None,
                0,
                &mut aux
            ),
            -1
        );
        assert_eq!(
            libsais_bwt_aux_ctx(
                &mut ctx,
                text,
                &mut full_u,
                &mut full_a,
                0,
                None,
                3,
                &mut aux
            ),
            -1
        );
        assert_eq!(
            libsais_bwt_aux_ctx(
                &mut ctx,
                text,
                &mut full_u,
                &mut full_a,
                0,
                None,
                4,
                &mut []
            ),
            -1
        );

        let mut missing_thread_state_ctx = Context {
            buckets: vec![0; 8 * ALPHABET_SIZE],
            thread_state: None,
            threads: 2,
        };
        assert_eq!(
            libsais_ctx(&mut missing_thread_state_ctx, text, &mut full_sa, 0, None),
            -2
        );

        let mut zero_thread_ctx = Context {
            buckets: vec![0; 8 * ALPHABET_SIZE],
            thread_state: None,
            threads: 0,
        };
        assert_eq!(
            libsais_ctx(&mut zero_thread_ctx, text, &mut full_sa, 0, None),
            -2
        );

        let mut short_thread_state_ctx = create_ctx_main(2).expect("context");
        short_thread_state_ctx
            .thread_state
            .as_mut()
            .expect("thread state")
            .truncate(1);
        assert_eq!(
            libsais_ctx(&mut short_thread_state_ctx, text, &mut full_sa, 0, None),
            -2
        );
    }

    #[test]
    fn libsais_unbwt_ctx_rejects_invalid_public_arguments() {
        let text = b"banana";
        let mut bwt = vec![0; text.len()];
        let mut work = vec![0; text.len()];
        let primary = libsais_bwt(text, &mut bwt, &mut work, 0, None);
        let mut ctx = unbwt_create_ctx().expect("context");

        let mut short_u = vec![0; text.len() - 1];
        let mut full_u = vec![0; text.len()];
        let mut short_a = vec![0; text.len() - 1];
        let mut full_a = vec![0; text.len()];
        let short_freq = vec![0; ALPHABET_SIZE - 1];
        let good_aux = vec![primary, 4];

        assert_eq!(
            libsais_unbwt_ctx(&mut ctx, &bwt, &mut short_u, &mut full_a, None, primary),
            -1
        );
        assert_eq!(
            libsais_unbwt_ctx(&mut ctx, &bwt, &mut full_u, &mut short_a, None, primary),
            -1
        );
        assert_eq!(
            libsais_unbwt_ctx(
                &mut ctx,
                &bwt,
                &mut full_u,
                &mut full_a,
                Some(&short_freq),
                primary
            ),
            -1
        );
        assert_eq!(
            libsais_unbwt_ctx(&mut ctx, &bwt, &mut full_u, &mut full_a, None, 0),
            -1
        );
        assert_eq!(
            libsais_unbwt_aux_ctx(&mut ctx, &bwt, &mut full_u, &mut full_a, None, 3, &good_aux),
            -1
        );
        assert_eq!(
            libsais_unbwt_aux_ctx(
                &mut ctx,
                &bwt,
                &mut full_u,
                &mut full_a,
                None,
                4,
                &[primary]
            ),
            -1
        );

        let mut malformed_ctx = UnbwtContext {
            bucket2: Vec::new(),
            fastbits: Vec::new(),
            buckets: None,
            threads: 1,
        };
        assert_eq!(
            libsais_unbwt_ctx(
                &mut malformed_ctx,
                &bwt,
                &mut full_u,
                &mut full_a,
                None,
                primary
            ),
            -2
        );

        let mut missing_parallel_buckets_ctx = UnbwtContext {
            bucket2: vec![0; ALPHABET_SIZE * ALPHABET_SIZE],
            fastbits: vec![0; 1 + (1 << UNBWT_FASTBITS)],
            buckets: None,
            threads: 2,
        };
        assert_eq!(
            libsais_unbwt_ctx(
                &mut missing_parallel_buckets_ctx,
                &bwt,
                &mut full_u,
                &mut full_a,
                None,
                primary
            ),
            -2
        );
    }

    #[test]
    fn unbwt_create_ctx_main_allocates_expected_buffers() {
        let ctx = unbwt_create_ctx_main(3).expect("context");
        assert_eq!(ctx.bucket2.len(), ALPHABET_SIZE * ALPHABET_SIZE);
        assert_eq!(ctx.fastbits.len(), 1 + (1 << UNBWT_FASTBITS));
        assert_eq!(
            ctx.buckets.as_ref().expect("parallel buckets").len(),
            3 * (ALPHABET_SIZE + ALPHABET_SIZE * ALPHABET_SIZE)
        );
        assert_eq!(ctx.threads, 3);
    }

    #[test]
    fn unbwt_compute_histogram_counts_bytes() {
        let t = b"banana";
        let mut count = vec![0u32; ALPHABET_SIZE];
        unbwt_compute_histogram(t, t.len() as FastSint, &mut count);
        assert_eq!(count[b'a' as usize], 3);
        assert_eq!(count[b'b' as usize], 1);
        assert_eq!(count[b'n' as usize], 2);
    }

    #[test]
    fn unbwt_transpose_bucket2_swaps_matrix_entries() {
        let mut bucket2 = vec![0u32; ALPHABET_SIZE * ALPHABET_SIZE];
        bucket2[(2 << 8) + 1] = 7;
        bucket2[(1 << 8) + 2] = 9;
        unbwt_transpose_bucket2(&mut bucket2);
        assert_eq!(bucket2[(1 << 8) + 2], 7);
        assert_eq!(bucket2[(2 << 8) + 1], 9);
    }

    #[test]
    fn unbwt_init_single_builds_monotone_fastbits_and_writes_psi() {
        let t = b"annb\x00aa";
        let mut p = vec![0u32; t.len() + 1];
        let mut bucket2 = vec![0u32; ALPHABET_SIZE * ALPHABET_SIZE];
        let mut fastbits = vec![0u16; 1 + (1 << UNBWT_FASTBITS)];
        let i = vec![4u32];

        unbwt_init_single(
            t,
            &mut p,
            t.len() as SaSint,
            None,
            &i,
            &mut bucket2,
            &mut fastbits,
        );

        assert!(fastbits
            .iter()
            .all(|&value| usize::from(value) < ALPHABET_SIZE * ALPHABET_SIZE));
        assert!(fastbits.iter().any(|&value| value != 0));
        assert!(p.iter().any(|&value| value != 0));
    }

    #[test]
    fn unbwt_init_parallel_currently_matches_single_initializer() {
        let t = b"annb\x00aa";
        let mut p_single = vec![0u32; t.len() + 1];
        let mut p_parallel = vec![0u32; t.len() + 1];
        let mut bucket2_single = vec![0u32; ALPHABET_SIZE * ALPHABET_SIZE];
        let mut bucket2_parallel = vec![0u32; ALPHABET_SIZE * ALPHABET_SIZE];
        let mut fastbits_single = vec![0u16; 1 + (1 << UNBWT_FASTBITS)];
        let mut fastbits_parallel = vec![0u16; 1 + (1 << UNBWT_FASTBITS)];
        let i = vec![4u32];
        let mut scratch = vec![0u32; 2 * (ALPHABET_SIZE + ALPHABET_SIZE * ALPHABET_SIZE)];

        unbwt_init_single(
            t,
            &mut p_single,
            t.len() as SaSint,
            None,
            &i,
            &mut bucket2_single,
            &mut fastbits_single,
        );
        unbwt_init_parallel(
            t,
            &mut p_parallel,
            t.len() as SaSint,
            None,
            &i,
            &mut bucket2_parallel,
            &mut fastbits_parallel,
            Some(&mut scratch),
            2,
        );

        assert_eq!(p_parallel, p_single);
        assert_eq!(bucket2_parallel, bucket2_single);
        assert_eq!(fastbits_parallel, fastbits_single);
    }

    #[test]
    fn unbwt_init_parallel_uses_block_partition_for_large_inputs() {
        let n = 70_003usize;
        let t: Vec<u8> = (0..n)
            .map(|i| i.wrapping_mul(37).wrapping_add(i >> 3) as u8)
            .collect();
        let i = [12_345u32];

        let mut single_p = vec![0u32; n + 1];
        let mut threaded_p = vec![0u32; n + 1];
        let mut single_bucket2 = vec![0u32; ALPHABET_SIZE * ALPHABET_SIZE];
        let mut threaded_bucket2 = vec![0u32; ALPHABET_SIZE * ALPHABET_SIZE];
        let mut single_fastbits = vec![0u16; 1 + (1 << UNBWT_FASTBITS)];
        let mut threaded_fastbits = vec![0u16; 1 + (1 << UNBWT_FASTBITS)];
        let mut buckets = vec![0u32; 4 * (ALPHABET_SIZE + ALPHABET_SIZE * ALPHABET_SIZE)];

        unbwt_init_single(
            &t,
            &mut single_p,
            n as SaSint,
            None,
            &i,
            &mut single_bucket2,
            &mut single_fastbits,
        );
        unbwt_init_parallel(
            &t,
            &mut threaded_p,
            n as SaSint,
            None,
            &i,
            &mut threaded_bucket2,
            &mut threaded_fastbits,
            Some(&mut buckets),
            4,
        );

        assert_eq!(threaded_p, single_p);
        assert_eq!(threaded_bucket2, single_bucket2);
        assert_eq!(threaded_fastbits, single_fastbits);
    }

    #[test]
    fn unbwt_decode_1_writes_big_endian_symbol_words() {
        let mut u = vec![0u8; 4];
        let p = vec![1u32, 0u32];
        let mut bucket2 = vec![0u32; ALPHABET_SIZE * ALPHABET_SIZE];
        bucket2[0x1234] = 0;
        bucket2[0x1235] = 2;
        let mut fastbits = vec![0u16; 1 + (1 << UNBWT_FASTBITS)];
        fastbits[0] = 0x1234;
        let mut i0 = 0usize;

        unbwt_decode_1(&mut u, &p, &bucket2, &fastbits, 0, &mut i0, 2);

        assert_eq!(u, vec![0x12, 0x35, 0x12, 0x35]);
        assert_eq!(i0, 0);
    }

    #[test]
    fn unbwt_decode_dispatches_two_block_tail_shape() {
        let mut u = vec![0u8; 8];
        let p = vec![1u32, 0u32];
        let mut bucket2 = vec![0u32; ALPHABET_SIZE * ALPHABET_SIZE];
        bucket2[0x1234] = 0;
        bucket2[0x1235] = 2;
        let mut fastbits = vec![0u16; 1 + (1 << UNBWT_FASTBITS)];
        fastbits[0] = 0x1234;
        let i = vec![0u32, 0u32];

        unbwt_decode(&mut u, &p, 4, 2, &i, &bucket2, &fastbits, 2, 2);

        assert_eq!(u, vec![0x12, 0x35, 0x12, 0x35, 0x00, 0x00, 0x00, 0x00]);
    }

    #[test]
    fn libsais_unbwt_aux_rejects_invalid_sampling_range() {
        let t = b"abc";
        let mut u = vec![0u8; t.len()];
        let mut a = vec![0i32; t.len()];

        let result = libsais_unbwt_aux(t, &mut u, &mut a, None, 2, &[0, 4]);

        assert_eq!(result, -1);

        assert_eq!(libsais_unbwt_aux(t, &mut u, &mut a, None, 0, &[1]), -1);

        let mut ctx = unbwt_create_ctx().expect("context");
        assert_eq!(
            libsais_unbwt_aux_ctx(&mut ctx, t, &mut u, &mut a, None, 0, &[1]),
            -1
        );
        assert_eq!(
            libsais_unbwt_aux_omp(t, &mut u, &mut a, None, 0, &[1], 2),
            -1
        );
    }

    #[test]
    fn libsais_bwt_and_unbwt_round_trip_small_text() {
        let t = b"banana";
        let mut bwt = vec![0u8; t.len()];
        let mut a = vec![0i32; t.len()];

        let primary = libsais_bwt(t, &mut bwt, &mut a, 0, None);
        assert!(primary > 0);

        let mut restored = vec![0u8; t.len()];
        let result = libsais_unbwt(&bwt, &mut restored, &mut a, None, primary);

        assert_eq!(result, 0);
        assert_eq!(restored, t);
    }

    #[test]
    fn libsais_bwt_aux_and_unbwt_aux_round_trip_small_text() {
        let t = b"mississippi";
        let mut bwt = vec![0u8; t.len()];
        let mut a = vec![0i32; t.len()];
        let mut samples = vec![0i32; 4];

        let result = libsais_bwt_aux(t, &mut bwt, &mut a, 0, None, 4, &mut samples);
        assert_eq!(result, 0);

        let mut restored = vec![0u8; t.len()];
        let result = libsais_unbwt_aux(&bwt, &mut restored, &mut a, None, 4, &samples);

        assert_eq!(result, 0);
        assert_eq!(restored, t);
    }

    #[test]
    fn libsais_bwt_aux_and_unbwt_aux_omp_round_trip_small_text() {
        let t = b"mississippi";
        let mut bwt = vec![0u8; t.len()];
        let mut a = vec![0i32; t.len()];
        let mut samples = vec![0i32; 4];

        let result = libsais_bwt_aux(t, &mut bwt, &mut a, 0, None, 4, &mut samples);
        assert_eq!(result, 0);

        let mut restored = vec![0u8; t.len()];
        let result = libsais_unbwt_aux_omp(&bwt, &mut restored, &mut a, None, 4, &samples, 2);

        assert_eq!(result, 0);
        assert_eq!(restored, t);
    }

    #[test]
    fn real_world_round_trip_on_upstream_readme() {
        let t = include_bytes!("../libsais/README.md");
        let mut bwt = vec![0u8; t.len()];
        let mut a = vec![0i32; t.len()];

        let primary = libsais_bwt(t, &mut bwt, &mut a, 0, None);
        assert!(primary > 0);

        let mut restored = vec![0u8; t.len()];
        let result = libsais_unbwt(&bwt, &mut restored, &mut a, None, primary);

        assert_eq!(result, 0);
        assert_eq!(restored, t);
    }

    #[test]
    fn real_world_aux_omp_round_trip_on_upstream_c_source() {
        let t = include_bytes!("../libsais/src/libsais.c");
        let mut bwt = vec![0u8; t.len()];
        let mut a = vec![0i32; t.len()];
        let r = 128i32;
        let mut samples = vec![0i32; (t.len() - 1) / usize::try_from(r).expect("fits") + 1];

        let result = libsais_bwt_aux(t, &mut bwt, &mut a, 0, None, r, &mut samples);
        assert_eq!(result, 0);

        let mut restored = vec![0u8; t.len()];
        let result = libsais_unbwt_aux_omp(&bwt, &mut restored, &mut a, None, r, &samples, 2);

        assert_eq!(result, 0);
        assert_eq!(restored, t);
    }

    #[test]
    fn libsais_bwt_aux_rejects_undersized_sampling_array() {
        let t = b"upstream source text";
        let mut bwt = vec![0u8; t.len()];
        let mut a = vec![0i32; t.len()];
        let mut samples = vec![0i32; 1];

        let result = libsais_bwt_aux(t, &mut bwt, &mut a, 0, None, 2, &mut samples);

        assert_eq!(result, -1);

        let result = libsais_bwt_aux(t, &mut bwt, &mut a, 0, None, 0, &mut samples);

        assert_eq!(result, -1);
    }

    #[test]
    fn libsais_bwt_aux_omp_rejects_invalid_sampling_rate_without_panicking() {
        let t = b"upstream source text";
        let mut bwt = vec![0u8; t.len()];
        let mut a = vec![0i32; t.len()];
        let mut samples = vec![0i32; 4];

        let result = libsais_bwt_aux_omp(t, &mut bwt, &mut a, 0, None, 0, &mut samples, 2);

        assert_eq!(result, -1);
    }

    #[test]
    fn count_helpers_match_c_predicates() {
        let sa = [1, -1, 0, -3, 4, 0, -9];
        assert_eq!(
            count_negative_marked_suffixes(&sa, 0, sa.len() as FastSint),
            3
        );
        assert_eq!(count_zero_marked_suffixes(&sa, 0, sa.len() as FastSint), 2);
        assert_eq!(count_negative_marked_suffixes(&sa, 2, 3), 1);
        assert_eq!(count_zero_marked_suffixes(&sa, 2, 3), 1);
    }

    #[test]
    fn flip_suffix_markers_omp_toggles_saint_min_bits() {
        let mut sa = vec![1, -2, 3, -4];
        flip_suffix_markers_omp(&mut sa, 4, 1);
        assert_eq!(
            sa,
            vec![1 ^ SAINT_MIN, -2 ^ SAINT_MIN, 3 ^ SAINT_MIN, -4 ^ SAINT_MIN]
        );
    }

    #[test]
    fn flip_suffix_markers_omp_uses_block_partition_for_large_inputs() {
        let n = 65_600usize;
        let mut single: Vec<SaSint> = (0..n).map(|i| (i as SaSint) ^ SAINT_MIN).collect();
        let mut threaded = single.clone();

        flip_suffix_markers_omp(&mut single, n as SaSint, 1);
        flip_suffix_markers_omp(&mut threaded, n as SaSint, 4);

        assert_eq!(threaded, single);
    }

    #[test]
    fn place_cached_suffixes_writes_indices_to_symbol_slots() {
        let mut sa = vec![0; 8];
        let cache = vec![
            ThreadCache {
                symbol: 2,
                index: 10,
            },
            ThreadCache {
                symbol: 5,
                index: 20,
            },
            ThreadCache {
                symbol: 1,
                index: 30,
            },
        ];

        // SAFETY: all symbols in the fixture are valid suffix-array indices.
        unsafe {
            place_cached_suffixes(
                crate::SyncMutPtr::new(&mut sa),
                &cache,
                0,
                cache.len() as FastSint,
            )
        };

        assert_eq!(sa[2], 10);
        assert_eq!(sa[5], 20);
        assert_eq!(sa[1], 30);
    }

    #[test]
    fn compact_and_place_cached_suffixes_discards_negative_symbols() {
        let mut sa = vec![0; 8];
        let mut cache = vec![
            ThreadCache {
                symbol: 2,
                index: 10,
            },
            ThreadCache {
                symbol: -1,
                index: 99,
            },
            ThreadCache {
                symbol: 5,
                index: 20,
            },
            ThreadCache {
                symbol: -4,
                index: 77,
            },
            ThreadCache {
                symbol: 1,
                index: 30,
            },
        ];
        // SAFETY: all nonnegative symbols in the fixture are valid SA indices.
        unsafe { compact_and_place_cached_suffixes(crate::SyncMutPtr::new(&mut sa), &mut cache) };

        assert_eq!(sa[2], 10);
        assert_eq!(sa[5], 20);
        assert_eq!(sa[1], 30);
        assert_eq!(
            cache[0],
            ThreadCache {
                symbol: 2,
                index: 10
            }
        );
        assert_eq!(
            cache[1],
            ThreadCache {
                symbol: 5,
                index: 20
            }
        );
        assert_eq!(
            cache[2],
            ThreadCache {
                symbol: 1,
                index: 30
            }
        );
    }

    #[test]
    fn gather_lms_suffixes_32s_collects_expected_suffix_starts() {
        let t = vec![2, 1, 3, 1, 0];
        let mut sa = vec![0; t.len()];
        let m = gather_lms_suffixes_32s(&t, &mut sa, t.len() as SaSint);
        assert!(m >= 0);
        assert!(sa
            .iter()
            .all(|&value| value >= 0 && value <= t.len() as SaSint));
        assert!(sa[t.len() - 1] >= 1 && sa[t.len() - 1] <= t.len() as SaSint - 1);
    }

    #[test]
    fn gather_compacted_lms_suffixes_32s_skips_negative_marked_symbols() {
        let t = vec![2, -1, 3, 1, 0];
        let mut sa = vec![0; t.len()];
        let m = gather_compacted_lms_suffixes_32s(&t, &mut sa, t.len() as SaSint);
        assert!(m >= 0);
        assert!(sa
            .iter()
            .all(|&value| value >= 0 && value <= t.len() as SaSint));
    }

    #[test]
    fn count_lms_suffixes_32s_2k_counts_two_bucket_categories() {
        let t = vec![2, 1, 3, 1, 0];
        let mut buckets = vec![0; 2 * 4];
        count_lms_suffixes_32s_2k(&t, t.len() as SaSint, 4, &mut buckets);
        assert_eq!(buckets.iter().sum::<SaSint>(), t.len() as SaSint);
    }

    #[test]
    fn count_lms_suffixes_32s_4k_counts_four_bucket_categories() {
        let t = vec![2, 1, 3, 1, 0];
        let mut buckets = vec![0; 4 * 4];
        count_lms_suffixes_32s_4k(&t, t.len() as SaSint, 4, &mut buckets);
        assert_eq!(buckets.iter().sum::<SaSint>(), t.len() as SaSint);
    }

    #[test]
    fn count_compacted_lms_suffixes_32s_2k_masks_saint_bits() {
        let t = vec![2, SAINT_MIN | 1, 3, 1, 0];
        let mut buckets = vec![0; 2 * 4];
        count_compacted_lms_suffixes_32s_2k(&t, t.len() as SaSint, 4, &mut buckets);
        assert_eq!(buckets.iter().sum::<SaSint>(), t.len() as SaSint);
    }

    #[test]
    fn count_and_gather_lms_suffixes_8u_updates_sa_and_buckets() {
        let t = vec![2_u8, 1, 3, 1, 0];
        let mut sa = vec![0; t.len()];
        let mut buckets = vec![0; 4 * ALPHABET_SIZE];
        let m = count_and_gather_lms_suffixes_8u(
            &t,
            &mut sa,
            t.len() as SaSint,
            &mut buckets,
            0,
            t.len() as FastSint,
        );
        assert_eq!(m, 1);
        assert_eq!(sa[t.len() - 1], 1);
        assert_eq!(buckets.iter().sum::<SaSint>(), t.len() as SaSint);
    }

    #[test]
    fn get_bucket_stride_prefers_aligned_sizes_when_space_allows() {
        assert_eq!(get_bucket_stride(8192, 1000, 2), 1024);
        assert_eq!(get_bucket_stride(256, 17, 2), 32);
        assert_eq!(get_bucket_stride(8, 17, 2), 17);
    }

    #[test]
    fn count_suffixes_32s_counts_symbol_histogram() {
        let t = vec![2, 1, 2, 3, 1, 0, 2];
        let mut buckets = vec![0; 4];
        count_suffixes_32s(&t, t.len() as SaSint, 4, &mut buckets);
        assert_eq!(buckets, vec![1, 2, 3, 1]);
    }

    #[test]
    fn initialize_buckets_start_and_end_8u_sets_ranges_and_freq() {
        let mut buckets = vec![0; 8 * ALPHABET_SIZE];
        buckets[buckets_index4(0, 0)] = 1;
        buckets[buckets_index4(1, 1)] = 2;
        buckets[buckets_index4(2, 3)] = 3;
        let mut freq = vec![0; ALPHABET_SIZE];
        let k = initialize_buckets_start_and_end_8u(&mut buckets, Some(&mut freq));
        assert_eq!(k, 3);
        assert_eq!(freq[0], 1);
        assert_eq!(freq[1], 2);
        assert_eq!(freq[2], 3);
        assert_eq!(buckets[6 * ALPHABET_SIZE], 0);
        assert_eq!(buckets[7 * ALPHABET_SIZE], 1);
        assert_eq!(buckets[6 * ALPHABET_SIZE + 1], 1);
        assert_eq!(buckets[7 * ALPHABET_SIZE + 1], 3);
    }

    #[test]
    fn initialize_buckets_start_and_end_32s_6k_sets_prefix_ranges() {
        let k = 3;
        let mut buckets = vec![0; 6 * k];
        buckets[buckets_index4(0, 0)] = 1;
        buckets[buckets_index4(0, 1)] = 2;
        buckets[buckets_index4(1, 2)] = 3;
        buckets[buckets_index4(2, 3)] = 4;
        initialize_buckets_start_and_end_32s_6k(k as SaSint, &mut buckets);
        assert_eq!(&buckets[4 * k..5 * k], &[0, 3, 6]);
        assert_eq!(&buckets[5 * k..6 * k], &[3, 6, 10]);
    }

    #[test]
    fn initialize_buckets_start_and_end_32s_4k_sets_prefix_ranges() {
        let k = 3;
        let mut buckets = vec![0; 4 * k];
        buckets[buckets_index2(0, 0)] = 1;
        buckets[buckets_index2(0, 1)] = 2;
        buckets[buckets_index2(1, 0)] = 3;
        buckets[buckets_index2(2, 1)] = 4;
        initialize_buckets_start_and_end_32s_4k(k as SaSint, &mut buckets);
        assert_eq!(&buckets[2 * k..3 * k], &[0, 3, 6]);
        assert_eq!(&buckets[3 * k..4 * k], &[3, 6, 10]);
    }

    #[test]
    fn initialize_buckets_end_32s_2k_rewrites_first_lanes_to_end_positions() {
        let k = 3;
        let mut buckets = vec![1, 2, 3, 4, 5, 6];
        initialize_buckets_end_32s_2k(k as SaSint, &mut buckets);
        assert_eq!(buckets[0], 3);
        assert_eq!(buckets[2], 10);
        assert_eq!(buckets[4], 21);
    }

    #[test]
    fn initialize_buckets_start_and_end_32s_2k_copies_start_positions() {
        let k = 3;
        let mut buckets = vec![3, 2, 10, 4, 21, 6];
        initialize_buckets_start_and_end_32s_2k(k as SaSint, &mut buckets);
        assert_eq!(&buckets[..k], &[3, 10, 21]);
        assert_eq!(&buckets[k..2 * k], &[0, 3, 10]);
    }

    #[test]
    fn initialize_buckets_start_32s_1k_builds_prefix_starts() {
        let mut buckets = vec![1, 2, 3];
        initialize_buckets_start_32s_1k(3, &mut buckets);
        assert_eq!(buckets, vec![0, 1, 3]);
    }

    #[test]
    fn initialize_buckets_end_32s_1k_builds_prefix_ends() {
        let mut buckets = vec![1, 2, 3];
        initialize_buckets_end_32s_1k(3, &mut buckets);
        assert_eq!(buckets, vec![1, 3, 6]);
    }

    #[test]
    fn initialize_buckets_for_lms_suffixes_radix_sort_8u_returns_total_lms_slots() {
        let t = vec![2_u8, 1, 3, 1, 0];
        let mut buckets = vec![0; 6 * ALPHABET_SIZE];
        buckets[buckets_index4(0, 1)] = 1;
        buckets[buckets_index4(1, 3)] = 2;
        let sum = initialize_buckets_for_lms_suffixes_radix_sort_8u(&t, &mut buckets, 4);
        assert!(sum >= 0);
    }

    #[test]
    fn initialize_buckets_for_lms_suffixes_radix_sort_32s_2k_rewrites_two_lane_prefixes() {
        let t = vec![2, 1, 3, 1, 0];
        let mut buckets = vec![0; 2 * 4];
        initialize_buckets_for_lms_suffixes_radix_sort_32s_2k(&t, 4, &mut buckets, 4);
        assert!(buckets.iter().any(|&v| v != 0));
    }

    #[test]
    fn initialize_buckets_for_lms_suffixes_radix_sort_32s_6k_returns_total_lms_slots() {
        let t = vec![2, 1, 3, 1, 0];
        let mut buckets = vec![0; 6 * 4];
        buckets[buckets_index4(0, 1)] = 1;
        buckets[buckets_index4(1, 3)] = 2;
        let sum = initialize_buckets_for_lms_suffixes_radix_sort_32s_6k(&t, 4, &mut buckets, 4);
        assert!(sum >= 0);
    }

    #[test]
    fn initialize_buckets_for_radix_and_partial_sorting_32s_4k_sets_start_end_views() {
        let t = vec![2, 1, 3, 1, 0];
        let k = 4usize;
        let mut buckets = vec![0; 4 * k];
        buckets[buckets_index2(0, 0)] = 1;
        buckets[buckets_index2(0, 1)] = 2;
        buckets[buckets_index2(1, 0)] = 3;
        initialize_buckets_for_radix_and_partial_sorting_32s_4k(&t, k as SaSint, &mut buckets, 4);
        assert_eq!(buckets[2 * k], 0);
        assert!(buckets[3 * k] >= buckets[2 * k]);
    }

    #[test]
    fn radix_sort_lms_suffixes_8u_places_suffixes_by_bucket() {
        let t = vec![1_u8, 0, 1, 0];
        let mut sa = vec![9, 9, 9, 9, 0, 1, 2, 3];
        let mut induction_bucket = vec![0; 2 * ALPHABET_SIZE];
        induction_bucket[buckets_index2(0, 0)] = 2;
        induction_bucket[buckets_index2(1, 0)] = 4;
        unsafe {
            radix_sort_lms_suffixes_8u(&t, &SyncMutPtr::new(&mut sa), &mut induction_bucket, 4, 4)
        };
        assert_eq!(&sa[..4], &[1, 3, 0, 2]);
    }

    #[test]
    fn radix_sort_lms_suffixes_8u_omp_wraps_sequential_version() {
        let t = vec![9_u8, 1, 0, 1, 0];
        let mut sa = vec![9, 9, 9, 9, 9, 1, 2, 3, 4];
        let mut buckets = vec![0; 6 * ALPHABET_SIZE];
        buckets[4 * ALPHABET_SIZE + buckets_index2(0, 0)] = 2;
        buckets[4 * ALPHABET_SIZE + buckets_index2(1, 0)] = 4;
        let mut thread_state = alloc_thread_state(2).unwrap();
        radix_sort_lms_suffixes_8u_omp(&t, &mut sa, 9, 5, 0, &mut buckets, 2, &mut thread_state);
        assert_eq!(&sa[..4], &[2, 4, 1, 3]);
    }

    #[test]
    fn radix_sort_lms_suffixes_8u_omp_uses_thread_state_for_large_inputs() {
        let m = 65_600usize;
        let n = 2 * m + 16;
        let start = n - m + 1;
        let t: Vec<u8> = (0..n).map(|i| (i % 4) as u8).collect();
        let suffixes: Vec<SaSint> = (0..m - 1).map(|i| i as SaSint).collect();

        let mut buckets = vec![0; 6 * ALPHABET_SIZE];
        for &suffix in &suffixes {
            buckets[4 * ALPHABET_SIZE + buckets_index2(t[suffix as usize] as usize, 0)] += 1;
        }
        let mut sum = 0;
        for symbol in 0..ALPHABET_SIZE {
            let bucket = 4 * ALPHABET_SIZE + buckets_index2(symbol, 0);
            sum += buckets[bucket];
            buckets[bucket] = sum;
        }

        let mut sa_single = vec![0; n];
        sa_single[start..start + suffixes.len()].copy_from_slice(&suffixes);
        let mut sa_threaded = sa_single.clone();
        let mut buckets_single = buckets.clone();
        let mut buckets_threaded = buckets;
        let mut thread_state = alloc_thread_state(4).unwrap();
        thread_state[3].m = m as FastSint;

        radix_sort_lms_suffixes_8u_omp(
            &t,
            &mut sa_single,
            n as SaSint,
            m as SaSint,
            0,
            &mut buckets_single,
            1,
            &mut [],
        );
        radix_sort_lms_suffixes_8u_omp(
            &t,
            &mut sa_threaded,
            n as SaSint,
            m as SaSint,
            0,
            &mut buckets_threaded,
            4,
            &mut thread_state,
        );

        assert_eq!(sa_threaded, sa_single);
    }

    #[test]
    fn radix_sort_lms_suffixes_32s_6k_places_suffixes_by_bucket() {
        let t = vec![1, 0, 1, 0];
        let mut sa = vec![9, 9, 9, 9, 0, 1, 2, 3];
        let mut induction_bucket = vec![2, 4];
        radix_sort_lms_suffixes_32s_6k(&t, &mut sa, &mut induction_bucket, 4, 4);
        assert_eq!(&sa[..4], &[1, 3, 0, 2]);
    }

    #[test]
    fn radix_sort_lms_suffixes_32s_2k_places_suffixes_by_bucket() {
        let t = vec![1, 0, 1, 0];
        let mut sa = vec![9, 9, 9, 9, 0, 1, 2, 3];
        let mut induction_bucket = vec![2, 0, 4, 0];
        radix_sort_lms_suffixes_32s_2k(&t, &mut sa, &mut induction_bucket, 4, 4);
        assert_eq!(&sa[..4], &[1, 3, 0, 2]);
    }

    #[test]
    fn radix_sort_lms_suffixes_32s_6k_omp_wraps_sequential_version() {
        let t = vec![9, 1, 0, 1, 0];
        let mut sa = vec![9, 9, 9, 9, 9, 1, 2, 3, 4];
        let mut induction_bucket = vec![2, 4];
        let mut thread_state = alloc_thread_state(2).unwrap();
        radix_sort_lms_suffixes_32s_6k_omp(
            &t,
            &mut sa,
            9,
            5,
            &mut induction_bucket,
            2,
            &mut thread_state,
        );
        assert_eq!(&sa[..4], &[2, 4, 1, 3]);
    }

    #[test]
    fn radix_sort_lms_suffixes_32s_2k_omp_wraps_sequential_version() {
        let t = vec![9, 1, 0, 1, 0];
        let mut sa = vec![9, 9, 9, 9, 9, 1, 2, 3, 4];
        let mut induction_bucket = vec![2, 0, 4, 0];
        let mut thread_state = alloc_thread_state(2).unwrap();
        radix_sort_lms_suffixes_32s_2k_omp(
            &t,
            &mut sa,
            9,
            5,
            &mut induction_bucket,
            2,
            &mut thread_state,
        );
        assert_eq!(&sa[..4], &[2, 4, 1, 3]);
    }

    #[test]
    fn radix_sort_lms_suffixes_32s_block_omp_runs_cache_pipeline() {
        let t = vec![9, 1, 0, 1, 0];
        let mut sa_6k = vec![9, 9, 9, 9, 9, 1, 2, 3, 4];
        let mut bucket_6k = vec![2, 4];
        let mut cache = vec![ThreadCache::default(); 9];
        radix_sort_lms_suffixes_32s_6k_block_omp(
            &t,
            &mut sa_6k,
            &mut bucket_6k,
            &mut cache,
            5,
            4,
            2,
        );
        assert_eq!(&sa_6k[..4], &[2, 4, 1, 3]);

        let mut sa_2k = vec![9, 9, 9, 9, 9, 1, 2, 3, 4];
        let mut bucket_2k = vec![2, 0, 4, 0];
        cache.fill(ThreadCache::default());
        radix_sort_lms_suffixes_32s_2k_block_omp(
            &t,
            &mut sa_2k,
            &mut bucket_2k,
            &mut cache,
            5,
            4,
            2,
        );
        assert_eq!(&sa_2k[..4], &[2, 4, 1, 3]);
    }

    #[test]
    fn radix_sort_lms_suffixes_32s_omp_uses_block_pipeline_for_large_inputs() {
        let m = 65_600usize;
        let n = 2 * m + 16;
        let start = n - m + 1;
        let t: Vec<SaSint> = (0..n).map(|i| (i % 4) as SaSint).collect();
        let suffixes: Vec<SaSint> = (0..m - 1).map(|i| i as SaSint).collect();

        let mut bucket_ends = vec![0; 4];
        for &suffix in &suffixes {
            bucket_ends[t[suffix as usize] as usize] += 1;
        }
        let mut sum = 0;
        for bucket in &mut bucket_ends {
            sum += *bucket;
            *bucket = sum;
        }

        let mut sa_single = vec![0; n];
        sa_single[start..start + suffixes.len()].copy_from_slice(&suffixes);
        let mut sa_threaded = sa_single.clone();
        let mut bucket_single = bucket_ends.clone();
        let mut bucket_threaded = bucket_ends.clone();
        let mut thread_state = alloc_thread_state(4).unwrap();

        radix_sort_lms_suffixes_32s_6k_omp(
            &t,
            &mut sa_single,
            n as SaSint,
            m as SaSint,
            &mut bucket_single,
            1,
            &mut [],
        );
        radix_sort_lms_suffixes_32s_6k_omp(
            &t,
            &mut sa_threaded,
            n as SaSint,
            m as SaSint,
            &mut bucket_threaded,
            4,
            &mut thread_state,
        );
        assert_eq!(sa_threaded, sa_single);
        assert_eq!(bucket_threaded, bucket_single);

        let mut bucket_2k = vec![0; 8];
        for (symbol, &end) in bucket_ends.iter().enumerate() {
            bucket_2k[buckets_index2(symbol, 0)] = end;
        }
        let mut sa_single = vec![0; n];
        sa_single[start..start + suffixes.len()].copy_from_slice(&suffixes);
        let mut sa_threaded = sa_single.clone();
        let mut bucket_single = bucket_2k.clone();
        let mut bucket_threaded = bucket_2k;

        radix_sort_lms_suffixes_32s_2k_omp(
            &t,
            &mut sa_single,
            n as SaSint,
            m as SaSint,
            &mut bucket_single,
            1,
            &mut [],
        );
        radix_sort_lms_suffixes_32s_2k_omp(
            &t,
            &mut sa_threaded,
            n as SaSint,
            m as SaSint,
            &mut bucket_threaded,
            4,
            &mut thread_state,
        );
        assert_eq!(sa_threaded, sa_single);
        assert_eq!(bucket_threaded, bucket_single);
    }

    #[test]
    fn radix_sort_lms_suffixes_32s_1k_collects_lms_suffixes() {
        let t = vec![2, 1, 3, 1, 0];
        let mut sa = vec![0; t.len()];
        let mut buckets = vec![0, 2, 4, 5];
        let m = radix_sort_lms_suffixes_32s_1k(&t, &mut sa, t.len() as SaSint, &mut buckets);
        assert!(m >= 0);
    }

    #[test]
    fn radix_sort_set_markers_32s_6k_marks_target_suffixes() {
        let mut sa = vec![0; 6];
        let induction_bucket = vec![1, 3, 5];
        radix_sort_set_markers_32s_6k(&mut sa, &induction_bucket, 0, 3);
        assert_eq!(sa[1], SAINT_MIN);
        assert_eq!(sa[3], SAINT_MIN);
        assert_eq!(sa[5], SAINT_MIN);
    }

    #[test]
    fn radix_sort_set_markers_32s_4k_marks_target_suffixes() {
        let mut sa = vec![0; 6];
        let induction_bucket = vec![1, 0, 3, 0, 5, 0];
        radix_sort_set_markers_32s_4k(&mut sa, &induction_bucket, 0, 3);
        assert_eq!(sa[1], SUFFIX_GROUP_MARKER);
        assert_eq!(sa[3], SUFFIX_GROUP_MARKER);
        assert_eq!(sa[5], SUFFIX_GROUP_MARKER);
    }

    #[test]
    fn radix_sort_set_markers_32s_6k_omp_wraps_sequential_version() {
        let mut sa = vec![0; 6];
        let induction_bucket = vec![1, 3, 5];
        radix_sort_set_markers_32s_6k_omp(&mut sa, 4, &induction_bucket, 2);
        assert_eq!(sa[1], SAINT_MIN);
        assert_eq!(sa[3], SAINT_MIN);
        assert_eq!(sa[5], SAINT_MIN);
    }

    #[test]
    fn radix_sort_set_markers_32s_4k_omp_wraps_sequential_version() {
        let mut sa = vec![0; 6];
        let induction_bucket = vec![1, 0, 3, 0, 5, 0];
        radix_sort_set_markers_32s_4k_omp(&mut sa, 4, &induction_bucket, 2);
        assert_eq!(sa[1], SUFFIX_GROUP_MARKER);
        assert_eq!(sa[3], SUFFIX_GROUP_MARKER);
        assert_eq!(sa[5], SUFFIX_GROUP_MARKER);
    }

    #[test]
    fn radix_sort_set_markers_32s_omp_partitions_large_inputs() {
        let k = 65_600usize;
        let induction_bucket_6k: Vec<SaSint> = (0..k).map(|i| i as SaSint).collect();
        let mut sa_single = vec![0; k];
        let mut sa_threaded = vec![0; k];
        radix_sort_set_markers_32s_6k_omp(&mut sa_single, k as SaSint, &induction_bucket_6k, 1);
        radix_sort_set_markers_32s_6k_omp(&mut sa_threaded, k as SaSint, &induction_bucket_6k, 4);
        assert_eq!(sa_threaded, sa_single);

        let mut induction_bucket_4k = vec![0; 2 * k];
        for i in 0..k {
            induction_bucket_4k[buckets_index2(i, 0)] = i as SaSint;
        }
        let mut sa_single = vec![0; k];
        let mut sa_threaded = vec![0; k];
        radix_sort_set_markers_32s_4k_omp(&mut sa_single, k as SaSint, &induction_bucket_4k, 1);
        radix_sort_set_markers_32s_4k_omp(&mut sa_threaded, k as SaSint, &induction_bucket_4k, 4);
        assert_eq!(sa_threaded, sa_single);
    }

    #[test]
    fn initialize_buckets_for_partial_sorting_8u_sets_start_and_distinct_views() {
        let t = vec![2_u8, 1, 3, 1, 0];
        let mut buckets = vec![0; 6 * ALPHABET_SIZE];
        buckets[buckets_index4(0, 0)] = 1;
        buckets[buckets_index4(0, 2)] = 2;
        initialize_buckets_for_partial_sorting_8u(&t, &mut buckets, 4, 3);
        assert!(buckets[0] >= 4);
        assert!(buckets[1] >= 0);
        assert!(buckets[4 * ALPHABET_SIZE] >= 4);
    }

    #[test]
    fn initialize_buckets_for_partial_sorting_32s_6k_rewrites_bucket_views() {
        let t = vec![2, 1, 3, 1, 0];
        let k = 4usize;
        let mut buckets = vec![0; 6 * k];
        buckets[buckets_index4(0, 0)] = 1;
        buckets[buckets_index4(0, 1)] = 2;
        buckets[buckets_index4(1, 2)] = 3;
        initialize_buckets_for_partial_sorting_32s_6k(&t, k as SaSint, &mut buckets, 4, 3);
        assert!(buckets[0] >= 4);
        assert!(buckets[4 * k] >= 4);
    }

    #[test]
    fn partial_sorting_scan_left_to_right_8u_emits_induced_suffixes() {
        let t = vec![2_u8, 1, 3, 1, 0];
        let mut sa = vec![2 | SAINT_MIN, 4, 0, 0, 0, 0];
        let mut buckets = vec![0; 6 * ALPHABET_SIZE];
        buckets[4 * ALPHABET_SIZE + buckets_index2(1, 0)] = 2;
        let d = partial_sorting_scan_left_to_right_8u(&t, &mut sa, &mut buckets, 0, 0, 2);
        assert!(d >= 0);
        assert!(sa.iter().any(|&v| v != 0));
    }

    #[test]
    fn partial_sorting_scan_left_to_right_8u_omp_wraps_sequential_version() {
        let t = vec![2_u8, 1, 3, 1, 0];
        let mut sa = vec![0; 8];
        let mut buckets = vec![0; 6 * ALPHABET_SIZE];
        buckets[4 * ALPHABET_SIZE + buckets_index2(0, 0)] = 1;
        let mut thread_state = alloc_thread_state(2).unwrap();
        let d = partial_sorting_scan_left_to_right_8u_omp(
            &t,
            &mut sa,
            5,
            4,
            &mut buckets,
            0,
            0,
            2,
            &mut thread_state,
        );
        assert!(d >= 1);
    }

    #[test]
    fn partial_sorting_scan_left_to_right_32s_6k_emits_induced_suffixes() {
        let t = vec![2, 1, 3, 1, 0];
        let mut sa = vec![2 | SAINT_MIN, 4, 0, 0, 0, 0];
        let mut buckets = vec![0; 4 * 4];
        buckets[buckets_index4(1, 0)] = 2;
        let d = partial_sorting_scan_left_to_right_32s_6k(&t, &mut sa, &mut buckets, 0, 0, 2);
        assert!(d >= 0);
        assert!(sa.iter().any(|&v| v != 0));
    }

    #[test]
    fn partial_sorting_scan_left_to_right_32s_4k_emits_induced_suffixes() {
        let t = vec![2, 1, 3, 1, 0];
        let k = 4usize;
        let mut sa = vec![2 | SUFFIX_GROUP_MARKER, 4, 0, 0, 0, 0];
        let mut buckets = vec![0; 4 * k];
        buckets[2 * k + 1] = 2;
        let d = partial_sorting_scan_left_to_right_32s_4k(
            &t,
            &mut sa,
            k as SaSint,
            &mut buckets,
            0,
            0,
            2,
        );
        assert!(d >= 0);
        assert!(sa.iter().any(|&v| v != 0));
    }

    #[test]
    fn partial_sorting_scan_left_to_right_32s_1k_emits_induced_suffixes() {
        let t = vec![2, 1, 3, 1, 0];
        let mut sa = vec![2, 4, 0, 0, 0, 0];
        let mut buckets = vec![0; 4];
        buckets[1] = 2;
        partial_sorting_scan_left_to_right_32s_1k(&t, &mut sa, &mut buckets, 0, 2);
        assert!(sa.iter().any(|&v| v != 0));
    }

    #[test]
    fn partial_sorting_scan_left_to_right_32s_6k_omp_wraps_sequential_version() {
        let t = vec![2, 1, 3, 1, 0];
        let mut sa = vec![0; 8];
        let mut buckets = vec![0; 4 * 4];
        let mut thread_state = alloc_thread_state(2).unwrap();
        let d = partial_sorting_scan_left_to_right_32s_6k_omp(
            &t,
            &mut sa,
            5,
            &mut buckets,
            0,
            0,
            2,
            &mut thread_state,
        );
        assert!(d >= 1);
    }

    #[test]
    fn partial_sorting_scan_left_to_right_32s_4k_omp_wraps_sequential_version() {
        let t = vec![2, 1, 3, 1, 0];
        let k = 4usize;
        let mut sa = vec![0; 8];
        let mut buckets = vec![0; 4 * k];
        let mut thread_state = alloc_thread_state(2).unwrap();
        let d = partial_sorting_scan_left_to_right_32s_4k_omp(
            &t,
            &mut sa,
            5,
            k as SaSint,
            &mut buckets,
            0,
            2,
            &mut thread_state,
        );
        assert!(d >= 1);
    }

    #[test]
    fn partial_sorting_scan_left_to_right_32s_1k_omp_wraps_sequential_version() {
        let t = vec![2, 1, 3, 1, 0];
        let mut sa = vec![0; 8];
        let mut buckets = vec![0; 4];
        let mut thread_state = alloc_thread_state(2).unwrap();
        partial_sorting_scan_left_to_right_32s_1k_omp(
            &t,
            &mut sa,
            5,
            &mut buckets,
            2,
            &mut thread_state,
        );
        assert!(sa.iter().any(|&v| v != 0));
    }

    #[test]
    fn partial_sorting_scan_left_to_right_32s_6k_block_gather_records_bucket_symbols() {
        let t = vec![3, 1, 2, 0];
        let mut sa = vec![2 | SAINT_MIN, 0, 0, 0];
        let mut cache = vec![ThreadCache::default(); 1];

        partial_sorting_scan_left_to_right_32s_6k_block_gather(&t, &mut sa, &mut cache, 0, 1);

        assert_eq!(cache[0].index, 2 | SAINT_MIN);
        assert_eq!(cache[0].symbol, buckets_index4(1, 1) as SaSint);
    }

    #[test]
    fn partial_sorting_scan_left_to_right_32s_1k_block_gather_zeroes_positive_entries() {
        let t = vec![3, 1, 2, 0];
        let mut sa = vec![2, 0, 0, 0];
        let mut cache = vec![ThreadCache::default(); 1];

        partial_sorting_scan_left_to_right_32s_1k_block_gather(&t, &mut sa, &mut cache, 0, 1);

        assert_eq!(cache[0].symbol, 1);
        assert_eq!(cache[0].index, 1);
        assert_eq!(sa[0], 0);
    }

    #[test]
    fn partial_sorting_scan_left_to_right_32s_1k_block_omp_uses_relative_cache() {
        let block_start = 20_000usize;
        let block_size = 16_384usize;
        let n = block_start + block_size + 8;
        let t = vec![1; n];
        let suffixes: Vec<SaSint> = (2..2 + block_size).map(|i| i as SaSint).collect();

        let mut sa_single = vec![0; n];
        sa_single[block_start..block_start + block_size].copy_from_slice(&suffixes);
        let mut sa_threaded = sa_single.clone();
        let mut bucket_single = vec![0, 0];
        let mut bucket_threaded = bucket_single.clone();
        let mut cache = vec![ThreadCache::default(); 4 * LIBSAIS_PER_THREAD_CACHE_SIZE];

        partial_sorting_scan_left_to_right_32s_1k(
            &t,
            &mut sa_single,
            &mut bucket_single,
            block_start as FastSint,
            block_size as FastSint,
        );
        partial_sorting_scan_left_to_right_32s_1k_block_omp(
            &t,
            &mut sa_threaded,
            &mut bucket_threaded,
            &mut cache,
            block_start as FastSint,
            block_size as FastSint,
            4,
        );

        assert_eq!(sa_threaded, sa_single);
        assert_eq!(bucket_threaded, bucket_single);
    }

    #[test]
    fn partial_sorting_scan_left_to_right_8u_block_prepare_records_cache_and_counts() {
        let t = vec![2_u8, 1, 3, 1, 0];
        let sa = vec![2 | SAINT_MIN, 4, 0, 0, 0, 0];
        let k = 4;
        let mut buckets = vec![0; 4 * k];
        let mut cache = vec![ThreadCache::default(); 8];
        let mut state = ThreadState::new();
        let (position, count) = partial_sorting_scan_left_to_right_8u_block_prepare(
            &t,
            &sa,
            k as SaSint,
            &mut buckets,
            &mut cache,
            0,
            2,
        );
        state.position = position;
        state.count = count;
        assert!(state.count >= 1);
        assert!(cache
            .iter()
            .take(state.count as usize)
            .any(|entry| entry.symbol >= 0));
    }

    #[test]
    fn partial_sorting_scan_left_to_right_8u_block_place_writes_induced_values() {
        let mut sa = vec![0; 8];
        let mut buckets = vec![0; 8];
        buckets[0] = 0;
        buckets[1] = 1;
        let cache = vec![
            ThreadCache {
                index: 3 | SAINT_MIN,
                symbol: 0,
            },
            ThreadCache {
                index: 5,
                symbol: 1,
            },
        ];
        // SAFETY: this test owns the SA and sample destinations.
        unsafe {
            partial_sorting_scan_left_to_right_8u_block_place(
                &SyncMutPtr::new(&mut sa),
                &mut buckets,
                2,
                &cache,
                2,
                0,
            )
        };
        assert!(sa[0] != 0 || sa[1] != 0);
    }

    #[test]
    fn partial_sorting_scan_left_to_right_8u_block_omp_wraps_sequential_version() {
        let t = vec![2_u8, 1, 3, 1, 0];
        let mut sa = vec![2 | SAINT_MIN, 4, 0, 0, 0, 0];
        let mut buckets = vec![0; 6 * ALPHABET_SIZE];
        let mut thread_state = alloc_thread_state(2).unwrap();
        let d = partial_sorting_scan_left_to_right_8u_block_omp(
            &t,
            &mut sa,
            4,
            &mut buckets,
            0,
            0,
            2,
            2,
            &mut thread_state,
        );
        assert!(d >= 0);
    }

    #[test]
    fn partial_sorting_shift_markers_8u_omp_toggles_segment_markers() {
        let mut sa = vec![1 | SAINT_MIN, 2 | SAINT_MIN, 3, 4 | SAINT_MIN, 5];
        let mut buckets = vec![0; 6 * ALPHABET_SIZE];
        buckets[4 * ALPHABET_SIZE + buckets_index2(1, 0)] = 5;
        buckets[buckets_index2(0, 0)] = 0;
        let len = sa.len() as SaSint;
        partial_sorting_shift_markers_8u_omp(&mut sa, len, &buckets, 1);
        assert!(sa.iter().any(|&v| (v & SAINT_MIN) == 0));
    }

    #[test]
    fn partial_sorting_shift_markers_32s_6k_omp_toggles_segment_markers() {
        let mut sa = vec![1 | SAINT_MIN, 2 | SAINT_MIN, 3, 4 | SAINT_MIN, 5];
        let k = 3usize;
        let mut buckets = vec![0; 6 * k];
        buckets[buckets_index4(1, 0)] = 5;
        buckets[4 * k + buckets_index2(0, 0)] = 0;
        partial_sorting_shift_markers_32s_6k_omp(&mut sa, k as SaSint, &buckets, 1);
        assert!(sa.iter().any(|&v| (v & SAINT_MIN) == 0));
    }

    #[test]
    fn partial_sorting_shift_markers_32s_4k_toggles_group_markers() {
        let mut sa = vec![
            1 | SUFFIX_GROUP_MARKER,
            2 | SUFFIX_GROUP_MARKER,
            3,
            4 | SUFFIX_GROUP_MARKER,
        ];
        let len = sa.len() as SaSint;
        partial_sorting_shift_markers_32s_4k(&mut sa, len);
        assert!(sa.iter().any(|&v| (v & SUFFIX_GROUP_MARKER) == 0));
    }

    #[test]
    fn partial_sorting_shift_buckets_32s_6k_moves_temp_bucket_view_into_main_slots() {
        let k = 3usize;
        let mut buckets = vec![0; 6 * k];
        buckets[4 * k + 0] = 10;
        buckets[4 * k + 1] = 11;
        buckets[4 * k + 2] = 12;
        buckets[4 * k + 3] = 13;
        partial_sorting_shift_buckets_32s_6k(k as SaSint, &mut buckets);
        assert_eq!(buckets[0], 10);
        assert_eq!(buckets[1], 11);
        assert_eq!(buckets[4], 12);
        assert_eq!(buckets[5], 13);
    }

    #[test]
    fn partial_sorting_scan_right_to_left_8u_emits_induced_suffixes() {
        let t = vec![0_u8, 1, 2, 1, 0];
        let mut sa = vec![0, 0, 4 | SAINT_MIN];
        let mut buckets = vec![0; 4 * ALPHABET_SIZE];
        buckets[buckets_index2(1, 1)] = 2;

        let d = partial_sorting_scan_right_to_left_8u(&t, &mut sa, &mut buckets, 0, 2, 1);

        assert_eq!(d, 1);
        assert_eq!(sa[1], 3 | SAINT_MIN);
        assert_eq!(buckets[buckets_index2(1, 1)], 1);
        assert_eq!(buckets[2 * ALPHABET_SIZE + buckets_index2(1, 1)], 1);
    }

    #[test]
    fn partial_gsa_scan_right_to_left_8u_skips_separator_bucket() {
        let t = vec![1_u8, 0, 0];
        let mut sa = vec![0, 2 | SAINT_MIN];
        let mut buckets = vec![0; 4 * ALPHABET_SIZE];
        buckets[buckets_index2(0, 1)] = 2;

        let d = partial_gsa_scan_right_to_left_8u(&t, &mut sa, &mut buckets, 0, 1, 1);

        assert_eq!(d, 1);
        assert_eq!(sa, vec![0, 2 | SAINT_MIN]);
        assert_eq!(buckets[buckets_index2(0, 1)], 2);
    }

    #[test]
    fn partial_sorting_scan_right_to_left_32s_6k_emits_induced_suffixes() {
        let t = vec![0, 1, 2, 1, 0];
        let mut sa = vec![0, 0, 4 | SAINT_MIN];
        let mut buckets = vec![0; 4 * 3];
        buckets[buckets_index4(1, 1)] = 2;

        let d = partial_sorting_scan_right_to_left_32s_6k(&t, &mut sa, &mut buckets, 0, 2, 1);

        assert_eq!(d, 1);
        assert_eq!(sa[1], 3 | SAINT_MIN);
        assert_eq!(buckets[buckets_index4(1, 1)], 1);
        assert_eq!(buckets[buckets_index4(1, 1) + 2], 1);
    }

    #[test]
    fn partial_sorting_scan_right_to_left_32s_1k_omp_wraps_sequential_version() {
        let t = vec![0, 1, 2, 1, 0];
        let mut sa = vec![0, 0, 4];
        let mut buckets = vec![0; 3];
        buckets[1] = 2;
        let mut thread_state = alloc_thread_state(2).unwrap();

        partial_sorting_scan_right_to_left_32s_1k_omp(
            &t,
            &mut sa,
            3,
            &mut buckets,
            2,
            &mut thread_state,
        );

        assert_eq!(sa[1], 3 | SAINT_MIN);
        assert_eq!(buckets[1], 1);
    }

    #[test]
    fn partial_sorting_scan_right_to_left_32s_6k_block_gather_records_symbols() {
        let t = vec![0, 1, 2, 1, 0];
        let sa = vec![0, 4 | SAINT_MIN, 0];
        let mut cache = vec![ThreadCache::default(); sa.len()];

        partial_sorting_scan_right_to_left_32s_6k_block_gather(&t, &sa, &mut cache, 1, 1);

        assert_eq!(cache[0].index, 4 | SAINT_MIN);
        assert_eq!(cache[0].symbol, buckets_index4(1, 1) as SaSint);
    }

    #[test]
    fn partial_sorting_scan_right_to_left_32s_4k_block_gather_zeroes_positive_entries() {
        let t = vec![0, 1, 2, 1, 0];
        let mut sa = vec![0, 4 | SUFFIX_GROUP_MARKER, 0];
        let mut cache = vec![ThreadCache::default(); sa.len()];

        partial_sorting_scan_right_to_left_32s_4k_block_gather(&t, &mut sa, &mut cache, 1, 1);

        assert_eq!(sa[1], 0);
        assert_eq!(cache[0].index, 4 | SUFFIX_GROUP_MARKER);
        assert_eq!(cache[0].symbol, buckets_index2(1, 1) as SaSint);
    }

    #[test]
    fn partial_sorting_scan_right_to_left_32s_1k_block_gather_stores_preinduced_entries() {
        let t = vec![0, 1, 2, 1, 0];
        let mut sa = vec![0, 4, 0];
        let mut cache = vec![ThreadCache::default(); sa.len()];

        partial_sorting_scan_right_to_left_32s_1k_block_gather(&t, &mut sa, &mut cache, 1, 1);

        assert_eq!(sa[1], 0);
        assert_eq!(cache[0].index, 3 | SAINT_MIN);
        assert_eq!(cache[0].symbol, 1);
    }

    #[test]
    fn partial_sorting_scan_right_to_left_32s_6k_block_sort_updates_bucket_and_marker_state() {
        let t = vec![0, 1, 2, 1, 0];
        let mut cache = vec![ThreadCache::default(); 3];
        cache[0].index = 4 | SAINT_MIN;
        cache[0].symbol = buckets_index4(1, 1) as SaSint;
        let mut buckets = vec![0; 4 * 3];
        buckets[buckets_index4(1, 1)] = 2;

        let d =
            partial_sorting_scan_32s_6k_block_sort::<true>(&t, &mut buckets, 0, &mut cache, 1, 1);

        assert_eq!(d, 1);
        assert_eq!(cache[0].index, 3 | SAINT_MIN);
        assert_eq!(buckets[buckets_index4(1, 1)], 1);
        assert_eq!(buckets[buckets_index4(1, 1) + 2], 1);
    }

    #[test]
    fn partial_sorting_scan_right_to_left_32s_1k_block_omp_places_cached_suffixes() {
        let t = vec![0, 1, 2, 1, 0];
        let mut sa = vec![0, 4, 0];
        let mut buckets = vec![0; 3];
        buckets[1] = 2;
        let mut cache = vec![ThreadCache::default(); sa.len()];

        partial_sorting_scan_right_to_left_32s_1k_block_omp(
            &t,
            &mut sa,
            &mut buckets,
            &mut cache,
            1,
            1,
            2,
        );

        assert_eq!(sa[1], 3 | SAINT_MIN);
        assert_eq!(buckets[1], 1);
    }

    #[test]
    fn partial_sorting_scan_right_to_left_32s_1k_block_omp_uses_relative_cache() {
        let block_start = 20_000usize;
        let block_size = 16_384usize;
        let n = block_start + block_size + 8;
        let t = vec![1; n];
        let suffixes: Vec<SaSint> = (2..2 + block_size).map(|i| i as SaSint).collect();

        let mut sa_single = vec![0; n];
        sa_single[block_start..block_start + block_size].copy_from_slice(&suffixes);
        let mut sa_threaded = sa_single.clone();
        let mut bucket_single = vec![0, block_size as SaSint];
        let mut bucket_threaded = bucket_single.clone();
        let mut cache = vec![ThreadCache::default(); 4 * LIBSAIS_PER_THREAD_CACHE_SIZE];

        partial_sorting_scan_right_to_left_32s_1k(
            &t,
            &mut sa_single,
            &mut bucket_single,
            block_start as FastSint,
            block_size as FastSint,
        );
        partial_sorting_scan_right_to_left_32s_1k_block_omp(
            &t,
            &mut sa_threaded,
            &mut bucket_threaded,
            &mut cache,
            block_start as FastSint,
            block_size as FastSint,
            4,
        );

        assert_eq!(sa_threaded, sa_single);
        assert_eq!(bucket_threaded, bucket_single);
    }

    #[test]
    fn partial_sorting_gather_lms_suffixes_32s_4k_compacts_negative_marked_entries() {
        let mut sa = vec![1 | SUFFIX_GROUP_MARKER, -3, 5 | SUFFIX_GROUP_MARKER, -7];
        let n = sa.len() as FastSint;

        let l = partial_sorting_gather_lms_suffixes_32s_4k(&mut sa, 0, n);

        assert_eq!(l, 2);
        assert_eq!(sa[0], -1073741827);
        assert_eq!(sa[1], -1073741831);
    }

    #[test]
    fn partial_sorting_gather_lms_suffixes_32s_1k_compacts_negative_marked_entries() {
        let mut sa = vec![1, -3, 5, -7];
        let n = sa.len() as FastSint;

        let l = partial_sorting_gather_lms_suffixes_32s_1k(&mut sa, 0, n);

        assert_eq!(l, 2);
        assert_eq!(sa[0], SAINT_MAX - 2);
        assert_eq!(sa[1], SAINT_MAX - 6);
    }

    #[test]
    fn partial_sorting_gather_lms_suffixes_32s_4k_omp_wraps_sequential_version() {
        let mut sa = vec![1 | SUFFIX_GROUP_MARKER, -3, 5 | SUFFIX_GROUP_MARKER, -7];
        let mut thread_state = alloc_thread_state(2).unwrap();

        partial_sorting_gather_lms_suffixes_32s_4k_omp(&mut sa, 4, 2, &mut thread_state);

        assert_eq!(sa[0], -1073741827);
        assert_eq!(sa[1], -1073741831);
    }

    #[test]
    fn partial_sorting_gather_lms_suffixes_32s_1k_omp_wraps_sequential_version() {
        let mut sa = vec![1, -3, 5, -7];
        let mut thread_state = alloc_thread_state(2).unwrap();

        partial_sorting_gather_lms_suffixes_32s_1k_omp(&mut sa, 4, 2, &mut thread_state);

        assert_eq!(sa[0], SAINT_MAX - 2);
        assert_eq!(sa[1], SAINT_MAX - 6);
    }

    #[test]
    fn partial_sorting_gather_lms_suffixes_32s_omp_uses_block_partition() {
        let n = 65_600usize;
        let input_4k: Vec<SaSint> = (0..n)
            .map(|i| {
                let value = (i as SaSint) | SUFFIX_GROUP_MARKER;
                if i % 5 == 0 {
                    value | SAINT_MIN
                } else {
                    value
                }
            })
            .collect();
        let count_4k = input_4k.iter().filter(|&&value| value < 0).count();

        let mut single = input_4k.clone();
        let mut threaded = input_4k;
        let mut thread_state = alloc_thread_state(4).unwrap();
        partial_sorting_gather_lms_suffixes_32s_4k_omp(&mut single, n as SaSint, 1, &mut []);
        partial_sorting_gather_lms_suffixes_32s_4k_omp(
            &mut threaded,
            n as SaSint,
            4,
            &mut thread_state,
        );
        assert_eq!(&threaded[..count_4k], &single[..count_4k]);

        let input_1k: Vec<SaSint> = (0..n)
            .map(|i| {
                let value = i as SaSint;
                if i % 7 == 0 {
                    value | SAINT_MIN
                } else {
                    value
                }
            })
            .collect();
        let count_1k = input_1k.iter().filter(|&&value| value < 0).count();

        let mut single = input_1k.clone();
        let mut threaded = input_1k;
        partial_sorting_gather_lms_suffixes_32s_1k_omp(&mut single, n as SaSint, 1, &mut []);
        partial_sorting_gather_lms_suffixes_32s_1k_omp(
            &mut threaded,
            n as SaSint,
            4,
            &mut thread_state,
        );
        assert_eq!(&threaded[..count_1k], &single[..count_1k]);
    }

    #[test]
    fn renumber_lms_suffixes_8u_writes_names_into_second_half() {
        let mut sa = vec![1 | SAINT_MIN, 3, 0, 0];

        let name = unsafe { renumber_lms_suffixes_8u(&SyncMutPtr::new(&mut sa), 2, 0, 0, 2) };

        assert_eq!(name, 1);
        assert_eq!(sa[2], SAINT_MIN);
        assert_eq!(sa[3], SAINT_MIN | 1);
    }

    #[test]
    fn renumber_lms_suffixes_8u_matches_upstream_c_helper() {
        let mut sa_rust = vec![1 | SAINT_MIN, 3, 0, 0];
        let mut sa_c = sa_rust.clone();

        let rust_name =
            unsafe { renumber_lms_suffixes_8u(&SyncMutPtr::new(&mut sa_rust), 2, 0, 0, 2) };
        let c_name = unsafe { probe_renumber_lms_suffixes_8u(sa_c.as_mut_ptr(), 2, 0, 0, 2) };

        assert_eq!(rust_name, c_name);
        assert_eq!(sa_rust, sa_c);
    }

    #[test]
    fn gather_marked_lms_suffixes_moves_negative_marked_entries_to_tail() {
        let mut sa = vec![0, 0, 1 | SAINT_MIN, 3];

        let l = unsafe { gather_marked_lms_suffixes(&SyncMutPtr::new(&mut sa), 2, 4, 0, 2) };

        assert_eq!(l, 3);
        assert_eq!(sa[3], 1);
    }

    #[test]
    fn gather_marked_lms_suffixes_matches_upstream_c_helper() {
        let mut sa_rust = vec![0, 0, 1 | SAINT_MIN, 3];
        let mut sa_c = sa_rust.clone();

        let rust_l =
            unsafe { gather_marked_lms_suffixes(&SyncMutPtr::new(&mut sa_rust), 2, 4, 0, 2) };
        let c_l = unsafe { probe_gather_marked_lms_suffixes(sa_c.as_mut_ptr(), 2, 4, 0, 2) };

        assert_eq!(rust_l, c_l);
        assert_eq!(sa_rust, sa_c);
    }

    #[test]
    fn renumber_lms_suffixes_8u_omp_wraps_sequential_version() {
        let mut sa = vec![1 | SAINT_MIN, 3, 0, 0];
        let mut thread_state = alloc_thread_state(2).unwrap();

        let name = renumber_lms_suffixes_8u_omp(&mut sa, 2, 2, &mut thread_state);

        assert_eq!(name, 1);
        assert_eq!(sa[2], SAINT_MIN);
    }

    #[test]
    fn renumber_lms_suffixes_8u_omp_uses_block_partition_for_large_inputs() {
        let m = 65_600usize;
        let mut input = vec![0; 2 * m];
        for (i, slot) in input[..m].iter_mut().enumerate() {
            let suffix = (2 * i + 1) as SaSint;
            *slot = if i % 5 == 0 {
                suffix | SAINT_MIN
            } else {
                suffix
            };
        }

        let mut single = input.clone();
        let mut threaded = input;
        let mut thread_state = alloc_thread_state(4).unwrap();
        let single_name = unsafe {
            renumber_lms_suffixes_8u(
                &SyncMutPtr::new(&mut single),
                m as SaSint,
                0,
                0,
                m as FastSint,
            )
        };
        let threaded_name =
            renumber_lms_suffixes_8u_omp(&mut threaded, m as SaSint, 4, &mut thread_state);

        assert_eq!(threaded_name, single_name);
        assert_eq!(threaded, single);
    }

    #[test]
    fn gather_marked_lms_suffixes_omp_uses_block_partition_for_large_inputs() {
        let n = 131_200usize;
        let half_n = n >> 1;
        let mut input = vec![-77; n];
        for (i, slot) in input[..half_n].iter_mut().enumerate() {
            let suffix = (3 * i + 1) as SaSint;
            *slot = if i % 7 == 0 {
                suffix | SAINT_MIN
            } else {
                suffix
            };
        }
        let marked_count = input[..half_n].iter().filter(|&&value| value < 0).count();

        let mut single = input.clone();
        let mut threaded = input;
        let mut thread_state = alloc_thread_state(4).unwrap();
        let _ = unsafe {
            gather_marked_lms_suffixes(
                &SyncMutPtr::new(&mut single),
                0,
                n as FastSint,
                0,
                half_n as FastSint,
            )
        };
        gather_marked_lms_suffixes_omp(&mut threaded, n as SaSint, 0, 0, 4, &mut thread_state);

        assert_eq!(&threaded[n - marked_count..], &single[n - marked_count..]);
    }

    #[test]
    fn cache_mask_handles_partial_groups_and_all_sign_bits() {
        let mut group = [ThreadCache::default(); 64];
        for (i, entry) in group.iter_mut().enumerate() {
            entry.symbol = if i % 3 == 0 { SAINT_MIN } else { i as SaSint };
            entry.index = !entry.symbol;
        }
        let mut expected = 0;
        for len in 1..=64 {
            if group[len - 1].symbol >= 0 {
                expected |= 1u64 << (len - 1);
            }
            assert_eq!(active_cache_mask(&group[..len]), expected);
        }
    }

    #[test]
    fn parallel_sparse_ties_keep_boundary_groups_together() {
        let count = 262_144;
        let mut sa = vec![0; 4 * count];
        for i in 0..count {
            sa[i] = (2 * i) as SaSint;
            sa[count + i] = (i as SaSint + 1) | SAINT_MIN;
        }
        // Each run extends past a split point. Its suffixes have a long
        // common prefix and require the deferred pass in both halves.
        for start in [count / 4 - 9, count / 2 - 9, 3 * count / 4 - 9] {
            sa[count + start..count + start + 24].fill(start as SaSint + 1);
            sa[start..start + 24].reverse();
        }
        let mut serial = sa.clone();
        let m = count as SaSint;
        for (array, threads) in [(&mut serial, 1), (&mut sa, 4)] {
            assert_eq!(
                resolve_nonunique_lms_suffixes(array, 4 * m, m, m - 69, false, threads),
                m
            );
            assert!(array[..count]
                .iter()
                .enumerate()
                .all(|(i, &p)| p == (2 * i) as SaSint));
        }
        assert_eq!(sa[..count], serial[..count]);
    }

    #[test]
    fn gather_marked_into_disjoint_tail_preserves_empty_blocks_and_guards() {
        let n = 131_075usize;
        let m = 777usize;
        let fs = 4096usize;
        let mut sa = vec![123; n + fs + 8];
        for i in 0..m {
            sa[m + 2 * i] = i as SaSint | SAINT_MIN;
        }
        let before = sa.clone();
        let mut state = alloc_thread_state(4).unwrap();
        gather_marked_lms_suffixes_omp(
            &mut sa,
            n as SaSint,
            m as SaSint,
            fs as SaSint,
            4,
            &mut state,
        );
        let start = n + fs - m;
        assert_eq!(sa[..start], before[..start]);
        assert_eq!(sa[n + fs..], before[n + fs..]);
        assert!(sa[start..n + fs]
            .iter()
            .enumerate()
            .all(|(i, &v)| v == i as SaSint));
    }

    #[test]
    fn sparse_ties_resolve_pairs_and_groups_in_suffix_order() {
        for marked in [false, true] {
            let mut sa = vec![0; 128];
            // The first three suffixes share a name, as do the next two.
            // Their successors in text order break both ties.
            let order = [0, 6, 12, 2, 8, 14, 10, 4];
            for i in 0..32 {
                let p = order.get(i).copied().unwrap_or(2 * i);
                let name = match i {
                    0..=2 => 1,
                    3..=4 => 2,
                    _ => i - 2,
                };
                sa[i] = p as SaSint;
                sa[32 + p / 2] = if marked {
                    ((name - 1) as SaSint) | SAINT_MIN
                } else {
                    name as SaSint
                };
            }
            assert_eq!(
                resolve_nonunique_lms_suffixes(&mut sa, 128, 32, 29, marked, 1),
                32
            );
            assert_eq!(&sa[..8], &[6, 0, 12, 8, 2, 14, 10, 4]);
        }
    }

    #[test]
    fn deferred_pairs_use_ranks_of_shorter_suffixes() {
        // Two copies of 1..=18 followed by different names. The first
        // two comparisons exceed the initial 16-name lookahead.
        let mut sa = vec![0; 512];
        for i in 0..18 {
            sa[2 * i] = 2 * (19 + i) as SaSint;
            sa[2 * i + 1] = 2 * i as SaSint;
            sa[128 + i] = i as SaSint + 1;
            sa[128 + 19 + i] = i as SaSint + 1;
        }
        sa[36] = 36;
        sa[128 + 18] = 19 | SAINT_MIN;
        for i in 37..128 {
            sa[i] = 2 * i as SaSint;
            sa[128 + i] = (i as SaSint - 17) | SAINT_MIN;
        }
        assert_eq!(
            resolve_nonunique_lms_suffixes(&mut sa, 512, 128, 110, false, 1),
            128
        );
        for i in 0..18 {
            assert_eq!(sa[2 * i], 2 * i as SaSint);
            assert_eq!(sa[2 * i + 1], 2 * (19 + i) as SaSint);
        }
    }

    #[test]
    fn sparse_ties_restore_names_when_deferred_group_cannot_fit() {
        for marked in [false, true] {
            let mut sa = vec![0; 68];
            for i in 0..32 {
                sa[i] = 2 * i as SaSint;
                let name = i.saturating_sub(2) as SaSint;
                sa[32 + i] = if marked {
                    name | SAINT_MIN
                } else if i < 3 {
                    1
                } else {
                    (name + 1) | SAINT_MIN
                };
            }
            let original = sa.clone();
            assert_eq!(
                resolve_nonunique_lms_suffixes(&mut sa, 68, 32, 30, marked, 1),
                30
            );
            assert_eq!(sa[..66], original[..66]);
        }
    }

    #[test]
    fn renumber_and_gather_lms_suffixes_omp_uses_large_input_paths() {
        let m = 65_600usize;
        let n = 2 * m;
        let mut input = vec![0; n];
        for (i, slot) in input[..m].iter_mut().enumerate() {
            let suffix = (2 * i + 1) as SaSint;
            *slot = if i % 5 == 0 {
                suffix | SAINT_MIN
            } else {
                suffix
            };
        }

        let mut single = input.clone();
        let mut threaded = input;
        let mut single_state = alloc_thread_state(1).unwrap();
        let mut threaded_state = alloc_thread_state(4).unwrap();
        let single_name = renumber_and_gather_lms_suffixes_omp(
            &mut single,
            n as SaSint,
            m as SaSint,
            0,
            1,
            &mut single_state,
        );
        let threaded_name = renumber_and_gather_lms_suffixes_omp(
            &mut threaded,
            n as SaSint,
            m as SaSint,
            0,
            4,
            &mut threaded_state,
        );

        assert_eq!(threaded_name, single_name);
        assert_eq!(threaded, single);
    }

    #[test]
    fn renumber_and_gather_lms_suffixes_omp_gathers_when_names_are_not_distinct() {
        let mut sa = vec![1 | SAINT_MIN, 3, 0, 0];
        let mut thread_state = alloc_thread_state(2).unwrap();

        let name = renumber_and_gather_lms_suffixes_omp(&mut sa, 4, 2, 0, 2, &mut thread_state);

        assert_eq!(name, 1);
        assert_eq!(sa[3], 1);
    }

    #[test]
    fn renumber_and_gather_lms_suffixes_omp_matches_upstream_c_helper() {
        let mut sa_rust = vec![1 | SAINT_MIN, 3, 0, 0];
        let mut sa_c = sa_rust.clone();
        let mut thread_state = alloc_thread_state(2).unwrap();

        let rust_name =
            renumber_and_gather_lms_suffixes_omp(&mut sa_rust, 4, 2, 0, 2, &mut thread_state);
        let c_name =
            unsafe { probe_renumber_and_gather_lms_suffixes_omp(sa_c.as_mut_ptr(), 4, 2, 0, 2) };

        assert_eq!(rust_name, c_name);
        assert_eq!(sa_rust, sa_c);
    }

    #[test]
    fn renumber_distinct_lms_suffixes_32s_4k_masks_sources_and_writes_second_half() {
        let mut sa = vec![1 | SAINT_MIN, 3 | SAINT_MIN, 0, 0];

        let name =
            unsafe { renumber_distinct_lms_suffixes_32s_4k(&SyncMutPtr::new(&mut sa), 2, 1, 0, 2) };

        assert_eq!(name, 3);
        assert_eq!(sa[0], 1);
        assert_eq!(sa[1], 3);
        assert_eq!(sa[2], 1);
        assert_eq!(sa[3], 2 | SAINT_MIN);
    }

    #[test]
    fn renumber_distinct_lms_suffixes_32s_4k_matches_upstream_c_helper() {
        let mut sa_rust = vec![1 | SAINT_MIN, 3 | SAINT_MIN, 0, 0];
        let mut sa_c = sa_rust.clone();

        let rust_name = unsafe {
            renumber_distinct_lms_suffixes_32s_4k(&SyncMutPtr::new(&mut sa_rust), 2, 1, 0, 2)
        };
        let c_name =
            unsafe { probe_renumber_distinct_lms_suffixes_32s_4k(sa_c.as_mut_ptr(), 2, 1, 0, 2) };

        assert_eq!(rust_name, c_name);
        assert_eq!(sa_rust, sa_c);
    }

    #[test]
    fn mark_distinct_lms_suffixes_32s_propagates_previous_nonzero_marker() {
        let mut sa = vec![0, 0, SAINT_MIN | 5, 0, SAINT_MIN | 7];

        mark_distinct_lms_suffixes_32s(&mut sa, 2, 0, 3);

        assert_eq!(sa[2], 5);
        assert_eq!(sa[3], 0);
        assert_eq!(sa[4], SAINT_MIN | 7);
    }

    #[test]
    fn clamp_lms_suffixes_length_32s_keeps_only_negative_lengths() {
        let mut sa = vec![0, 0, SAINT_MIN | 5, 7, SAINT_MIN | 3];

        clamp_lms_suffixes_length_32s(&mut sa, 2, 0, 3);

        assert_eq!(sa[2], 5);
        assert_eq!(sa[3], 0);
        assert_eq!(sa[4], 3);
    }

    #[test]
    fn renumber_and_mark_distinct_lms_suffixes_32s_4k_omp_marks_second_half_when_names_repeat() {
        let mut sa = vec![1 | SAINT_MIN, 3 | SAINT_MIN, 0, 0];
        let mut thread_state = alloc_thread_state(2).unwrap();

        let name =
            renumber_and_mark_distinct_lms_suffixes_32s_4k_omp(&mut sa, 4, 2, 2, &mut thread_state);

        assert_eq!(name, 2);
        assert_eq!(sa[2], 1);
        assert_eq!(sa[3], SAINT_MIN | 2);
    }

    #[test]
    fn renumber_and_mark_distinct_lms_suffixes_32s_4k_omp_matches_upstream_c_helper() {
        let mut sa_rust = vec![1 | SAINT_MIN, 3 | SAINT_MIN, 0, 0];
        let mut sa_c = sa_rust.clone();
        let mut thread_state = alloc_thread_state(2).unwrap();

        let rust_name = renumber_and_mark_distinct_lms_suffixes_32s_4k_omp(
            &mut sa_rust,
            4,
            2,
            2,
            &mut thread_state,
        );
        let c_name = unsafe {
            probe_renumber_and_mark_distinct_lms_suffixes_32s_4k_omp(sa_c.as_mut_ptr(), 4, 2, 2)
        };

        assert_eq!(rust_name, c_name);
        assert_eq!(sa_rust, sa_c);
    }

    #[test]
    fn reconstruct_lms_suffixes_maps_indices_from_tail_interval() {
        let mut sa = vec![0, 1, 2, 7, 11, 13];

        reconstruct_lms_suffixes_omp(&mut sa, 6, 3, 1);

        assert_eq!(&sa[..3], &[7, 11, 13]);
    }

    #[test]
    fn reconstruct_lms_suffixes_omp_wraps_sequential_version() {
        let mut sa = vec![0, 1, 2, 7, 11, 13];

        reconstruct_lms_suffixes_omp(&mut sa, 6, 3, 2);

        assert_eq!(&sa[..3], &[7, 11, 13]);
    }

    #[test]
    fn reconstruct_lms_suffixes_omp_uses_block_partition_for_large_inputs() {
        let m = 65_600usize;
        let n = 2 * m;
        let mut input = vec![0; n];
        for (i, slot) in input[..m].iter_mut().enumerate() {
            *slot = (m - 1 - i) as SaSint;
        }
        for (i, slot) in input[m..].iter_mut().enumerate() {
            *slot = (i * 17 + 3) as SaSint;
        }

        let mut single = input.clone();
        let mut threaded = input;
        reconstruct_lms_suffixes_omp(&mut single, n as SaSint, m as SaSint, 1);
        reconstruct_lms_suffixes_omp(&mut threaded, n as SaSint, m as SaSint, 4);

        assert_eq!(threaded, single);
    }

    #[test]
    fn renumber_and_mark_distinct_lms_suffixes_32s_1k_omp_handles_single_lms_suffix() {
        let t = vec![2, 1, 0];
        let mut sa = vec![0; t.len()];

        let name = renumber_and_mark_distinct_lms_suffixes_32s_1k_omp(&t, &mut sa, 3, 1, 1);

        assert_eq!(name, 1);
        assert_eq!(sa[1], SAINT_MIN | 1);
    }

    #[test]
    fn libsais_main_32s_entry_matches_upstream_c_on_6k_branch() {
        assert_main_32s_entry_matches_upstream_c_for_branch(300);
    }

    #[test]
    fn libsais_main_32s_entry_matches_upstream_c_on_4k_branch() {
        assert_main_32s_entry_matches_upstream_c_for_branch(400);
    }

    #[test]
    fn libsais_main_32s_entry_matches_upstream_c_on_2k_branch() {
        assert_main_32s_entry_matches_upstream_c_for_branch(700);
    }

    #[test]
    fn libsais_main_32s_entry_matches_upstream_c_on_1k_branch() {
        assert_main_32s_entry_matches_upstream_c_for_branch(1501);
    }

    #[test]
    fn libsais_main_32s_entry_matches_upstream_c_on_recursive_repetitive_6k_case() {
        assert_main_32s_entry_matches_upstream_c(make_recursive_main_32s_text(24), 300, 0, true);
    }

    #[test]
    fn libsais_main_32s_entry_matches_upstream_c_on_recursive_repetitive_1k_case() {
        assert_main_32s_entry_matches_upstream_c(make_recursive_main_32s_text(24), 1501, 0, true);
    }

    #[test]
    fn libsais_main_32s_entry_matches_upstream_c_on_large_generated_6k_case() {
        assert_main_32s_entry_matches_upstream_c(
            make_large_main_32s_stress_text(1024, 300),
            300,
            0,
            true,
        );
    }

    #[test]
    fn libsais_main_32s_entry_matches_upstream_c_on_large_generated_6k_case_with_fs() {
        assert_main_32s_entry_matches_upstream_c(
            make_large_main_32s_stress_text(1024, 300),
            300,
            2048,
            false,
        );
    }

    #[test]
    fn libsais_main_32s_entry_matches_upstream_c_on_large_generated_4k_case() {
        assert_main_32s_entry_matches_upstream_c(
            make_large_main_32s_stress_text(1024, 400),
            400,
            0,
            true,
        );
    }

    #[test]
    fn libsais_main_32s_entry_matches_upstream_c_on_large_generated_4k_case_with_fs() {
        assert_main_32s_entry_matches_upstream_c(
            make_large_main_32s_stress_text(1024, 400),
            400,
            2048,
            false,
        );
    }

    #[test]
    fn libsais_main_32s_entry_matches_upstream_c_on_large_generated_2k_case() {
        assert_main_32s_entry_matches_upstream_c(
            make_large_main_32s_stress_text(1024, 700),
            700,
            0,
            true,
        );
    }

    #[test]
    fn libsais_main_32s_entry_matches_upstream_c_on_large_generated_2k_case_with_fs() {
        assert_main_32s_entry_matches_upstream_c(
            make_large_main_32s_stress_text(1024, 700),
            700,
            2048,
            false,
        );
    }

    #[test]
    fn libsais_main_32s_entry_matches_upstream_c_on_large_generated_1k_case_with_fs() {
        assert_main_32s_entry_matches_upstream_c(
            make_large_main_32s_stress_text(1024, 1501),
            1501,
            2048,
            false,
        );
    }

    #[test]
    fn place_lms_suffixes_interval_32s_4k_moves_suffixes_into_bucket_intervals() {
        let mut sa = vec![10, 11, 12, 13, 14];
        let k = 3usize;
        let mut buckets = vec![0; 4 * k];
        buckets[buckets_index2(0, 1)] = 0;
        buckets[buckets_index2(1, 1)] = 2;
        buckets[buckets_index2(2, 1)] = 3;
        buckets[3 * k] = 2;
        buckets[3 * k + 1] = 5;

        place_lms_suffixes_interval_32s_4k(&mut sa, 5, k as SaSint, 5, &buckets);

        assert_eq!(sa, vec![0, 0, 0, 0, 14]);
    }

    #[test]
    fn place_lms_suffixes_interval_32s_2k_moves_suffixes_into_bucket_intervals() {
        let mut sa = vec![10, 11, 12, 13, 14];
        let mut buckets = vec![0; 2 * 3];
        buckets[buckets_index2(0, 0)] = 2;
        buckets[buckets_index2(0, 1)] = 0;
        buckets[buckets_index2(1, 0)] = 5;
        buckets[buckets_index2(1, 1)] = 2;
        buckets[buckets_index2(2, 0)] = 5;
        buckets[buckets_index2(2, 1)] = 3;

        place_lms_suffixes_interval_32s_2k(&mut sa, 5, 3, 5, &buckets);

        assert_eq!(sa, vec![0, 0, 0, 0, 14]);
    }

    #[test]
    fn place_lms_suffixes_interval_32s_1k_places_suffixes_by_symbol_bucket() {
        let t = vec![0, 1, 1, 2, 2];
        let mut sa = vec![1, 2, 3, 4, 99];
        let buckets = vec![0, 2, 5];

        place_lms_suffixes_interval_32s_1k(&t, &mut sa, 3, 4, &buckets);

        assert_eq!(sa, vec![1, 2, 0, 3, 4]);
    }

    #[test]
    fn final_bwt_scan_left_to_right_8u_rewrites_sa_and_induces_suffixes() {
        let t = vec![0_u8, 1, 2, 1, 0];
        let mut sa = vec![1, 0, 0];
        let mut induction_bucket = vec![0, 1, 3];

        final_bwt_scan_left_to_right_8u(&t, &mut sa, &mut induction_bucket, 0, 1);

        assert_eq!(sa[0], 0);
        assert_eq!(induction_bucket[0], 1);
    }

    #[test]
    fn final_bwt_aux_scan_left_to_right_8u_updates_sampling_array() {
        let t = vec![0_u8, 1, 2, 1, 0];
        let mut sa = vec![1, 0, 0];
        let mut induction_bucket = vec![0, 1, 3];
        let mut i_out = vec![0; 2];

        final_bwt_aux_scan_left_to_right_8u(
            &t,
            &mut sa,
            0,
            &mut i_out,
            &mut induction_bucket,
            0,
            1,
        );

        assert_eq!(i_out[0], 1);
    }

    #[test]
    fn final_sorting_scan_left_to_right_8u_clears_marker_and_places_suffix() {
        let t = vec![0_u8, 1, 2, 1, 0];
        let mut sa = vec![1, 0, 0];
        let mut induction_bucket = vec![0, 1, 3];

        final_sorting_scan_left_to_right_8u(&t, &mut sa, &mut induction_bucket, 0, 1);

        assert_eq!(sa[0], 0);
        assert_eq!(induction_bucket[0], 1);
    }

    #[test]
    fn final_sorting_scan_left_to_right_32s_clears_marker_and_places_suffix() {
        let t = vec![0, 1, 2, 1, 0];
        let mut sa = vec![1, 0, 0];
        let mut induction_bucket = vec![0, 1, 3];

        final_sorting_scan_left_to_right_32s(&t, &mut sa, &mut induction_bucket, 0, 1);

        assert_eq!(sa[0], 0);
        assert_eq!(induction_bucket[0], 1);
    }

    #[test]
    fn final_bwt_scan_left_to_right_8u_block_prepare_records_cache_and_counts() {
        let t = vec![0_u8, 1, 2, 1, 0];
        let mut sa = vec![1, 2, 0];
        let mut buckets = vec![99; ALPHABET_SIZE];
        let mut cache = vec![ThreadCache::default(); 4];

        let count = final_bwt_scan_left_to_right_8u_block_prepare(
            &t,
            &mut sa,
            ALPHABET_SIZE as SaSint,
            &mut buckets,
            &mut cache,
            0,
            2,
        );

        assert_eq!(count, 2);
        assert_eq!(sa[0] & SAINT_MAX, 0);
        assert_eq!(sa[1], 1 | SAINT_MIN);
        assert_eq!(buckets[0], 1);
        assert_eq!(buckets[1], 1);
        assert_eq!(cache[0].symbol, 0);
        assert_eq!(cache[0].index & SAINT_MAX, 0);
        assert_eq!(cache[1].symbol, 1);
        assert_eq!(cache[1].index & SAINT_MAX, 1);
    }

    #[test]
    fn final_sorting_scan_left_to_right_32s_block_omp_places_cached_suffixes() {
        let t = vec![0, 1, 2, 1, 0];
        let mut sa = vec![1, 2, 0, 0];
        let mut induction_bucket = vec![0, 1, 3];
        let mut cache = vec![ThreadCache::default(); LIBSAIS_PER_THREAD_CACHE_SIZE];

        final_sorting_scan_left_to_right_32s_block_omp(
            &t,
            &mut sa,
            &mut induction_bucket,
            &mut cache,
            0,
            2,
            2,
        );

        assert_eq!(sa[0] & SAINT_MAX, 0);
        assert_eq!(sa[1] & SAINT_MAX, 1);
        assert_eq!(induction_bucket[0], 1);
        assert_eq!(induction_bucket[1], 2);
    }

    #[test]
    fn final_32s_placement_skips_inactive_entries_across_mask_boundaries() {
        let t = [4, 3, 5, 1];
        for reverse in [false, true] {
            let mut sa: Vec<SaSint> = [0, SAINT_MIN, 1, -3, 3, 2, 4]
                .into_iter()
                .cycle()
                .take(259)
                .collect();
            let original = sa.clone();
            let mut cache = vec![
                ThreadCache {
                    symbol: 999,
                    index: 999
                };
                sa.len()
            ];
            let n = sa.len() as FastSint;
            if reverse {
                final_sorting_scan_32s_block_gather::<true>(&t, &mut sa, &mut cache, 0, n);
            } else {
                final_sorting_scan_32s_block_gather::<false>(&t, &mut sa, &mut cache, 0, n);
            }
            let mut expected = vec![-1; sa.len()];
            for (i, &p) in original.iter().enumerate() {
                if p <= 0 {
                    assert!(cache[i].symbol < 0);
                    continue;
                }
                let j = (p - 1) as usize;
                assert_eq!(cache[i].symbol, t[j]);
                let mark = j > 0
                    && if reverse {
                        t[j - 1] > t[j]
                    } else {
                        t[j - 1] < t[j]
                    };
                let dest = sa.len() - 1 - i;
                cache[i].symbol = dest as SaSint;
                expected[dest] = (p - 1) | if mark { SAINT_MIN } else { 0 };
            }
            sa.fill(-1);
            // SAFETY: destinations are a subset of the reverse permutation.
            unsafe { place_final_32s(&mut sa, &cache, 128) };
            assert_eq!(sa, expected);
        }
    }

    #[test]
    fn final_sorting_scan_left_to_right_32s_block_parallel_gather_matches_serial_gather() {
        let block_start = 4_096usize;
        let block_size = 4 * LIBSAIS_PER_THREAD_CACHE_SIZE;
        let n = block_start + block_size + 16;
        let t = vec![1; n];
        let suffixes: Vec<SaSint> = (2..2 + block_size).map(|i| i as SaSint).collect();

        let mut expected_sa = vec![0; n];
        expected_sa[block_start..block_start + block_size].copy_from_slice(&suffixes);
        let mut gathered_sa = expected_sa.clone();
        let mut expected_cache = vec![ThreadCache::default(); block_size];
        let mut gathered_cache = vec![ThreadCache::default(); block_size];

        final_sorting_scan_32s_block_gather::<false>(
            &t,
            &mut expected_sa,
            &mut expected_cache,
            block_start as FastSint,
            block_size as FastSint,
        );

        let sa_ptr = SyncMutPtr::new(&mut gathered_sa);
        let cache_ptr = SyncMutPtr::new(&mut gathered_cache);
        run_rayon_with_threads(4, || {
            (0..4usize).into_par_iter().for_each(|thread_num| {
                let relative_start = thread_num * LIBSAIS_PER_THREAD_CACHE_SIZE;
                let sa_start = block_start + relative_start;
                // SAFETY: this test partitions both buffers by worker.
                let sa =
                    unsafe { sa_ptr.slice_mut(sa_start..sa_start + LIBSAIS_PER_THREAD_CACHE_SIZE) };
                let cache = unsafe {
                    cache_ptr
                        .slice_mut(relative_start..relative_start + LIBSAIS_PER_THREAD_CACHE_SIZE)
                };
                final_sorting_scan_32s_block_gather::<false>(
                    &t,
                    sa,
                    cache,
                    0,
                    LIBSAIS_PER_THREAD_CACHE_SIZE as FastSint,
                );
            });
        });

        let first_sa_diff = gathered_sa
            .iter()
            .zip(&expected_sa)
            .position(|(a, b)| a != b);
        if let Some(index) = first_sa_diff {
            panic!(
                "first SA mismatch at {index}: threaded={}, expected={}",
                gathered_sa[index], expected_sa[index]
            );
        }
        let first_cache_diff = gathered_cache
            .iter()
            .zip(&expected_cache)
            .position(|(a, b)| a != b);
        if let Some(index) = first_cache_diff {
            panic!(
                "first cache mismatch at {index}: threaded={:?}, expected={:?}",
                gathered_cache[index], expected_cache[index]
            );
        }
    }

    #[test]
    fn final_sorting_scan_left_to_right_8u_omp_wraps_sequential_behavior() {
        let t = vec![0_u8, 1, 2, 1, 0];
        let mut sa = vec![0; t.len()];
        let mut induction_bucket = vec![0, 1, 3];
        let mut expected_sa = sa.clone();
        let mut expected_bucket = induction_bucket.clone();

        final_sorting_scan_left_to_right_8u_omp(
            &t,
            &mut expected_sa,
            t.len() as FastSint,
            ALPHABET_SIZE as SaSint,
            &mut expected_bucket,
            1,
            &mut [],
        );

        let mut thread_state = alloc_thread_state(2).unwrap();

        final_sorting_scan_left_to_right_8u_omp(
            &t,
            &mut sa,
            t.len() as FastSint,
            ALPHABET_SIZE as SaSint,
            &mut induction_bucket,
            2,
            &mut thread_state,
        );

        assert_eq!(sa, expected_sa);
        assert_eq!(induction_bucket, expected_bucket);
    }

    #[test]
    fn final_sorting_scan_left_to_right_8u_block_omp_uses_thread_buckets() {
        let block_start = 20_000usize;
        let block_size = 16_384usize;
        let n = block_start + block_size + 8;
        let t = vec![1_u8; n];
        let suffixes: Vec<SaSint> = (2..2 + block_size).map(|i| i as SaSint).collect();

        let mut expected_sa = vec![0; n];
        expected_sa[block_start..block_start + block_size].copy_from_slice(&suffixes);
        let mut threaded_sa = expected_sa.clone();
        let mut expected_bucket = vec![0; ALPHABET_SIZE];
        let mut threaded_bucket = expected_bucket.clone();
        let mut thread_state = alloc_thread_state(4).unwrap();

        final_sorting_scan_left_to_right_8u(
            &t,
            &mut expected_sa,
            &mut expected_bucket,
            block_start as FastSint,
            block_size as FastSint,
        );
        final_sorting_scan_left_to_right_8u_block_omp(
            &t,
            &mut threaded_sa,
            ALPHABET_SIZE as SaSint,
            &mut threaded_bucket,
            block_start as FastSint,
            block_size as FastSint,
            4,
            &mut thread_state,
        );

        assert_eq!(
            threaded_sa
                .iter()
                .zip(&expected_sa)
                .position(|(a, b)| a != b),
            None
        );
        assert_eq!(threaded_bucket, expected_bucket);
    }

    #[test]
    fn final_bwt_left_to_right_8u_block_omp_uses_thread_buckets() {
        let block_start = 20_000usize;
        let block_size = 16_384usize;
        let n = block_start + block_size + 8;
        let t = vec![1_u8; n];
        let suffixes: Vec<SaSint> = (2..2 + block_size).map(|i| i as SaSint).collect();

        let mut expected_sa = vec![0; n];
        expected_sa[block_start..block_start + block_size].copy_from_slice(&suffixes);
        let mut threaded_sa = expected_sa.clone();
        let mut expected_bucket = vec![0; ALPHABET_SIZE];
        let mut threaded_bucket = expected_bucket.clone();
        let mut thread_state = alloc_thread_state(4).unwrap();

        final_bwt_scan_left_to_right_8u(
            &t,
            &mut expected_sa,
            &mut expected_bucket,
            block_start as FastSint,
            block_size as FastSint,
        );
        final_bwt_scan_left_to_right_8u_block_omp(
            &t,
            &mut threaded_sa,
            ALPHABET_SIZE as SaSint,
            &mut threaded_bucket,
            block_start as FastSint,
            block_size as FastSint,
            4,
            &mut thread_state,
        );

        let first_diff = threaded_sa
            .iter()
            .zip(&expected_sa)
            .position(|(a, b)| a != b);
        if let Some(index) = first_diff {
            panic!(
                "first SA mismatch at {index}: threaded={}, expected={}",
                threaded_sa[index], expected_sa[index]
            );
        }
        assert_eq!(threaded_bucket, expected_bucket);
    }

    #[test]
    fn final_bwt_aux_left_to_right_8u_block_omp_uses_thread_buckets() {
        let block_start = 20_000usize;
        let block_size = 16_384usize;
        let n = block_start + block_size + 8;
        let t = vec![1_u8; n];
        let suffixes: Vec<SaSint> = (2..2 + block_size).map(|i| i as SaSint).collect();

        let mut expected_sa = vec![0; n];
        expected_sa[block_start..block_start + block_size].copy_from_slice(&suffixes);
        let mut threaded_sa = expected_sa.clone();
        let mut expected_i = vec![0; n];
        let mut threaded_i = vec![0; n];
        let mut expected_bucket = vec![0; ALPHABET_SIZE];
        let mut threaded_bucket = expected_bucket.clone();
        let mut thread_state = alloc_thread_state(4).unwrap();

        final_bwt_aux_scan_left_to_right_8u(
            &t,
            &mut expected_sa,
            0,
            &mut expected_i,
            &mut expected_bucket,
            block_start as FastSint,
            block_size as FastSint,
        );
        final_bwt_aux_scan_left_to_right_8u_block_omp(
            &t,
            &mut threaded_sa,
            ALPHABET_SIZE as SaSint,
            0,
            &mut threaded_i,
            &mut threaded_bucket,
            block_start as FastSint,
            block_size as FastSint,
            4,
            &mut thread_state,
        );

        assert_eq!(threaded_sa, expected_sa);
        assert_eq!(threaded_i, expected_i);
        assert_eq!(threaded_bucket, expected_bucket);
    }

    #[test]
    fn final_bwt_scan_right_to_left_8u_returns_zero_index_and_induces_suffixes() {
        let t = vec![0_u8, 1, 2, 1, 0];
        let mut sa = vec![0, 2, 0];
        let mut induction_bucket = vec![1, 2, 3];

        let index = final_bwt_scan_right_to_left_8u(&t, &mut sa, &mut induction_bucket, 0, 2);

        assert_eq!(index, 0);
        assert_eq!(sa[1], 1);
        assert_eq!(induction_bucket[1], 1);
    }

    #[test]
    fn final_sorting_scan_right_to_left_32s_block_omp_runs_block_pipeline() {
        let t = vec![0, 1, 2, 1, 0];
        let mut sa = vec![0, 2, 0, 0];
        let mut induction_bucket = vec![1, 2, 3];
        let mut expected_sa = sa.clone();
        let mut expected_bucket = induction_bucket.clone();
        let mut cache = vec![ThreadCache::default(); LIBSAIS_PER_THREAD_CACHE_SIZE];

        final_sorting_scan_right_to_left_32s(&t, &mut expected_sa, &mut expected_bucket, 0, 2);
        final_sorting_scan_right_to_left_32s_block_omp(
            &t,
            &mut sa,
            &mut induction_bucket,
            &mut cache,
            0,
            2,
            2,
        );

        assert_eq!(sa, expected_sa);
        assert_eq!(induction_bucket, expected_bucket);
    }

    #[test]
    fn final_sorting_scan_right_to_left_32s_block_parallel_gather_matches_serial_gather() {
        let block_start = 4_096usize;
        let block_size = 4 * LIBSAIS_PER_THREAD_CACHE_SIZE;
        let n = block_start + block_size + 16;
        let t = vec![1; n];
        let suffixes: Vec<SaSint> = (2..2 + block_size).map(|i| i as SaSint).collect();

        let mut expected_sa = vec![0; n];
        expected_sa[block_start..block_start + block_size].copy_from_slice(&suffixes);
        let mut gathered_sa = expected_sa.clone();
        let mut expected_cache = vec![ThreadCache::default(); block_size];
        let mut gathered_cache = vec![ThreadCache::default(); block_size];

        final_sorting_scan_32s_block_gather::<true>(
            &t,
            &mut expected_sa,
            &mut expected_cache,
            block_start as FastSint,
            block_size as FastSint,
        );

        let sa_ptr = SyncMutPtr::new(&mut gathered_sa);
        let cache_ptr = SyncMutPtr::new(&mut gathered_cache);
        run_rayon_with_threads(4, || {
            (0..4usize).into_par_iter().for_each(|thread_num| {
                let relative_start = thread_num * LIBSAIS_PER_THREAD_CACHE_SIZE;
                let sa_start = block_start + relative_start;
                // SAFETY: this test partitions both buffers by worker.
                let sa =
                    unsafe { sa_ptr.slice_mut(sa_start..sa_start + LIBSAIS_PER_THREAD_CACHE_SIZE) };
                let cache = unsafe {
                    cache_ptr
                        .slice_mut(relative_start..relative_start + LIBSAIS_PER_THREAD_CACHE_SIZE)
                };
                final_sorting_scan_32s_block_gather::<true>(
                    &t,
                    sa,
                    cache,
                    0,
                    LIBSAIS_PER_THREAD_CACHE_SIZE as FastSint,
                );
            });
        });

        let first_sa_diff = gathered_sa
            .iter()
            .zip(&expected_sa)
            .position(|(a, b)| a != b);
        if let Some(index) = first_sa_diff {
            panic!(
                "first SA mismatch at {index}: threaded={}, expected={}",
                gathered_sa[index], expected_sa[index]
            );
        }
        let first_cache_diff = gathered_cache
            .iter()
            .zip(&expected_cache)
            .position(|(a, b)| a != b);
        if let Some(index) = first_cache_diff {
            panic!(
                "first cache mismatch at {index}: threaded={:?}, expected={:?}",
                gathered_cache[index], expected_cache[index]
            );
        }
    }

    #[test]
    fn final_sorting_scan_right_to_left_8u_block_omp_uses_thread_buckets() {
        let block_start = 20_000usize;
        let block_size = 16_384usize;
        let n = block_start + block_size + 8;
        let t = vec![1_u8; n];
        let suffixes: Vec<SaSint> = (2..2 + block_size).map(|i| i as SaSint).collect();

        let mut expected_sa = vec![0; n];
        expected_sa[block_start..block_start + block_size].copy_from_slice(&suffixes);
        let mut threaded_sa = expected_sa.clone();
        let mut expected_bucket = vec![0; ALPHABET_SIZE];
        expected_bucket[1] = n as SaSint;
        let mut threaded_bucket = expected_bucket.clone();
        let mut thread_state = alloc_thread_state(4).unwrap();

        final_sorting_scan_right_to_left_8u(
            &t,
            &mut expected_sa,
            &mut expected_bucket,
            block_start as FastSint,
            block_size as FastSint,
        );
        final_sorting_scan_right_to_left_8u_block_omp(
            &t,
            &mut threaded_sa,
            ALPHABET_SIZE as SaSint,
            &mut threaded_bucket,
            block_start as FastSint,
            block_size as FastSint,
            4,
            &mut thread_state,
        );

        assert_eq!(threaded_sa, expected_sa);
        assert_eq!(threaded_bucket, expected_bucket);
    }

    #[test]
    fn final_bwt_right_to_left_8u_block_omp_uses_thread_buckets() {
        let block_start = 20_000usize;
        let block_size = 16_384usize;
        let n = block_start + block_size + 8;
        let t = vec![1_u8; n];
        let suffixes: Vec<SaSint> = (2..2 + block_size).map(|i| i as SaSint).collect();

        let mut expected_sa = vec![0; n];
        expected_sa[block_start..block_start + block_size].copy_from_slice(&suffixes);
        let mut threaded_sa = expected_sa.clone();
        let mut expected_bucket = vec![0; ALPHABET_SIZE];
        expected_bucket[1] = n as SaSint;
        let mut threaded_bucket = expected_bucket.clone();
        let mut thread_state = alloc_thread_state(4).unwrap();

        final_bwt_scan_right_to_left_8u(
            &t,
            &mut expected_sa,
            &mut expected_bucket,
            block_start as FastSint,
            block_size as FastSint,
        );
        final_bwt_scan_right_to_left_8u_block_omp(
            &t,
            &mut threaded_sa,
            ALPHABET_SIZE as SaSint,
            &mut threaded_bucket,
            block_start as FastSint,
            block_size as FastSint,
            4,
            &mut thread_state,
        );

        assert_eq!(threaded_sa, expected_sa);
        assert_eq!(threaded_bucket, expected_bucket);
    }

    #[test]
    fn final_bwt_aux_right_to_left_8u_block_omp_uses_thread_buckets() {
        let block_start = 20_000usize;
        let block_size = 16_384usize;
        let n = block_start + block_size + 8;
        let t = vec![1_u8; n];
        let suffixes: Vec<SaSint> = (2..2 + block_size).map(|i| i as SaSint).collect();

        let mut expected_sa = vec![0; n];
        expected_sa[block_start..block_start + block_size].copy_from_slice(&suffixes);
        let mut threaded_sa = expected_sa.clone();
        let mut expected_i = vec![0; n];
        let mut threaded_i = vec![0; n];
        let mut expected_bucket = vec![0; ALPHABET_SIZE];
        expected_bucket[1] = n as SaSint;
        let mut threaded_bucket = expected_bucket.clone();
        let mut thread_state = alloc_thread_state(4).unwrap();

        final_bwt_aux_scan_right_to_left_8u(
            &t,
            &mut expected_sa,
            0,
            &mut expected_i,
            &mut expected_bucket,
            block_start as FastSint,
            block_size as FastSint,
        );
        final_bwt_aux_scan_right_to_left_8u_block_omp(
            &t,
            &mut threaded_sa,
            ALPHABET_SIZE as SaSint,
            0,
            &mut threaded_i,
            &mut threaded_bucket,
            block_start as FastSint,
            block_size as FastSint,
            4,
            &mut thread_state,
        );

        assert_eq!(threaded_sa, expected_sa);
        assert_eq!(threaded_i, expected_i);
        assert_eq!(threaded_bucket, expected_bucket);
    }

    #[test]
    fn final_gsa_right_to_left_8u_block_omp_uses_thread_buckets() {
        let block_start = 20_000usize;
        let block_size = 16_384usize;
        let n = block_start + block_size + 8;
        let t = vec![1_u8; n];
        let suffixes: Vec<SaSint> = (2..2 + block_size).map(|i| i as SaSint).collect();

        let mut expected_sa = vec![0; n];
        expected_sa[block_start..block_start + block_size].copy_from_slice(&suffixes);
        let mut threaded_sa = expected_sa.clone();
        let mut expected_bucket = vec![0; ALPHABET_SIZE];
        expected_bucket[1] = n as SaSint;
        let mut threaded_bucket = expected_bucket.clone();
        let mut thread_state = alloc_thread_state(4).unwrap();

        final_gsa_scan_right_to_left_8u(
            &t,
            &mut expected_sa,
            &mut expected_bucket,
            block_start as FastSint,
            block_size as FastSint,
        );
        final_gsa_scan_right_to_left_8u_block_omp(
            &t,
            &mut threaded_sa,
            ALPHABET_SIZE as SaSint,
            &mut threaded_bucket,
            block_start as FastSint,
            block_size as FastSint,
            4,
            &mut thread_state,
        );

        assert_eq!(threaded_sa, expected_sa);
        assert_eq!(threaded_bucket, expected_bucket);
    }

    #[test]
    fn final_reverse_induction_handles_long_runs_and_empty_buckets() {
        let mut text = vec![0; 131_073];
        for i in (0..text.len()).step_by(32_769) {
            text[i] = 255;
        }
        let mut expected = vec![0; text.len()];
        let mut actual = vec![-1; text.len()];
        assert_eq!(libsais(&text, &mut expected, 0, None), 0);
        assert_eq!(libsais_omp(&text, &mut actual, 0, None, 3), 0);
        assert_eq!(actual, expected);
    }

    #[test]
    fn final_sorting_scan_right_to_left_8u_omp_matches_sequential_path() {
        let t = vec![0_u8, 1, 2, 1, 0];
        let mut sa = vec![0, 2, 0, 0];
        let mut induction_bucket = vec![1, 2, 3];
        let mut expected_sa = sa.clone();
        let mut expected_bucket = induction_bucket.clone();

        final_sorting_scan_right_to_left_8u_omp(
            &t,
            &mut expected_sa,
            &[],
            2,
            ALPHABET_SIZE as SaSint,
            &mut expected_bucket,
            1,
            &mut [],
        );

        let mut thread_state = alloc_thread_state(2).unwrap();
        final_sorting_scan_right_to_left_8u_omp(
            &t,
            &mut sa,
            &[],
            2,
            ALPHABET_SIZE as SaSint,
            &mut induction_bucket,
            2,
            &mut thread_state,
        );

        assert_eq!(sa, expected_sa);
        assert_eq!(induction_bucket, expected_bucket);
    }

    #[test]
    fn clear_lms_suffixes_omp_zeroes_requested_bucket_ranges() {
        let mut sa = vec![5, 4, 3, 2, 1, 9];
        let n = sa.len() as SaSint;
        let bucket_start = vec![1, 4, 5];
        let bucket_end = vec![3, 5, 5];

        clear_lms_suffixes_omp(&mut sa, n, 3, &bucket_start, &bucket_end, 2);

        assert_eq!(sa, vec![5, 0, 0, 2, 0, 9]);
    }

    #[test]
    fn induce_final_order_8u_omp_non_bwt_matches_direct_final_scans() {
        let t = vec![0_u8, 1, 2, 1, 0];
        let mut sa = vec![0, 2, 0, 0, 0];
        let mut buckets = vec![0; 8 * ALPHABET_SIZE];
        buckets[6 * ALPHABET_SIZE..6 * ALPHABET_SIZE + 3].copy_from_slice(&[0, 1, 3]);
        buckets[7 * ALPHABET_SIZE..7 * ALPHABET_SIZE + 3].copy_from_slice(&[2, 4, 5]);

        let mut expected_sa = sa.clone();
        let mut expected_left = vec![0, 1, 3];
        let mut expected_right = vec![2, 4, 5];
        final_sorting_scan_left_to_right_8u_omp(
            &t,
            &mut expected_sa,
            t.len() as FastSint,
            ALPHABET_SIZE as SaSint,
            &mut expected_left,
            1,
            &mut [],
        );
        final_sorting_scan_right_to_left_8u_omp(
            &t,
            &mut expected_sa,
            &[],
            t.len() as FastSint,
            ALPHABET_SIZE as SaSint,
            &mut expected_right,
            1,
            &mut [],
        );

        let mut thread_state = alloc_thread_state(2).unwrap();
        let result = induce_final_order_8u_omp(
            &t,
            &mut sa,
            t.len() as SaSint,
            ALPHABET_SIZE as SaSint,
            LIBSAIS_FLAGS_NONE,
            0,
            None,
            &mut buckets,
            2,
            &mut thread_state,
        );

        assert_eq!(result, 0);
        assert_eq!(sa, expected_sa);
        assert_eq!(
            &buckets[6 * ALPHABET_SIZE..6 * ALPHABET_SIZE + 3],
            expected_left.as_slice()
        );
        assert_eq!(
            &buckets[7 * ALPHABET_SIZE..7 * ALPHABET_SIZE + 3],
            expected_right.as_slice()
        );
    }

    #[test]
    fn renumber_unique_and_nonunique_lms_suffixes_32s_marks_new_unique_names() {
        let mut t = vec![0, 0, 0, 0];
        let mut sa = vec![0, 2, -1, 5];

        let f = unsafe {
            renumber_unique_and_nonunique_lms_suffixes_32s(
                &SyncMutPtr::new(&mut t),
                &SyncMutPtr::new(&mut sa),
                2,
                0,
                0,
                2,
            )
        };

        assert_eq!(f, 1);
        assert_eq!(t[0], SAINT_MIN);
        assert_eq!(sa[2], SAINT_MIN);
        assert_eq!(sa[3], 4);
    }

    #[test]
    fn renumber_unique_and_nonunique_lms_suffixes_32s_matches_upstream_c_helper() {
        let mut t_rust = vec![0, 0, 0, 0];
        let mut sa_rust = vec![0, 2, -1, 5];
        let mut t_c = t_rust.clone();
        let mut sa_c = sa_rust.clone();

        let rust_f = unsafe {
            renumber_unique_and_nonunique_lms_suffixes_32s(
                &SyncMutPtr::new(&mut t_rust),
                &SyncMutPtr::new(&mut sa_rust),
                2,
                0,
                0,
                2,
            )
        };
        let c_f = unsafe {
            probe_renumber_unique_and_nonunique_lms_suffixes_32s(
                t_c.as_mut_ptr(),
                sa_c.as_mut_ptr(),
                2,
                0,
                0,
                2,
            )
        };

        assert_eq!(rust_f, c_f);
        assert_eq!(t_rust, t_c);
        assert_eq!(sa_rust, sa_c);
    }

    #[test]
    fn renumber_unique_and_nonunique_lms_suffixes_32s_omp_matches_upstream_c_helper() {
        let mut t_rust = vec![0, 0, 0, 0];
        let mut sa_rust = vec![0, 2, -1, 5];
        let mut t_c = t_rust.clone();
        let mut sa_c = sa_rust.clone();
        let mut thread_state = alloc_thread_state(1).unwrap();

        let rust_f = renumber_unique_and_nonunique_lms_suffixes_32s_omp(
            &mut t_rust,
            &mut sa_rust,
            2,
            1,
            &mut thread_state,
        );
        let c_f = unsafe {
            probe_renumber_unique_and_nonunique_lms_suffixes_32s_omp(
                t_c.as_mut_ptr(),
                sa_c.as_mut_ptr(),
                2,
                1,
            )
        };

        assert_eq!(rust_f, c_f);
        assert_eq!(t_rust, t_c);
        assert_eq!(sa_rust, sa_c);
    }

    #[test]
    fn renumber_unique_and_nonunique_lms_suffixes_32s_omp_uses_block_partition() {
        let m = 65_600usize;
        let n = 2 * m;
        let t = vec![0; n];
        let mut sa = vec![0; n];
        for i in 0..m {
            sa[i] = (2 * i) as SaSint;
            sa[m + i] = if i % 5 == 0 {
                -((i as SaSint) + 1)
            } else {
                i as SaSint + 7
            };
        }

        let mut single_t = t.clone();
        let mut single_sa = sa.clone();
        let mut threaded_t = t;
        let mut threaded_sa = sa;
        let mut thread_state = alloc_thread_state(4).unwrap();
        let single_f = unsafe {
            renumber_unique_and_nonunique_lms_suffixes_32s(
                &SyncMutPtr::new(&mut single_t),
                &SyncMutPtr::new(&mut single_sa),
                m as SaSint,
                0,
                0,
                m as FastSint,
            )
        };
        let threaded_f = renumber_unique_and_nonunique_lms_suffixes_32s_omp(
            &mut threaded_t,
            &mut threaded_sa,
            m as SaSint,
            4,
            &mut thread_state,
        );

        assert_eq!(threaded_f, single_f);
        assert_eq!(threaded_t, single_t);
        assert_eq!(threaded_sa, single_sa);
    }

    #[test]
    fn compact_unique_and_nonunique_lms_suffixes_32s_splits_unique_and_nonunique_ranges() {
        let mut sa = vec![0, 0, SAINT_MIN | 7, 4];
        let (l, r) = compact_unique_and_nonunique_lms_suffixes_32s(&mut sa, 2, 2);
        assert_eq!((l, r), (1, 3));
        assert_eq!(sa[l], 7);
        assert_eq!(sa[r], 3);
    }

    #[test]
    fn compact_lms_suffixes_32s_omp_runs_renumber_then_compaction() {
        let mut t = vec![0, 0, 0, 0];
        let mut sa = vec![0, 2, -1, 5, 77, 88];
        let mut thread_state = alloc_thread_state(2).unwrap();

        let f = compact_lms_suffixes_32s_omp(&mut t, &mut sa, 4, 2, 2, 2, &mut thread_state);

        assert_eq!(f, 1);
        assert_eq!(sa[2] & SAINT_MAX, 0);
        assert_eq!(sa[5], 3);
    }

    #[test]
    fn compaction_matches_filtered_names_at_the_overlap_boundary() {
        let n = 131_075usize;
        let half = n / 2;
        let m = 50_000usize;
        let disjoint = 2 * m + half - n;
        for f in [0, 1, m / 3, m - 1, m] {
            let mut marks = vec![0; half];
            for i in 0..m {
                marks[i * half / m] = if i < f {
                    i as SaSint | SAINT_MIN
                } else {
                    i as SaSint + 1
                };
            }
            // Mix the two streams and empty slots, keeping the expected
            // output independent of the compaction implementation.
            marks.rotate_left(half / 3);
            let mut expected: Vec<_> = marks
                .iter()
                .filter(|&&x| x < 0)
                .map(|&x| x & SAINT_MAX)
                .collect();
            expected.extend(marks.iter().filter(|&&x| x > 0).map(|&x| x - 1));
            for fs in [0, disjoint - 1, disjoint, disjoint + 1] {
                let mut sa = vec![-77; n + fs + 8];
                sa[m..m + half].copy_from_slice(&marks);
                compact_unique_and_nonunique_lms_suffixes_32s_omp(
                    &mut sa,
                    n as SaSint,
                    m as SaSint,
                    fs as SaSint,
                    f as SaSint,
                    3,
                );
                assert_eq!(&sa[n + fs - m..n + fs], &expected);
                assert_eq!(&sa[n + fs..], &[-77; 8]);
            }
        }
    }

    #[test]
    fn compact_unique_and_nonunique_lms_suffixes_32s_omp_uses_block_partition() {
        let n = 131_200usize;
        let m = 65_600usize;
        let fs = m + 32;
        let half_n = n >> 1;
        let f = m / 5;
        let mut sa = vec![0; n + fs];
        for i in 0..half_n {
            sa[m + i] = if i % 5 == 0 {
                SAINT_MIN | i as SaSint
            } else {
                i as SaSint + 1
            };
        }
        for i in 0..f {
            sa[m - f + i] = (10_000 + i) as SaSint;
        }

        let mut single = sa.clone();
        let mut threaded = sa;
        compact_unique_and_nonunique_lms_suffixes_32s_omp(
            &mut single,
            n as SaSint,
            m as SaSint,
            fs as SaSint,
            f as SaSint,
            1,
        );
        compact_unique_and_nonunique_lms_suffixes_32s_omp(
            &mut threaded,
            n as SaSint,
            m as SaSint,
            fs as SaSint,
            f as SaSint,
            4,
        );

        let unique_dst = n + fs - m;
        assert_eq!(
            &threaded[unique_dst..unique_dst + m],
            &single[unique_dst..unique_dst + m]
        );
    }

    #[test]
    fn compact_lms_suffixes_32s_omp_uses_large_input_paths() {
        let n = 131_200usize;
        let m = 65_600usize;
        let fs = m + 32;
        let t = vec![0; n];
        let mut sa = vec![0; n + fs];
        for i in 0..m {
            sa[i] = (2 * i) as SaSint;
            sa[m + i] = if i % 5 == 0 {
                -((i as SaSint) + 1)
            } else {
                i as SaSint + 7
            };
        }

        let mut single_t = t.clone();
        let mut single_sa = sa.clone();
        let mut threaded_t = t;
        let mut threaded_sa = sa;
        let mut single_state = alloc_thread_state(1).unwrap();
        let mut threaded_state = alloc_thread_state(4).unwrap();
        let single_f = compact_lms_suffixes_32s_omp(
            &mut single_t,
            &mut single_sa,
            n as SaSint,
            m as SaSint,
            fs as SaSint,
            1,
            &mut single_state,
        );
        let threaded_f = compact_lms_suffixes_32s_omp(
            &mut threaded_t,
            &mut threaded_sa,
            n as SaSint,
            m as SaSint,
            fs as SaSint,
            4,
            &mut threaded_state,
        );

        assert_eq!(threaded_f, single_f);
        assert_eq!(threaded_t, single_t);
        let unique_dst = n + fs - m;
        let unique_len = usize::try_from(threaded_f).expect("f must be non-negative");
        assert_eq!(
            &threaded_sa[unique_dst..unique_dst + unique_len],
            &single_sa[unique_dst..unique_dst + unique_len]
        );
    }

    #[test]
    fn merge_unique_lms_suffixes_32s_noops_for_empty_block() {
        let mut t = vec![1, SAINT_MIN, 2, SAINT_MIN];
        let mut sa = vec![0, 0, 1, 3];
        let before_t = t.clone();
        let before_sa = sa.clone();

        unsafe {
            merge_unique_lms_suffixes_32s(
                &SyncMutPtr::new(&mut t),
                &SyncMutPtr::new(&mut sa),
                4,
                1,
                0,
                0,
                0,
            )
        };

        assert_eq!(t, before_t);
        assert_eq!(sa, before_sa);
    }

    #[test]
    fn merge_nonunique_lms_suffixes_32s_noops_for_empty_block() {
        let mut sa = vec![0, 7, 0, 13, 11];
        let before = sa.clone();

        unsafe { merge_nonunique_lms_suffixes_32s(&SyncMutPtr::new(&mut sa), 4, 1, 0, 0, 0) };

        assert_eq!(sa, before);
    }

    #[test]
    fn merge_compacted_lms_suffixes_32s_omp_preserves_input_text_and_fills_zero_slots() {
        let mut t = vec![1, 2, 3, 4];
        let mut sa = vec![0, 1, 2, 3, 4, 5];
        let before_t = t.clone();
        let mut thread_state = alloc_thread_state(2).unwrap();

        merge_compacted_lms_suffixes_32s_omp(&mut t, &mut sa, 4, 1, 1, 2, &mut thread_state);

        assert_eq!(t, before_t);
        assert_eq!(sa[0], 3);
        assert_eq!(sa[1], 1);
    }

    #[test]
    fn merge_unique_lms_suffixes_32s_omp_uses_block_partition_for_large_inputs() {
        let n = 65_600usize;
        let m = 1_024usize;
        let mut t = vec![1; n];
        for i in (0..n).step_by(257) {
            t[i] = SAINT_MIN | ((i % 251) as SaSint);
        }
        let f = t.iter().filter(|&&value| value < 0).count();
        let mut sa = vec![-1; n];
        let src = n - m - 1;
        for i in 0..f {
            sa[src + i] = i as SaSint;
        }

        let mut single_t = t.clone();
        let mut single_sa = sa.clone();
        let mut threaded_t = t;
        let mut threaded_sa = sa;
        let mut thread_state = alloc_thread_state(4).unwrap();
        merge_unique_lms_suffixes_32s_omp(
            &mut single_t,
            &mut single_sa,
            n as SaSint,
            m as SaSint,
            1,
            &mut [],
        );
        merge_unique_lms_suffixes_32s_omp(
            &mut threaded_t,
            &mut threaded_sa,
            n as SaSint,
            m as SaSint,
            4,
            &mut thread_state,
        );

        assert_eq!(threaded_t, single_t);
        assert_eq!(threaded_sa, single_sa);
    }

    #[test]
    fn merge_nonunique_lms_suffixes_32s_omp_uses_block_partition_for_large_inputs() {
        let n = 131_200usize;
        let m = 65_600usize;
        let f = 7usize;
        let mut sa = vec![1; n];
        let zero_count = (0..m).filter(|i| i % 17 == 0).count();
        for i in (0..m).step_by(17) {
            sa[i] = 0;
        }
        let src = n - m - 1 + f;
        for i in 0..zero_count {
            sa[src + i] = 10_000 + i as SaSint;
        }

        let mut single = sa.clone();
        let mut threaded = sa;
        let mut thread_state = alloc_thread_state(4).unwrap();
        merge_nonunique_lms_suffixes_32s_omp(
            &mut single,
            n as SaSint,
            m as SaSint,
            f as SaSint,
            1,
            &mut [],
        );
        merge_nonunique_lms_suffixes_32s_omp(
            &mut threaded,
            n as SaSint,
            m as SaSint,
            f as SaSint,
            4,
            &mut thread_state,
        );

        assert_eq!(threaded, single);
    }

    #[test]
    fn merge_compacted_lms_suffixes_32s_omp_uses_block_partition_for_large_inputs() {
        let n = 131_200usize;
        let m = 65_600usize;
        let mut t = vec![1; n];
        for i in (0..n).step_by(257) {
            t[i] = SAINT_MIN | ((i % 251) as SaSint);
        }
        let f = t.iter().filter(|&&value| value < 0).count();

        let mut sa = vec![1; n];
        let zero_count = (0..m).filter(|i| i % 17 == 0).count();
        for i in (0..m).step_by(17) {
            sa[i] = 0;
        }
        let unique_src = n - m - 1;
        for i in 0..f {
            sa[unique_src + i] = i as SaSint;
        }
        for i in 0..zero_count {
            sa[unique_src + f + i] = 10_000 + i as SaSint;
        }

        let mut single_t = t.clone();
        let mut single_sa = sa.clone();
        let mut threaded_t = t;
        let mut threaded_sa = sa;
        let mut single_state = alloc_thread_state(1).unwrap();
        let mut threaded_state = alloc_thread_state(4).unwrap();
        merge_compacted_lms_suffixes_32s_omp(
            &mut single_t,
            &mut single_sa,
            n as SaSint,
            m as SaSint,
            f as SaSint,
            1,
            &mut single_state,
        );
        merge_compacted_lms_suffixes_32s_omp(
            &mut threaded_t,
            &mut threaded_sa,
            n as SaSint,
            m as SaSint,
            f as SaSint,
            4,
            &mut threaded_state,
        );

        assert_eq!(threaded_t, single_t);
        assert_eq!(threaded_sa, single_sa);
    }

    #[test]
    fn bwt_copy_8u_copies_low_bytes_from_suffix_array_storage() {
        let a = vec![65, 255, 256, -1];
        let mut u = vec![0_u8; 4];

        bwt_copy_8u(&mut u, &a, 4);

        assert_eq!(u, vec![65, 255, 0, 255]);
    }

    #[test]
    fn bwt_copy_8u_omp_matches_sequential_copy() {
        let a = vec![1, 2, 3, 4, 5];
        let mut u = vec![0_u8; 5];

        bwt_copy_8u_omp(&mut u, &a, 5, 4);

        assert_eq!(u, vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn bwt_copy_8u_omp_uses_block_partition_for_large_inputs() {
        let n = 65_600usize;
        let a: Vec<SaSint> = (0..n).map(|i| (i * 17) as SaSint).collect();
        let mut threaded = vec![0; n];
        let mut sequential = vec![0; n];

        bwt_copy_8u_omp(&mut threaded, &a, n as SaSint, 4);
        bwt_copy_8u(&mut sequential, &a, n as SaSint);

        assert_eq!(threaded, sequential);
    }

    #[test]
    fn plcp_lcp_omp_wrappers_match_single_thread_on_large_inputs() {
        let n = 65_600usize;
        let text: Vec<u8> = (0..n).map(|i| (1 + (i % 251)) as u8).collect();
        let sa: Vec<SaSint> = (0..n as SaSint).collect();

        let mut plcp_single = vec![0; n];
        let mut plcp_threaded = vec![0; n];
        assert!(compute_phi_omp(&sa, &mut plcp_single, n as SaSint, 1));
        assert!(compute_phi_omp(&sa, &mut plcp_threaded, n as SaSint, 4));
        assert_eq!(plcp_threaded, plcp_single);

        compute_plcp_omp(&text, &mut plcp_single, n as SaSint, 1);
        compute_plcp_omp(&text, &mut plcp_threaded, n as SaSint, 4);
        assert_eq!(plcp_threaded, plcp_single);

        let mut lcp_single = vec![0; n];
        let mut lcp_threaded = vec![0; n];
        compute_lcp_omp(&plcp_single, &sa, &mut lcp_single, n as SaSint, 1);
        compute_lcp_omp(&plcp_threaded, &sa, &mut lcp_threaded, n as SaSint, 4);
        assert_eq!(lcp_threaded, lcp_single);
    }

    #[test]
    fn count_and_gather_lms_suffixes_8u_omp_preserves_sequential_wrapper_behavior() {
        let t = vec![2_u8, 1, 3, 1, 0];
        let mut sa = vec![0; t.len()];
        let mut buckets = vec![0; 4 * ALPHABET_SIZE];
        let mut thread_state = alloc_thread_state(2).unwrap();
        let m = count_and_gather_lms_suffixes_8u_omp(
            &t,
            &mut sa,
            t.len() as SaSint,
            &mut buckets,
            2,
            &mut thread_state,
        );
        assert_eq!(m, 1);
        assert_eq!(buckets.iter().sum::<SaSint>(), t.len() as SaSint);
    }

    #[test]
    fn count_and_gather_lms_suffixes_8u_omp_uses_block_partition_for_large_inputs() {
        let n = 65_600usize;
        let text: Vec<u8> = (0..n)
            .map(|i| 1 + ((i * 37 + i / 17) % 251) as u8)
            .collect();

        let mut sa_threaded = vec![-99; n];
        let mut sa_scalar = vec![-99; n];
        let mut buckets_threaded = vec![0; 4 * ALPHABET_SIZE];
        let mut buckets_scalar = vec![0; 4 * ALPHABET_SIZE];
        let mut thread_state = alloc_thread_state(4).unwrap();

        let m_threaded = count_and_gather_lms_suffixes_8u_omp(
            &text,
            &mut sa_threaded,
            n as SaSint,
            &mut buckets_threaded,
            4,
            &mut thread_state,
        );
        let m_scalar = count_and_gather_lms_suffixes_8u(
            &text,
            &mut sa_scalar,
            n as SaSint,
            &mut buckets_scalar,
            0,
            n as FastSint,
        );

        assert!(sa_threaded[..n - m_threaded as usize]
            .iter()
            .all(|&x| x == 0));
        assert_eq!(m_threaded, m_scalar);
        assert_eq!(
            &sa_threaded[n - m_threaded as usize..],
            &sa_scalar[n - m_scalar as usize..]
        );
        assert_eq!(buckets_threaded, buckets_scalar);
    }

    #[test]
    fn gather_lms_suffixes_8u_omp_uses_thread_state_for_large_inputs() {
        let n = 65_600usize;
        let text: Vec<u8> = (0..n)
            .map(|i| 1 + ((i * 37 + i / 17) % 251) as u8)
            .collect();
        let mut thread_state = alloc_thread_state(4).unwrap();
        let mut count_sa = vec![-99; n];
        let mut buckets = vec![0; 4 * ALPHABET_SIZE];
        let m = count_and_gather_lms_suffixes_8u_omp(
            &text,
            &mut count_sa,
            n as SaSint,
            &mut buckets,
            4,
            &mut thread_state,
        );

        let mut threaded = vec![-99; n];
        let mut scalar = vec![-99; n];
        gather_lms_suffixes_8u_omp(&text, &mut threaded, n as SaSint, 4, &mut thread_state);
        gather_lms_suffixes_8u(
            &text,
            &mut scalar,
            n as SaSint,
            n as FastSint - 1,
            0,
            n as FastSint,
        );

        assert_eq!(&threaded[n - m as usize..], &scalar[n - m as usize..]);
    }

    #[test]
    fn count_and_gather_lms_suffixes_32s_4k_updates_counts_and_suffixes() {
        let t = vec![2, 1, 3, 1, 0];
        let mut sa = vec![0; t.len()];
        let mut buckets = vec![0; 4 * 4];
        let m = count_and_gather_lms_suffixes_32s_4k(
            &t,
            &mut sa,
            t.len() as SaSint,
            4,
            &mut buckets,
            0,
            t.len() as FastSint,
        );
        assert!(m >= 0);
        assert_eq!(buckets.iter().sum::<SaSint>(), t.len() as SaSint);
    }

    #[test]
    fn count_and_gather_lms_suffixes_32s_2k_updates_counts_and_suffixes() {
        let t = vec![2, 1, 3, 1, 0];
        let mut sa = vec![0; t.len()];
        let mut buckets = vec![0; 2 * 4];
        let m = count_and_gather_lms_suffixes_32s_2k(
            &t,
            &mut sa,
            t.len() as SaSint,
            4,
            &mut buckets,
            0,
            t.len() as FastSint,
        );
        assert!(m >= 0);
        assert_eq!(buckets.iter().sum::<SaSint>(), t.len() as SaSint);
    }

    #[test]
    fn count_and_gather_compacted_lms_suffixes_32s_2k_updates_counts_and_suffixes() {
        let t = vec![2, SAINT_MIN | 1, 3, 1, 0];
        let mut sa = vec![0; t.len()];
        let mut buckets = vec![0; 2 * 4];
        let m = count_and_gather_compacted_lms_suffixes_32s_2k(
            &t,
            &mut sa,
            t.len() as SaSint,
            4,
            &mut buckets,
            0,
            t.len() as FastSint,
        );
        assert!(m >= 0);
        assert_eq!(buckets.iter().sum::<SaSint>(), t.len() as SaSint);
    }

    #[test]
    fn count_and_gather_lms_suffixes_32s_4k_nofs_omp_wraps_sequential_version() {
        let t = vec![2, 1, 3, 1, 0];
        let mut sa = vec![0; t.len()];
        let mut buckets = vec![0; 4 * 4];
        let m = count_and_gather_lms_suffixes_32s_4k_nofs_omp(
            &t,
            &mut sa,
            t.len() as SaSint,
            4,
            &mut buckets,
            2,
        );
        assert!(m >= 0);
        assert_eq!(buckets.iter().sum::<SaSint>(), t.len() as SaSint);
    }

    #[test]
    fn count_and_gather_lms_suffixes_32s_2k_nofs_omp_wraps_sequential_version() {
        let t = vec![2, 1, 3, 1, 0];
        let mut sa = vec![0; t.len()];
        let mut buckets = vec![0; 2 * 4];
        let m = count_and_gather_lms_suffixes_32s_2k_nofs_omp(
            &t,
            &mut sa,
            t.len() as SaSint,
            4,
            &mut buckets,
            2,
        );
        assert!(m >= 0);
        assert_eq!(buckets.iter().sum::<SaSint>(), t.len() as SaSint);
    }

    #[test]
    fn count_and_gather_compacted_lms_suffixes_32s_2k_nofs_omp_wraps_sequential_version() {
        let t = vec![2, SAINT_MIN | 1, 3, 1, 0];
        let mut sa = vec![0; t.len()];
        let mut buckets = vec![0; 2 * 4];
        let m = count_and_gather_compacted_lms_suffixes_32s_2k_nofs_omp(
            &t,
            &mut sa,
            t.len() as SaSint,
            4,
            &mut buckets,
            2,
        );
        assert!(m >= 0);
        assert_eq!(buckets.iter().sum::<SaSint>(), t.len() as SaSint);
    }

    #[test]
    fn count_and_gather_lms_suffixes_32s_nofs_omp_uses_large_input_paths() {
        let n = 65_600usize;
        let k = 257usize;
        let text: Vec<SaSint> = (0..n)
            .map(|i| 1 + ((i * 37 + i / 17) % (k - 1)) as SaSint)
            .collect();

        let mut sa_threaded = vec![-99; n];
        let mut sa_scalar = vec![-99; n];
        let mut buckets_threaded = vec![0; 4 * k];
        let mut buckets_scalar = vec![0; 4 * k];
        let m_threaded = count_and_gather_lms_suffixes_32s_4k_nofs_omp(
            &text,
            &mut sa_threaded,
            n as SaSint,
            k as SaSint,
            &mut buckets_threaded,
            4,
        );
        let m_scalar = count_and_gather_lms_suffixes_32s_4k(
            &text,
            &mut sa_scalar,
            n as SaSint,
            k as SaSint,
            &mut buckets_scalar,
            0,
            n as FastSint,
        );
        assert_eq!(m_threaded, m_scalar);
        assert_eq!(
            &sa_threaded[n - m_threaded as usize..],
            &sa_scalar[n - m_scalar as usize..]
        );
        assert_eq!(buckets_threaded, buckets_scalar);

        let mut sa_threaded = vec![-99; n];
        let mut sa_scalar = vec![-99; n];
        let mut buckets_threaded = vec![0; 2 * k];
        let mut buckets_scalar = vec![0; 2 * k];
        let m_threaded = count_and_gather_lms_suffixes_32s_2k_nofs_omp(
            &text,
            &mut sa_threaded,
            n as SaSint,
            k as SaSint,
            &mut buckets_threaded,
            4,
        );
        let m_scalar = count_and_gather_lms_suffixes_32s_2k(
            &text,
            &mut sa_scalar,
            n as SaSint,
            k as SaSint,
            &mut buckets_scalar,
            0,
            n as FastSint,
        );
        assert_eq!(m_threaded, m_scalar);
        assert_eq!(
            &sa_threaded[n - m_threaded as usize..],
            &sa_scalar[n - m_scalar as usize..]
        );
        assert_eq!(buckets_threaded, buckets_scalar);
    }

    #[test]
    fn count_and_gather_lms_suffixes_32s_fs_omp_uses_large_input_paths() {
        let n = 65_600usize;
        let k = 257usize;
        let text: Vec<SaSint> = (0..n)
            .map(|i| 1 + ((i * 37 + i / 17) % (k - 1)) as SaSint)
            .collect();
        let mut thread_state = alloc_thread_state(4).unwrap();

        let mut sa_threaded = vec![-99; n];
        let mut sa_scalar = vec![-99; n];
        let mut buckets_threaded = vec![0; 4 * k];
        let mut buckets_scalar = vec![0; 4 * k];
        let m_threaded = count_and_gather_lms_suffixes_32s_4k_fs_omp(
            &text,
            &mut sa_threaded,
            n as SaSint,
            k as SaSint,
            &mut buckets_threaded,
            0,
            4,
            &mut thread_state,
        );
        let m_scalar = count_and_gather_lms_suffixes_32s_4k(
            &text,
            &mut sa_scalar,
            n as SaSint,
            k as SaSint,
            &mut buckets_scalar,
            0,
            n as FastSint,
        );
        assert_eq!(m_threaded, m_scalar);
        assert_eq!(
            &sa_threaded[n - m_threaded as usize..],
            &sa_scalar[n - m_scalar as usize..]
        );
        assert_eq!(buckets_threaded, buckets_scalar);

        let mut sa_threaded = vec![-99; n];
        let mut sa_scalar = vec![-99; n];
        let mut buckets_threaded = vec![0; 2 * k];
        let mut buckets_scalar = vec![0; 2 * k];
        let m_threaded = count_and_gather_lms_suffixes_32s_2k_fs_omp(
            &text,
            &mut sa_threaded,
            n as SaSint,
            k as SaSint,
            &mut buckets_threaded,
            0,
            4,
            &mut thread_state,
        );
        let m_scalar = count_and_gather_lms_suffixes_32s_2k(
            &text,
            &mut sa_scalar,
            n as SaSint,
            k as SaSint,
            &mut buckets_scalar,
            0,
            n as FastSint,
        );
        assert_eq!(m_threaded, m_scalar);
        assert_eq!(
            &sa_threaded[n - m_threaded as usize..],
            &sa_scalar[n - m_scalar as usize..]
        );
        assert_eq!(buckets_threaded, buckets_scalar);
    }

    #[test]
    fn count_and_gather_compacted_lms_suffixes_32s_nofs_omp_uses_large_input_path() {
        let n = 65_600usize;
        let k = 257usize;
        let text: Vec<SaSint> = (0..n)
            .map(|i| {
                let value = 1 + ((i * 37 + i / 17) % (k - 1)) as SaSint;
                if i % 19 == 0 {
                    value | SAINT_MIN
                } else {
                    value
                }
            })
            .collect();

        let mut sa_threaded = vec![-99; n];
        let mut sa_split = vec![-99; n];
        let mut buckets_threaded = vec![0; 2 * k];
        let mut buckets_split = vec![0; 2 * k];
        let m_threaded = count_and_gather_compacted_lms_suffixes_32s_2k_nofs_omp(
            &text,
            &mut sa_threaded,
            n as SaSint,
            k as SaSint,
            &mut buckets_threaded,
            4,
        );
        count_compacted_lms_suffixes_32s_2k(&text, n as SaSint, k as SaSint, &mut buckets_split);
        let m_split = gather_compacted_lms_suffixes_32s(&text, &mut sa_split, n as SaSint);

        assert_eq!(m_threaded, m_split);
        assert_eq!(
            &sa_threaded[n - m_threaded as usize..],
            &sa_split[n - m_split as usize..]
        );
        assert_eq!(buckets_threaded, buckets_split);
    }

    #[test]
    fn count_and_gather_compacted_lms_suffixes_32s_fs_omp_uses_large_input_path() {
        let n = 65_600usize;
        let k = 257usize;
        let text: Vec<SaSint> = (0..n)
            .map(|i| {
                let value = 1 + ((i * 37 + i / 17) % (k - 1)) as SaSint;
                if i % 19 == 0 {
                    value | SAINT_MIN
                } else {
                    value
                }
            })
            .collect();

        let mut sa_threaded = vec![-99; 2 * n];
        let mut sa_scalar = vec![-99; n];
        let mut buckets_threaded = vec![0; 2 * k];
        let mut buckets_scalar = vec![0; 2 * k];
        let mut thread_state = alloc_thread_state(4).unwrap();
        count_and_gather_compacted_lms_suffixes_32s_2k_fs_omp(
            &text,
            &mut sa_threaded,
            n as SaSint,
            k as SaSint,
            &mut buckets_threaded,
            0,
            4,
            &mut thread_state,
        );
        let m_scalar = count_and_gather_compacted_lms_suffixes_32s_2k(
            &text,
            &mut sa_scalar,
            n as SaSint,
            k as SaSint,
            &mut buckets_scalar,
            0,
            n as FastSint,
        );

        assert_eq!(
            &sa_threaded[n - m_scalar as usize..n],
            &sa_scalar[n - m_scalar as usize..]
        );
        assert_eq!(buckets_threaded, buckets_scalar);
    }

    #[test]
    fn accumulate_counts_helpers_match_prefix_bucket_addition() {
        let mut bucket00 = vec![4, 5, 6];
        let bucket01 = vec![1, 2, 3];
        let bucket02 = vec![7, 8, 9];
        let bucket03 = vec![10, 11, 12];
        let bucket04 = vec![13, 14, 15];
        let bucket05 = vec![16, 17, 18];
        let bucket06 = vec![19, 20, 21];
        let bucket07 = vec![22, 23, 24];
        let bucket08 = vec![25, 26, 27];

        accumulate_counts_s32_2(&mut bucket00, &bucket01);
        assert_eq!(bucket00, vec![5, 7, 9]);

        accumulate_counts_s32_3(&mut bucket00, &bucket01, &bucket02);
        assert_eq!(bucket00, vec![13, 17, 21]);

        accumulate_counts_s32_4(&mut bucket00, &bucket01, &bucket02, &bucket03);
        assert_eq!(bucket00, vec![31, 38, 45]);

        accumulate_counts_s32_5(&mut bucket00, &bucket01, &bucket02, &bucket03, &bucket04);
        assert_eq!(bucket00, vec![62, 73, 84]);

        accumulate_counts_s32_6(
            &mut bucket00,
            &bucket01,
            &bucket02,
            &bucket03,
            &bucket04,
            &bucket05,
        );
        assert_eq!(bucket00, vec![109, 125, 141]);

        accumulate_counts_s32_7(
            &mut bucket00,
            &bucket01,
            &bucket02,
            &bucket03,
            &bucket04,
            &bucket05,
            &bucket06,
        );
        assert_eq!(bucket00, vec![175, 197, 219]);

        accumulate_counts_s32_8(
            &mut bucket00,
            &bucket01,
            &bucket02,
            &bucket03,
            &bucket04,
            &bucket05,
            &bucket06,
            &bucket07,
        );
        assert_eq!(bucket00, vec![263, 292, 321]);

        accumulate_counts_s32_9(
            &mut bucket00,
            &bucket01,
            &bucket02,
            &bucket03,
            &bucket04,
            &bucket05,
            &bucket06,
            &bucket07,
            &bucket08,
        );
        assert_eq!(bucket00, vec![376, 413, 450]);
    }

    #[test]
    fn accumulate_counts_s32_matches_c_dispatch_for_small_bucket_counts() {
        let mut buckets = vec![1, 2, 3, 4, 5, 6, 7, 8];
        // SAFETY: this test owns the full workspace.
        unsafe { accumulate_counts_s32(&SyncMutPtr::new(&mut buckets), 0, 2, 2, 4) };
        assert_eq!(buckets, vec![1, 2, 3, 4, 5, 6, 16, 20]);
    }

    #[test]
    fn accumulate_counts_s32_matches_c_dispatch_for_nine_buckets() {
        let mut buckets = vec![
            1, 10, 2, 20, 3, 30, 4, 40, 5, 50, 6, 60, 7, 70, 8, 80, 9, 90,
        ];
        // SAFETY: this test owns the full workspace.
        unsafe { accumulate_counts_s32(&SyncMutPtr::new(&mut buckets), 0, 2, 2, 9) };
        assert_eq!(
            buckets,
            vec![1, 10, 2, 20, 3, 30, 4, 40, 5, 50, 6, 60, 7, 70, 8, 80, 45, 450]
        );
    }

    #[test]
    fn accumulate_counts_s32_matches_c_chunked_nine_then_tail_behavior() {
        let mut buckets = (1..=11).collect::<Vec<SaSint>>();
        // SAFETY: this test owns the full workspace.
        unsafe { accumulate_counts_s32(&SyncMutPtr::new(&mut buckets), 0, 1, 1, 11) };
        assert_eq!(buckets, vec![1, 2, 3, 4, 5, 6, 7, 8, 45, 10, 66]);
    }

    fn deterministic_large_input(seed: u64, len: usize, alphabet: u32) -> Vec<u8> {
        let mut rng = seed | 1;
        (0..len)
            .map(|_| {
                rng = rng.wrapping_add(0x9e3779b97f4a7c15);
                let mut z = rng;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                z ^= z >> 31;
                (z % u64::from(alphabet)) as u8
            })
            .collect()
    }

    /// `threads>1` must hit the parallel branch (n>=65_536) and produce the
    /// exact same suffix array as the single-thread path. Regression test for
    /// the OMP-to-rayon port.
    #[test]
    fn libsais_omp_threads_2_matches_single_thread_on_large_input() {
        let text = deterministic_large_input(0xC0FFEE, 200_000, 4);
        let mut sa_single = vec![0 as SaSint; text.len() + 1];
        let mut sa_omp = vec![0 as SaSint; text.len() + 1];
        assert_eq!(libsais(&text, &mut sa_single, 0, None), 0);
        assert_eq!(libsais_omp(&text, &mut sa_omp, 0, None, 2), 0);
        assert_eq!(sa_single, sa_omp, "threads=2 SA must match threads=1 SA");
    }

    #[test]
    fn libsais_omp_threads_4_matches_single_thread_on_large_input() {
        let text = deterministic_large_input(0xBADF00D, 250_000, 8);
        let mut sa_single = vec![0 as SaSint; text.len() + 1];
        let mut sa_omp = vec![0 as SaSint; text.len() + 1];
        assert_eq!(libsais(&text, &mut sa_single, 0, None), 0);
        assert_eq!(libsais_omp(&text, &mut sa_omp, 0, None, 4), 0);
        assert_eq!(sa_single, sa_omp, "threads=4 SA must match threads=1 SA");
    }

    #[cfg(feature = "upstream-c")]
    #[test]
    fn libsais_omp_threads_4_matches_upstream_c_on_dna_input() {
        let text = deterministic_large_input(0xD1A5_D1A5, 128_000, 5);
        let mut rust_sa = vec![0 as SaSint; text.len()];
        let mut c_sa = vec![0 as SaSint; text.len()];

        assert_eq!(libsais_omp(&text, &mut rust_sa, 0, None, 4), 0);
        assert_eq!(libsais_upstream_c_omp(&text, &mut c_sa, 0, None, 4), 0);
        assert_eq!(rust_sa, c_sa, "threads=4 DNA SA must match upstream C");
    }

    /// Guard against the README's "futex deadlock when called from inside a
    /// host rayon pool" regression. The crate must not build a nested rayon
    /// pool — `run_rayon_with_threads` checks `current_thread_index()` and
    /// reuses the ambient pool in that case.
    #[test]
    fn libsais_omp_does_not_deadlock_when_invoked_from_rayon_worker() {
        use rayon::prelude::*;
        let text = deterministic_large_input(0x5EED, 100_000, 4);
        let inputs: Vec<&[u8]> = vec![&text, &text, &text, &text];
        let results: Vec<SaSint> = inputs
            .par_iter()
            .map(|t| {
                let mut sa = vec![0 as SaSint; t.len() + 1];
                libsais_omp(t, &mut sa, 0, None, 4)
            })
            .collect();
        assert!(results.iter().all(|&rc| rc == 0));
    }
}
/// Thread-count identity and pool-nesting tests for the `*_omp` entry points.
///
/// Deliberately gated on `test` alone, not on `upstream-c`: these check the
/// parallel paths against this crate's own serial paths, so they must stay
/// runnable on a machine with no C toolchain.
#[cfg(test)]
mod omp_scaling_tests {
    // A reduced problem with repeated LMS names exercises recursive workspace.
    const RECURSIVE_TEXT: [u8; 73] = [
        2, 53, 245, 195, 38, 139, 18, 22, 2, 53, 245, 195, 38, 139, 18, 23, 17, 33, 42, 226, 20,
        70, 43, 34, 81, 48, 143, 213, 226, 20, 70, 43, 34, 81, 48, 143, 213, 136, 23, 17, 33, 42,
        226, 20, 70, 43, 34, 81, 48, 143, 213, 226, 20, 70, 43, 34, 81, 48, 143, 213, 136, 163, 0,
        76, 9, 136, 163, 0, 49, 9, 5, 75, 239,
    ];

    fn reference_suffix_array(text: &[u8]) -> Vec<i32> {
        let mut expected: Vec<i32> = (0..text.len() as i32).collect();
        expected.sort_by(|&l, &r| text[l as usize..].cmp(&text[r as usize..]));
        expected
    }

    #[test]
    fn wide_integer_leaf_reuses_free_space_for_final_counts() {
        let n = 65_536;
        let k = 24_577;
        let mut state = 17u32;
        let text: Vec<i32> = (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 8) % k as u32) as i32
            })
            .collect();
        let mut expected: Vec<i32> = (0..n as i32).collect();
        expected.sort_unstable_by(|&a, &b| text[a as usize..].cmp(&text[b as usize..]));
        for fs in [6 * k, 9 * k] {
            let mut input = text.clone();
            let mut sa = vec![-1; n + fs];
            assert_eq!(
                crate::libsais_int(&mut input, &mut sa, k as i32, fs as i32),
                0
            );
            assert_eq!(&sa[..n], expected);
            assert_eq!(input, text);
        }
    }

    #[test]
    fn libsais_recursive_workspace_is_disjoint_from_text() {
        let text = RECURSIVE_TEXT;
        let expected = reference_suffix_array(&text);
        let expected64: Vec<_> = expected.iter().copied().map(i64::from).collect();
        for fs in [0, 22, 256] {
            let mut sa = vec![0; text.len() + fs];
            assert_eq!(crate::libsais(&text, &mut sa, fs as i32, None), 0);
            assert_eq!(&sa[..text.len()], expected.as_slice(), "fs={fs}");

            let mut sa64 = vec![0; text.len() + fs];
            let mut text64 = text.map(i64::from);
            assert_eq!(
                crate::libsais64::libsais64_long(&mut text64, &mut sa64, 256, fs as i64),
                0
            );
            assert_eq!(&sa64[..text.len()], expected64.as_slice(), "64-bit fs={fs}");
        }
    }

    #[test]
    fn libsais16_recursive_workspaces_are_disjoint_from_text() {
        let text = RECURSIVE_TEXT;
        let text16 = text.map(u16::from);
        let expected = reference_suffix_array(&text);
        let expected64: Vec<_> = expected.iter().copied().map(i64::from).collect();
        for fs in [0, 22, 256] {
            let mut sa16 = vec![0; text.len() + fs];
            assert_eq!(crate::libsais16(&text16, &mut sa16, fs as i32, None), 0);
            assert_eq!(&sa16[..text.len()], expected.as_slice(), "16-bit fs={fs}");

            let mut sa64 = vec![0; text.len() + fs];
            assert_eq!(crate::libsais16x64(&text16, &mut sa64, fs as i64, None), 0);
            assert_eq!(&sa64[..text.len()], expected64.as_slice(), "16x64 fs={fs}");
        }
    }

    #[test]
    fn parallel_inverse_bwt_decodes_disjoint_output_blocks() {
        let text = b"banana bandana bananas and bands";
        let mut transformed = [0; 32];
        let mut result = [0; 32];
        let mut workspace = [0; 32];
        let mut samples = [0; 4];
        assert_eq!(
            crate::libsais_bwt_aux(
                text,
                &mut transformed,
                &mut workspace,
                0,
                None,
                8,
                &mut samples
            ),
            0
        );
        assert_eq!(
            crate::libsais_unbwt_aux_omp(
                &transformed,
                &mut result,
                &mut workspace,
                None,
                8,
                &samples,
                2
            ),
            0
        );
        assert_eq!(&result, text);
    }

    /// Repetitive small-alphabet text: the case libsais is built for, and the
    /// case where a mismerged per-thread bucket actually shows up.
    fn dna_like(n: usize, seed: u64) -> Vec<u8> {
        let mut state = seed | 1;
        (0..n)
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                // Long exact repeats every so often, which is what drives the
                // deeper recursion levels.
                if (i / 4096) % 3 == 0 {
                    (i % 4) as u8
                } else {
                    (state >> 33) as u8 & 3
                }
            })
            .collect()
    }

    const THREAD_COUNTS: [i32; 3] = [4, 8, 16];

    #[test]
    fn libsais_omp_thread_sweep_matches_single_thread_on_large_input() {
        let text = dna_like(4_000_000, 0x2545_F491_4F6C_DD1D);
        let mut expected = vec![0i32; text.len()];
        assert_eq!(crate::libsais(&text, &mut expected, 0, None), 0);

        for threads in THREAD_COUNTS {
            let mut sa = vec![0i32; text.len()];
            assert_eq!(crate::libsais_omp(&text, &mut sa, 0, None, threads), 0);
            assert_eq!(sa, expected, "libsais_omp diverged at {threads} threads");
        }
    }

    #[test]
    fn libsais64_omp_thread_sweep_matches_single_thread_on_large_input() {
        let text = dna_like(4_000_000, 0x9E37_79B9_7F4A_7C15);
        let mut expected = vec![0i64; text.len()];
        assert_eq!(
            crate::libsais64::libsais64(&text, &mut expected, 0, None),
            0
        );

        for threads in THREAD_COUNTS {
            let mut sa = vec![0i64; text.len()];
            assert_eq!(
                crate::libsais64::libsais64_omp(&text, &mut sa, 0, None, threads as i64),
                0
            );
            assert_eq!(sa, expected, "libsais64_omp diverged at {threads} threads");
        }
    }

    /// Full-scale identity check on a real 10 to 100 MB genome.
    ///
    /// Ignored by default: it needs an input prepared by
    /// `tools/prepare_chr21.sh` and pointed at by `LIBSAIS_BENCH_INPUT`. Skips
    /// cleanly when absent so `cargo test -- --ignored` still runs elsewhere.
    #[test]
    #[ignore = "needs LIBSAIS_BENCH_INPUT, see tools/prepare_chr21.sh"]
    fn libsais64_omp_thread_sweep_matches_single_thread_on_genome_scale_input() {
        let Ok(path) = std::env::var("LIBSAIS_BENCH_INPUT") else {
            eprintln!("LIBSAIS_BENCH_INPUT unset, skipping");
            return;
        };
        let Ok(text) = std::fs::read(&path) else {
            eprintln!("{path} unreadable, skipping");
            return;
        };
        assert!(
            text.len() >= 10_000_000,
            "genome-scale input must be at least 10 MB, got {}",
            text.len()
        );

        let mut expected = vec![0i64; text.len()];
        assert_eq!(
            crate::libsais64::libsais64(&text, &mut expected, 0, None),
            0
        );

        for threads in THREAD_COUNTS {
            let mut sa = vec![0i64; text.len()];
            assert_eq!(
                crate::libsais64::libsais64_omp(&text, &mut sa, 0, None, threads as i64),
                0
            );
            assert_eq!(sa, expected, "diverged at {threads} threads on {path}");
        }
    }

    /// The requested thread count must win over an ambient pool, and installing
    /// into a foreign pool must not deadlock at any outer size.
    #[test]
    fn omp_honours_requested_threads_inside_a_foreign_pool() {
        for outer_threads in [1usize, 2, 16] {
            let outer = rayon::ThreadPoolBuilder::new()
                .num_threads(outer_threads)
                .build()
                .expect("outer pool must build");
            for requested in [4usize, 8, 16] {
                let observed =
                    outer.install(|| crate::install_pool(requested, rayon::current_num_threads));
                assert_eq!(
                    observed, requested,
                    "outer={outer_threads} requested={requested}"
                );
            }
        }
    }

    #[test]
    fn install_pool_reuses_an_ambient_pool_of_matching_size() {
        let outer = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("outer pool must build");
        let (inner_id, outer_id) = outer.install(|| {
            let outer_id = rayon::current_thread_index();
            let inner_id = crate::install_pool(4, rayon::current_thread_index);
            (inner_id, outer_id)
        });
        assert_eq!(
            inner_id, outer_id,
            "a matching ambient pool must be reused, not rebuilt"
        );
    }

    #[test]
    fn libsais_omp_matches_serial_when_called_from_inside_a_rayon_pool() {
        let text = dna_like(400_000, 0xDEAD_BEEF_CAFE_1234);
        let mut expected = vec![0i32; text.len()];
        assert_eq!(crate::libsais(&text, &mut expected, 0, None), 0);

        for outer_threads in [1usize, 2, 16] {
            let outer = rayon::ThreadPoolBuilder::new()
                .num_threads(outer_threads)
                .build()
                .expect("outer pool must build");
            for threads in THREAD_COUNTS {
                let mut sa = vec![0i32; text.len()];
                let rc = outer.install(|| crate::libsais_omp(&text, &mut sa, 0, None, threads));
                assert_eq!(rc, 0, "outer={outer_threads} inner={threads}");
                assert_eq!(sa, expected, "outer={outer_threads} inner={threads}");
            }
        }
    }

    /// End-to-end correctness against a sort-based reference, at sizes that
    /// straddle the point where the induce scans switch from their tail loop to
    /// their unrolled, prefetching loop (`prefetch_distance + 1`, so 65). That
    /// unrolled loop reads past the cursor without a bounds check, and every
    /// other end-to-end test in this crate is gated behind `upstream-c` and so
    /// never runs in CI. Small enough to run under Miri.
    #[test]
    fn libsais_matches_a_sort_based_reference_on_small_texts() {
        fn reference(text: &[u8]) -> Vec<i32> {
            let mut sa: Vec<i32> = (0..text.len() as i32).collect();
            sa.sort_by(|&l, &r| text[l as usize..].cmp(&text[r as usize..]));
            sa
        }

        for n in 0..300usize {
            let text = dna_like(n, 0x1234_5678_9ABC_DEF0);
            let mut sa = vec![0i32; n];
            assert_eq!(crate::libsais(&text, &mut sa, 0, None), 0, "n={n}");
            assert_eq!(sa, reference(&text), "n={n}");
        }
    }

    /// `renumber_lms_suffixes_8u` primes the cache by reading
    /// `prefetch_distance` elements past the cursor, so its unrolled loop has to
    /// stop exactly that far from the end of the block. The distance and the
    /// bound used to be written independently, one as a named binding and one as
    /// a literal `64`, so raising the distance panicked with an out-of-bounds
    /// index instead of prefetching further ahead. Sweeping the block size
    /// across the guard boundary pins the two together.
    #[test]
    fn renumber_lms_suffixes_8u_stays_in_bounds_across_the_prefetch_guard() {
        for m in 1..300usize {
            // The first half holds LMS entries whose payload `(p & MAX) >> 1`
            // indexes the second half; a negative entry starts a new name.
            let mut sa = vec![0i32; 2 * m];
            for (k, slot) in sa[..m].iter_mut().enumerate() {
                let d = (m - 1 - k) as i32;
                *slot = (d << 1) | if k % 3 == 0 { crate::SAINT_MIN } else { 0 };
            }

            let mut expected = vec![0i32; m];
            let mut expected_name = 0;
            for k in 0..m {
                let p = sa[k];
                let d = ((p & crate::SAINT_MAX) >> 1) as usize;
                expected[d] = expected_name | crate::SAINT_MIN;
                expected_name += i32::from(p < 0);
            }

            let name = unsafe {
                crate::renumber_lms_suffixes_8u(
                    &crate::SyncMutPtr::new(&mut sa),
                    m as i32,
                    0,
                    0,
                    m as isize,
                )
            };

            assert_eq!(name, expected_name, "m={m}");
            assert_eq!(&sa[m..], &expected[..], "m={m}");
        }
    }
}
