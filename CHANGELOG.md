# Changelog

## 0.4.0 (2027-01-02)

* Fix a panic on short valid texts in the byte functions. In texts of length
  4k + 1 where every second symbol is a local minimum, such as `CACAC`, the
  scan for LMS suffixes read the first four symbols twice. Present since the
  first version.
* Fix panics in the multithreaded 16-bit functions for texts of 65,536
  symbols or more, and in the 16-bit integer functions for texts shorter than
  seven symbols. The 16-bit modules no longer have their own integer code but
  share that of the 8-bit ones, which also makes them faster.
* Fix a panic in the multithreaded BWT with auxiliary indexes when one symbol
  fills the worker caches, and truncation of 64-bit alphabet sizes above 2^31.
* Fix overlapping mutable slices in the recursion, found with Miri.
* The parallel PLCP functions are safe again. They check each suffix as they
  write, and return -1 if one is out of range or occurs twice. This check and
  that of the LCP functions are now part of the main loop, so that they no
  longer need a pass or memory of their own.
* Return -1 instead of panicking for texts that are too long for the index
  type, and for short buffers in the 16-bit BWT with auxiliary indexes.
* The parallel PLCP, LCP and inverse BWT functions use only the requested
  number of threads. The 64-bit BWT and integer functions sort in the memory
  of the caller instead of allocating their own.
* Check the bounds of all writes that workers make to shared arrays.
* Test all public functions against their definitions, without the C library
  (`tests/definitions.rs`).

* Track filled byte buckets during reverse suffix sorting to skip a
  clearing pass. For blocks of bytes in 0..=3, count symbol and type
  combinations with POPCNT on x86-64 when available.
* Reuse integer histograms in spare workspace when the reduced alphabet
  is wide and all names are unique. Prefetch name and text positions
  during renumbering. Place final integer suffixes directly from the
  active cache entries.

* Resolve independent groups of tied suffixes in parallel. Use smaller
  blocks for integer induction and compact names directly into the
  output when space permits. The overlapping path now scans backwards
  in place, removing a temporary copy of half the reduced input.

* Resolve sparse ties before recursing in the 32-bit core. Skip inactive
  cache entries during final induction and share the forward and reverse
  scan logic. Gather byte suffixes into disjoint output slices while
  clearing the workspace in parallel.

* Speed up parallel induction by checking groups of suffix slots and
  using bucket heads to find long blocks. Prefetch symbols during
  recursive sorting and merge worker counts directly into the last row.
  Widen packed indexes in parallel for large 64-bit outputs. Count
  only newly built Rayon pools in the developer profiler.
* Fix parallel reverse placement when a worker has only one or two
  suffixes to write. Present in 0.2.4 and 0.3.0, where it can also write
  outside of the array. The previous loop could consume stale cache entries
  and corrupt the suffix array. Workers now place only their counted
  entries into disjoint bucket ranges.
* Speed up byte suffix sorting with four-position scans, recursive bucket
  prefetching and x86-64 SSE2 classification of 64 comparisons at a time.
  Add an 8 MiB workload to the Rust/C benchmark.
* Target libsais 2.12.3. Add all ten cyclic BWT and inverse functions,
  including context and threaded entry points. Cyclic primary rows start
  at zero. Existing suffix construction signatures are unchanged.
* Check short workspaces, out-of-range suffixes, inconsistent frequencies,
  invalid integer symbols and oversized 64-bit thread counts. Compact
  extremely sparse integer alphabets before allocating bucket storage.
* Reuse the caller's 64-bit workspace for 32-bit suffixes. Size byte
  sorter caches by workload, compare PLCP prefixes in 16-byte blocks,
  and write inverse BWT byte pairs in big-endian order on all targets.
* Update the development C probes for the new cache and thread arguments.

## 0.3.0 (2027-01-01)

### Changed

* Internal cache, bucket and induction helpers are crate-private. Contexts
  expose their constructors and operations while keeping scratch state private.
* The 32-bit and 64-bit parallel PLCP entry points are unsafe when supplied a
  raw suffix-array slice. Callers must establish that it is an in-bounds
  permutation before the parallel scatter.

### Fixed

* Cached suffix placement keeps its single pass and shares only raw destination
  pointers across workers. The cache and gather phases use disjoint worker
  ranges. Fixes the public helper boundary reported in
  [#7](https://github.com/henriksson-lab/libsais-rs/issues/7).
* Recursive input, working suffix-array ranges, and bucket borrows are disjoint.
  Parallel inverse BWT workers borrow only their own output range.

## 0.2.4

### Fixed

* Fixed undefined behavior reported by Miri Tree Borrows during suffix-array
  recursion ([#6](https://github.com/henriksson-lab/libsais-rs/issues/6)). The
  recursive text and workspace now use disjoint mutable slices, and recursive
  calls preserve the validity of pointers into the shared local bucket buffer.
* Added a regression test using the reported input with three workspace sizes.
  It passes Miri Tree Borrows and matches a reference suffix sort.

No public API changes.

## 0.2.3

No public API change. Every `pub` item, and every signature, is as in 0.2.2:
the `profile` module below is public only when its own developer-only feature is
enabled, so a default build adds nothing. One **behaviour** change is documented
first, because it is observable at runtime even though nothing breaks at compile
time.

### Changed, and it affects callers

**`threads` now wins over an ambient rayon pool.** Before this release, calling a
`*_omp` entry point from inside your own rayon pool silently ignored the
`threads` argument and ran on the ambient pool. Now `threads >= 1` gives exactly
that many workers in every case. `threads == 0` still means
`available_parallelism()`, and `threads < 0` is still an error.

An ambient pool that already has exactly `threads` workers is reused rather than
rebuilt, so that case costs nothing. The way this can surprise an existing
caller: with `threads == 0`, code running inside a deliberately small pool used
to get that pool's size and now gets the machine's.

### Performance

Everything below is measured against `main` **after** #1, not against 0.2.2, so
it is this release's own contribution rather than a re-count of that work.

1. **Software prefetch was x86-only.** `libsais_prefetchr` and
   `libsais_prefetchw` compiled to nothing on every non-x86_64 target, so on
   arm64 the port ran with no software prefetching at all while upstream emits
   `prfm` through `__builtin_prefetch`. libsais is a prefetch-driven algorithm
   and this was the whole of the remaining single-threaded gap: **2.01 s to
   1.35 s**. `core::arch::aarch64::_prefetch` is still unstable, so the
   instruction is emitted with inline asm. It is a hint: architecturally it
   cannot fault, cannot change registers or memory, and cannot alter results,
   only when a cache line arrives. **x86_64 is unaffected**, since that path
   already emitted prefetches.

2. **340 prefetch calls were dropped in translation.** An audit comparing every
   C function against its Rust counterpart found 86 functions where the C
   prefetches and the Rust does not. In three, the translator kept the index
   computation and discarded the call, leaving `let _prefetch_index = ...` bound
   to nothing. Restored for the twelve functions on the suffix-array hot path.
   The measured effect on top of #1 is small (1.35 s to 1.33 s), so this is
   worth having as a faithfulness fix rather than for the speed; the audit is
   the useful part, since the same divergence is waiting in the ~74 functions
   that are cold on this workload.

3. **The BWT and GSA final-scan block passes still ran serially.** #1 made the
   suffix-array final scans parallel but left four siblings running their
   per-thread work in plain `for` loops, serving `libsais_bwt_omp`,
   `libsais_bwt_aux_omp` and `libsais_gsa_omp`, which an SA benchmark cannot
   see. Same defect, same shape: above one thread they took the two-pass
   cache-based block path, which exists only to enable parallelism, and executed
   it serially. `libsais_bwt_omp` at 8 threads: **1.50 s to 1.09 s**.

4. **The pool was entered once per region rather than once per call.** #1's
   cache removes the thread spawn; this enters it once at the top of the call,
   worth about 2% at 8 threads. Separately, the serial entry points no longer
   touch rayon's global pool at all: every region ran its block loop as
   `(0..n).into_par_iter()` even at `n == 1`, so a pure-serial `libsais()` call
   had 17 OS threads on a 16-core machine and now has 1. That part does not
   change the clock.

80.2 MB of DNA (hg38 chr21 forward ++ reverse complement, alphabet `0..=3`),
Apple Mac16,5, arm64, 16 cores, macOS Darwin 25.6.0, `--release`, median of
three runs, serial baseline measured in the same process as every parallel run:

| path | serial | 4 threads | 8 threads | 16 threads |
|---|---|---|---|---|
| 0.2.2 | 1.94 s | 1.77 s | 1.68 s | 1.71 s |
| main after #1 | 2.01 s | 0.93 s | 0.71 s | 0.73 s |
| 0.2.3 | 1.31 s | 0.84 s | 0.67 s | 0.69 s |
| upstream C 2.10.4 | 1.21 s | 0.72 s | 0.60 s | 0.59 s |

Read that as: #1 did the parallel-scaling work, and this release is mostly the
single-threaded one. Against the C, 1.72x behind serially before this release
and about 1.08x after.

### Causes tested and rejected, each by measurement

* `-C target-cpu=native`: no change. This was never a vectorisation or
  compiler-flag difference.
* Bounds checks: replacing every index in the hottest induction loop with
  `get_unchecked` moved that phase 0.349 s to 0.351 s, i.e. nothing. The loop is
  memory-latency bound and the compare-and-branch hides behind the cache misses.
  **This is why nothing here adds `unsafe` beyond the existing `SyncMutPtr`
  pattern: on this workload that constraint costs nothing measurable.**
* The 64-bit wrapper's zeroed allocation and element-wise copy back: 11 ms, not
  the ~100 ms a sampling profile suggested; it was misattributing inlined
  callees.
* Prefetches are not unconditionally good: adding them to the block-gather and
  block-prepare helpers measured *worse* and was reverted.
* The 1k recursion branch's zeroing `vec![0; k]`, where the C mallocs without
  zeroing: a real divergence, but dead code on this input.

### Added

* `examples/scaling_report.rs`, which prints the table above and asserts
  bit-identity against a serial baseline measured in the same process.
* `tools/prepare_chr21.sh`, which prepares the benchmark input.
* A developer-only `profile` feature with per-phase wall-clock time and a rayon
  pool-construction count. Time is attributed exclusively, so a phase is never
  charged for time inside a nested phase and the phases sum to the run. No-op
  without the feature.
* Bit-identity thread sweeps at 4, 8 and 16 threads for `libsais_omp` and
  `libsais64_omp`, an `#[ignore]`d genome-scale sweep driven by
  `LIBSAIS_BENCH_INPUT`, and tests that the requested thread count is honoured
  inside foreign rayon pools of size 1, 2 and 16 without deadlock.

### Fixed

* The `upstream-c` developer feature now builds under Apple clang against the
  LLVM OpenMP runtime (`brew install libomp`, or set `LIBOMP_PREFIX`). It
  previously assumed GCC and `libgomp`, which meant the entire test suite, gated
  on that feature, could not run on macOS at all.
