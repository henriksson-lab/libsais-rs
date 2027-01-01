# libsais-rs

`libsais-rs` is a Rust translation of [`IlyaGrebnov/libsais`](https://github.com/IlyaGrebnov/libsais) for suffix array construction and related transforms.

The current development version targets [libsais 2.12.3](https://github.com/IlyaGrebnov/libsais/tree/9dfb327003f4fd62a649ff31e5538e7f7b734cba).
See [implementation differences](DEVIATIONS.md) and [upstream review](UPSTREAM_BUGS.md).

* 2027-01-01 — Audit of the whole code. **Do not use earlier versions.** With several threads they can return a wrong suffix array or corrupt memory on valid texts. They also panic on some short texts such as `CACAC`, and on 16-bit texts of 65,536 symbols or more with several threads. Fixed in 0.4.0 (unreleased), which also makes the 16-bit functions faster. See the [changelog](CHANGELOG.md).
* 2027-01-01 — **0.4.0 (unreleased)** adds cyclic BWT, reuses 64-bit suffix-array storage for smaller indexes, and checks integer alphabets, transform frequencies and worker counts. See [performance](#performance) for the faster byte sorter.
* **0.3.0 (unreleased)** fixes unsafe cache placement and mutable aliasing in threaded and recursive code. The placement loop still runs in one pass. See the [changelog](CHANGELOG.md#030-unreleased) and [issue #7](https://github.com/henriksson-lab/libsais-rs/issues/7).
* 2026-11-18: 0.2.4 fixes mutable aliasing during suffix-array recursion reported by Miri Tree Borrows ([#6](https://github.com/henriksson-lab/libsais-rs/issues/6)).
* 2026-08-01: Added CI
* 2026-05-17: parallelization audit, work on 64bit. Appears to be functional
* 2026-05-15: Feature complete and seemingly tested
* 2026-04-24: Appears to be a functional translation on par with speed. More testing needed, compare with original version before you consider swapping it out

## This is an LLM-mediated faithful translation, not the original code

* You can [see how we approach translations here](https://github.com/henriksson-lab/rustification)
* In short, we mostly agree with [this manifesto](https://rewrites.bio/)
* **Check the original GitHub pages for information about the package**. This README is kept sparse on purpose. It is not meant to be the primary source of information.
* Translations are not endorsed by the original authors unless otherwise noted. **Do not send bug
  reports to the original developers**. Use the Rust translation GitHub issues page instead.
* If this is scientific code and you use it for your research:
  * Please cite the original authors
  * Behavior is not guaranteed to be the same as the original version. Be sure to specify the git commit hash of the Rust translation
  * If you like our translations, feel free to also cite [our preprint](https://doi.org/10.48550/arXiv.2608.13029)

## Usage

```toml
[dependencies]
libsais-rs = { git = "https://github.com/henriksson-lab/libsais-rs" }
```

```rust
use libsais_rs::{libsais, SaSint};

fn main() {
    let text = b"banana";
    let mut sa = vec![0 as SaSint; text.len()];

    let rc = libsais(text, &mut sa, 0, None);
    assert_eq!(rc, 0, "libsais failed with status {rc}");

    println!("{sa:?}");
}
```

Notes:

- `sa.len()` must be at least `text.len() + fs`
- `fs` is extra scratch space made available at the tail of `sa`
- `freq`, when used, must have length at least `256`
- The 64-bit API is available as `libsais_rs::libsais64::libsais64` and uses `libsais_rs::SaSint64`.
- 16-bit input APIs are available under `libsais_rs::libsais16` and `libsais_rs::libsais16x64`.

### Cyclic BWT

Use `libsais_bwt_cyclic` and `libsais_unbwt_cyclic` for rotations without a
sentinel. The primary row is zero-based. Ordinary BWT keeps its existing
one-based convention for nonempty input.

```rust
use libsais_rs::{libsais_bwt_cyclic, libsais_unbwt_cyclic};

let input = b"banana";
let mut work = [0; 7];
let mut encoded = [0; 6];
let mut decoded = [0; 6];
let row = libsais_bwt_cyclic(input, &mut encoded, &mut work, 0, None);
assert_eq!(row, 3);
assert_eq!(&encoded, b"nnbaaa");
assert_eq!(libsais_unbwt_cyclic(&encoded, &mut decoded, &mut work, None, row), 0);
assert_eq!(&decoded, input);
```

## Development

`cargo test` checks all public functions against their definitions and needs no C compiler. Set `LIBSAIS_TEST_SECONDS` and `LIBSAIS_TEST_SEED` to run the random part longer and with other input.

The differential suite compares Rust results against the original C implementation. See [Using the `upstream-c` feature](#using-the-upstream-c-feature) below for the prerequisites, then:

```bash
cargo test --features upstream-c
```

Run the local Rust-vs-C benchmark example with:

```bash
cargo run --release --features upstream-c --example bench_vs_c
```

### Measuring a change

Wall-clock on a laptop is not precise enough for the optimisations that are
left. Repeated runs of the same binary on the same input move by roughly 8%
here, and the remaining wins in the induce and recursion phases are worth about
that much each. Three tools, in the order they are useful:

1. **Where the time goes, by phase.** Exact, and the number to quote:

   ```bash
   cargo run --release --features profile --example scaling_report -- <input> 8
   ```

2. **Where the time goes, by function.** [`tools/profile.sh`](tools/profile.sh)
   records a profile with [samply](https://github.com/mstange/samply) and prints
   self time per symbol. Note that it deliberately builds without cross-crate
   LTO: with `lto = "fat"` about 40% of samples land in an inlined `main` and
   attribution is useless.

   ```bash
   cargo install samply
   tools/profile.sh <input>
   ```

3. **Did this change do less work.** [`benches/induce.rs`](benches/induce.rs)
   counts instructions and cache misses under Callgrind, which is deterministic:
   same code, same input, same numbers on every run and every machine. Linux
   only, and the whole suite takes a few seconds.

   ```bash
   cargo install iai-callgrind-runner --version 0.16.1
   cargo bench --features bench --bench induce -- --save-baseline=before
   # ... make the change ...
   cargo bench --features bench --bench induce -- --baseline=before
   ```

   An instruction count answers "less work", not "faster". A prefetch that
   removes a stall adds an instruction and reads as a regression here while
   being a win in wall-clock, so read the cache-miss counters next to it and
   confirm end-to-end with 1.

### Historical arm64 profile

Self time on chr21 (80 MB, forward ++ reverse complement, serial, one arm64
machine), from `tools/profile.sh`:

| function | share |
| --- | --- |
| `final_sorting_scan_right_to_left_8u` | 15.8% |
| `final_sorting_scan_left_to_right_8u` | 12.6% |
| `final_sorting_scan_right_to_left_32s` | 7.8% |
| `partial_sorting_scan_right_to_left_8u` | 6.6% |
| `partial_sorting_scan_left_to_right_8u` | 6.1% |
| `final_sorting_scan_left_to_right_32s` | 6.1% |
| `partial_sorting_scan_*_32s_6k` | 6.1% |

**Induction is 61% of the program.** The `32s` entries are the same scans
running inside the recursion, which is why the recursion phase is 45% of
parallel time yet only scales 1.45x: it is mostly induction too, and there is no
separate recursion problem to solve.

Per phase, and this is the ceiling that matters (`profile` feature, chr21):

| phase | serial | 8 threads | speedup |
| --- | --- | --- | --- |
| count+gather LMS | 0.075 s | 0.014 s | 5.4x |
| radix sort LMS | 0.045 s | 0.013 s | 3.5x |
| induce partial order | 0.175 s | 0.097 s | 1.80x |
| renumber+gather LMS | 0.074 s | 0.019 s | 3.9x |
| recursion | 0.450 s | 0.310 s | 1.45x |
| gather+reconstruct LMS | 0.108 s | 0.020 s | 5.4x |
| induce final order | 0.357 s | 0.219 s | 1.63x |
| **total** | **1.285 s** | **0.691 s** | **1.87x** |

Recursion and the two induce phases are 91% of the parallel time. Driving the
other four phases to zero would take the total from 1.87x to 2.11x, so anything
outside those three is worth at most 10%.

### Things that were tried and did not work

Recorded so they are not retried blind.

- **Raising the assertion instead of using `get_unchecked`.** Establishing the
  block bound once and hoping the compiler would then elide the per-iteration
  bounds checks in the induce scans: +0.09% instructions, the cost of the
  assertion with none of the benefit.
- **`-C target-cpu=native` on aarch64.** 1.284 s against 1.285 s. These runs
  predate the x86-64 SSE2 classifier. The arm64 classifier remains scalar.
- **Transparent huge pages for the suffix array.** `MADV_HUGEPAGE` on a 305 MB
  suffix array, Linux arm64, eight paired rounds: median 1.603 s against 1.524 s
  for `MADV_NOHUGEPAGE`, slower in all eight. Measured inside a VM with nested
  paging, so treat it as "no evidence of a win here" rather than settled; worth
  redoing on bare metal. Note the crate cannot do this itself in any case, since
  the suffix array belongs to the caller.
- **Prefetch distance 32.** Serial chr21 1.366 s against 1.285 s at 64.
  Distance 128 is neutral. 64 stays.
- **The 32-bit entry point for its memory traffic.** `libsais` against
  `libsais64` on the same 80 MB input: 1.03x, inside the noise. The 32-bit path
  is worth choosing for its footprint (305 MB against 611 MB), not its speed.

## Using the `upstream-c` developer feature

The `upstream-c` Cargo feature builds the original C `libsais` alongside the Rust translation and exposes `libsais*_upstream_c*` wrappers around it. It is also what gates the differential test suite. **The upstream C source is not bundled in the crate**, so anyone — contributor or downstream user — who wants this feature must fetch it themselves.

Requirements:

1. The upstream C source at `./libsais/` next to `Cargo.toml`:

   ```bash
   git clone --depth 1 --branch v2.12.3 https://github.com/IlyaGrebnov/libsais.git libsais
   ```

2. GCC with OpenMP (`libgomp`). Other compilers/runtimes (clang/`libomp`, MSVC/`vcomp`) are not supported (let us know if this is a problem).

Practical consequence: the feature only works from a source checkout of this crate that has `./libsais/` populated. It is **not** usable as a regular opt-in feature from a `crates.io` dependency, because Cargo unpacks dependency crates into a location where you cannot inject the C tree. If you need the original C from a downstream project, depend on the upstream C library directly instead.

Default (no `upstream-c`) end users do not need GCC, OpenMP, or any C source — the default build is pure Rust + rayon.

## Threading

The byte-input suffix sort uses Rayon. A zero thread count selects
available parallelism. Negative counts and 64-bit counts above
`i32::MAX` return an error. For large explicit requests, the worker
limit is the greater of 64 and available parallelism to bound scratch
allocation. A matching ambient pool can be reused. The cyclic inverse
uses a serial rank walk even through the threaded entry point.

## Parallel scaling

On 2027-01-01 we ran the 80,177,238-byte chr21 fixture below on a shared
Intel Xeon Gold 6138 Linux host with CPU affinity 16–35. Each cell gives
the median wall time in seconds across three release runs. The 64-bit
Rust and C outputs matched the Rust serial suffix array in every run.

| Implementation | Serial | 4 threads | 8 threads | 16 threads |
| --- | ---: | ---: | ---: | ---: |
| Rust 0.4.0 | 4.21 | 1.96 | 1.49 | 1.41 |
| C 2.12.3 | 4.05 | 1.92 | 1.37 | 1.23 |

At eight threads Rust took 1.45–1.61 s and C took
1.31–1.55 s. Load on the shared machine varied across runs.

For a separate eight-thread comparison on CPUs 16–23, we ran three
pairs of builds and reversed their order in the middle pair. Median
time was 2.14 s at `14588ae` and 1.77 s with the latest changes.
The new build was faster in all three pairs. C took 1.58–1.82 s across
the six runs. All outputs matched.

The plain byte sorter tracks filled bucket ranges during reverse induction.
On x86-64 with POPCNT it counts occurrences of symbols 0–3 by suffix type
using bit masks when all 64 bytes in a block are in that range.
Integer sorting reuses saved counts on wide-alphabet leaves when the
workspace permits and places active entries directly in the final scan.

The byte sorter gathers suffixes directly into the tail while other
workers clear the prefix. It resolves sparse ties by comparing subsequent
names within a bounded work budget. On this fixture that lets the sorter
finish a level with 1,411,148 suffixes without further recursion.
Each worker processes complete groups of ties. With enough free space they
pack names directly into the final output ranges. Otherwise a backwards
scan handles overlap without cloning half the reduced input.
The final integer scan uses a 64-bit mask to skip inactive cache entries.
For 64-bit output, workers widen disjoint ranges of packed indexes in place.

To reproduce the table on Linux with the upstream checkout in place, run

```bash
bash tools/prepare_chr21.sh /tmp/libsais-bench
cargo build --release --example scaling_report --features upstream-c
for run in 1 2 3; do
    taskset -c 16-35 target/release/examples/scaling_report /tmp/libsais-bench/chr21.0123 4 8 16
done
```

### Historical Apple Silicon results

80.2 MB of DNA (hg38 chr21 forward ++ reverse complement, one byte per base over
`0..=3`, prepared by [`tools/prepare_chr21.sh`](tools/prepare_chr21.sh)). Apple
Mac16,5, arm64, 16 cores, macOS Darwin 25.6.0, `--release`. Median of three
runs; every run verifies the parallel suffix array against the serial one
produced in the same process.

| path | serial | 4 threads | 8 threads | 16 threads |
|---|---|---|---|---|
| 0.2.2 | 1.94 s | 1.77 s | 1.68 s | 1.71 s |
| after #1 | 2.01 s | 0.93 s | 0.71 s | 0.73 s |
| 0.2.3 | 1.31 s | 0.84 s | **0.67 s** | 0.69 s |
| upstream C 2.10.4 | 1.21 s | 0.72 s | 0.60 s | 0.59 s |

Reproduce with:

```bash
tools/prepare_chr21.sh /tmp/libsais-bench
cargo run --release --example scaling_report -- /tmp/libsais-bench/chr21.0123 4 8 16
```

Add `--features upstream-c` for the C rows and `--features profile` for a
per-phase breakdown.

Two caveats. The single-threaded gain is arm64-specific: it comes from restoring
software prefetches that were only ever emitted on x86_64, so on x86_64 that
path was already correct and this changes nothing there. And 16 threads is no
faster than 8 on this machine, which has 12 performance and 4 efficiency cores.

## Performance

The single-threaded [benchmark](examples/bench_vs_c.rs) checks the entire
suffix array against C before timing each workload. These are medians of
three release runs of `c18ee8e` on CPU 10 of the shared Xeon host above on 2027-01-01.
Rust used the default x86-64 target and GCC used `-march=native`. Times are
milliseconds per construction with 32-bit indexes and no extra workspace.
Ratios divide the median Rust time by the median C time. The README input
comes from the same commit.

| Input | Rust 0.4.0 | C 2.12.3 | Rust / C | Rust peak KiB | C peak KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `README.md` | 0.595 | 0.406 | 1.47x | 2,560 | 2,240 |
| `libsais/src/libsais.c` | 23.175 | 17.930 | 1.29x | 6,400 | 6,080 |
| `generated/mixed-1MiB` | 32.706 | 23.679 | 1.38x | 7,680 | 7,360 |
| `generated/mixed-8MiB` | 299.962 | 247.239 | 1.21x | 43,520 | 43,200 |

Reproduce the single-thread measurements with

```bash
cargo build --release --features upstream-c --example bench_vs_c
for run in 1 2 3; do taskset -c 10 target/release/examples/bench_vs_c; done
```

Timings vary with machine, compiler and system load. RSS is measured as Linux `VmHWM` from separate child processes for the Rust and C implementations.

## Citing

Please cite the original software at [`IlyaGrebnov/libsais`](https://github.com/IlyaGrebnov/libsais)

If you use our translation, we recommend that you also cite the precise version you use. If you link to [crates.io](http://crates.io), you can cite the version number;
but if you link to our Git repository, for reproducibility, it is better that you provide the URL to the repository and the git hash (Github lists it high up on the page as 7 letters, under the Code button, e.g. '21751cd')

In addition, we appreciate if you cite the paper below describing the translation approach. If for some reason you struggle with journal citation limits, please prioritizing citing the original software over our translation paper.

> Johan Henriksson. Static analysis-guided agentic AI translation enables Rust as a full stack bioinformatics language. arXiv:2608.13029, 2026. https://doi.org/10.48550/arXiv.2608.13029

## License

Apache License 2.0. Upstream C added the LLVM exceptions in 2.12.0.
