# Differences from libsais

- Format: 1
- Upstream: libsais 2.12.3, commit 9dfb327003f4fd62a649ff31e5538e7f7b734cba
- Audited: 2027-01-01, 2 rounds of the whole C source
- Not covered: big-endian execution, ARM vector code, inputs above 2 GiB, `LIBSAIS_OPENMP` builds with other compilers than GCC

### LIBSAIS-D001: Slice-based interface
- Reason: safety
- Output: none
- Upstream: buffers and lengths are passed separately and several operations allow overlapping input and output
- Here: slices determine lengths and transforms take distinct input and output slices

If memory for the buckets runs out, the process aborts, as is usual in Rust;
upstream returns -2.

### LIBSAIS-D002: Parallel scheduling
- Reason: portability
- Output: none
- Upstream: OpenMP partitions blocks among workers
- Here: Rayon schedules logical blocks and caps very large thread requests to limit scratch storage

The byte-input suffix sort uses the available parallelism for zero.
With fewer than eight suffixes per alphabet symbol, the 32-bit core
runs induction on one worker. For the six-bucket layout it can still
assign names and resolve ties in parallel. On the benchmark host the
scatter caches and histogram merges cost more than a serial scan at
this density.
Some 16-bit paths run their partitions sequentially. A thread count of zero means one
thread in the 16-bit text functions and all processors in the integer ones. On x86-64, Rust uses
baseline SSE2 for byte classification and extracting marker bits. If the
CPU has POPCNT, the histogram kernel counts intersections of symbol and
type masks for 64-byte windows containing only values 0 through 3. Other
targets keep the scalar implementation of these operations. Upstream C
also provides additional architecture-specific vector kernels.

For the plain byte suffix array, the parallel reverse pass uses bucket
heads and tails to find filled ranges. This avoids clearing and rescanning
slots after forward induction. The generalized suffix array and BWT keep
their own scans. The final integer pass scatters directly from active cache
entries. A wide-alphabet leaf can reuse counts saved in two spare slots
per symbol if the caller supplied enough workspace.

### LIBSAIS-D003: Cyclic transforms
- Reason: api
- Output: none
- Upstream: the final induction pass emits the cyclic BWT directly and inverse transforms can use parallel workers
- Here: sort the least rotation in caller scratch and gather preceding symbols from the original input

The inverse builds the last-to-first permutation in caller scratch. Its
context and threaded entry points use the same serial rank walk. They
validate the supplied histogram against the input. The primary row is
zero-based for cyclic operations, including periodic input.

### LIBSAIS-D004: Sparse integer alphabets
- Reason: safety
- Output: none
- Upstream: bucket storage depends on the declared alphabet size
- Here: for very sparse alphabets, sort the distinct values and use their ranks as symbols

This keeps the bucket allocation proportional to the input length when
the declared alphabet is extremely large. The extra sort can take O(n log n).

### LIBSAIS-D005: Sparse ties and cached induction
- Reason: performance
- Output: none
- Upstream: samples denser ties and can distribute tied groups across OpenMP workers
- Here: the 32-bit core splits sparse ties at group boundaries and uses ordinary SA-IS for denser ties

Each worker uses a disjoint portion of the caller's free suffix-array
slots. Workers join their group records in suffix order before ranking
deferred groups. If the work budget or scratch runs out,
the sorter retains or restores the dense names before
recursing. The integer final scan builds one mask per 64 cached entries
as it reaches them. The C implementation prepares masks ahead of time
and selects a scan based on the number of sign changes.

### LIBSAIS-D006: Frequency table of the inverse BWT is checked
- Reason: safety
- Output: none
- Upstream: a table that does not match the input is used unchecked in single-threaded calls; the README states that it must match
- Here: a table that does not match returns -1

### LIBSAIS-D007: The 16-bit functions use the integer code of the 8-bit ones
- Reason: performance
- Output: none
- Upstream: each source file has its own copy of the functions that sort the reduced text
- Here: `libsais16` calls those of `libsais`, and `libsais16x64` those of `libsais64`
