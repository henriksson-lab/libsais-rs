# Upstream bugs

- Format: 1
- Upstream: libsais 2.12.3, commit 9dfb327003f4fd62a649ff31e5538e7f7b734cba
- Audited: 2027-01-01, 2 rounds of the whole C source
- Not covered: big-endian execution, ARM vector code, inputs above 2 GiB, `LIBSAIS_OPENMP` builds with other compilers than GCC

The whole C source was read. In addition, about 1.3 million results on valid input were compared with the definitions of the
transforms: vector and scalar code, one to four threads, also with the address and undefined behavior sanitizers. No wrong
result and no access outside of a buffer was found. All entries are about unstated requirements, documentation or formally
undefined behavior. Earlier fixes are recorded in the upstream
[change history](https://github.com/IlyaGrebnov/libsais/blob/v2.12.3/CHANGES).

### LIBSAIS-B001: Integer suffix sorting does not check that symbols are below the alphabet size
- Type: validation (CWE-129)
- Effect: memory-write
- Trigger: api
- Input: option
- Severity: medium
- Security: no
- Evidence: read
- Location: libsais.c:10325, libsais_int; libsais.c:2801, libsais_count_suffixes_32s
- Upstream: found in 9dfb327003f4; latest checked: 9dfb327003f4 (2027-01-01); reported: no
- Port: fixed

`libsais_int` checks that `k` is positive, but not that the values of `T` are from 0 to `k - 1`. They are used directly as
bucket indices (`buckets[T[i]]++`), so a negative or too large value reads and writes outside the buckets. The header calls `k`
"the alphabet size" and does not state the requirement. The `_omp` variant and the integer functions of the other modules take
the same path. Expected: return -1, or document the requirement. The port returns -1.

### LIBSAIS-B002: PLCP and LCP functions do not check the suffix array
- Type: validation (CWE-129)
- Effect: memory-write
- Trigger: api
- Input: option
- Severity: medium
- Security: no
- Evidence: read
- Location: libsais.c:13945, libsais_compute_phi; libsais.c:14825, libsais_compute_lcp
- Upstream: found in 9dfb327003f4; latest checked: 9dfb327003f4 (2027-01-01); reported: no
- Port: fixed

`libsais_plcp*` writes to `PLCP[SA[i]]` and `libsais_lcp*` reads `PLCP[SA[i]]` without checking that the entries are from 0 to
`n - 1`. This matters if the suffix array was read from a file rather than just computed. The requirement is not documented.
Expected: return -1, or document it. The port returns -1; its PLCP functions also do so if
a suffix occurs twice.

### LIBSAIS-B003: String sets with an empty string are refused without this being documented
- Type: docs
- Effect: cosmetic
- Trigger: api
- Input: user
- Severity: low
- Security: no
- Evidence: reproduced
- Location: libsais.c:9936, libsais_main_8u; include/libsais.h:93
- Upstream: found in 9dfb327003f4; latest checked: 9dfb327003f4 (2027-01-01); reported: no
- Port: reproduced

The `gsa` functions return -1 if the text starts with 0 or has two zeros in a row, that is, if a string of the set is empty. The
check is deliberate, but the header only says that 0 separates the strings and that the last symbol must be 0. Expected: state
that the strings must not be empty.

### LIBSAIS-B004: Inverse BWT can read an unset lookup cell if the input is not a valid BWT
- Type: uninitialized (CWE-457)
- Effect: none
- Trigger: malformed-file
- Input: user
- Severity: low
- Security: no
- Evidence: read
- Location: libsais.c:11145, libsais_unbwt_calculate_fastbits
- Upstream: found in 9dfb327003f4; latest checked: 9dfb327003f4 (2027-01-01); reported: no
- Port: fixed

`fastbits` is allocated without being cleared, and only the cells that some pair of symbols reaches are filled. A valid BWT never
leads to another cell. An invalid one, or a wrong primary index, can reach the last cell, whose value is then used as the start
of a search that stays within its table. The output is meaningless in either case, but can differ between runs.

### LIBSAIS-B005: Inverse BWT writes 16-bit units to a byte buffer that may have an odd address
- Type: portability
- Effect: none
- Trigger: api
- Input: option
- Severity: low
- Security: no
- Evidence: reproduced
- Location: libsais.c:13598, libsais_unbwt_decode_packed_1; libsais.c:12101, 12769, 12806
- Upstream: found in 9dfb327003f4; latest checked: 9dfb327003f4 (2027-01-01); reported: no
- Port: not-applicable

The output `U` is a byte pointer that is cast to `uint16_t *`. If the caller passes an odd address, for example the position
after a one-byte header, the stores are misaligned, which is undefined in C. Reported by the undefined behavior sanitizer on an
ordinary round trip; the result was right. It works on x86-64 and common ARM processors.

### LIBSAIS-B006: Parameters are declared `restrict` although in-place use is documented
- Type: portability
- Effect: none
- Trigger: api
- Input: option
- Severity: low
- Security: no
- Evidence: read
- Location: libsais.c:13437, libsais_unbwt_core; libsais.c:14825, libsais_compute_lcp
- Upstream: found in 9dfb327003f4; latest checked: 9dfb327003f4 (2027-01-01); reported: no
- Port: not-applicable

The header allows `U` to be `T`, and `LCP` to be `SA`. The internal functions declare both pointers `RESTRICT`, which promises
the compiler that they do not overlap. In-place calls are therefore undefined, although no wrong result was seen with GCC.

### LIBSAIS-B007: Threads can set the same marker at the same time
- Type: concurrency (CWE-362)
- Effect: none
- Trigger: option
- Input: option
- Severity: low
- Security: no
- Evidence: read
- Location: libsais.c:3488, libsais_radix_sort_set_markers_32s_6k; libsais.c:3514, libsais_radix_sort_set_markers_32s_4k
- Upstream: found in 9dfb327003f4; latest checked: 9dfb327003f4 (2027-01-01); reported: no
- Port: fixed

Workers run `SA[induction_bucket[i]] |= SAINT_MIN` for different symbols. Symbols without suffixes share the same bucket position,
so that two threads can update one cell without synchronization. Both set the same bit, so the result is right in practice.

### LIBSAIS-B008: README understates the memory used per thread
- Type: docs
- Effect: cosmetic
- Trigger: option
- Input: option
- Severity: low
- Security: no
- Evidence: read
- Location: README.md:17; libsais.c:80
- Upstream: found in 9dfb327003f4; latest checked: 9dfb327003f4 (2027-01-01); reported: no
- Port: not-applicable

The README states 200 KB per thread. The cache alone has 49,152 entries of 8 bytes, which is 384 KB. The 16-bit functions also
keep 8 buckets for each of 65,536 symbols.
