# Upstream bugs

- Format: 1
- Upstream: libsais 2.12.3, commit 9dfb327003f4fd62a649ff31e5538e7f7b734cba
- Audited: 2027-01-01, 2 rounds
- Not covered: exhaustive instruction-level comparison, big-endian execution, inputs above 2 GiB

Two rounds reviewed the changes up to 2.12.3; the whole C source has not been audited. Both entries below come from
checks that the port has and upstream lacks. Earlier fixes are recorded in the upstream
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
Expected: return -1, or document it. The safe functions of the port return -1; its raw parallel functions are marked `unsafe` and
state the requirement.
