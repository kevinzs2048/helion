# Hexagon packed-weight format contract

Frozen for `format_version = 1`. This document is the source the independent test
reference (`test/qualcomm_pack_reference.py`) is written from; the production
packer (`weight_pack.py`) is written as a `reshape`/`permute` chain. Two
derivations from two descriptions, compared elementwise on coordinate-encoded
data, is what makes a layout claim checkable.

## 0. Why this document exists

Both this backend and the `hexagon-decode-prototype` repo called their layout
"q8x4x2". They are **not the same layout**. They are different nesting orders of
the same data, and they produce **byte-identical** bodies at `K = 256` and
**different** bodies at every larger `K`. Measured:

| shape (K, N) | Helion K-blocks | N-tiles | Helion body == prototype body |
|---|---|---|---|
| 256, 64 | 1 | 1 | **yes** (degenerate) |
| 256, 128 | 1 | 2 | **yes** (degenerate) |
| 512, 64 | 2 | 1 | no (same multiset) |
| 512, 128 | 2 | 2 | no (same multiset) |
| 2048, 512 | 8 | 8 | no (same multiset) |

`K = 256` is a **coincidence**, not agreement: with one K-block Helion's `d` loop
vanishes and both orders flatten to the same sequence. It is the shape most
likely to be used in a first test, so it is the shape most likely to certify a
format mismatch as a match. Hence: every layout carries an **ID**, the DSP reads
the ID and never infers layout from bytes, and the cross-repo out-gate is
**semantic** (`unpack(pack(W)) == W` on both sides) rather than byte equality.

## 1. Layout names

Bare `q8x4x2` is retired as an identifier.

| name | id | produced by | consumed by |
|---|---|---|---|
| `HELION_Q8X4X2_KBLOCK_V1` | 1 | Helion | **yes** |
| `HELION_Q4X4X2_KBLOCK_V1` | 2 | Helion | **yes**, by `Q4_PARTIAL_U8_V1` only |
| `PROTO_Q8X4X2_NBLOCK_V1` | 101 | prototype repo only | no — rejected distinctly |

101 is registered precisely so a prototype blob is refused as *a known foreign
layout* (`HEX_KSTAT_BLOB_LAYOUT_UNSUPPORTED`) rather than falling into the
unknown-id bucket. Helion never emits it.

## 2. Logical matrix and geometry

The logical weight is **row-major `[K, N]`**: `K` is the reduction extent
(contracted against the activation), `N` the output-column extent. `w[k, n]`
contributes to output column `n`.

> The prototype's logical weight is `W[N, K]` — the transpose. Its formula below
> is restated over `[K, N]` coordinates so the two can be compared without an
> orientation confound.

| symbol | value | meaning |
|---|---|---|
| `K_BLOCK` | 256 | K-block: the int32 accumulation span (`256 * 127² < 2³¹`) |
| `KJ` | 4 | K-values per `vrmpy` chunk (one 32-bit word) |
| `KCHUNK` | 64 | `K_BLOCK / KJ`: K-chunks per K-block |
| `LANES` | 32 | output columns per N-block = 32 int32 lanes of one HVX vector |
| `NBLK_TILE` | 2 | N-blocks per N-tile — the 2-accumulator production kernel |
| `N_TILE` | 64 | `NBLK_TILE * LANES`: columns streamed/computed at once |

One 128-byte HVX vector holds one `(kc, nb)` pair: 32 lanes × 4 K-values.

## 3. Coordinate formulas

### 3.1 `HELION_*_KBLOCK_V1`

Nesting, outermost first: `n_tile, d, nb, kc, lane, j`.

```
d    = k // 256           kc   = (k % 256) // 4        j    = k % 4
n_t  = n // 64            nb   = (n % 64) // 32        lane = n % 32
D    = K // 256

v    = ((n_t * D + d) * 2 + nb) * 64 + kc          # 128-byte vector index
flat = (v * 32 + lane) * 4 + j                     # byte index within the body
```

Each 64-column N-tile is a **contiguous** run of bytes, so the emission streams
one tile at a time as a single DMA transfer; within a tile the K-block loop `d`
runs before the N-block `nb`.

### 3.2 `PROTO_Q8X4X2_NBLOCK_V1` (foreign, documented for rejection)

Nesting, outermost first: `nb, b, kc, lane, j`.

```
nb   = n // 32            lane = n % 32
b    = k // 32            kc   = (k % 32) // 4         j = k % 4
nblk = K // 32                                        # 32-value K-blocks!

flat = (((nb * nblk + b) * 8 + kc) * 32 + lane) * 4 + j
```

**The two differences that matter:**

1. **K-block length** — 256 (Helion) vs 32 (prototype).
2. **Nesting** — the prototype puts its K-block `b` *inside* the N-block `nb`;
   Helion puts its K-block `d` *inside* the N-tile but *outside* `nb`.

With `D == 1` the `d` loop disappears and Helion's `(d, kc)` collapses into a
single run of 64 chunks — which is exactly the prototype's `(b, kc)` run of
8 × 8. That, and only that, is why `K = 256` coincides.

### 3.3 Traversal order summary

`HELION`: for each N-tile → for each K-block → for each of 2 N-blocks → for each
of 64 K-chunks → 32 lanes × 4 K-values.

## 4. Element encoding

### 4.1 q8 — signedness

Body elements are **signed** `int8`, two's complement, values `-128 .. 127`
stored verbatim. `-128` is **not** clamped to `-127`. The microkernel consumes
them via `Q6_Vw_vrmpyacc_VwVubVb` — **unsigned** activation byte × **signed**
weight byte — so the weight keeps its sign in the instruction and no bias is
folded into the q8 data.

### 4.2 q4 — nibble order and sign extension

Logical values are symmetric int4, `-8 .. 7`. Stored as a **raw nibble `0..15`**
with the midpoint folded out: `nibble = value + 8`. There is **no sign extension
on load** — the nibble stays unsigned through the byte dot-product and the
`-8 · Σact` midpoint correction is applied in the epilogue.

Pairing is over the **128-byte vector index `v`** of §3.1:

```
packed_byte[(v >> 1) * 128 + t] , t = lane * 4 + j

  v even (kc even)  ->  LOW  nibble   (byte & 0x0F)
  v odd  (kc odd)   ->  HIGH nibble   (byte >> 4)
```

Because `KCHUNK = 64` is even, `parity(v) == parity(kc)`: a byte's two halves are
always **consecutive K-chunks of the same N-block**, never straddling an `nb`,
`d` or `n_tile` boundary. The DSP unpack is therefore `vand 0x0F` → `kc = 2m`,
`vlsr 4` → `kc = 2m+1`, both feeding the same accumulator.

Body length is exactly `K*N/2`.

## 5. scale and sumw

**These do not follow the prototype.** The prototype's sections were examined and
found to differ on both granularity and ordering; its semantics were *not*
copied. Conviction table:

| property | Helion (this contract) | prototype | same? |
|---|---|---|---|
| scale granularity | per (256-K-block, column) | per (32-K-block, column) | **no** |
| scale element count | `(K/256) * N` | `(K/32) * N` | **no** |
| section ordering | `[gb][col]`, K-block-major by **global** column | `[nb][b][lane]`, N-block-major | **no** |
| scale dtype | fp32 | fp32 | yes |
| sumw definition | `Σ` of the 256 int8 weights of that block/column | `Σ` of 32 | **no** (same formula, different span) |
| sumw dtype | int32 | int32 | yes |
| padding in sumw | impossible — no padding exists (§7) | n/a | — |

Helion's granularity is **fixed by its own consumer**, not chosen: the emitted fp
kernel indexes `scales[gb * N + t*64 + i*32]` and accumulates per K-block, so the
scale must exist at exactly the accumulation granularity. Note the section is in
**global column order**, *not* the body's tiled order — the two orders are
different and conflating them is a live hazard.

`sumw[gb, col] = Σ_{k ∈ K-block gb} w[k, col]`, accumulated in int64 and narrowed
to int32 (bound `256 × 128 = 32768`, far inside int32). It is the zero-point
correction term: with activations carried as uint8 via a `+z` offset,

```
Σ_k (a_k − z) · w_k  ==  vrmpy_result − z · sumw
```

which is why it is per K-block: the correction has to be applicable wherever the
accumulation is cut.

## 6. Blob

```
[ header    128 B, 128-aligned ]
[ packed    K*N (q8) | K*N/2 (q4) ]
[ scale     (K/256)*N fp32 ]
[ sumw      (K/256)*N int32 ]
```

Length formula (executable in `pack_format.blob_geometry`):

```
packed_off  = 128
packed_bytes = K*N          (int8)   |   K*N/2   (int4)
scale_off   = align128(packed_off + packed_bytes)
scale_bytes = (K/256)*N*4
sumw_off    = align128(scale_off + scale_bytes)
sumw_bytes  = (K/256)*N*4
total_bytes = sumw_off + sumw_bytes
```

**Alignment** is 128 bytes — the HVX vector length — for every section start, so
every section can be loaded with aligned vector loads. With the accepted shapes
(§7) the align-up is always a no-op, but it is asserted rather than assumed. Any
alignment gap is **zero-filled**, so a gap can never be read as data.

**Endianness** is little, everywhere. The header carries `endian_probe =
0x01020304` and a `flags` LE bit; a big-endian producer fails loud instead of
scrambling silently.

### Header (32 × u32, little-endian)

| word | field | | word | field |
|---|---|---|---|---|
| 0 | `magic` = `0x314B5048` ("HPK1") | | 13 | `packed_bytes` |
| 1 | `format_version` | | 14 | `scale_off` |
| 2 | `layout_id` | | 15 | `scale_bytes` |
| 3 | `dtype_id` | | 16 | `scale_elems` |
| 4 | `k` | | 17 | `scale_dtype_id` |
| 5 | `n` | | 18 | `sumw_off` |
| 6 | `k_block` = 256 | | 19 | `sumw_bytes` |
| 7 | `n_tile` = 64 | | 20 | `sumw_elems` |
| 8 | `lanes` = 32 | | 21 | `sumw_dtype_id` |
| 9 | `kj` = 4 | | 22 | `total_bytes` |
| 10 | `nblk_tile` = 2 | | 23 | `align` = 128 |
| 11 | `header_bytes` = 128 | | 24 | `flags` |
| 12 | `packed_off` | | 25 | `endian_probe` |

Words 26–31 reserved, must be zero. Word indices are **fixed forever** for a
given `format_version`: new fields take reserved slots, existing ones never move.

The C view is generated from `pack_format.py` into
`device/helion_pack_format.h`, with a drift test — same rule as the wire ABI.

### Rejection

Each kernel mode accepts EXACTLY ONE layout, which it passes to the validator
explicitly (`Q8_PARTIAL_U8_V1` -> layout 1, `Q4_PARTIAL_U8_V1` -> layout 2).
There is ONE validator implementation, shared by both modes and by the host, for
the reason recorded below: two copies of this check drifted apart once already.
A layout the build knows but the calling mode did not ask for -- a Q8 blob handed
to the Q4 mode -- is reported as 212, distinctly from an unregistered id (213).
Everything else is refused with a **distinct** kernel status in the `1..999` band (they are kernel statuses, not
ABI errors: the call marshalled fine, the kernel ran and refused its weights).

| code | meaning |
|---|---|
| 210 | magic / endianness wrong |
| 211 | unsupported `format_version` |
| 212 | known layout, unsupported here (**a prototype blob lands here**) |
| 213 | layout id not in the registry |
| 214 | header `K`/`N` disagrees with the dispatch shape |
| 215 | tile geometry word disagrees with this build |
| 216 | section out of range, wrong length, or overlapping |
| 217 | buffer shorter than `total_bytes` |
| 218 | section start not 128-aligned |
| 219 | `scale_elems`/`sumw_elems` wrong |
| 220 | `total_bytes` inconsistent with the sections |
| 221 | dtype id wrong for the layout |
| 222 | a reserved header word carries data |
| 223 | an inter-section alignment gap is not zero (see below) |

Checks run in that order — identity first, then agreement with the call, then the
section map — so a foreign format is reported as a foreign format rather than as
"bad offsets". **The DSP never guesses a format and never repairs a blob.**

## 7. Accepted and rejected shapes

```
K % 256 == 0        and        N % 64 == 0
```

`N % 64`, not `N % 32`: the body is N-tile-major at 64 columns because the
production kernel holds 2 accumulators. All real decode shapes satisfy both
(512 / 2048 / 8192 / 128256 are all `% 64 == 0`). `N = 64` is the single-tile
case and reduces to the original layout.

**Section offsets are CANONICAL, not merely self-consistent.** They must equal
the values the length formula produces. A blob carrying an extra aligned hole can
satisfy every range, overlap and total rule and still not be this format;
accepting it would let a producer invent a layout this document does not
describe, so it is refused (216) whether or not the hole is zero-filled. Both
validators — host Python and device C — enforce this; they disagreed about
exactly this point once, and the device side was the permissive one.

Consequently there is no padding REGION at all. Status 223 is therefore
unreachable at v1 geometry (`K*N` and `(K/256)*N*4` are both multiples of 128, so
every align-up is a no-op) and is retained as the guard that fires the day the
geometry constants move and a real gap appears: unaccounted bytes inside a
length-checked blob get refused rather than ignored.

**There is no padding and no tail path.** A partial K-block would have to be
zero-filled and then excluded from `sumw` — and a `sumw` that silently includes
padding is a *wrong* correction term, not an approximately right one. Anything
outside the rule above is rejected at build time (`HEX_KSTAT_BLOB_SHAPE_MISMATCH`,
raised as `PackFormatError`) rather than padded. Tail support, if it is ever
needed, is a `format_version` bump with an explicit tail field, never an implicit
zero-fill.

## 8. Version and upgrade rules

* **`format_version`** covers the header and section map. Bump it when a field
  moves, a section is added, or the length formula changes. New fields consume
  reserved words; existing word indices never move.
* **`layout_id`** covers the body permutation. A different nesting order, tile
  geometry or nibble pairing is a **new id**, never a redefinition of an existing
  one — that redefinition is exactly the failure this document was written after.
* Geometry constants (`k_block`, `n_tile`, `lanes`, `kj`, `nblk_tile`) are
  written into every blob and checked against the build. A kernel built with
  different geometry refuses old blobs (215) instead of misreading them.
* Fixtures under `test/qualcomm_pack_fixtures/` record both repos' commits and
  packer source hashes. Any change here means regenerating them, and the hash
  diff is the review surface.
