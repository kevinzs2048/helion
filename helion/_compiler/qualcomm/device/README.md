# Hexagon device layer

Everything that turns generated C into something a Hexagon DSP actually runs,
and everything that must be true for the result to be trustworthy.

| file | role |
|---|---|
| `helion_hexagon.idl` | the wire ABI. Fixed and generic: qaic runs **once per ABI version**, never per JIT kernel. |
| `abi.py` | single source of truth for host *and* skel: version, arity, dtype length rules, error codes. Renders `helion_hexagon_abi.h`. |
| `helion_hexagon_{h,_skel.c,_stub.c}` | qaic products. Regenerate only when the IDL changes. |
| `skel_wrapper.c` | fixed DSP-side wrapper: version handshake, buffer sanity, then delegate to the per-kernel adapter. |
| `hexagon_cross.py` | Hexagon cross-compile + build manifest + the three stale-artifact gates. |
| `runner.cpp` / `hexagon_runner.py` | fixed ARM64 runner and its build/deploy/invoke orchestration. |
| **`NUMERICS.md`** | **which paths are bit-exact and which are not, and why.** Read this before treating a non-bit-exact fp32 result as a regression. |
| `helion_pack_format.h` | generated C view of the packed-weight blob header (drift-tested against `pack_format.py`). |
| **[`../PACK_FORMAT.md`](../PACK_FORMAT.md)** | **the packed-weight layout contract.** Read this before comparing packed bytes against another repo's. |
| **[`../QUANTIZED_API.md`](../QUANTIZED_API.md)** | **how to call the fused int8/int4 path**, and what the two performance ratios mean. |
| [`../MERGE_CHECKLIST.md`](../MERGE_CHECKLIST.md) | M5 branch inventory and the recommended merge order. |

## Which entry reaches which kernel

| entry | path |
|---|---|
| graph `mm(uint8, int8)` / `addmm` | **legacy only** |
| `quantized_api.hexagon_quantized_matmul` | **fused Hexagon path** (QCS8550, Hexagon v73 DSP/HVX) |

The graph path is not wired to the fused kernels and must not be described as
though it were. The M5-F1.0 audit found the matched subgraph carries no scale of
either kind -- no activation scale, no weight scale, and no packer call anywhere
in the production chain -- so it cannot express what the fused kernel needs.
Supplying one would mean fabricating a number the caller never gave. The explicit
API is therefore the only supported entry, and it takes the activation scale as a
required argument. Extending the graph matcher to recognise a dequant pattern is
a separate project.

## Two things worth knowing before debugging anything here

**fp32 vector add on v73 is not bit-identical to scalar.** This is an ISA
limitation, not a bug: v73 has no IEEE fp32 vector add, so the only path goes
through a `qf32` intermediate that carries fewer mantissa bits. Integer paths
(and therefore int8/int4) stay bit-exact. The measurement, the disassembly that
proves it, and the fixed envelope that bounds it are all in
[`NUMERICS.md`](NUMERICS.md).

**"q8x4x2" named two different layouts.** This backend's packed-weight order and
the `hexagon-decode-prototype` repo's order shared a name, and their bodies are
byte-identical at `K=256` and different at every larger `K`. Every layout now
carries an explicit ID that the DSP reads rather than infers, and the cross-repo
check is semantic (`unpack(pack(W)) == W`), not byte equality. Details, both
coordinate formulas, and the rejection codes are in
[`../PACK_FORMAT.md`](../PACK_FORMAT.md).

**A build that did not run leaves the previous artifact behind.** Three gates
close that: the target is deleted before compiling, the object must post-date
its sources, and the manifest fingerprint must match before anything is loaded
or deployed. The remote directory is `remote_dir/build_id/run_id` for the same
reason -- a rerun must never land among another run's files.
