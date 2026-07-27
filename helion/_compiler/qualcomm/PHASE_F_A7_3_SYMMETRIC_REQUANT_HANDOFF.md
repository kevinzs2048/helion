# Phase F-A7.3 symmetric resident requant handoff

## Scope and evidence grade

This change adds the symmetric per-token requant brick required before the
production entry can move an fp32 layer output into the next resident Q8
projection. It does not connect the production entry and does not change
asymmetric mode 516.

The Python reference and host-compiled native C numerical comparisons are real
board-free measurements. DSP execution, allocation identity, residency, adb,
and board reply statistics remain `NOT_MEASURED`; `board_binding` is `UNSET`.

## Mode allocation: 529

`device/abi.py:134-182` is the resident selector source of truth. Before this
change its occupied high range ended at 528, with 518 deliberately deleted.
`fused.py:42-50` uses only legacy selectors 16-18; the other legacy JIT/partial
families use 256/512 and do not occupy the resident table. A repository scan of
the rendered `helion_hexagon_abi.h`, `fused.py`, the resident table, and the C
dispatcher found no existing 529 binding.

Therefore the next unoccupied resident selector is:

```text
529 = f_a7_symmetric_requant_u8
```

The binding is at `device/abi.py:178-182`; the generated header and dispatcher
are drift-pinned by the board-free tests. Mode 516 remains bound to
`f_a4_requant_u8` and its source files are unchanged.

## Frozen numerical contract

The ground truth is the production host path at
`activation_bridge.py:218-235`, called with `symmetric=True`. For each fp32 row:

```text
amax    = max(max(abs(row)), 1e-12)
scale   = fp32(amax / 127.0)
zp_s8   = 0
q_s8    = clamp(round_half_to_even(row / scale), -128, 127)
q_u8    = q_s8 + 128
zp_u8   = 128
```

The resident envelope stays layout-compatible with the existing Q8 consumer:

```text
u8[M,N] ++ zp_u8 int32[M] ++ scale fp32[M]
```

`zp_s8=0` is the quantization mathematics. The envelope stores `zp_u8=128`
because the activation carrier has been shifted into uint8; the Q8 projection
subtracts the zero point in that same domain.

The native implementation is separately rendered at
`device/helion_resident_symmetric_requant_native.c:11-55`. It uses `rintf` under
the resident build's default `FE_TONEAREST`, explicitly matching production
`torch.round` and mode 516's round-half-to-even choice. It is a new translation
unit and symbol, so no mode-516 arithmetic was copied over or repurposed.

The independent NumPy reference at
`device/resident_symmetric_requant_ref.py:15-39` neither imports the production
bridge nor the native renderer. The test compares both implementations
separately against production, preventing a ref derived from the implementation
from certifying itself.

## Board-free result

`test/test_qualcomm_hexagon_f_a7_3_symmetric_requant.py` covers:

- the all-zero `1e-12` clamp;
- exact half-way values that distinguish ties-to-even;
- sub-clamp tiny values;
- randomized multi-token rows; and
- the production width `N=768`.

Across 5 cases, 10 rows, and 3352 elements:

```text
q mismatches          = 0
uint8-zp mismatches   = 0
fp32 scale bit diffs  = 0
tolerance             = 0
```

The same test host-compiles the real dispatcher plus every resident native
translation unit and calls mode 529 through `helion_resident_kernel_entry`.
That is `HOST_MEASURED_BIT_EXACT` native arithmetic evidence, not DSP evidence.
It also verifies that the public resident torch op constructs a descriptor-only
mode-529 `invoke_resident` request; it does not connect that op to
`torch_module.py`, `torch_op.py`, or `device_runner.py`.

## EOF registry conclusion: reset is not redundant

Answer: **No. `helion_hexagon_close(h)` is not a source-level substitute for
`helion_resident_registry_reset`.**

The normal close path explicitly resets the mapping registry and coherency
state before freeing resident rpcmem and closing the handle
(`device/runner.cpp:1214-1223`). Individual release likewise unmaps through
`helion_resident_registry_release` before `resident_erase` frees rpcmem
(`device/runner.cpp:1599-1624`). These orderings encode the required invariant:
unmap while the fd/buffer is still valid, then free it.

The EOF path violates that order: it calls `resident_clear()` directly and only
then `helion_hexagon_close(h)`, with no registry or coherency reset
(`device/runner.cpp:2080-2087`). `resident_clear()` ultimately calls
`rpcmem_free`, so the bookkeeping still names buffers already freed.

The close implementation on the DSP side is itself a no-op
(`device/skel_wrapper.c:63-77`). The generated host stub delegates to
`remote_handle64_close` (`device/helion_hexagon_stub.c:291-295`), but contains no
call back into the runner's `g_map_registry` and no `fastrpc_munmap`. Eventual
process/domain teardown may reclaim external resources, but it neither executes
the registry reset nor preserves the required unmap-before-free lifecycle.
Consequently it cannot make reset redundant.

Before production connection, EOF cleanup must mirror explicit close:

```text
cache_clear
registry_reset
coherency_reset
resident_clear
helion_hexagon_close
```

This task records that required delta but deliberately does not implement it.
Production connection and cleanup repair remain subsequent work.
