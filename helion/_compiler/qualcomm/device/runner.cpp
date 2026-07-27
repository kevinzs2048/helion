/* Fixed ARM64 runner for the Helion Hexagon wire ABI.
 *
 * Built ONCE per ABI version -- it never changes with the kernel, because the
 * wire signature never changes with the kernel. Its whole job is the transport
 * round trip: allocate rpcmem, load the declared inputs, flush, invoke, write
 * the output back, and report what happened in a form the host can parse.
 *
 * Two reporting rules, both deliberate:
 *
 *   * stdout is ONLY a JSON status object. An ABI error code cannot survive a
 *     process exit status, so `rpc_rc` is carried in the JSON. A nonzero exit means "the round trip itself failed"; a
 *     successful round trip that returned an ABI error still exits 0 and says
 *     so in `rpc_rc`. Conflating the two is how a deployment failure gets
 *     mistaken for a numerical one.
 *   * stderr carries diagnostics, never status.
 *
 * The output file is written to a temporary name and renamed only after it is
 * complete, so a truncated or failed run can never leave a half-written file
 * that a later step reads as a result.
 */

#include <dirent.h>
#include <time.h>
#include <unistd.h>

#include <cerrno>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "helion_hexagon.h"
#include "helion_hexagon_abi.h"
/* C linkage: the validator is compiled as C (it is the same source the DSP
 * kernel compiles) and this translation unit is C++ */
extern "C" {
#include "helion_pack_format.h"
/* F-A2.3: the runner packs the descriptor with the SAME pure-C packer the DSP
 * resolver ships with, so the wire encoding is single-sourced -- runner and DSP
 * cannot disagree on the layout. */
#include "helion_resident.h"
/* F-A3.6: alias-aware unique (fd, generation) mapping plan. Header-only, pure
 * C, no fastrpc dependency; the impl is emitted in THIS translation unit. */
#define HELION_RESIDENT_MAP_PLAN_IMPL
#include "helion_resident_map_plan.h"
/* F-A3.7: persistent (fd, generation) mapping registry. A storage is mapped
 * once out of the measurement window (buffer_alloc); invoke_resident does a
 * map-HIT lookup only; release/reset unmap. Pure C, impl emitted here. */
#define HELION_RESIDENT_MAP_REGISTRY_IMPL
#include "helion_resident_map_registry.h"
/* F-A3.8: per-storage copy-coherency state machine. Under F-A3.7 alloc-time
 * mapping the DSP read incoherent backing because H2D/D2H are plain host
 * memcpy with no cache maintenance. This SDK has no host per-range cache-sync
 * API, so the resident buffers are allocated UNCACHED (see rpc_alloc): the H2D
 * host write is DSP-visible and the D2H host read sees the latest DSP bytes by
 * construction. The machine tracks per-storage state and marks a device write
 * without syncing (K1->K2 stays device-only). Pure C, impl emitted here. */
#define HELION_RESIDENT_COHERENCY_IMPL
#include "helion_resident_coherency.h"

}
#include "rpcmem.h"

namespace {

struct BufArg {
    std::string path;  // empty => unused input (logical length 0)
    int bytes = 0;     // DECLARED length; must equal the file's real size
    unsigned char *mem = nullptr;
};

[[noreturn]] void fail(const char *step, const std::string &detail) {
    std::fprintf(stderr, "runner[%s]: %s\n", step, detail.c_str());
    std::exit(2);
}

std::string opt(int argc, char **argv, const char *key, bool required,
                const std::string &dflt = "") {
    const std::string pfx = std::string("--") + key + "=";
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], pfx.c_str(), pfx.size()) == 0) {
            return std::string(argv[i] + pfx.size());
        }
    }
    if (required) fail("args", std::string("missing --") + key);
    return dflt;
}

/* Read one newline-terminated line straight from fd 0.
 *
 * This replaced `std::getline(std::cin, ...)` while hunting a 50 ms stall, on a
 * theory about cin's buffering that turned out to be WRONG -- swapping it
 * changed nothing, and the real cost was stdout's 4 KB buffer on the reply side
 * (see main()). It is kept because the framing is now explicit -- bytes
 * accumulate until a newline and a short read is an ordinary event rather than
 * end of input -- not because it made anything faster. Recorded that way so the
 * next person does not read a performance claim into it.
 *
 * Returns false only on real EOF, which is how the host learns the runner died.
 */
bool read_line_fd(std::string *out) {
    static std::string buf;
    static size_t pos = 0;
    out->clear();
    for (;;) {
        const size_t nl = buf.find('\n', pos);
        if (nl != std::string::npos) {
            out->assign(buf, pos, nl - pos);
            pos = nl + 1;
            if (pos > (1u << 20)) { buf.erase(0, pos); pos = 0; }
            return true;
        }
        if (pos > 0) { buf.erase(0, pos); pos = 0; }
        char chunk[1 << 16];
        const ssize_t got = ::read(0, chunk, sizeof(chunk));
        if (got < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (got == 0) return !buf.empty() ? (out->swap(buf), true) : false;
        buf.append(chunk, (size_t)got);
    }
}

/* Monotonic microseconds. CLOCK_MONOTONIC, so a wall-clock step cannot make a
 * measured interval negative or absurd. */
long long now_us() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000000LL + ts.tv_nsec / 1000;
}

/* Runner CONTROL-PROTOCOL version. Deliberately NOT the ABI version: the wire
 * ABI is the DSP call signature, this is the host<->runner JSON. They move for
 * different reasons, and reusing one number for both means a protocol change
 * either forces a spurious ABI bump or hides behind an unchanged one. */
/* v2 adds INLINE I/O: activation, activation scale and the output travel as
 * base64 inside the existing stdin/stdout JSON instead of as pushed/pulled
 * files. That changes the transport semantics, not just the field list, so it
 * is a version bump rather than an optional v1 field -- a v1 host talking to a
 * v2 runner would silently get files it never reads. */
/* v3 adds the RESIDENT WEIGHT: `weight_put`/`weight_drop`, and an invoke that
 * names an already-uploaded blob by a DEVICE-computed id instead of carrying
 * its bytes. That is a cache-lifecycle contract, not an extra field -- a v2
 * host would send blob bytes every call and never drop anything -- so it is a
 * version bump with an exact-match handshake and no negotiated downgrade. */
/* v4 turns the single resident weight slot into a BOUNDED LRU of many. That
 * changes cache lifetime and the meaning of every hit/miss/eviction field, so
 * it is a version bump with an exact-match handshake and no downgrade: a v3
 * host assumes one slot and would read a hit as proof the previous put was
 * still resident. */
/* v5 adds the resident FD+descriptor invoke path (`invoke_resident`,
 * F-A2.2/F-A2.3): a reply now carries the DSP-authored residency evidence and
 * the fd/offset/generation/span the host pairs K1.out against K2.in on. A v4
 * host has no invoke_resident contract and no evidence re-check, so this is a
 * version bump with an exact-match handshake and no downgrade -- the host
 * (RUNNER_PROTOCOL_VERSION 5) rejects any runner that does not report 5. */
#define HELION_RUNNER_PROTOCOL_VERSION 5

/* Inline payloads are bounded: the JSON line is read into memory, so an
 * unbounded field is a denial of service and a silent truncation risk.
 *
 * The packed weight blob travels this way too (T2) but ONCE per handle, via
 * `weight_put`, after which it stays resident in rpcmem and each invoke names it
 * by cache id. The bound is what stops a large-N weight from being uploaded at
 * all rather than being uploaded and then failing somewhere less obvious. */
#define HELION_MAX_INLINE_BYTES (4 * 1024 * 1024)

/* Largest reply line the runner will emit, base64 and JSON included. Declared
 * rather than discovered: without it the ceiling would be whatever the stdout
 * buffer happens to be, which is exactly the "works at this shape, hangs at a
 * bigger one" failure. An output that would exceed it is refused BEFORE the
 * kernel runs. 4 MB of payload encodes to ~5.6 MB, so 8 MB leaves headroom for
 * the JSON around it. */
#define HELION_MAX_REPLY_BYTES (8 * 1024 * 1024)

/* Resident-tensor op version (F-A2). Deliberately SEPARATE from both the wire
 * ABI and the runner control protocol: the resident-buffer ops
 * (buffer_alloc/copy_h2d/copy_d2h/release, invoke_resident, context_reset) are
 * additive on the v4 session channel -- a runner advertises the version it
 * implements in READY, and the host (hexagon_device_tensor.RESIDENT_TENSOR_ABI_
 * VERSION) requires an exact match with no negotiated downgrade. Bumping this,
 * not the protocol version, is what a resident-op change costs, so a session
 * handshake that predates these ops still works and only the first buffer_alloc
 * against an old runner fails -- loud, up front, not as wrong numbers later.
 *
 * v2 (F-A2.2): invoke_resident stopped calling the legacy pointer entrypoint
 * (helion_hexagon_run) and now calls the resident FD+offset entrypoint
 * (helion_hexagon_run_resident): each operand fd is registered with
 * fastrpc_mmap, the operand is addressed on the DSP as dsp_base + byte_offset,
 * and the reply carries abi_path=fd_offset_dsp_map. A v1 host reading a v2
 * reply would misreport the transport, so exact match, no downgrade. */
#define HELION_RESIDENT_TENSOR_ABI 2

/* Guard suffix after EVERY rpcmem allocation. A kernel that writes one element
 * past its declared output does not crash -- it quietly corrupts whatever the
 * allocator placed next, and the run still looks clean. The pattern is
 * position-dependent so that a block copy of a constant region cannot restore
 * it by accident.
 *
 * The pointer handed to the RPC is always the allocation BASE, and the length is
 * always the exact LOGICAL byte count -- the canary lives beyond that length and
 * is invisible to the callee. No sub-range/offset pointer is ever passed. */
static const int CANARY_BYTES = 64;

unsigned char canary_byte(int i) { return (unsigned char)(0xC5 ^ (i * 31)); }

/* A zero-length (declared-unused) buffer still gets one real byte, so the canary
 * never starts at offset 0 where the dummy write would clobber it. */
int canary_off(int logical) { return logical > 0 ? logical : 1; }
int alloc_size(int logical) { return canary_off(logical) + CANARY_BYTES; }

void fill_canary(unsigned char *base, int logical) {
    unsigned char *c = base + canary_off(logical);
    for (int i = 0; i < CANARY_BYTES; ++i) c[i] = canary_byte(i);
}

int canary_intact(const unsigned char *base, int logical) {
    if (!base) return 1;
    const unsigned char *c = base + canary_off(logical);
    for (int i = 0; i < CANARY_BYTES; ++i) {
        if (c[i] != canary_byte(i)) return 0;
    }
    return 1;
}

/* --------------------------------------------------------------- base64 --
 * Written out rather than pulled in: the runner links against libcdsprpc and
 * liblog only, and a transport bug here would be indistinguishable from a
 * kernel bug, so it is small enough to read in one sitting.
 *
 * Decode is STRICT. Any character outside the alphabet, any wrong length, any
 * misplaced padding is a hard failure -- never a best-effort partial buffer,
 * because a short decode that is accepted becomes wrong numbers later. */
static const char B64C[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

int b64_val(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

/* Returns decoded length, or -1 on ANY malformation. */
long b64_decode(const std::string &in, unsigned char *out, long out_cap) {
    const size_t n = in.size();
    if (n % 4 != 0) return -1;
    if (n == 0) return 0;
    size_t pad = 0;
    if (in[n - 1] == '=') ++pad;
    if (n >= 2 && in[n - 2] == '=') ++pad;
    const long declen = (long)(n / 4 * 3) - (long)pad;
    if (declen < 0 || declen > out_cap) return -1;
    long o = 0;
    for (size_t i = 0; i < n; i += 4) {
        int v[4];
        for (int j = 0; j < 4; ++j) {
            const char c = in[i + j];
            if (c == '=') {
                /* padding is only legal in the final quantum, trailing */
                if (i + 4 != n) return -1;
                if (j < 2) return -1;
                if (j == 2 && in[i + 3] != '=') return -1;
                v[j] = 0;
            } else {
                v[j] = b64_val(c);
                if (v[j] < 0) return -1;
            }
        }
        const unsigned int trip =
            ((unsigned)v[0] << 18) | ((unsigned)v[1] << 12) |
            ((unsigned)v[2] << 6) | (unsigned)v[3];
        if (o < declen) out[o++] = (unsigned char)((trip >> 16) & 0xFF);
        if (o < declen) out[o++] = (unsigned char)((trip >> 8) & 0xFF);
        if (o < declen) out[o++] = (unsigned char)(trip & 0xFF);
    }
    return o == declen ? o : -1;
}

void b64_encode(const unsigned char *in, long n, std::string *out) {
    out->clear();
    out->reserve((size_t)((n + 2) / 3 * 4));
    long i = 0;
    for (; i + 2 < n; i += 3) {
        const unsigned int t =
            ((unsigned)in[i] << 16) | ((unsigned)in[i + 1] << 8) | in[i + 2];
        out->push_back(B64C[(t >> 18) & 63]);
        out->push_back(B64C[(t >> 12) & 63]);
        out->push_back(B64C[(t >> 6) & 63]);
        out->push_back(B64C[t & 63]);
    }
    if (i < n) {
        const long rem = n - i;
        unsigned int t = (unsigned)in[i] << 16;
        if (rem == 2) t |= (unsigned)in[i + 1] << 8;
        out->push_back(B64C[(t >> 18) & 63]);
        out->push_back(B64C[(t >> 12) & 63]);
        out->push_back(rem == 2 ? B64C[(t >> 6) & 63] : '=');
        out->push_back('=');
    }
}

long file_size(const std::string &path) {
    std::FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return -1;
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fclose(f);
    return n;
}

/* Load a declared buffer into rpcmem. The declared byte count is checked
 * against the file's ACTUAL size: a mismatch means host and device disagree
 * about what is being sent, which must surface here rather than as wrong
 * numbers later. */
void load_input(BufArg &b, const char *name) {
    if (b.bytes == 0) {
        /* Declared-unused. Some FastRPC builds reject a null pointer even at
         * length 0, so hand over a 1-byte aligned allocation -- the LOGICAL
         * length stays 0 and the kernel must not read it. */
        b.mem = static_cast<unsigned char *>(rpcmem_alloc(25, 1, alloc_size(0)));
        if (!b.mem) fail("alloc", std::string(name) + ": rpcmem_alloc(dummy) failed");
        b.mem[0] = 0;
        fill_canary(b.mem, 0);
        return;
    }
    if (b.path.empty()) {
        fail("args", std::string(name) + ": bytes>0 but no path given");
    }
    const long real = file_size(b.path);
    if (real < 0) fail("input", std::string(name) + ": cannot open " + b.path);
    if (real != b.bytes) {
        fail("input", std::string(name) + ": declared " + std::to_string(b.bytes) +
                          " bytes but file holds " + std::to_string(real));
    }
    b.mem = static_cast<unsigned char *>(rpcmem_alloc(25, 1, alloc_size(b.bytes)));
    if (!b.mem) fail("alloc", std::string(name) + ": rpcmem_alloc failed");
    fill_canary(b.mem, b.bytes);
    std::FILE *f = std::fopen(b.path.c_str(), "rb");
    if (!f) fail("input", std::string(name) + ": reopen failed");
    if (std::fread(b.mem, 1, static_cast<size_t>(b.bytes), f) !=
        static_cast<size_t>(b.bytes)) {
        std::fclose(f);
        fail("input", std::string(name) + ": short read");
    }
    std::fclose(f);
}


/* ---------------------------------------------------------------- resident --
 * A resident session keeps ONE FastRPC domain handle across many invokes. That
 * is the whole point (open is expensive), and it is also the first lifecycle
 * state this runner has ever held -- so the failure modes it introduces are
 * handled explicitly rather than papered over:
 *
 *   * protocol corruption (bad JSON, wrong session, non-monotonic request_id)
 *     TERMINATES the runner. The host then sees EOF and marks the session
 *     invalidated. Continuing after a desync would silently answer request N
 *     with request M's result.
 *   * neither an ABI error (1000-1999, the call was malformed and the kernel
 *     never ran) nor a kernel status (1-999, it ran and reported an outcome)
 *     is a session failure: each ends that one invoke, session stays usable.
 *
 * There is deliberately no auto-reopen: a session that died must be visible as
 * dead, not quietly replaced by a new one wearing the same id.
 */

long g_rpcmem_allocs = 0, g_rpcmem_frees = 0;
long g_domain_opens = 0, g_domain_closes = 0;
long g_invoke_ok = 0, g_invoke_fail = 0;

long long g_alloc_us = 0, g_free_us = 0;   /* per-request, reset each invoke */

unsigned char *rpc_alloc(int bytes) {
    const long long t0 = now_us();
    /* F-A3.8: resident buffers stay FASTRPC_MAP_FD-mapped across invokes
     * (F-A3.7), for which the SDK makes the user responsible for CPU/DSP cache
     * maintenance -- and this SDK offers NO host per-range sync API. Allocate
     * UNCACHED (RPCMEM_FLAG_UNCACHED == 0) so a host memcpy at the H2D boundary
     * is immediately DSP-visible and a host read at D2H sees the latest DSP
     * content: coherency by construction, closing B's F-B4.3
     * persistent_mapping_copy_coherence finding. */
    void *p = rpcmem_alloc(25, RPCMEM_FLAG_UNCACHED, bytes);
    g_alloc_us += now_us() - t0;
    if (p) ++g_rpcmem_allocs;
    return static_cast<unsigned char *>(p);
}

void rpc_free(unsigned char *p) {
    if (!p) return;
    const long long t0 = now_us();
    rpcmem_free(p);
    g_free_us += now_us() - t0;
    ++g_rpcmem_frees;
}

/* ---- SHA-256 -------------------------------------------------------------
 *
 * The host declares a digest for the weight blob it uploads and the device
 * recomputes it over the bytes it actually received. Comparing lengths is not
 * enough: the failure this catches is a blob that arrives the right size and
 * the wrong content, which afterwards looks like a numerical bug rather than a
 * transport one. It is computed here, on the received buffer, and never taken
 * on trust from the request.
 */
struct Sha256 {
    unsigned int s[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                         0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    unsigned long long len = 0;
    unsigned char buf[64] = {0};
    size_t have = 0;

    static unsigned int ror(unsigned int x, int n) {
        return (x >> n) | (x << (32 - n));
    }
    void block(const unsigned char *p) {
        static const unsigned int k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,
            0x923f82a4u,0xab1c5ed5u,0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,
            0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,0xe49b69c1u,0xefbe4786u,
            0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,
            0x06ca6351u,0x14292967u,0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,
            0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,0xa2bfe8a1u,0xa81a664bu,
            0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,
            0x5b9cca4fu,0x682e6ff3u,0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,
            0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
        unsigned int w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((unsigned int)p[4 * i] << 24) | ((unsigned int)p[4 * i + 1] << 16) |
                   ((unsigned int)p[4 * i + 2] << 8) | (unsigned int)p[4 * i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const unsigned int a = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const unsigned int b = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + a + w[i - 7] + b;
        }
        unsigned int a = s[0], b = s[1], c = s[2], d = s[3];
        unsigned int e = s[4], f = s[5], g = s[6], h = s[7];
        for (int i = 0; i < 64; ++i) {
            const unsigned int t1 = h + (ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)) +
                                    ((e & f) ^ (~e & g)) + k[i] + w[i];
            const unsigned int t2 = (ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)) +
                                    ((a & b) ^ (a & c) ^ (b & c));
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        s[0] += a; s[1] += b; s[2] += c; s[3] += d;
        s[4] += e; s[5] += f; s[6] += g; s[7] += h;
    }
    void update(const unsigned char *p, size_t n) {
        len += (unsigned long long)n * 8ull;
        while (n) {
            const size_t take = (64 - have) < n ? (64 - have) : n;
            std::memcpy(buf + have, p, take);
            have += take; p += take; n -= take;
            if (have == 64) { block(buf); have = 0; }
        }
    }
    /* padding bytes are NOT message bytes, so they go in without touching len */
    void raw(unsigned char c) {
        buf[have++] = c;
        if (have == 64) { block(buf); have = 0; }
    }
    std::string hex() {
        const unsigned long long bits = len;
        raw(0x80);
        while (have != 56) raw(0);
        for (int i = 0; i < 8; ++i) raw((unsigned char)(bits >> (56 - 8 * i)));
        char out[65];
        for (int i = 0; i < 8; ++i) {
            std::snprintf(out + 8 * i, 9, "%08x", s[i]);
        }
        return std::string(out, 64);
    }
};

std::string sha256_hex(const unsigned char *p, size_t n) {
    Sha256 h;
    h.update(p, n);
    return h.hex();
}

/* ---- resident weight slot (T2) -------------------------------------------
 *
 * The packed weight is the only megabyte-scale input and it does not change
 * between calls that share a handle, so it is uploaded once and kept in
 * rpcmem for the life of the session.
 *
 * What is cached is the HOST rpcmem buffer, deliberately and only that. No
 * address the DSP hands back is retained: the buffer is passed to every invoke
 * exactly as before, so FastRPC re-establishes the mapping each call. Caching a
 * DSP-side address would be caching something whose lifetime this process does
 * not control.
 *
 * ONE slot, not a map. A second handle evicts the first and says so, so the
 * memory ceiling is a blob rather than a workload, and an alternating workload
 * shows up as a miss rate instead of as growth.
 */
struct WeightEntry {
    /* `key` is derived on THIS side from the received bytes and the validated
     * header: sha256-bytes-layout-formatversion. `host_id` is what the host
     * calls the same thing, kept for diagnostics only -- it never decides
     * whether a lookup hits. */
    std::string key;
    std::string host_id;
    std::string sha;
    unsigned char *mem = nullptr;
    int bytes = 0;
    int layout = 0, fmtver = 0, K = 0, N = 0;
    long long used = 0;          /* LRU stamp */
};

/* Bounded LRU of resident weights.
 *
 * S2 measured what one slot costs: a GPT-2 block has four weights, so every
 * projection evicted the previous one and the block re-uploaded 7.30 MB (Q8)
 * every forward. Holding many is the whole point of this stage.
 *
 * A vector with a linear scan, deliberately: the working set is tens of entries
 * (48 projections for GPT-2), and a linear scan over 48 strings is far cheaper
 * than a millisecond of the FastRPC call it saves. The order is explicit and
 * the eviction decision is auditable, which a hash map with iterator
 * invalidation would not be.
 *
 * Eviction never touches an entry the current request is using: the protocol is
 * strictly serial -- one request line at a time, request ids monotonic -- so the
 * only entry that could be in use is the one being bound, and `cache_evict_to`
 * is told to spare it.
 */
std::vector<WeightEntry> g_cache;
long long g_cache_bytes = 0;
long long g_cache_cap = 128LL * 1024 * 1024;   /* overridable: --weight-cache-bytes */
long long g_lru_clock = 0;
long g_slot_puts = 0, g_slot_evictions = 0, g_slot_hits = 0, g_slot_misses = 0,
     g_slot_rejects = 0;

int cache_find(const std::string &key) {
    for (size_t i = 0; i < g_cache.size(); ++i) {
        if (g_cache[i].key == key) return (int)i;
    }
    return -1;
}

void cache_erase(size_t i) {
    rpc_free(g_cache[i].mem);
    g_cache_bytes -= g_cache[i].bytes;
    g_cache.erase(g_cache.begin() + (long)i);
}

void cache_clear() {
    while (!g_cache.empty()) cache_erase(g_cache.size() - 1);
    g_cache_bytes = 0;
}

/* Evict least-recently-used until `need` more bytes fit. `spare` is a key that
 * must not be evicted (the one the current request is using). Returns how many
 * entries were evicted. */
int cache_evict_to(long long need, const std::string &spare) {
    int evicted = 0;
    while (g_cache_bytes + need > g_cache_cap && !g_cache.empty()) {
        long long oldest = -1;
        size_t victim = g_cache.size();
        for (size_t i = 0; i < g_cache.size(); ++i) {
            if (!spare.empty() && g_cache[i].key == spare) continue;
            if (oldest < 0 || g_cache[i].used < oldest) {
                oldest = g_cache[i].used;
                victim = i;
            }
        }
        if (victim == g_cache.size()) break;    /* nothing evictable */
        cache_erase(victim);
        ++g_slot_evictions;
        ++evicted;
    }
    return evicted;
}

/* stats appended to every reply, so a caller never has to infer cache state */
std::string cache_stats_json() {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "\"cache_entries\":%d,\"cache_bytes\":%lld,"
                  "\"cache_capacity\":%lld,\"cache_hits\":%ld,"
                  "\"cache_misses\":%ld,\"cache_puts\":%ld,"
                  "\"cache_evictions\":%ld,\"cache_rejects\":%ld",
                  (int)g_cache.size(), g_cache_bytes, g_cache_cap,
                  g_slot_hits, g_slot_misses, g_slot_puts, g_slot_evictions,
                  g_slot_rejects);
    return std::string(buf);
}

/* Open FDs, read from /proc/self/fd. A resident session that leaks a handle
 * shows up here long before allocation starts failing. */
int fd_count() {
    DIR *d = opendir("/proc/self/fd");
    if (!d) return -1;
    int n = 0;
    while (struct dirent *e = readdir(d)) {
        if (e->d_name[0] != '.') ++n;
    }
    closedir(d);
    return n;
}

/* Minimal flat-JSON field readers. Both sides of this protocol are machine
 * generated, so a full parser would be weight without benefit -- but anything
 * these cannot read is treated as corruption, never guessed at. */
bool json_str(const std::string &line, const char *key, std::string *out) {
    /* Tolerate whitespace after the colon: a serializer that pretty-prints
     * `"k": "v"` is still valid JSON, and a parser that only accepts `"k":"v"`
     * rejects it as corruption -- which then looks like a dead runner. */
    const std::string pat = std::string("\"") + key + "\":";
    const size_t a = line.find(pat);
    if (a == std::string::npos) return false;
    size_t b = a + pat.size();
    while (b < line.size() && line[b] == ' ') ++b;
    if (b >= line.size() || line[b] != '"') return false;
    ++b;
    const size_t e = line.find('"', b);
    if (e == std::string::npos) return false;
    *out = line.substr(b, e - b);
    return true;
}

bool json_num(const std::string &line, const char *key, long long *out) {
    const std::string pat = std::string("\"") + key + "\":";
    const size_t a = line.find(pat);
    if (a == std::string::npos) return false;
    size_t b = a + pat.size();
    while (b < line.size() && (line[b] == ' ')) ++b;
    const size_t st = b;
    if (b < line.size() && (line[b] == '-' || line[b] == '+')) ++b;
    while (b < line.size() && (isdigit((unsigned char)line[b]) || line[b] == '.')) ++b;
    if (b == st) return false;
    *out = std::atoll(line.substr(st, b - st).c_str());
    return true;
}

/* Like json_num but keeps the fraction: eps rides the wire as a float literal
 * (`"eps":2.0`), and json_num -> atoll would truncate a fractional scalar to
 * its integer part. The one-shot `invoke` path sends eps as an int so it never
 * needed this; invoke_resident sends a genuine float. */
bool json_dbl(const std::string &line, const char *key, double *out) {
    const std::string pat = std::string("\"") + key + "\":";
    const size_t a = line.find(pat);
    if (a == std::string::npos) return false;
    size_t b = a + pat.size();
    while (b < line.size() && line[b] == ' ') ++b;
    const size_t st = b;
    if (b < line.size() && (line[b] == '-' || line[b] == '+')) ++b;
    while (b < line.size() &&
           (isdigit((unsigned char)line[b]) || line[b] == '.' ||
            line[b] == 'e' || line[b] == 'E' || line[b] == '-' || line[b] == '+')) {
        ++b;
    }
    if (b == st) return false;
    *out = std::strtod(line.substr(st, b - st).c_str(), nullptr);
    return true;
}

/* Finish a reply: flush, and CHECK the flush.
 *
 * The 1 MB stdout buffer added in main() is a performance change only. If
 * correctness depended on it -- if a reply could sit in the buffer and the host
 * wait forever -- then the buffer size would silently become part of the
 * protocol, and the first output larger than it would hang instead of fail. So
 * every complete reply ends here, and a flush that does not succeed kills the
 * runner rather than leaving the host blocked on a line that will never come. */
void emit_done() {
    if (std::fflush(stdout) != 0) {
        std::fprintf(stderr, "runner[protocol]: fflush failed, errno=%d\n", errno);
        std::fflush(stderr);
        std::exit(4);
    }
}

[[noreturn]] void protocol_abort(const std::string &why) {
    /* stderr, never stdout: stdout carries protocol only. Exiting is what makes
     * the session invalid on the host side -- there is no "recover and hope". */
    std::fprintf(stderr, "runner[protocol]: %s\n", why.c_str());
    std::fflush(stderr);
    std::exit(3);
}

/* =========================================================================
 * F-A2: device-resident tensor ops.
 *
 * Everything above keeps a buffer for exactly one call and frees it on the way
 * out (the `invoke` path's `rpc_free` at the end is the whole design there). The
 * residency ops invert that: a buffer allocated by `buffer_alloc` OUTLIVES the
 * call that made it and is addressed on later calls by the fd it was registered
 * under. That fd -- from `rpcmem_to_fd` over the rpcmem base pointer -- is the
 * one the host records in a DeviceTensorDesc and the device looks up here.
 *
 * The invariants that make "K1's output IS K2's input" a checkable fact rather
 * than a claim:
 *
 *   * a resident buffer is freed ONLY by an explicit `buffer_release` or a
 *     `context_reset`/close -- never at the end of an `invoke_resident`. So a
 *     kernel's output stays put for the next kernel to read.
 *   * every operand names its buffer by fd + mapping_generation. A generation
 *     that is not the live one is refused before the kernel runs (the domain was
 *     rebuilt; the fd would resolve to a different buffer now). This is the
 *     device half of the host's stale-tensor guard.
 *   * a buffer carries the same position-dependent canary as every other
 *     allocation, checked after every kernel: a resident buffer that a kernel
 *     overran is caught here, not as wrong numbers three invokes later.
 *   * an operand's [byte_offset, byte_offset+logical_bytes) must fit inside the
 *     registered allocation. A view at a nonzero offset is legal (K2 consuming a
 *     slice of K1's output); a span past the end is a hard reject.
 * ========================================================================= */

/* mapping generation: bumped by context_reset. A descriptor stamped with an
 * older value named a buffer in a domain that no longer exists. Starts at 1 to
 * agree with the host (a default-constructed generation 0 can then never
 * validate against a live context). */
long long g_mapping_generation = 1;

struct ResidentBuffer {
    std::string allocation_id;   /* host-facing handle, echoed on every op */
    int fd = -1;                 /* rpcmem_to_fd(base): the descriptor's key */
    unsigned char *mem = nullptr;/* allocation base; canary lives beyond logical */
    int nbytes = 0;              /* LOGICAL length; alloc_size() adds the canary */
    long long generation = 0;    /* the domain this buffer was minted in */
};

std::vector<ResidentBuffer> g_resident;
long g_res_allocs = 0, g_res_releases = 0, g_res_invokes = 0;

int resident_find_by_id(const std::string &id) {
    for (size_t i = 0; i < g_resident.size(); ++i) {
        if (g_resident[i].allocation_id == id) return (int)i;
    }
    return -1;
}

int resident_find_by_fd(int fd) {
    for (size_t i = 0; i < g_resident.size(); ++i) {
        if (g_resident[i].fd == fd) return (int)i;
    }
    return -1;
}

void resident_erase(size_t i) {
    rpc_free(g_resident[i].mem);
    ++g_res_releases;
    g_resident.erase(g_resident.begin() + (long)i);
}

void resident_clear() {
    while (!g_resident.empty()) resident_erase(g_resident.size() - 1);
}

/* F-A3.7: the persistent (fd, generation) mapping registry. A storage's fd is
 * fastrpc_mmap-ed exactly once at buffer_alloc (out of the measurement window)
 * and fastrpc_munmap-ed exactly once at buffer_release / context_reset / close;
 * invoke_resident only looks up a HIT. The map hook recovers the allocation
 * base (mem) from g_resident by fd -- the registry stores only (fd, generation,
 * storage) so it stays a pure, board-free-testable table. */
helion_resident_registry g_map_registry;

int registry_map_hook(void * /*ctx*/, long long fd, long long storage_bytes) {
    const int i = resident_find_by_fd((int)fd);
    if (i < 0) return -1;  /* no backing allocation -- cannot map */
    return fastrpc_mmap(CDSP_DOMAIN_ID, (int)fd, g_resident[(size_t)i].mem, 0,
                        (size_t)storage_bytes, FASTRPC_MAP_FD);
}

void registry_unmap_hook(void * /*ctx*/, long long fd) {
    fastrpc_munmap(CDSP_DOMAIN_ID, (int)fd, nullptr, 0);
}

/* F-A3.8: the per-storage copy-coherency state machine and its two directional
 * boundary hooks. The machine is pure C (board-free-testable); these hooks are
 * the runner's binding of its coherency boundaries to the actual rpcmem
 * backing. This SDK has NO host per-range cache-sync API (rpcmem.h / libcdsprpc
 * export only alloc/free/to_fd + fastrpc_mmap), so the resident buffers are
 * allocated UNCACHED in rpc_alloc: a host memcpy is coherent with the DSP by
 * construction. Each hook therefore only VERIFIES that `fd` names a live
 * backing (a missing backing is a real fault -> non-zero -> the machine
 * surfaces HEX_ERR_RES_MAP_FAILED and the copy op aborts rather than run
 * against an unmapped fd). The [offset, span) is recorded by the machine for
 * the ledger + range check.
 *   host->device (after H2D memcpy): the uncached host write is DSP-visible;
 *   device->host (before D2H read):  the uncached host read sees DSP content. */
helion_resident_coherency g_coherency;

int coherency_flush_hook(void * /*ctx*/, long long fd, long long /*offset*/,
                         long long /*span*/) {
    const int i = resident_find_by_fd((int)fd);
    if (i < 0) return -1;  /* no backing allocation -- cannot be coherent */
    return 0;              /* uncached backing: host write already DSP-visible */
}

int coherency_invalidate_hook(void * /*ctx*/, long long fd, long long /*offset*/,
                              long long /*span*/) {
    const int i = resident_find_by_fd((int)fd);
    if (i < 0) return -1;  /* no backing allocation -- cannot be coherent */
    return 0;              /* uncached backing: host read sees latest DSP bytes */
}

/* F-A8.0: ONE teardown sequence for every resident-session exit.
 *
 * Normal close and stdin EOF used to duplicate this lifecycle and had drifted:
 * EOF freed resident rpcmem before resetting the persistent mapping registry.
 * Keep the order in one function so a future lifecycle edit cannot repair one
 * exit while leaving the other unsafe. Registry/coherency state is dropped
 * while every fd still names live rpcmem, then the buffers and domain die. */
void teardown_resident_session(remote_handle64 h) {
    cache_clear();
    helion_resident_registry_reset(&g_map_registry, registry_unmap_hook, nullptr);
    helion_resident_coherency_reset(&g_coherency);
    resident_clear();
    helion_hexagon_close(h);
    ++g_domain_closes;
}

/* One operand descriptor as parsed off the invoke_resident request.
 *
 * The host sends inputs:[{desc},...] and output:{desc} -- NESTED objects the
 * flat json_num/json_str cannot reach. rather than pull in a full JSON parser
 * (both sides are machine-generated, and a parser is one more thing that can be
 * subtly wrong on the device), the fields are read out of a single {..} object
 * span with a scoped variant of the flat readers: find the object by scanning
 * balanced braces, then read each key WITHIN that span. Anything these cannot
 * read is corruption and aborts -- never a guessed value. */
struct OperandDesc {
    int fd = -1;
    long long byte_offset = 0;
    long long storage_bytes = 0;
    long long logical_bytes = 0;
    long long mapping_generation = 0;
    /* F-A2.3: the real layout, carried from the host and packed for the DSP to
     * VALIDATE (no longer zero-filled). rank <= HELION_RESIDENT_MAX_RANK; unused
     * slots stay 0. dtype_code is the wire-string mapped to its stable code. */
    int dtype_code = 0;
    int rank = 0;
    long long shape[HELION_RESIDENT_MAX_RANK] = {0, 0, 0, 0};
    long long strides[HELION_RESIDENT_MAX_RANK] = {0, 0, 0, 0};
};

/* Map a wire dtype string to its stable resident dtype_code (mirror of abi.py
 * RESIDENT_DTYPE_CODES). Returns false for an unknown string -- the runner does
 * not invent a code; a descriptor it cannot classify is corruption. int4 is on
 * the wire map for completeness but is out of the PoC scope; the DSP validator
 * rejects it by itemsize, so the runner still carries the real code through. */
bool dtype_string_to_code(const std::string &s, int *code) {
    if (s == "fp32")  { *code = HELION_RESIDENT_DTYPE_FP32;  return true; }
    if (s == "fp16")  { *code = HELION_RESIDENT_DTYPE_FP16;  return true; }
    if (s == "int32") { *code = HELION_RESIDENT_DTYPE_INT32; return true; }
    if (s == "int8")  { *code = HELION_RESIDENT_DTYPE_INT8;  return true; }
    if (s == "uint8") { *code = HELION_RESIDENT_DTYPE_UINT8; return true; }
    if (s == "int4")  { *code = HELION_RESIDENT_DTYPE_INT4;  return true; }
    return false;
}

/* Return [start,end) of the object VALUE for `key` (the span from its '{' to the
 * matching '}', inclusive), or false if the key/object is absent or unbalanced.
 * Scans balanced braces so a nested object inside the value does not end it
 * early -- the descriptors are flat today, but a brace-counting scan is correct
 * regardless and cannot be fooled by a future nested field. */
bool json_object_span(const std::string &line, const char *key, size_t from,
                      size_t *start, size_t *end) {
    const std::string pat = std::string("\"") + key + "\":";
    const size_t a = line.find(pat, from);
    if (a == std::string::npos) return false;
    size_t b = a + pat.size();
    while (b < line.size() && line[b] == ' ') ++b;
    if (b >= line.size() || line[b] != '{') return false;
    int depth = 0;
    for (size_t i = b; i < line.size(); ++i) {
        if (line[i] == '{') ++depth;
        else if (line[i] == '}') {
            if (--depth == 0) { *start = b; *end = i + 1; return true; }
        }
    }
    return false;
}

/* The next balanced {..} object at or after `from`, up to `limit`. Used to walk
 * the inputs:[{..},{..}] array one operand at a time: find the array's opening
 * bracket once, then step this from each object's end. Returns false when the
 * next '{' is past `limit` (the array closed) or none remains. */
bool next_object_span(const std::string &line, size_t from, size_t limit,
                      size_t *start, size_t *end) {
    const size_t b = line.find('{', from);
    if (b == std::string::npos || b >= limit) return false;
    int depth = 0;
    for (size_t i = b; i < line.size(); ++i) {
        if (line[i] == '{') ++depth;
        else if (line[i] == '}') {
            if (--depth == 0) { *start = b; *end = i + 1; return true; }
        }
    }
    return false;
}

/* Read `key`'s numeric value within the object span [start,end). Same parsing
 * tolerance as json_num (whitespace after the colon), but bounded to the object
 * span so a same-named key elsewhere on the line cannot bleed in. */
bool desc_num(const std::string &line, size_t start, size_t end, const char *key,
              long long *out) {
    const std::string pat = std::string("\"") + key + "\":";
    const size_t a = line.find(pat, start);
    if (a == std::string::npos || a >= end) return false;
    size_t b = a + pat.size();
    while (b < end && line[b] == ' ') ++b;
    const size_t st = b;
    if (b < end && (line[b] == '-' || line[b] == '+')) ++b;
    while (b < end && (isdigit((unsigned char)line[b]) || line[b] == '.')) ++b;
    if (b == st) return false;
    *out = std::atoll(line.substr(st, b - st).c_str());
    return true;
}

/* Read `key`'s STRING value within the object span [start,end): the bytes
 * between the opening and closing double-quote after the colon. No escape
 * handling -- the dtype strings the host emits are a fixed alphanumeric set
 * (fp32/fp16/int32/int8/uint8/int4), so a quote or backslash inside is
 * corruption, not a value. Bounded to the span so a same-named key elsewhere
 * cannot bleed in. */
bool desc_str(const std::string &line, size_t start, size_t end, const char *key,
              std::string *out) {
    const std::string pat = std::string("\"") + key + "\":";
    const size_t a = line.find(pat, start);
    if (a == std::string::npos || a >= end) return false;
    size_t b = a + pat.size();
    while (b < end && line[b] == ' ') ++b;
    if (b >= end || line[b] != '"') return false;
    const size_t st = ++b;
    while (b < end && line[b] != '"') ++b;
    if (b >= end) return false;
    *out = line.substr(st, b - st);
    return true;
}

/* Read `key`'s ARRAY-of-integers value within [start,end) into `out` (up to
 * `max` entries), returning the count via `*n`. Reads the bracketed list right
 * after the colon: "[1, 3, 5]". A count above `max` (a rank past
 * HELION_RESIDENT_MAX_RANK) is corruption and returns false rather than
 * truncating silently. Bounded to the span. */
bool desc_int_array(const std::string &line, size_t start, size_t end,
                    const char *key, long long *out, int max, int *n) {
    const std::string pat = std::string("\"") + key + "\":";
    const size_t a = line.find(pat, start);
    if (a == std::string::npos || a >= end) return false;
    size_t b = a + pat.size();
    while (b < end && line[b] == ' ') ++b;
    if (b >= end || line[b] != '[') return false;
    ++b;
    int count = 0;
    while (b < end && line[b] != ']') {
        while (b < end && (line[b] == ' ' || line[b] == ',')) ++b;
        if (b < end && line[b] == ']') break;
        const size_t stv = b;
        if (b < end && (line[b] == '-' || line[b] == '+')) ++b;
        while (b < end && isdigit((unsigned char)line[b])) ++b;
        if (b == stv) return false;  /* a non-numeric token in the array */
        if (count >= max) return false;  /* more entries than the struct holds */
        out[count++] = std::atoll(line.substr(stv, b - stv).c_str());
    }
    if (b >= end || line[b] != ']') return false;  /* array never closed */
    *n = count;
    return true;
}

/* Parse a descriptor object at [start,end). Every field the device needs to
 * address the buffer and prove the access in bounds is REQUIRED: a truncated
 * descriptor is corruption, not a set of defaults to fill in.
 *
 * F-A2.3: dtype/rank/shape/strides are now consumed here too. The runner does
 * NOT interpret them (it addresses whole bytes by offset+length as before); it
 * maps the dtype string to its stable code and carries the real rank/shape/
 * strides into the packed descriptor so the DSP can VALIDATE the layout on the
 * far side. Internal consistency the runner CAN cheaply check -- known dtype,
 * rank in [0, MAX_RANK], shape/strides lengths equal to rank -- is checked here
 * so a self-inconsistent descriptor is rejected as corruption before packing;
 * the semantic layout checks (contiguity, numel*itemsize) are the DSP's job. */
bool parse_operand(const std::string &line, size_t start, size_t end,
                   OperandDesc *d) {
    long long fd = 0;
    if (!desc_num(line, start, end, "fd", &fd) ||
        !desc_num(line, start, end, "byte_offset", &d->byte_offset) ||
        !desc_num(line, start, end, "storage_bytes", &d->storage_bytes) ||
        !desc_num(line, start, end, "logical_bytes", &d->logical_bytes) ||
        !desc_num(line, start, end, "mapping_generation", &d->mapping_generation)) {
        return false;
    }
    d->fd = (int)fd;

    std::string dtype;
    long long rank = 0;
    if (!desc_str(line, start, end, "dtype", &dtype) ||
        !desc_num(line, start, end, "rank", &rank)) {
        return false;
    }
    if (!dtype_string_to_code(dtype, &d->dtype_code)) {
        return false;  /* unknown dtype string: the runner cannot classify it */
    }
    if (rank < 0 || rank > HELION_RESIDENT_MAX_RANK) {
        return false;  /* rank past what the descriptor holds */
    }
    d->rank = (int)rank;
    int ns = 0, nt = 0;
    if (!desc_int_array(line, start, end, "shape", d->shape,
                        HELION_RESIDENT_MAX_RANK, &ns) ||
        !desc_int_array(line, start, end, "strides", d->strides,
                        HELION_RESIDENT_MAX_RANK, &nt)) {
        return false;
    }
    if (ns != d->rank || nt != d->rank) {
        return false;  /* shape/strides length must match the declared rank */
    }
    return true;
}

/* Resolve an operand to a base pointer for the kernel call.
 *
 * Every check here is one the host also made (generation, bounds, storage
 * agreement), and that is deliberate: the host guard keeps a bad call off the
 * wire, the device guard means a corrupt or forged descriptor that somehow
 * arrives still cannot make the kernel read outside a registered buffer. A
 * failure is an ABI-band rc (>= HELION_ABI_RESIDENT_BASE), so the host records
 * it as "the call was malformed and the kernel never ran", not a kernel status.
 *
 * Returns the base pointer of the addressed buffer on success (the RPC still
 * receives the allocation base with the LOGICAL length, exactly as the one-shot
 * path does -- the offset is applied by the kernel from M/N/K, not by handing it
 * a sub-range pointer whose canary would be invisible). *rc names the operand's
 * span for the kernel; on failure returns nullptr and sets *abi_rc. */
#define HELION_ABI_RESIDENT_BASE 1900
#define HELION_ABI_RES_UNKNOWN_FD   (HELION_ABI_RESIDENT_BASE + 1)
#define HELION_ABI_RES_STALE_GEN    (HELION_ABI_RESIDENT_BASE + 2)
#define HELION_ABI_RES_OOB          (HELION_ABI_RESIDENT_BASE + 3)
#define HELION_ABI_RES_STORAGE_SKEW (HELION_ABI_RESIDENT_BASE + 4)

ResidentBuffer *resolve_operand(const OperandDesc &d, int *abi_rc) {
    const int i = resident_find_by_fd(d.fd);
    if (i < 0) { *abi_rc = HELION_ABI_RES_UNKNOWN_FD; return nullptr; }
    ResidentBuffer &rb = g_resident[(size_t)i];
    if (d.mapping_generation != rb.generation) {
        *abi_rc = HELION_ABI_RES_STALE_GEN;
        return nullptr;
    }
    /* the host sends the whole-allocation size too; a disagreement means host
     * and device do not share the same idea of this buffer, which must surface
     * here rather than as an off-by-a-buffer read. */
    if (d.storage_bytes != rb.nbytes) {
        *abi_rc = HELION_ABI_RES_STORAGE_SKEW;
        return nullptr;
    }
    if (d.byte_offset < 0 || d.logical_bytes < 0 ||
        d.byte_offset + d.logical_bytes > rb.nbytes) {
        *abi_rc = HELION_ABI_RES_OOB;
        return nullptr;
    }
    *abi_rc = HEX_OK;
    return &rb;
}

/* Emit the reply for a resident op that failed at the marshaling layer: an
 * ABI-band rpc_rc, the kernel never ran. Mirrors the invoke reply shape enough
 * that the host's rc_band sees an abi_error and raises DeviceTensorABIError. */
void emit_resident_abi_error(const std::string &sid, long long rid,
                             const char *op, int abi_rc, const std::string &why) {
    std::printf(
        "{\"op\":\"%s\",\"session_id\":\"%s\",\"request_id\":%lld,"
        "\"rpc_rc\":%d,\"detail\":\"%s\"}\n",
        op, sid.c_str(), rid, abi_rc, why.c_str());
    emit_done();
}

/* Pack the fixed 112-byte little-endian operand descriptor the DSP resolver
 * reads, via the SAME pure-C packer (helion_resident_pack_desc) the DSP ships
 * with -- runner and DSP therefore cannot disagree on the wire layout.
 *
 * F-A2.3: the REAL dtype_code/rank/shape/strides are written (no zero-fill,
 * the F-A2.2 gap). The registry is the authority for fd/generation/storage, so
 * those come from the ResidentBuffer; byte_offset/logical_bytes and the layout
 * come from the parsed operand. The DSP validates the layout before addressing
 * anything. */
void pack_operand_desc(unsigned char *d, const ResidentBuffer &rb,
                       const OperandDesc &o) {
    helion_resident_pack_desc(d, rb.fd, rb.generation, rb.nbytes,
                              o.byte_offset, o.logical_bytes,
                              o.dtype_code, o.rank, o.shape, o.strides);
}

/* Little-endian readers over the DSP-authored evidence record. The runner does
 * NOT author these bytes -- the DSP packs them with helion_resident_pack_evidence
 * after it maps every fd and resolves every operand -- and these readers only
 * TRANSCRIBE them into the JSON reply. The layout is the fixed
 * HELION_RESIDENT_EVI_* offsets from the generated header. */
long long evi_i64(const unsigned char *e, int off) {
    long long v = 0;
    for (int i = 0; i < 8; ++i) v |= (long long)e[off + i] << (8 * i);
    return v;
}
int evi_i32(const unsigned char *e, int off) {
    unsigned int v = 0;
    for (int i = 0; i < 4; ++i) v |= (unsigned int)e[off + i] << (8 * i);
    return (int)v;
}


void load_input_res(BufArg &b, const char *name) {
    if (b.bytes == 0) {
        b.mem = rpc_alloc(alloc_size(0));  /* aligned dummy; LOGICAL length stays 0 */
        if (!b.mem) protocol_abort(std::string(name) + ": dummy alloc failed");
        b.mem[0] = 0;
        fill_canary(b.mem, 0);
        return;
    }
    if (b.path.empty()) protocol_abort(std::string(name) + ": bytes>0 but no path");
    const long real = file_size(b.path);
    if (real != b.bytes) {
        protocol_abort(std::string(name) + ": declared " + std::to_string(b.bytes) +
                       " but file holds " + std::to_string(real));
    }
    b.mem = rpc_alloc(alloc_size(b.bytes));
    if (!b.mem) protocol_abort(std::string(name) + ": rpcmem_alloc failed");
    fill_canary(b.mem, b.bytes);
    std::FILE *f = std::fopen(b.path.c_str(), "rb");
    if (!f) protocol_abort(std::string(name) + ": reopen failed");
    const size_t got = std::fread(b.mem, 1, (size_t)b.bytes, f);
    std::fclose(f);
    if (got != (size_t)b.bytes) protocol_abort(std::string(name) + ": short read");
}

/* v2 inline input: the bytes arrive in the request line itself. The declared
 * byte count is authoritative -- a decode that produces any other length is a
 * hard failure, not a short buffer to work with, and the PREVIOUS request's
 * buffer is never reused as a fallback. */
void load_input_inline(BufArg &b, const std::string &b64, const char *name) {
    if (b.bytes < 0 || b.bytes > HELION_MAX_INLINE_BYTES) {
        protocol_abort(std::string(name) + ": inline length out of range: " +
                       std::to_string(b.bytes));
    }
    b.mem = rpc_alloc(alloc_size(b.bytes));
    if (!b.mem) protocol_abort(std::string(name) + ": rpcmem_alloc failed");
    fill_canary(b.mem, b.bytes);
    const long got = b64_decode(b64, b.mem, b.bytes);
    if (got != (long)b.bytes) {
        protocol_abort(std::string(name) + ": base64 decoded " +
                       std::to_string(got) + " bytes, declared " +
                       std::to_string(b.bytes));
    }
}

/* Temp-then-rename, as in the one-shot path: a failed invoke must never leave a
 * partial file that the next step reads as this invoke's result. */
void write_output_res(const BufArg &out) {
    const std::string tmp = out.path + ".part";
    std::remove(tmp.c_str());
    std::FILE *f = std::fopen(tmp.c_str(), "wb");
    if (!f) protocol_abort("cannot create " + tmp);
    const size_t wrote = std::fwrite(out.mem, 1, (size_t)out.bytes, f);
    const int cerr_ = std::fclose(f);
    if (wrote != (size_t)out.bytes || cerr_ != 0) {
        std::remove(tmp.c_str());
        protocol_abort("short write to " + tmp);
    }
    std::remove(out.path.c_str());
    if (std::rename(tmp.c_str(), out.path.c_str()) != 0) {
        protocol_abort("rename to " + out.path + " failed");
    }
}

int resident_main(const std::string &session_id, const std::string &build_id) {
    std::printf(
        "{\"event\":\"ready\",\"abi_version\":%d,\"protocol_version\":%d,"
        "\"build_id\":\"%s\",\"session_id\":\"%s\",\"pid\":%d,"
        "\"canary_bytes\":%d,\"resident_tensor_abi\":%d,\"fd_count\":%d}\n",
        HELION_HEXAGON_ABI_VERSION, HELION_RUNNER_PROTOCOL_VERSION,
        build_id.c_str(), session_id.c_str(), (int)getpid(), CANARY_BYTES,
        HELION_RESIDENT_TENSOR_ABI, fd_count());
    emit_done();

    remote_rpc_control_unsigned_module um;
    um.domain = CDSP_DOMAIN_ID;
    um.enable = 1;
    if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um)) != 0) {
        protocol_abort("unsigned PD enable failed");
    }
    remote_handle64 h = static_cast<remote_handle64>(-1);
    const int orc = helion_hexagon_open(helion_hexagon_URI "&_dom=cdsp", &h);
    if (orc != 0) protocol_abort("open rc=" + std::to_string(orc));
    ++g_domain_opens;
    /* F-A3.7: start the session's persistent mapping registry empty. Each
     * buffer_alloc maps once into it; invoke_resident is lookup-only. */
    helion_resident_registry_init(&g_map_registry);
    /* F-A3.8: start the copy-coherency state machine empty too -- each
     * buffer_alloc registers its storage, each H2D/D2H drives a boundary
     * sync, release/reset clear the state. */
    helion_resident_coherency_init(&g_coherency);

    long long last_request = 0;
    std::string line;
    /* Timing probe: the host can see only the total round trip, so the runner
     * reports how much of it was spent waiting for the request line to arrive
     * and how much writing the reply. Without this the remaining wall clock can
     * only be attributed by subtraction, which is how the last two hypotheses
     * (PTY, cin buffering) both looked plausible and were both wrong. */
    long long t_reply_done = now_us();
    long long read_wait_us = 0, reply_write_us = 0;
    while (read_line_fd(&line)) {
        read_wait_us = now_us() - t_reply_done;
        if (line.empty()) continue;
        std::string op, sid;
        long long rid = 0;
        if (!json_str(line, "op", &op) || !json_str(line, "session_id", &sid) ||
            !json_num(line, "request_id", &rid)) {
            protocol_abort("malformed request: " + line.substr(0, 120));
        }
        if (sid != session_id) protocol_abort("session_id mismatch: " + sid);
        if (rid <= last_request) {
            protocol_abort("request_id not monotonic: " + std::to_string(rid) +
                           " after " + std::to_string(last_request));
        }
        last_request = rid;

        if (op == "close") {
            /* F-A8.0: the same unmap/reset/free/close sequence as stdin EOF. */
            teardown_resident_session(h);
            std::printf(
                "{\"op\":\"close\",\"session_id\":\"%s\",\"request_id\":%lld,"
                "\"status\":\"closed\",\"fd_count\":%d,\"rpcmem_alloc\":%ld,"
                "\"rpcmem_free\":%ld,\"domain_open\":%ld,\"domain_close\":%ld,"
                "\"invoke_ok\":%ld,\"invoke_fail\":%ld,%s}\n",
                session_id.c_str(), rid, fd_count(), g_rpcmem_allocs, g_rpcmem_frees,
                g_domain_opens, g_domain_closes, g_invoke_ok, g_invoke_fail,
                cache_stats_json().c_str());
            emit_done();
            return 0;
        }
        if (op == "weight_drop") {
            std::string dkey;
            int dropped = 0;
            if (json_str(line, "cache_id", &dkey)) {
                const int i = cache_find(dkey);
                if (i >= 0) { cache_erase((size_t)i); dropped = 1; }
            } else {
                dropped = (int)g_cache.size();
                cache_clear();
            }
            std::printf(
                "{\"op\":\"weight_drop\",\"session_id\":\"%s\",\"request_id\":%lld,"
                "\"dropped\":%d,%s,\"rpcmem_alloc\":%ld,\"rpcmem_free\":%ld,"
                "\"fd_count\":%d,\"read_wait_us\":%lld,\"line_bytes\":%zu}\n",
                session_id.c_str(), rid, dropped, cache_stats_json().c_str(),
                g_rpcmem_allocs, g_rpcmem_frees, fd_count(), read_wait_us,
                line.size());
            emit_done();
            t_reply_done = now_us();
            continue;
        }
        if (op == "weight_put") {
            /* Upload-and-verify.
             *
             * Two classes of failure, deliberately not merged:
             *
             *  * TRANSPORT corruption -- a field missing, a length out of
             *    range, base64 that does not decode to the declared count --
             *    aborts. The stream itself is untrustworthy after that, and
             *    answering a request parsed out of a corrupt line is worse than
             *    dying.
             *  * CONTENT rejection -- digest mismatch, or a blob the validator
             *    refuses -- replies `stored:0` and keeps the session alive, but
             *    LEAVES NOTHING RESIDENT. Both are fail-loud; only the second
             *    is survivable, and it has to be, or "the id you just failed to
             *    upload cannot be run" would be vacuously true because the
             *    session was dead anyway.
             *
             * The slot is dropped on rejection rather than left holding its
             * previous occupant, so "after a failed upload nothing is resident"
             * is a structural property instead of a convention.
             */
            std::string hostid, sha_want, b64;
            long long wb = 0, layout = 0, wK = 0, wN = 0;
            if (!json_str(line, "host_id", &hostid) ||
                !json_str(line, "sha256", &sha_want) ||
                !json_str(line, "w_b64", &b64) ||
                !json_num(line, "w_bytes", &wb) ||
                !json_num(line, "layout", &layout) ||
                !json_num(line, "w_K", &wK) || !json_num(line, "w_N", &wN)) {
                protocol_abort("weight_put missing host_id/sha256/w_b64/w_bytes/layout/w_K/w_N");
            }
            if (wb <= 0 || wb > HELION_MAX_INLINE_BYTES) {
                protocol_abort("weight_put: length out of range: " + std::to_string(wb));
            }
            unsigned char *mem = rpc_alloc(alloc_size((int)wb));
            if (!mem) protocol_abort("weight_put: rpcmem_alloc failed");
            fill_canary(mem, (int)wb);
            const long got = b64_decode(b64, mem, (int)wb);
            if (got != (long)wb) {
                rpc_free(mem);
                protocol_abort("weight_put: base64 decoded " + std::to_string(got) +
                               " bytes, declared " + std::to_string(wb));
            }
            const char *reject = nullptr;
            int reject_status = 0;
            /* recomputed HERE, over the bytes that actually arrived. The host's
             * handle id is an identity claim; it is not evidence about bytes. */
            const std::string sha_got = sha256_hex(mem, (size_t)wb);
            if (sha_got != sha_want) {
                reject = "sha256 mismatch";
            } else {
                /* The SAME validator the kernel uses, not a summary of it: a
                 * blob the kernel would reject must never become resident, or
                 * the rejection moves to whichever call happens to use it. */
                hpk_map mp;
                reject_status = hpk_check(mem, (int)wb, (int)wK, (int)wN,
                                          (unsigned int)layout, &mp);
                if (reject_status != 0) reject = "validator";
            }
            if (reject) {
                /* An invalid upload must leave the cache exactly as it was:
                 * only the new buffer is freed, no entry is evicted, no
                 * counter but `rejects` moves. */
                rpc_free(mem);
                ++g_slot_rejects;
                std::printf(
                    "{\"op\":\"weight_put\",\"session_id\":\"%s\",\"request_id\":%lld,"
                    "\"stored\":0,\"reject\":\"%s\",\"status\":%d,"
                    "\"sha256\":\"%s\",%s,\"rpcmem_alloc\":%ld,"
                    "\"rpcmem_free\":%ld,\"fd_count\":%d}\n",
                    session_id.c_str(), rid, reject, reject_status,
                    sha_got.c_str(), cache_stats_json().c_str(),
                    g_rpcmem_allocs, g_rpcmem_frees, fd_count());
                emit_done();
                t_reply_done = now_us();
                continue;
            }
            /* The DEVICE key is derived from the bytes and from the header the
             * validator just accepted -- never from the host's handle id. A
             * host that mislabels a blob gets a key it did not predict and its
             * next invoke fails, instead of running the wrong weight. */
            const unsigned int *hw = (const unsigned int *)(const void *)mem;
            const int blob_layout = (int)hw[HPK_W_LAYOUT_ID];
            const int blob_fmtver = (int)hw[HPK_W_FORMAT_VERSION];
            char keybuf[160];
            std::snprintf(keybuf, sizeof(keybuf), "%s-%lld-%d-%d",
                          sha_got.c_str(), wb, blob_layout, blob_fmtver);
            const int already = cache_find(keybuf);
            if (already >= 0) {
                /* Same content already resident: keep the incumbent (its buffer
                 * may be in use) and drop the duplicate. Idempotent by content,
                 * which is what a content-derived key is for. */
                rpc_free(mem);
                g_cache[(size_t)already].used = ++g_lru_clock;
                ++g_slot_puts;
                std::printf(
                    "{\"op\":\"weight_put\",\"session_id\":\"%s\",\"request_id\":%lld,"
                    "\"stored\":1,\"already_resident\":1,\"device_weight_id\":\"%s\","
                    "\"host_id\":\"%s\",\"sha256\":\"%s\",\"bytes\":%d,"
                    "\"layout\":%d,\"format_version\":%d,\"evicted\":0,%s,"
                    "\"rpcmem_alloc\":%ld,\"rpcmem_free\":%ld,\"fd_count\":%d}\n",
                    session_id.c_str(), rid, keybuf, hostid.c_str(),
                    sha_got.c_str(), (int)wb, blob_layout, blob_fmtver,
                    cache_stats_json().c_str(), g_rpcmem_allocs, g_rpcmem_frees,
                    fd_count());
                emit_done();
                t_reply_done = now_us();
                continue;
            }
            if (wb > g_cache_cap) {
                rpc_free(mem);
                ++g_slot_rejects;
                protocol_abort("weight_put: blob of " + std::to_string(wb) +
                               " bytes cannot fit the cache capacity " +
                               std::to_string(g_cache_cap));
            }
            const int evicted = cache_evict_to(wb, std::string());
            WeightEntry e;
            e.key = keybuf;
            e.host_id = hostid;
            e.sha = sha_got;
            e.mem = mem;
            e.bytes = (int)wb;
            e.layout = blob_layout;
            e.fmtver = blob_fmtver;
            e.K = (int)wK;
            e.N = (int)wN;
            e.used = ++g_lru_clock;
            g_cache.push_back(e);
            g_cache_bytes += (long long)wb;
            ++g_slot_puts;
            std::printf(
                "{\"op\":\"weight_put\",\"session_id\":\"%s\",\"request_id\":%lld,"
                "\"stored\":1,\"device_weight_id\":\"%s\",\"host_id\":\"%s\","
                "\"sha256\":\"%s\",\"bytes\":%d,\"layout\":%d,\"format_version\":%d,"
                "\"evicted\":%d,%s,\"rpcmem_alloc\":%ld,\"rpcmem_free\":%ld,"
                "\"fd_count\":%d}\n",
                session_id.c_str(), rid, keybuf, hostid.c_str(), sha_got.c_str(),
                (int)wb, blob_layout, blob_fmtver, evicted,
                cache_stats_json().c_str(), g_rpcmem_allocs, g_rpcmem_frees,
                fd_count());
            emit_done();
            t_reply_done = now_us();  /* every reply stamps it, not just invoke:
                                       * a probe that skips ops reports the gap
                                       * since some earlier request instead */
            continue;
        }
        /* ---- F-A2 resident-tensor ops ------------------------------------
         *
         * All six answer on the SAME synchronous channel as the ops above; a
         * marshaling error (bad field, unknown fd, stale generation, out of
         * bounds) that leaves the STREAM trustworthy replies with an ABI-band
         * rpc_rc and keeps the session -- only genuine stream corruption
         * (missing op fields) aborts. A resident buffer is freed ONLY here, by
         * buffer_release or context_reset; never at the tail of an invoke. */
        if (op == "buffer_alloc") {
            long long nb = 0;
            if (!json_num(line, "nbytes", &nb) || nb <= 0) {
                protocol_abort("buffer_alloc: missing/invalid nbytes");
            }
            if (nb > HELION_MAX_INLINE_BYTES) {
                protocol_abort("buffer_alloc: nbytes out of range: " +
                               std::to_string(nb));
            }
            unsigned char *mem = rpc_alloc(alloc_size((int)nb));
            if (!mem) protocol_abort("buffer_alloc: rpcmem_alloc failed");
            fill_canary(mem, (int)nb);
            /* the fd is what the descriptor carries; retaining the rpcmem
             * buffer AND its fd across calls is the whole gap this closes --
             * without it FastRPC re-maps every call because nothing holds it. */
            const int fd = rpcmem_to_fd(mem);
            if (fd < 0) {
                rpc_free(mem);
                protocol_abort("buffer_alloc: rpcmem_to_fd returned " +
                               std::to_string(fd));
            }
            char idbuf[64];
            std::snprintf(idbuf, sizeof(idbuf), "res%ld", g_res_allocs);
            ResidentBuffer rb;
            rb.allocation_id = idbuf;
            rb.fd = fd;
            rb.mem = mem;
            rb.nbytes = (int)nb;
            rb.generation = g_mapping_generation;
            g_resident.push_back(rb);
            ++g_res_allocs;
            /* F-A3.7: map this storage ONCE, here, out of the measurement
             * window. invoke_resident later does a lookup-only HIT and never
             * calls fastrpc_mmap on the hot path. The registry storage_bytes is
             * nb -- exactly what resolve_operand requires the descriptor to
             * carry -- so the warm lookup identity matches bit-for-bit. A map
             * failure here rolls back the registry entry (prepare is
             * all-or-nothing); we then drop the rpcmem buffer and abort so no
             * half-mapped storage is ever advertised as resident. */
            {
                helion_resident_map_operand op;
                op.fd = fd;
                op.generation = rb.generation;
                op.storage_bytes = nb;
                const int prc = helion_resident_registry_prepare(
                    &g_map_registry, &op, 1,
                    registry_map_hook, registry_unmap_hook, nullptr);
                if (prc != HEX_OK) {
                    g_resident.pop_back();
                    rpc_free(mem);
                    protocol_abort("buffer_alloc: registry map failed rc=" +
                                   std::to_string(prc));
                }
                /* F-A3.8: track this storage's consistency state. It starts
                 * coherent; the first H2D will flush host->device before any
                 * invoke reads it. Registering here (same fd/generation/storage
                 * as the mapping) keeps the two tables in lockstep. */
                const int crc = helion_resident_coherency_register(
                    &g_coherency, fd, rb.generation, nb);
                if (crc != HEX_OK) {
                    helion_resident_registry_release(
                        &g_map_registry, fd, registry_unmap_hook, nullptr);
                    g_resident.pop_back();
                    rpc_free(mem);
                    protocol_abort("buffer_alloc: coherency register failed rc=" +
                                   std::to_string(crc));
                }
            }
            std::printf(
                "{\"op\":\"buffer_alloc\",\"session_id\":\"%s\","
                "\"request_id\":%lld,\"allocation_id\":\"%s\",\"fd\":%d,"
                "\"nbytes\":%d,\"mapping_generation\":%lld,\"fd_count\":%d}\n",
                session_id.c_str(), rid, rb.allocation_id.c_str(), fd, (int)nb,
                g_mapping_generation, fd_count());
            emit_done();
            t_reply_done = now_us();
            continue;
        }
        if (op == "buffer_copy_h2d") {
            std::string aid, b64;
            long long off = 0, nb = 0;
            if (!json_str(line, "allocation_id", &aid) ||
                !json_num(line, "byte_offset", &off) ||
                !json_num(line, "nbytes", &nb) ||
                !json_str(line, "data_b64", &b64)) {
                protocol_abort("buffer_copy_h2d: missing fields");
            }
            const int i = resident_find_by_id(aid);
            if (i < 0) protocol_abort("buffer_copy_h2d: unknown allocation " + aid);
            ResidentBuffer &rb = g_resident[(size_t)i];
            if (off < 0 || nb < 0 || off + nb > rb.nbytes) {
                protocol_abort("buffer_copy_h2d: span out of bounds");
            }
            const long got = b64_decode(b64, rb.mem + off, nb);
            if (got != (long)nb) {
                protocol_abort("buffer_copy_h2d: decoded " + std::to_string(got) +
                               " bytes, declared " + std::to_string(nb));
            }
            if (!canary_intact(rb.mem, rb.nbytes)) {
                protocol_abort("buffer_copy_h2d: canary broken on " + aid);
            }
            /* F-A3.8 boundary: AFTER the host memcpy, flush host->device over
             * exactly the written [off, nb) so the DSP sees this write before
             * any invoke reads the storage. Under the F-A3.7 alloc-time mapping
             * this is what was missing -- the DSP read stale backing. A flush
             * failure means the write is NOT visible, so we abort rather than
             * advertise the copy as complete. */
            {
                const int hrc = helion_resident_coherency_note_h2d_write(
                    &g_coherency, rb.fd, off, nb, coherency_flush_hook, nullptr);
                if (hrc != HEX_OK) {
                    protocol_abort("buffer_copy_h2d: host->device sync fd=" +
                                   std::to_string(rb.fd) + " rc=" +
                                   std::to_string(hrc));
                }
            }
            std::printf(
                "{\"op\":\"buffer_copy_h2d\",\"session_id\":\"%s\","
                "\"request_id\":%lld,\"copied\":%lld}\n",
                session_id.c_str(), rid, nb);
            emit_done();
            t_reply_done = now_us();
            continue;
        }
        if (op == "buffer_copy_d2h") {
            std::string aid;
            long long off = 0, nb = 0;
            if (!json_str(line, "allocation_id", &aid) ||
                !json_num(line, "byte_offset", &off) ||
                !json_num(line, "nbytes", &nb)) {
                protocol_abort("buffer_copy_d2h: missing fields");
            }
            const int i = resident_find_by_id(aid);
            if (i < 0) protocol_abort("buffer_copy_d2h: unknown allocation " + aid);
            ResidentBuffer &rb = g_resident[(size_t)i];
            if (off < 0 || nb < 0 || off + nb > rb.nbytes) {
                protocol_abort("buffer_copy_d2h: span out of bounds");
            }
            const long long enc = (nb + 2) / 3 * 4 + 1024;
            if (enc > HELION_MAX_REPLY_BYTES) {
                protocol_abort("buffer_copy_d2h: reply would exceed the limit");
            }
            /* F-A3.8 boundary: BEFORE the host reads the storage, invalidate
             * device->host over exactly the read [off, nb) IF the DSP wrote it
             * (device_dirty) so the host sees the latest DSP content. A storage
             * the device never wrote is already coherent and no sync fires. A
             * failed invalidate means the host may still see stale bytes, so we
             * abort rather than emit them. */
            {
                const int drc = helion_resident_coherency_note_d2h_read(
                    &g_coherency, rb.fd, off, nb, coherency_invalidate_hook,
                    nullptr);
                if (drc != HEX_OK) {
                    protocol_abort("buffer_copy_d2h: device->host sync fd=" +
                                   std::to_string(rb.fd) + " rc=" +
                                   std::to_string(drc));
                }
            }
            std::string data_b64;
            b64_encode(rb.mem + off, nb, &data_b64);
            std::printf(
                "{\"op\":\"buffer_copy_d2h\",\"session_id\":\"%s\","
                "\"request_id\":%lld,\"data_b64\":\"%s\"}\n",
                session_id.c_str(), rid, data_b64.c_str());
            emit_done();
            t_reply_done = now_us();
            continue;
        }
        if (op == "buffer_release") {
            std::string aid;
            if (!json_str(line, "allocation_id", &aid)) {
                protocol_abort("buffer_release: missing allocation_id");
            }
            const int i = resident_find_by_id(aid);
            /* An unknown allocation id is NOT a silent no-op: the host already
             * drops a stale-generation storage locally and never reaches here,
             * and its per-storage released flag stops any second send, so a
             * release the device does not recognize is genuine corruption -- a
             * double free, a wrong id, or a release racing a reset. Abort loud,
             * exactly as every other op does for an unknown id (see
             * buffer_copy_d2h). A quiet released:0 would let a double-free pass
             * for success. */
            if (i < 0) {
                protocol_abort("buffer_release: unknown allocation " + aid +
                               " (double free or wrong id -- residency holds " +
                               std::to_string(g_resident.size()) + " buffers)");
            }
            /* F-A3.7: unmap this storage's fd exactly once, symmetric with the
             * single fastrpc_mmap buffer_alloc performed. The registry release
             * fails loud on an unknown fd (a double free the host bypasses),
             * matching the allocation-id guard above. Release BEFORE freeing the
             * rpcmem buffer so the fd is still valid for fastrpc_munmap. */
            {
                const long long fd = g_resident[(size_t)i].fd;
                const int rrc = helion_resident_registry_release(
                    &g_map_registry, fd, registry_unmap_hook, nullptr);
                if (rrc != HEX_OK) {
                    protocol_abort("buffer_release: registry release fd=" +
                                   std::to_string(fd) + " rc=" +
                                   std::to_string(rrc));
                }
                /* F-A3.8: drop the coherency state for this storage too --
                 * symmetric with the mapping release. Unknown fd fails loud,
                 * matching the registry release. */
                const int crc = helion_resident_coherency_release(&g_coherency,
                                                                  fd);
                if (crc != HEX_OK) {
                    protocol_abort("buffer_release: coherency release fd=" +
                                   std::to_string(fd) + " rc=" +
                                   std::to_string(crc));
                }
            }
            resident_erase((size_t)i);
            std::printf(
                "{\"op\":\"buffer_release\",\"session_id\":\"%s\","
                "\"request_id\":%lld,\"released\":1}\n",
                session_id.c_str(), rid);
            emit_done();
            t_reply_done = now_us();
            continue;
        }
        if (op == "context_reset") {
            /* Bump FIRST, then free: even if the reply is lost and the session
             * dies, every outstanding descriptor is already a stale generation
             * on the host side. The device drops every resident buffer -- the
             * domain the host is rebuilding no longer maps any of them. */
            long long want_gen = 0;
            json_num(line, "mapping_generation", &want_gen);
            ++g_mapping_generation;
            /* F-A3.7: unmap every live storage (reverse order) and clear the
             * registry before freeing the rpcmem buffers -- the whole session's
             * mappings go at once on the reset/close path. */
            helion_resident_registry_reset(&g_map_registry, registry_unmap_hook,
                                           nullptr);
            helion_resident_coherency_reset(&g_coherency);
            resident_clear();
            std::printf(
                "{\"op\":\"context_reset\",\"session_id\":\"%s\","
                "\"request_id\":%lld,\"mapping_generation\":%lld}\n",
                session_id.c_str(), rid, g_mapping_generation);
            emit_done();
            t_reply_done = now_us();
            continue;
        }
        if (op == "invoke_resident") {
            /* K1/K2 are two DISTINCT kernel_ids mapped to two mode selectors,
             * two ordered helion_hexagon_run calls. There is no fused path: this
             * op runs ONE kernel over resident operands and writes into a
             * resident output, leaving both buffers registered. */
            std::string kid;
            long long mode = 0, M = 0, N = 0, K = 0;
            double eps = 0;
            if (!json_str(line, "kernel_id", &kid)) {
                protocol_abort("invoke_resident: missing kernel_id");
            }
            json_num(line, "mode", &mode);
            json_num(line, "M", &M);
            json_num(line, "N", &N);
            json_num(line, "K", &K);
            json_dbl(line, "eps", &eps);
            long long abiv = HELION_HEXAGON_ABI_VERSION;
            json_num(line, "abi_version", &abiv);

            /* The input operands live in inputs:[{...}]; walk each balanced
             * object between the inputs array bracket and the output object, so
             * a stray "fd" elsewhere on the line cannot be read as an operand. */
            OperandDesc in_desc[3];
            int n_inputs = 0;
            {
                const std::string apat = "\"inputs\":";
                const size_t aa = line.find(apat);
                if (aa == std::string::npos) {
                    protocol_abort("invoke_resident: missing inputs");
                }
                /* the inputs array closes before "output": bound the walk there
                 * so the output descriptor is never mistaken for a fourth input. */
                size_t out_at = line.find("\"output\":", aa);
                if (out_at == std::string::npos) out_at = line.size();
                size_t scan = aa + apat.size();
                while (n_inputs < 3) {
                    size_t s = 0, e = 0;
                    if (!next_object_span(line, scan, out_at, &s, &e)) break;
                    if (!parse_operand(line, s, e, &in_desc[n_inputs])) {
                        protocol_abort("invoke_resident: malformed input descriptor");
                    }
                    scan = e;
                    ++n_inputs;
                }
            }
            if (n_inputs < 1) {
                protocol_abort("invoke_resident: no input descriptor parsed");
            }
            size_t os = 0, oe = 0;
            OperandDesc out_desc;
            if (!json_object_span(line, "output", 0, &os, &oe) ||
                !parse_operand(line, os, oe, &out_desc)) {
                protocol_abort("invoke_resident: missing/malformed output descriptor");
            }

            /* Resolve every operand to a registered resident buffer. A failure
             * is an ABI-band rc: the kernel never ran, the session stays. */
            int abi_rc = HEX_OK;
            ResidentBuffer *ins[3] = {nullptr, nullptr, nullptr};
            ResidentBuffer *outb = nullptr;
            bool resolved = true;
            for (int i = 0; i < n_inputs && resolved; ++i) {
                ins[i] = resolve_operand(in_desc[i], &abi_rc);
                if (!ins[i]) {
                    emit_resident_abi_error(session_id, rid, "invoke_resident",
                                            abi_rc, "input operand rejected");
                    resolved = false;
                }
            }
            if (resolved) {
                outb = resolve_operand(out_desc, &abi_rc);
                if (!outb) {
                    emit_resident_abi_error(session_id, rid, "invoke_resident",
                                            abi_rc, "output operand rejected");
                    resolved = false;
                }
            }
            if (!resolved) {
                t_reply_done = now_us();
                continue;
            }

            {
                (void)abiv;
                /* F-A2.2/F-A3.4c: the resident path uses the FD+offset
                 * entrypoint, NOT the legacy pointer helion_hexagon_run. Each
                 * PRESENT operand fd was registered ONCE at buffer_alloc so the
                 * DSP can HAP_mmap it, and the operand is addressed on the DSP as
                 * dsp_base + byte_offset. The packed descriptor carries fd/
                 * generation/storage/offset/length. Every parsed input is passed
                 * (K1: three inputs; K2: two; scalar modes: one) -- in1/in2 are
                 * NO LONGER fd = -1 placeholders. NOTHING is freed here: outb
                 * stays registered so the next kernel reads it by fd -- that is
                 * residency. F-A3.7: the registration lives in the persistent
                 * session registry, mapped out of the measurement window; this
                 * hot path only looks up a HIT and never maps or unmaps. */
                unsigned char d_in[3][HELION_RESIDENT_OPERAND_DESC_BYTES];
                unsigned char d_out[HELION_RESIDENT_OPERAND_DESC_BYTES];
                for (int i = 0; i < n_inputs; ++i) {
                    pack_operand_desc(d_in[i], *ins[i], in_desc[i]);
                }
                pack_operand_desc(d_out, *outb, out_desc);

                /* rout evidence buffer: the DSP fills it via
                 * helion_resident_pack_evidence after it maps+resolves; the
                 * runner supplies the storage and only reads it back. Zeroed so
                 * that if the DSP never touches it (e.g. an early abi/version
                 * reject before mapping), the magic tag stays 0 and the host
                 * reads it as "no DSP evidence". */
                unsigned char evidence[HELION_RESIDENT_EVIDENCE_BYTES] = {0};

                /* F-A3.7: the hot path MAPS NOTHING. Every storage was
                 * registered once at buffer_alloc, out of the measurement
                 * window, into the persistent registry. Here we only build the
                 * operand list and do a map-HIT LOOKUP: each operand must name
                 * an already-registered (fd, generation, storage) -- aliasing
                 * views (same fd) collapse to the same entry, a stale generation
                 * or inconsistent storage is an abi-band reject, and an fd that
                 * was never prepared is HEX_ERR_RES_UNKNOWN_FD (a PREPARE-contract
                 * violation, never a lazy map). No DSP map/unmap syscall runs in
                 * this window -- that is the whole F-A3.7 gain. */
                helion_resident_map_operand map_ops[
                    HELION_RESIDENT_MAP_MAX_OPERANDS];
                for (int i = 0; i < n_inputs; ++i) {
                    map_ops[i].fd = in_desc[i].fd;
                    map_ops[i].generation = in_desc[i].mapping_generation;
                    map_ops[i].storage_bytes = in_desc[i].storage_bytes;
                }
                map_ops[n_inputs].fd = out_desc.fd;
                map_ops[n_inputs].generation = out_desc.mapping_generation;
                map_ops[n_inputs].storage_bytes = out_desc.storage_bytes;
                const int n_map_ops = n_inputs + 1;

                const int lookup_rc = helion_resident_registry_lookup(
                    &g_map_registry, map_ops, n_map_ops);
                const bool all_mapped = (lookup_rc == HEX_OK);
                const char *mapping = all_mapped ? "hit" : "miss";

                const long long t0_us = now_us();
                int rc;
                if (!all_mapped) {
                    /* an operand was not resident, or two aliasing operands
                     * disagreed on generation/storage: the kernel never runs,
                     * the reply is the abi-band reject, the session lives. The
                     * registry mapped nothing here, so there is nothing to undo. */
                    rc = lookup_rc;
                } else {
                    /* Absent inputs (past n_inputs) pass fd = -1 + null desc:
                     * the DSP entry counts the dense present operands and never
                     * dereferences a slot it did not map. */
                    rc = helion_hexagon_run_resident(
                        h, HELION_RESIDENT_ENTRY_ABI_VERSION, (int)mode,
                        (int)M, (int)N, (int)K, (float)eps,
                        ins[0]->fd, d_in[0], HELION_RESIDENT_OPERAND_DESC_BYTES,
                        n_inputs > 1 ? ins[1]->fd : -1,
                        n_inputs > 1 ? d_in[1] : nullptr,
                        n_inputs > 1 ? HELION_RESIDENT_OPERAND_DESC_BYTES : 0,
                        n_inputs > 2 ? ins[2]->fd : -1,
                        n_inputs > 2 ? d_in[2] : nullptr,
                        n_inputs > 2 ? HELION_RESIDENT_OPERAND_DESC_BYTES : 0,
                        outb->fd, d_out, HELION_RESIDENT_OPERAND_DESC_BYTES,
                        evidence, HELION_RESIDENT_EVIDENCE_BYTES);
                }
                const long long invoke_us = now_us() - t0_us;
                /* F-A3.7: NO per-invoke unmap. The storage stays mapped in the
                 * registry across invokes and is released once at
                 * buffer_release / context_reset / close. */
                /* F-A3.8: a successful invoke wrote the output storage on the
                 * DSP. MARK it device_dirty -- do NOT sync. The K1->K2 hand-off
                 * keeps the buffer device-resident; only a later buffer_copy_d2h
                 * pulls it back to the host (device->host invalidate there).
                 * This is the "after DSP write" boundary, and it adds ZERO
                 * host<->device sync in the invoke window. */
                if (rc == HEX_OK) {
                    helion_resident_coherency_note_device_write(&g_coherency,
                                                                outb->fd);
                }
                if (rc == HEX_OK) ++g_invoke_ok; else ++g_invoke_fail;
                ++g_res_invokes;

                /* Guard EVERY touched resident buffer -- a kernel that overran
                 * its resident output is caught now, not three invokes later. */
                int canary_ok = canary_intact(outb->mem, outb->nbytes);
                for (int i = 0; i < n_inputs; ++i) {
                    if (!canary_intact(ins[i]->mem, ins[i]->nbytes)) canary_ok = 0;
                }

                /* TRANSCRIBE the DSP-authored residency evidence. The runner
                 * authors NONE of these facts: it reads the magic the DSP
                 * stamped and the fd/generation/byte_offset/span the DSP actually
                 * addressed. abi_path is derived from the DSP magic tag, not a
                 * runner constant -- a reply that never rode the DSP (magic 0,
                 * e.g. the fd could not be mapped so run_resident never packed
                 * the record) reports abi_path=none, and the host refuses to
                 * record it as a residency result. */
                const int evi_magic = evi_i32(evidence, HELION_RESIDENT_EVI_OFF_MAGIC);
                const bool dsp_authored =
                    (evi_magic == HELION_RESIDENT_EVIDENCE_ABI_TAG);
                const char *abi_path = dsp_authored ? "fd_offset_dsp_map" : "none";
                const int evi_abi = evi_i32(evidence, HELION_RESIDENT_EVI_OFF_ABI_VERSION);
                const int evi_map = evi_i32(evidence, HELION_RESIDENT_EVI_OFF_MAPPING_STATUS);
                const long long evi_mode = evi_i64(evidence, HELION_RESIDENT_EVI_OFF_MODE);
                const int evi_nop = evi_i32(evidence, HELION_RESIDENT_EVI_OFF_N_OPERANDS);
                const int evi_nin = evi_i32(evidence, HELION_RESIDENT_EVI_OFF_N_INPUTS);
                /* Transcribe the indexed operand array (widened F-A3.4). The
                 * runner authors none of these numbers -- it walks the
                 * n_operands sub-records the DSP packed and echoes each one. in0
                 * (first input) and out (last operand) are echoed too so the
                 * residency pairing keys stay stable across the ABI widening. */
                int evi_ops_n = evi_nop;
                if (evi_ops_n < 0) evi_ops_n = 0;
                if (evi_ops_n > HELION_RESIDENT_EVIDENCE_MAX_OPERANDS)
                    evi_ops_n = HELION_RESIDENT_EVIDENCE_MAX_OPERANDS;
                std::string operands_json = "[";
                for (int i = 0; i < evi_ops_n; ++i) {
                    const int base = HELION_RESIDENT_EVI_OFF_OPERANDS +
                        i * HELION_RESIDENT_EVIDENCE_OPERAND_BYTES;
                    char ob_buf[256];
                    std::snprintf(ob_buf, sizeof(ob_buf),
                        "%s{\"fd\":%lld,\"generation\":%lld,"
                        "\"byte_offset\":%lld,\"span\":%lld,\"dsp_addr\":%lld}",
                        i ? "," : "",
                        evi_i64(evidence, base + HELION_RESIDENT_EVI_OP_OFF_FD),
                        evi_i64(evidence, base + HELION_RESIDENT_EVI_OP_OFF_GENERATION),
                        evi_i64(evidence, base + HELION_RESIDENT_EVI_OP_OFF_BYTE_OFFSET),
                        evi_i64(evidence, base + HELION_RESIDENT_EVI_OP_OFF_SPAN),
                        evi_i64(evidence, base + HELION_RESIDENT_EVI_OP_OFF_DSP_ADDR));
                    operands_json += ob_buf;
                }
                operands_json += "]";
                /* in0 = first input operand; out = last operand (the output). */
                const int evi_in0_base = HELION_RESIDENT_EVI_OFF_OPERANDS;
                const int evi_out_base = HELION_RESIDENT_EVI_OFF_OPERANDS +
                    (evi_ops_n > 0 ? evi_ops_n - 1 : 0)
                        * HELION_RESIDENT_EVIDENCE_OPERAND_BYTES;
                std::printf(
                    "{\"op\":\"invoke_resident\",\"session_id\":\"%s\","
                    "\"request_id\":%lld,\"kernel_id\":\"%s\",\"rpc_rc\":%d,"
                    "\"mode\":%d,\"invoke_us\":%lld,\"canary_ok\":%d,"
                    "\"abi_path\":\"%s\",\"mapping\":\"%s\","
                    "\"evidence\":{\"magic\":%d,\"abi_version\":%d,"
                    "\"rc\":%d,\"mapping_status\":%d,\"mode\":%lld,"
                    "\"n_operands\":%d,\"n_inputs\":%d,\"operands\":%s,"
                    "\"in0\":{\"fd\":%lld,\"generation\":%lld,"
                    "\"byte_offset\":%lld,\"span\":%lld,\"dsp_addr\":%lld},"
                    "\"out\":{\"fd\":%lld,\"generation\":%lld,"
                    "\"byte_offset\":%lld,\"span\":%lld,\"dsp_addr\":%lld}},"
                    "\"resident_invokes\":%ld,\"fd_count\":%d}\n",
                    session_id.c_str(), rid, kid.c_str(), rc, (int)mode,
                    invoke_us, canary_ok, abi_path, mapping,
                    evi_magic, evi_abi,
                    evi_i32(evidence, HELION_RESIDENT_EVI_OFF_RC), evi_map,
                    evi_mode, evi_nop, evi_nin, operands_json.c_str(),
                    evi_i64(evidence, evi_in0_base +
                                          HELION_RESIDENT_EVI_OP_OFF_FD),
                    evi_i64(evidence, evi_in0_base +
                                          HELION_RESIDENT_EVI_OP_OFF_GENERATION),
                    evi_i64(evidence, evi_in0_base +
                                          HELION_RESIDENT_EVI_OP_OFF_BYTE_OFFSET),
                    evi_i64(evidence, evi_in0_base +
                                          HELION_RESIDENT_EVI_OP_OFF_SPAN),
                    evi_i64(evidence, evi_in0_base +
                                          HELION_RESIDENT_EVI_OP_OFF_DSP_ADDR),
                    evi_i64(evidence, evi_out_base +
                                          HELION_RESIDENT_EVI_OP_OFF_FD),
                    evi_i64(evidence, evi_out_base +
                                          HELION_RESIDENT_EVI_OP_OFF_GENERATION),
                    evi_i64(evidence, evi_out_base +
                                          HELION_RESIDENT_EVI_OP_OFF_BYTE_OFFSET),
                    evi_i64(evidence, evi_out_base +
                                          HELION_RESIDENT_EVI_OP_OFF_SPAN),
                    evi_i64(evidence, evi_out_base +
                                          HELION_RESIDENT_EVI_OP_OFF_DSP_ADDR),
                    g_res_invokes, fd_count());
                emit_done();
                t_reply_done = now_us();
            }
            continue;
        }
        if (op != "invoke") protocol_abort("unknown op: " + op);


        long long mode = 0, M = 0, N = 0, K = 0, ob = 0;
        double eps = 0;
        std::string outp, runid;
        json_num(line, "mode", &mode);
        json_num(line, "M", &M);
        json_num(line, "N", &N);
        json_num(line, "K", &K);
        { long long e = 0; if (json_num(line, "eps", &e)) eps = (double)e; }
        if (!json_str(line, "run_id", &runid) || !json_str(line, "out0", &outp) ||
            !json_num(line, "out0_bytes", &ob) || ob <= 0) {
            protocol_abort("invoke missing run_id/out0/out0_bytes");
        }
        long long abiv = HELION_HEXAGON_ABI_VERSION;
        json_num(line, "abi", &abiv);

        g_alloc_us = 0;
        g_free_us = 0;
        BufArg in[3];
        bool from_slot[3] = {false, false, false};
        int slot_hit = 0;
        for (int i = 0; i < 3; ++i) {
            const std::string tag = "in" + std::to_string(i);
            std::string p, b64, want_cid;
            long long nb = 0;
            json_num(line, (tag + "_bytes").c_str(), &nb);
            in[i].bytes = (int)nb;
            /* v2: inline wins when present. A request carrying BOTH is
             * ambiguous about which is authoritative, so it is refused. */
            const bool has_b64 = json_str(line, (tag + "_b64").c_str(), &b64);
            const bool has_path = json_str(line, tag.c_str(), &p);
            const bool has_cache = json_str(line, (tag + "_cache").c_str(), &want_cid);
            if ((int)has_b64 + (int)has_path + (int)has_cache > 1) {
                protocol_abort(tag + ": both inline and path given");
            }
            if (has_cache) {
                /* A cache reference names bytes the host is NOT sending, so
                 * every disagreement is fatal rather than a reason to fall back
                 * and re-upload: silently re-uploading would turn a cache-key
                 * bug into a slow but passing test, which is exactly the bug
                 * this cache could introduce. */
                const int ci = cache_find(want_cid);
                if (ci < 0) {
                    ++g_slot_misses;
                    protocol_abort(tag + ": " + want_cid +
                                   " is not resident (cache holds " +
                                   std::to_string(g_cache.size()) + " entries)");
                }
                WeightEntry &ent = g_cache[(size_t)ci];
                if (ent.bytes != in[i].bytes) {
                    protocol_abort(tag + ": cache length mismatch, resident " +
                                   std::to_string(ent.bytes) + " != declared " +
                                   std::to_string(in[i].bytes));
                }
                if (!canary_intact(ent.mem, ent.bytes)) {
                    protocol_abort(tag + ": resident weight canary broken");
                }
                ent.used = ++g_lru_clock;
                in[i].mem = ent.mem;
                from_slot[i] = true;
                slot_hit = 1;
                ++g_slot_hits;
            } else if (has_b64) {
                load_input_inline(in[i], b64, tag.c_str());
            } else {
                if (has_path) in[i].path = p;
                load_input_res(in[i], tag.c_str());
            }
        }
        long long inline_out = 0;
        json_num(line, "out0_inline", &inline_out);
        if (inline_out) {
            /* checked here, before any work: the encoded reply is 4/3 of the
             * payload plus the JSON around it. Refusing up front means an
             * oversized shape is a clear error rather than a kernel run whose
             * result cannot be delivered. */
            const long long enc = (ob + 2) / 3 * 4 + 1024;
            if (enc > HELION_MAX_REPLY_BYTES) {
                protocol_abort("out0 would encode to " + std::to_string(enc) +
                               " bytes, over the reply limit " +
                               std::to_string((long long)HELION_MAX_REPLY_BYTES));
            }
        }
        BufArg out;
        out.path = outp;
        out.bytes = (int)ob;
        out.mem = rpc_alloc(alloc_size(out.bytes));
        if (!out.mem) protocol_abort("out0 rpcmem_alloc failed");
        std::memset(out.mem, 0xA5, (size_t)out.bytes);
        fill_canary(out.mem, out.bytes);

        /* Timed around the FastRPC call ONLY: this is the number a perf claim
         * may quote. It excludes build, adb push/pull and session open, all of
         * which dwarf the kernel and would turn any speedup into transport
         * noise. It still INCLUDES FastRPC overhead, so a compute ratio needs a
         * transport floor measured with a kernel that returns immediately --
         * the ratio of two raw invoke times understates the real one. */
        const long long t0_us = now_us();
        const int rc = helion_hexagon_run(h, (int)abiv, (int)mode, (int)M, (int)N,
                                          (int)K, (float)eps,
                                          in[0].mem, in[0].bytes,
                                          in[1].mem, in[1].bytes,
                                          in[2].mem, in[2].bytes,
                                          out.mem, out.bytes);
        const long long invoke_us = now_us() - t0_us;
        if (rc == HEX_OK) ++g_invoke_ok; else ++g_invoke_fail;

        const int canary_ok =
            canary_intact(in[0].mem, in[0].bytes) && canary_intact(in[1].mem, in[1].bytes) &&
            canary_intact(in[2].mem, in[2].bytes) && canary_intact(out.mem, out.bytes);

        std::string out_b64;
        if (inline_out) {
            b64_encode(out.mem, out.bytes, &out_b64);
        } else {
            write_output_res(out);
        }
        /* the slot buffer outlives the call -- freeing it here is what would
         * turn a cache into a use-after-free */
        for (int i = 0; i < 3; ++i) {
            if (!from_slot[i]) rpc_free(in[i].mem);
        }
        rpc_free(out.mem);

        std::printf(
            "{\"op\":\"invoke\",\"session_id\":\"%s\",\"request_id\":%lld,"
            "\"run_id\":\"%s\",\"rpc_rc\":%d,\"output_bytes\":%d,"
            "\"invoke_us\":%lld,\"canary_ok\":%d,\"mode\":%d,"
            "\"fd_count\":%d,\"device_weight_cache_hit\":%d,\"slot_hits\":%ld,"
            "\"rpcmem_alloc\":%ld,\"rpcmem_free\":%ld,\"read_wait_us\":%lld,"
            "\"prev_reply_write_us\":%lld,\"rpcmem_alloc_us\":%lld,"
            "\"rpcmem_free_us\":%lld,\"out0_b64\":\"%s\"}\n",
            session_id.c_str(), rid, runid.c_str(), rc, out.bytes, invoke_us,
            canary_ok, (int)mode, fd_count(), slot_hit, g_slot_hits,
            g_rpcmem_allocs, g_rpcmem_frees, read_wait_us, reply_write_us,
            g_alloc_us, g_free_us, out_b64.c_str());
        {
            const long long t_w0 = now_us();
            emit_done();
            reply_write_us = now_us() - t_w0;
            t_reply_done = now_us();
        }
    }
    /* EOF without an explicit close is the same teardown event as close. */
    teardown_resident_session(h);
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    /* Unsynchronise cin from C stdio and give it a large buffer.
     *
     * Measured on the board: a 22 KB request took ~52 ms to read while the same
     * 22 KB through `adb shell -T cat` took ~4.9 ms and a near-empty request to
     * this same runner took ~4.1 ms. Synchronised cin refills from the socket in
     * small pieces, and on an adb-forwarded socket each refill is a round trip,
     * so the cost was one stall per KB rather than one per request.
     *
     * Input goes through cin and output through printf -- two different streams
     * -- so dropping the synchronisation cannot reorder anything. */
    /* Give stdout ONE buffer big enough for a whole reply.
     *
     * This is the single largest win in M6. Default stdio buffering on a pipe is
     * 4 KB, so a 22 KB reply left the device as several separate writes, each
     * its own adb packet. Split-timed from the host: the first reply byte
     * arrived 9.9 ms after the request was written -- transit plus the 2 ms
     * kernel, exactly as expected -- and the REMAINING bytes of that one line
     * took a further 40.7 ms. With one buffer the reply is a single write and
     * the drain disappears: warm wall clock went 55.6 ms -> 8.7 ms at
     * M8/K2048/N512.
     *
     * Worth stating plainly because the search cost a lot: the packed weight,
     * the PTY, cin's buffering and rpcmem allocation were all suspected first
     * and all measured innocent. rpcmem alloc+free is 385 us per call. */
    static char coutbuf[1 << 20];
    std::setvbuf(stdout, coutbuf, _IOFBF, sizeof(coutbuf));
    static char cinbuf[1 << 20];
    std::ios::sync_with_stdio(false);
    std::cin.rdbuf()->pubsetbuf(cinbuf, sizeof(cinbuf));
    {   /* cache capacity: explicit, not a compiled-in secret */
        const std::string cap = opt(argc, argv, "weight-cache-bytes", false, "");
        if (!cap.empty()) {
            const long long v = std::atoll(cap.c_str());
            if (v <= 0) fail("args", "--weight-cache-bytes must be positive");
            g_cache_cap = v;
        }
    }
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--resident") == 0) {
            return resident_main(opt(argc, argv, "session-id", true),
                                 opt(argc, argv, "build-id", true));
        }
    }
    const std::string build_id = opt(argc, argv, "build-id", true);
    const std::string run_id = opt(argc, argv, "run-id", true);
    const int abi_version = std::atoi(opt(argc, argv, "abi", true).c_str());
    const int mode = std::atoi(opt(argc, argv, "mode", false, "0").c_str());
    const int M = std::atoi(opt(argc, argv, "M", false, "0").c_str());
    const int N = std::atoi(opt(argc, argv, "N", false, "0").c_str());
    const int K = std::atoi(opt(argc, argv, "K", false, "0").c_str());
    const float eps = std::strtof(opt(argc, argv, "eps", false, "0").c_str(), nullptr);

    BufArg in[3];
    for (int i = 0; i < 3; ++i) {
        const std::string tag = "in" + std::to_string(i);
        in[i].path = opt(argc, argv, tag.c_str(), false);
        in[i].bytes = std::atoi(opt(argc, argv, (tag + "-bytes").c_str(), false, "0").c_str());
    }
    BufArg out;
    out.path = opt(argc, argv, "out0", true);
    out.bytes = std::atoi(opt(argc, argv, "out0-bytes", true).c_str());
    if (out.bytes <= 0) fail("args", "out0-bytes must be > 0 (this ABI has no empty output)");

    /* No rpcmem_init(): this FastRPC build auto-initializes and does not even
     * export the symbol (libcdsprpc exports alloc/alloc2/free/to_fd only). */
    for (int i = 0; i < 3; ++i) load_input(in[i], ("in" + std::to_string(i)).c_str());
    out.mem = static_cast<unsigned char *>(rpcmem_alloc(25, 1, alloc_size(out.bytes)));
    if (!out.mem) fail("alloc", "out0: rpcmem_alloc failed");
    /* Sentinel, not zero: if the kernel never writes, a zeroed buffer looks
     * exactly like a kernel that legitimately produced zeros. */
    std::memset(out.mem, 0xA5, static_cast<size_t>(out.bytes));
    fill_canary(out.mem, out.bytes);

    /* Enable the UNSIGNED PD before opening. A JIT-built skel is not signed, and
     * without this the DSP simply refuses to load it -- surfacing as a bare
     * open rc=0x80000406 that looks like "file not found" rather than "not
     * permitted to load unsigned code". */
    remote_rpc_control_unsigned_module um;
    um.domain = CDSP_DOMAIN_ID;
    um.enable = 1;
    const int urc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));
    if (urc != 0) fail("unsigned-pd", "remote_session_control rc=" + std::to_string(urc));

    remote_handle64 h = static_cast<remote_handle64>(-1);
    const int orc = helion_hexagon_open(helion_hexagon_URI "&_dom=cdsp", &h);
    if (orc != 0) fail("open", "helion_hexagon_open rc=" + std::to_string(orc));

    const int rc = helion_hexagon_run(h, abi_version, mode, M, N, K, eps,
                                      in[0].mem, in[0].bytes,
                                      in[1].mem, in[1].bytes,
                                      in[2].mem, in[2].bytes,
                                      out.mem, out.bytes);
    helion_hexagon_close(h);

    /* Guard check BEFORE anything else touches the buffers. */
    const int canary_ok =
        canary_intact(in[0].mem, in[0].bytes) && canary_intact(in[1].mem, in[1].bytes) &&
        canary_intact(in[2].mem, in[2].bytes) && canary_intact(out.mem, out.bytes);

    /* --dump-io=DIR writes every buffer back as the DEVICE sees it after the
     * call -- logical bytes plus the guard suffix. The host then hashes the
     * logical region against what it sent (proving the callee did not mutate an
     * input) and checks the suffix itself, rather than trusting a boolean the
     * runner computed. Off by default; this is a guardrail instrument, not part
     * of the normal round trip. */
    const std::string dump_dir = opt(argc, argv, "dump-io", false);
    if (!dump_dir.empty()) {
        const char *names[4] = {"in0", "in1", "in2", "out0"};
        const BufArg *bufs[4] = {&in[0], &in[1], &in[2], &out};
        for (int i = 0; i < 4; ++i) {
            if (!bufs[i]->mem) continue;
            const std::string dp = dump_dir + "/" + names[i] + ".post";
            std::FILE *df = std::fopen(dp.c_str(), "wb");
            if (!df) fail("dump", "cannot create " + dp);
            const size_t nb = (size_t)alloc_size(bufs[i]->bytes);
            const size_t dw = std::fwrite(bufs[i]->mem, 1, nb, df);
            if (std::fclose(df) != 0 || dw != nb) fail("dump", "short write to " + dp);
        }
    }

    /* Write to a temp name, then rename: a failed or truncated run must never
     * leave a partial file that a later step reads as a result. */
    const std::string tmp = out.path + ".part";
    std::remove(tmp.c_str());
    std::FILE *f = std::fopen(tmp.c_str(), "wb");
    if (!f) fail("output", "cannot create " + tmp);
    const size_t wrote = std::fwrite(out.mem, 1, static_cast<size_t>(out.bytes), f);
    const int cerr_ = std::fclose(f);
    if (wrote != static_cast<size_t>(out.bytes) || cerr_ != 0) {
        std::remove(tmp.c_str());
        fail("output", "short write to " + tmp);
    }
    std::remove(out.path.c_str());
    if (std::rename(tmp.c_str(), out.path.c_str()) != 0) {
        fail("output", "rename " + tmp + " -> " + out.path + " failed");
    }

    std::printf(
        "{\"abi_version\":%d,\"protocol_version\":%d,\"build_id\":\"%s\","
        "\"run_id\":\"%s\",\"rpc_rc\":%d,\"output_bytes\":%d,"
        "\"canary_ok\":%d,\"canary_bytes\":%d}\n",
        abi_version, HELION_RUNNER_PROTOCOL_VERSION, build_id.c_str(),
        run_id.c_str(), rc, out.bytes, canary_ok, CANARY_BYTES);

    /* Free every allocation: the runner is invoked once per call, and a leaked
     * ION buffer accumulates across runs until allocation starts failing. */
    for (int i = 0; i < 3; ++i) {
        if (in[i].mem) rpcmem_free(in[i].mem);
    }
    rpcmem_free(out.mem);
    return 0;
}
