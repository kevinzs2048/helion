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

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "helion_hexagon.h"
#include "helion_hexagon_abi.h"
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
#define HELION_RUNNER_PROTOCOL_VERSION 2

/* Inline payloads are bounded: the JSON line is read into memory, so an
 * unbounded field is a denial of service and a silent truncation risk. The
 * packed weight blob deliberately does NOT travel this way (it is megabytes;
 * T2 makes it resident instead). */
#define HELION_MAX_INLINE_BYTES (4 * 1024 * 1024)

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

unsigned char *rpc_alloc(int bytes) {
    void *p = rpcmem_alloc(25, 1, bytes);
    if (p) ++g_rpcmem_allocs;
    return static_cast<unsigned char *>(p);
}

void rpc_free(unsigned char *p) {
    if (p) { rpcmem_free(p); ++g_rpcmem_frees; }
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

[[noreturn]] void protocol_abort(const std::string &why) {
    /* stderr, never stdout: stdout carries protocol only. Exiting is what makes
     * the session invalid on the host side -- there is no "recover and hope". */
    std::fprintf(stderr, "runner[protocol]: %s\n", why.c_str());
    std::fflush(stderr);
    std::exit(3);
}

/* Resident-mode input load. Same contract as the one-shot path -- the declared
 * byte count must equal the file's real size -- but allocations are counted, so
 * a leak across a hundred invokes is visible rather than inferred. */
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
        "\"canary_bytes\":%d,\"fd_count\":%d}\n",
        HELION_HEXAGON_ABI_VERSION, HELION_RUNNER_PROTOCOL_VERSION,
        build_id.c_str(), session_id.c_str(), (int)getpid(), CANARY_BYTES,
        fd_count());
    std::fflush(stdout);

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

    long long last_request = 0;
    std::string line;
    while (std::getline(std::cin, line)) {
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
            helion_hexagon_close(h);
            ++g_domain_closes;
            std::printf(
                "{\"op\":\"close\",\"session_id\":\"%s\",\"request_id\":%lld,"
                "\"status\":\"closed\",\"fd_count\":%d,\"rpcmem_alloc\":%ld,"
                "\"rpcmem_free\":%ld,\"domain_open\":%ld,\"domain_close\":%ld,"
                "\"invoke_ok\":%ld,\"invoke_fail\":%ld}\n",
                session_id.c_str(), rid, fd_count(), g_rpcmem_allocs, g_rpcmem_frees,
                g_domain_opens, g_domain_closes, g_invoke_ok, g_invoke_fail);
            std::fflush(stdout);
            return 0;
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

        BufArg in[3];
        for (int i = 0; i < 3; ++i) {
            const std::string tag = "in" + std::to_string(i);
            std::string p, b64;
            long long nb = 0;
            json_num(line, (tag + "_bytes").c_str(), &nb);
            in[i].bytes = (int)nb;
            /* v2: inline wins when present. A request carrying BOTH is
             * ambiguous about which is authoritative, so it is refused. */
            const bool has_b64 = json_str(line, (tag + "_b64").c_str(), &b64);
            const bool has_path = json_str(line, tag.c_str(), &p);
            if (has_b64 && has_path) {
                protocol_abort(tag + ": both inline and path given");
            }
            if (has_b64) {
                load_input_inline(in[i], b64, tag.c_str());
            } else {
                if (has_path) in[i].path = p;
                load_input_res(in[i], tag.c_str());
            }
        }
        long long inline_out = 0;
        json_num(line, "out0_inline", &inline_out);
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
        for (int i = 0; i < 3; ++i) rpc_free(in[i].mem);
        rpc_free(out.mem);

        std::printf(
            "{\"op\":\"invoke\",\"session_id\":\"%s\",\"request_id\":%lld,"
            "\"run_id\":\"%s\",\"rpc_rc\":%d,\"output_bytes\":%d,"
            "\"invoke_us\":%lld,\"canary_ok\":%d,\"mode\":%d,"
            "\"fd_count\":%d,\"out0_b64\":\"%s\"}\n",
            session_id.c_str(), rid, runid.c_str(), rc, out.bytes, invoke_us,
            canary_ok, (int)mode, fd_count(), out_b64.c_str());
        std::fflush(stdout);
    }
    /* EOF without an explicit close: the host loses the session. Close the
     * domain so the handle is not leaked on the way out. */
    helion_hexagon_close(h);
    ++g_domain_closes;
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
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
