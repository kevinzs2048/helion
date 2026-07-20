/* Fixed ARM64 runner for the Helion Hexagon wire ABI.
 *
 * Built ONCE per ABI version -- it never changes with the kernel, because the
 * wire signature never changes with the kernel. Its whole job is the transport
 * round trip: allocate rpcmem, load the declared inputs, flush, invoke, write
 * the output back, and report what happened in a form the host can parse.
 *
 * Two reporting rules, both deliberate:
 *
 *   * stdout is ONLY a JSON status object. The negative ABI error codes
 *     (-1001..) cannot survive a process exit status, so `rpc_rc` is carried in
 *     the JSON. A nonzero exit means "the round trip itself failed"; a
 *     successful round trip that returned an ABI error still exits 0 and says
 *     so in `rpc_rc`. Conflating the two is how a deployment failure gets
 *     mistaken for a numerical one.
 *   * stderr carries diagnostics, never status.
 *
 * The output file is written to a temporary name and renamed only after it is
 * complete, so a truncated or failed run can never leave a half-written file
 * that a later step reads as a result.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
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
        b.mem = static_cast<unsigned char *>(rpcmem_alloc(25, 1, 1));
        if (!b.mem) fail("alloc", std::string(name) + ": rpcmem_alloc(dummy) failed");
        b.mem[0] = 0;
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
    b.mem = static_cast<unsigned char *>(rpcmem_alloc(25, 1, b.bytes));
    if (!b.mem) fail("alloc", std::string(name) + ": rpcmem_alloc failed");
    std::FILE *f = std::fopen(b.path.c_str(), "rb");
    if (!f) fail("input", std::string(name) + ": reopen failed");
    if (std::fread(b.mem, 1, static_cast<size_t>(b.bytes), f) !=
        static_cast<size_t>(b.bytes)) {
        std::fclose(f);
        fail("input", std::string(name) + ": short read");
    }
    std::fclose(f);
}

}  // namespace

int main(int argc, char **argv) {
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
    if (out.bytes <= 0) fail("args", "out0-bytes must be > 0 (ABI v1 has no empty output)");

    /* No rpcmem_init(): this FastRPC build auto-initializes and does not even
     * export the symbol (libcdsprpc exports alloc/alloc2/free/to_fd only). */
    for (int i = 0; i < 3; ++i) load_input(in[i], ("in" + std::to_string(i)).c_str());
    out.mem = static_cast<unsigned char *>(rpcmem_alloc(25, 1, out.bytes));
    if (!out.mem) fail("alloc", "out0: rpcmem_alloc failed");
    /* Sentinel, not zero: if the kernel never writes, a zeroed buffer looks
     * exactly like a kernel that legitimately produced zeros. */
    std::memset(out.mem, 0xA5, static_cast<size_t>(out.bytes));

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
        "{\"abi_version\":%d,\"build_id\":\"%s\",\"run_id\":\"%s\","
        "\"rpc_rc\":%d,\"output_bytes\":%d}\n",
        abi_version, build_id.c_str(), run_id.c_str(), rc, out.bytes);

    /* Free every allocation: the runner is invoked once per call, and a leaked
     * ION buffer accumulates across runs until allocation starts failing. */
    for (int i = 0; i < 3; ++i) {
        if (in[i].mem) rpcmem_free(in[i].mem);
    }
    rpcmem_free(out.mem);
    return 0;
}
