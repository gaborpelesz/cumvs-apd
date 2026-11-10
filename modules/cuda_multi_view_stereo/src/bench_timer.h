// bench_timer.h -- phase-boundary trace for the MVS benchmarking harness.
//
// Deviation class: instrumentation. This file is vendored byte-identically into
// every campaign fork; change it in one fork and copy it to the others, never
// let the copies diverge.
//
//   compile out   -DBENCH_PHASES=0      every macro expands to nothing
//   enable        MVS_BENCH_PHASES=1    otherwise the scopes take one
//                                       always-false branch and emit nothing
//   sink          MVS_BENCH_FILE=<path> falls back to stderr
//
// Line format, one per boundary:
//
//   PHASE <name> BEGIN|END <CLOCK_MONOTONIC ns> [key=value ...]
//
// The sink is line buffered so that the trace of a run that segfaults, is
// killed by the timeout, or runs out of memory survives up to the last
// completed boundary.
//
// BENCH_PHASE(name, ...) opens a span that closes when its block does. Where a
// phase ends part-way through a scope whose locals are still live -- HPM-MVS's
// per-level prior blocks -- BENCH_PHASE_BEGIN/BENCH_PHASE_END name the scope
// and close it explicitly, so the span boundaries stay where the phase survey
// puts them instead of where C++ scoping happens to allow.
//
// NVTX (experiment branch exp/perf-instr only). When the CUDA toolkit's
// header-only NVTX v3 is available, every scope also pushes an NVTX range on
// the calling thread and pops it when the scope closes, named
// "<name> <attributes>" ("<attributes>" alone when they start with
// "<name>=", so the scale phase is the range "scale=N"). The ranges are
// emitted whether or not MVS_BENCH_PHASES is set: without a tool attached an
// NVTX call is a test of an unset function pointer, and the formatting is one
// snprintf per phase. BENCH_NVTX_RANGE(format, ...) opens an NVTX-only range
// (no PHASE line), used around single kernel launches so that Nsight Compute
// can select one launch with --nvtx --nvtx-include. -DBENCH_NVTX=0 compiles
// the NVTX part out and leaves the timer as it was.
//
// BENCH_SYNC() is for CUMVS, the only implementation whose kernel launches are
// not all followed by a device synchronisation; everywhere else a host
// timestamp is already GPU-truthful and adding a barrier would change what is
// measured. It expands to a synchronise only when MVS_BENCH_SYNC is set, and it
// is deliberately undefined unless <cuda_runtime.h> was included first, so a
// translation unit that cannot synchronise fails to compile instead of
// silently timestamping an asynchronous launch.

#pragma once

#if !defined(BENCH_PHASES) || BENCH_PHASES

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

#ifndef BENCH_NVTX
#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#define BENCH_NVTX 1
#endif
#endif
#endif
#if defined(BENCH_NVTX) && BENCH_NVTX
#include <nvtx3/nvToolsExt.h>
#else
#undef BENCH_NVTX
#define BENCH_NVTX 0
#endif

namespace bench {

inline bool enabled()
{
    static const bool on = [] {
        const char *value = getenv("MVS_BENCH_PHASES");
        return value && *value && *value != '0';
    }();
    return on;
}

inline bool sync_requested()
{
    static const bool on = [] {
        const char *value = getenv("MVS_BENCH_SYNC");
        return value && *value && *value != '0';
    }();
    return on;
}

inline FILE *sink()
{
    static FILE *const file = [] {
        const char *path = getenv("MVS_BENCH_FILE");
        FILE *handle = (path && *path) ? fopen(path, "w") : nullptr;
        if (!handle) {
            handle = stderr;
        }
        setvbuf(handle, nullptr, _IOLBF, BUFSIZ);
        return handle;
    }();
    return file;
}

inline long long monotonic_ns()
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return now.tv_sec * 1000000000LL + now.tv_nsec;
}

inline void emit(const char *name, const char *edge, const char *attributes)
{
    fprintf(sink(), "PHASE %s %s %lld%s%s\n", name, edge, monotonic_ns(),
            (attributes && *attributes) ? " " : "", attributes ? attributes : "");
}

// NVTX range name of a phase: "<name> <attributes>", or the attributes alone
// when they already start with "<name>=".
inline void nvtx_push(const char *name, const char *attributes)
{
#if BENCH_NVTX
    char label[256];
    const size_t n = strlen(name);
    if (!attributes || !*attributes) {
        snprintf(label, sizeof(label), "%s", name);
    } else if (strncmp(attributes, name, n) == 0 && attributes[n] == '=') {
        snprintf(label, sizeof(label), "%s", attributes);
    } else {
        snprintf(label, sizeof(label), "%s %s", name, attributes);
    }
    nvtxRangePushA(label);
#else
    (void)name;
    (void)attributes;
#endif
}

inline void nvtx_pop()
{
#if BENCH_NVTX
    nvtxRangePop();
#endif
}

// The attribute string is a member array, so the only allocation the timer ever
// makes is the sink's, on the first event.
class Scope
{
public:
    explicit Scope(const char *name) : name_(name)
    {
        attributes_[0] = '\0';
        nvtx_push(name_, attributes_);
        if (enabled()) {
            emit(name_, "BEGIN", attributes_);
        }
    }

    template <typename... Args>
    Scope(const char *name, const char *format, Args... args) : name_(name)
    {
        attributes_[0] = '\0';
        if (!enabled() && !BENCH_NVTX) {
            return;
        }
        snprintf(attributes_, sizeof(attributes_), format, args...);
        nvtx_push(name_, attributes_);
        if (enabled()) {
            emit(name_, "BEGIN", attributes_);
        }
    }

    // Closes the span before the enclosing scope does. Idempotent.
    void end()
    {
        if (open_ && enabled()) {
            emit(name_, "END", attributes_);
        }
        if (open_) {
            nvtx_pop();
        }
        open_ = false;
    }

    ~Scope() { end(); }

    Scope(const Scope &) = delete;
    Scope &operator=(const Scope &) = delete;

private:
    const char *name_;
    bool open_ = true;
    char attributes_[192];
};

// An NVTX-only range (no PHASE line) that closes with its block.
class NvtxRange
{
public:
    template <typename... Args>
    explicit NvtxRange(const char *format, Args... args)
    {
#if BENCH_NVTX
        char label[256];
        snprintf(label, sizeof(label), format, args...);
        nvtxRangePushA(label);
#else
        (void)format;
#endif
    }
    ~NvtxRange() { nvtx_pop(); }
    NvtxRange(const NvtxRange &) = delete;
    NvtxRange &operator=(const NvtxRange &) = delete;
};

} // namespace bench

#define BENCH_JOIN_(a, b) a##b
#define BENCH_JOIN(a, b) BENCH_JOIN_(a, b)
#define BENCH_PHASE(name, ...) \
    ::bench::Scope BENCH_JOIN(bench_scope_, __LINE__)(name, ##__VA_ARGS__)
#define BENCH_PHASE_BEGIN(scope, name, ...) ::bench::Scope scope(name, ##__VA_ARGS__)
#define BENCH_PHASE_END(scope) (scope).end()
#define BENCH_NVTX_RANGE(...) \
    ::bench::NvtxRange BENCH_JOIN(bench_nvtx_, __LINE__)(__VA_ARGS__)

#ifdef CUDART_VERSION
#define BENCH_SYNC()                        \
    do {                                    \
        if (::bench::sync_requested()) {    \
            cudaDeviceSynchronize();        \
        }                                   \
    } while (0)
#endif

#else

#define BENCH_PHASE(name, ...) ((void)0)
#define BENCH_PHASE_BEGIN(scope, name, ...) ((void)0)
#define BENCH_PHASE_END(scope) ((void)0)
#define BENCH_NVTX_RANGE(...) ((void)0)
#define BENCH_SYNC() ((void)0)

#endif
