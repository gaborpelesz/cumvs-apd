// region_timer.h -- bench-timer regions that also record page faults.
//
// Instrumentation only (exp/s43-input-timers). A region is a bench_timer phase
// whose BEGIN and END lines carry the process's minor page-fault count,
// getrusage(RUSAGE_SELF).ru_minflt, as the attribute "minflt=<n>":
//
//   PHASE <name> BEGIN|END <CLOCK_MONOTONIC ns> minflt=<n>
//
// RUSAGE_SELF counts every thread of the process, so faults taken on OpenCV's
// pool threads during a region are included. END - BEGIN is the region's
// fault count. The NVTX range is named after the region alone.
//
// APD_REGION(name) closes with its block; APD_REGION_BEGIN(scope, name) and
// APD_REGION_END(scope) mark a region inside a block without changing the
// lifetime of any local. Compiled out with -DBENCH_PHASES=0, like the timer.

#pragma once

#include "bench_timer.h"

#if !defined(BENCH_PHASES) || BENCH_PHASES

#include <sys/resource.h>

namespace apd {

inline long MinorFaults()
{
	struct rusage usage;
	getrusage(RUSAGE_SELF, &usage);
	return usage.ru_minflt;
}

class RegionScope
{
public:
	explicit RegionScope(const char *name) : name_(name)
	{
		::bench::nvtx_push(name_, nullptr);
		if (::bench::enabled()) {
			Emit("BEGIN");
		}
	}

	// Closes the region before the enclosing block does. Idempotent.
	void end()
	{
		if (!open_) {
			return;
		}
		if (::bench::enabled()) {
			Emit("END");
		}
		::bench::nvtx_pop();
		open_ = false;
	}

	~RegionScope() { end(); }

	RegionScope(const RegionScope &) = delete;
	RegionScope &operator=(const RegionScope &) = delete;

private:
	void Emit(const char *edge)
	{
		char attributes[48];
		snprintf(attributes, sizeof(attributes), "minflt=%ld", MinorFaults());
		::bench::emit(name_, edge, attributes);
	}

	const char *name_;
	bool open_ = true;
};

} // namespace apd

#define APD_REGION(name) ::apd::RegionScope BENCH_JOIN(apd_region_, __LINE__)(name)
#define APD_REGION_BEGIN(scope, name) ::apd::RegionScope scope(name)
#define APD_REGION_END(scope) (scope).end()

#else

#define APD_REGION(name) ((void)0)
#define APD_REGION_BEGIN(scope, name) ((void)0)
#define APD_REGION_END(scope) ((void)0)

#endif
