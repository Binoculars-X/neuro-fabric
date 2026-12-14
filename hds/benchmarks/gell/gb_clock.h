/* SPDX-License-Identifier: MIT
   Benchmark patch: an elapsed-wall-time replacement of clock(), so that the per-iteration times printed by the patched Gell program are elapsed times (clock() counts process CPU
   time, which depends on how the host thread waits for the GPU). */
#pragma once
#include <time.h>
static inline clock_t gb_wall_clock() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (clock_t)((double)ts.tv_sec * CLOCKS_PER_SEC + (double)ts.tv_nsec * (CLOCKS_PER_SEC / 1e9));
}
#define clock() gb_wall_clock()
