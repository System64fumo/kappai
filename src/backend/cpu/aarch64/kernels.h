#ifndef CPU_AARCH64_KERNELS_H
#define CPU_AARCH64_KERNELS_H

#include "backend/cpu/aarch64/core.h"

void shortconv_centered_neon(int begin, int end, int tid, void *ctx);

#endif
