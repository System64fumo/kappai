#ifndef CPU_AARCH64_COMMON_H
#define CPU_AARCH64_COMMON_H

#include "backend/cpu/common.h"
#include "numeric_neon.h"

#include <arm_neon.h>
#include <string.h>

typedef enum {
	CPU_VARIANT_BASE = 0,
	CPU_VARIANT_DOTPROD,
	CPU_VARIANT_SVE,
	CPU_VARIANT_I8MM,
	CPU_VARIANT_COUNT,
} cpu_variant;

const char *cpu_variant_name(cpu_variant variant);
cpu_variant cpu_variant_select(void);
bool		cpu_variant_available(cpu_variant variant);

const cpu_matmul_packing *cpu_q8_x4_packing_get(void);

#define CACHE_LINE_BYTES (g_cpu_cache.line_bytes)
#define L1D_SIZE_BYTES (g_cpu_cache.l1d_bytes)
#define L2_SIZE_BYTES (g_cpu_cache.l2_bytes)

#ifndef PREFETCH_LOCALITY
#define PREFETCH_LOCALITY 3
#endif

#define PREFETCH(addr) __builtin_prefetch((addr), 0, PREFETCH_LOCALITY)

#define PF_ELEMS(base_elems_64b_line)                                                              \
	(((base_elems_64b_line) * (CACHE_LINE_BYTES > 64 ? CACHE_LINE_BYTES : 64)) / 64)

#define PREFETCH_MIN_AHEAD_BYTES 512

#define prefetch_ahead(cur, consumed) prefetch_ahead_level((cur), (consumed), PREFETCH_LOCALITY)
#define prefetch_ahead_l2(cur, consumed) prefetch_ahead_level((cur), (consumed), 2)

static inline void prefetch_ahead_level(const void *cur, size_t consumed, int level) {
	const char *p = (const char *)cur +
					(consumed > PREFETCH_MIN_AHEAD_BYTES ? consumed : PREFETCH_MIN_AHEAD_BYTES);
	for (size_t off = 0; off < consumed; off += 64) {
		if (level >= 3)
			__builtin_prefetch(p + off, 0, 3);
		else
			__builtin_prefetch(p + off, 0, 2);
	}
}

static inline float f16_to_f32_fast(uint16_t h) {
	__fp16 v;
	memcpy(&v, &h, sizeof(v));
	return (float)v;
}

static inline float32x4_t silu_mul_vec4(float32x4_t g, float32x4_t u) {
	return vmulq_f32(vsiluq_f32(g), u);
}

static inline float32x4_t gelu_mul_vec4(float32x4_t g, float32x4_t u) {
	return vmulq_f32(vgeluq_f32(g), u);
}

#endif
