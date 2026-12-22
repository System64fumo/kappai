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

#ifndef PREFETCH_LOCALITY
#define PREFETCH_LOCALITY 3
#endif

#define PREFETCH(addr) __builtin_prefetch((addr), 0, PREFETCH_LOCALITY)

#define PF_ELEMS(base_elems_64b_line)                                                              \
	(((base_elems_64b_line) * (CACHE_LINE_BYTES > 64 ? CACHE_LINE_BYTES : 64)) / 64)

#define PREFETCH_MIN_AHEAD_BYTES 512

#define prefetch_ahead(cur, consumed) prefetch_ahead_level((cur), (consumed), PREFETCH_LOCALITY)

static inline __attribute__((always_inline)) void prefetch_range(const char *p, size_t consumed,
																 int level, size_t step) {
	for (size_t off = 0; off < consumed; off += step) {
		if (level >= 3)
			__builtin_prefetch(p + off, 0, 3);
		else
			__builtin_prefetch(p + off, 0, 2);
	}
}

static inline void prefetch_ahead_level(const void *cur, size_t consumed, int level) {
	const char *p = (const char *)cur +
					(consumed > PREFETCH_MIN_AHEAD_BYTES ? consumed : PREFETCH_MIN_AHEAD_BYTES);
	switch (CACHE_LINE_BYTES) {
	case 32:
		prefetch_range(p, consumed, level, 32);
		break;
	case 128:
		prefetch_range(p, consumed, level, 128);
		break;
	case 256:
		prefetch_range(p, consumed, level, 256);
		break;
	default:
		prefetch_range(p, consumed, level, 64);
		break;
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
	const uint16x4_t idx = vreinterpret_u16_f16(vcvt_f16_f32(g));
	uint16_t		 is[4];
	float			 vals[4];
	vst1_u16(is, idx);
	for (int i = 0; i < 4; i++)
		vals[i] = num_gelu_table[is[i]];
	float32x4_t tg = vld1q_f32(vals);
	tg			   = vbslq_f32(vcgeq_f32(g, vdupq_n_f32(10.0f)), g, tg);
	tg			   = vbslq_f32(vcleq_f32(g, vdupq_n_f32(-10.0f)), vdupq_n_f32(0.0f), tg);
	return vmulq_f32(tg, u);
}

static inline void store_i8x16_scaled(int8x16_t v, float *dst, float32x4_t d) {
	const int16x8_t v0 = vmovl_s8(vget_low_s8(v));
	const int16x8_t v1 = vmovl_s8(vget_high_s8(v));
	vst1q_f32(dst + 0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v0))), d));
	vst1q_f32(dst + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v0))), d));
	vst1q_f32(dst + 8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v1))), d));
	vst1q_f32(dst + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v1))), d));
}

static inline void store_i8x16_scaled_add(int8x16_t v, float *dst, float32x4_t d, float32x4_t m) {
	const int16x8_t v0 = vmovl_s8(vget_low_s8(v));
	const int16x8_t v1 = vmovl_s8(vget_high_s8(v));
	vst1q_f32(dst + 0, vaddq_f32(m, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v0))), d)));
	vst1q_f32(dst + 4, vaddq_f32(m, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v0))), d)));
	vst1q_f32(dst + 8, vaddq_f32(m, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v1))), d)));
	vst1q_f32(dst + 12, vaddq_f32(m, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v1))), d)));
}

#endif
