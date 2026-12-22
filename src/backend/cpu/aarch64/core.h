#ifndef CPU_AARCH64_CORE_H
#define CPU_AARCH64_CORE_H

#include "backend/cpu/common.h"
#include <arm_neon.h>
#include <string.h>



static inline float32x4_t vexpq_f32(float32x4_t x) {
	const float32x4_t r = vdupq_n_f32(0x1.8p23f);
	const float32x4_t z = vfmaq_f32(r, x, vdupq_n_f32(0x1.715476p+0f));
	const float32x4_t n = vsubq_f32(z, r);
	const float32x4_t b =
		vfmsq_f32(vfmsq_f32(x, n, vdupq_n_f32(0x1.62e4p-1f)), n, vdupq_n_f32(0x1.7f7d1cp-20f));
	const uint32x4_t  e = vshlq_n_u32(vreinterpretq_u32_f32(z), 23);
	const float32x4_t k =
		vreinterpretq_f32_u32(vaddq_u32(e, vreinterpretq_u32_f32(vdupq_n_f32(1.0f))));
	const uint32x4_t  c = vcagtq_f32(n, vdupq_n_f32(126));
	const float32x4_t u = vmulq_f32(b, b);
	const float32x4_t j = vfmaq_f32(
		vmulq_f32(vdupq_n_f32(0x1.ffffecp-1f), b),
		vfmaq_f32(vfmaq_f32(vdupq_n_f32(0x1.fffdb6p-2f), vdupq_n_f32(0x1.555e66p-3f), b),
				  vfmaq_f32(vdupq_n_f32(0x1.573e2ep-5f), vdupq_n_f32(0x1.0e4020p-7f), b), u),
		u);
	if (!vpaddd_u64(vreinterpretq_u64_u32(c)))
		return vfmaq_f32(k, j, k);
	const uint32x4_t  d	 = vandq_u32(vclezq_f32(n), vdupq_n_u32(0x82000000));
	const float32x4_t s1 = vreinterpretq_f32_u32(vaddq_u32(d, vdupq_n_u32(0x7f000000)));
	const float32x4_t s2 = vreinterpretq_f32_u32(vsubq_u32(e, d));
	return vbslq_f32(vcagtq_f32(n, vdupq_n_f32(192)), vmulq_f32(s1, s1),
					 vbslq_f32(c, vmulq_f32(vfmaq_f32(s2, s2, j), s1), vfmaq_f32(k, k, j)));
}

static inline float32x4_t vtanhq_f32(float32x4_t x) {
	float v[4];
	vst1q_f32(v, x);
	for (int i = 0; i < 4; i++)
		v[i] = tanhf(v[i]);
	return vld1q_f32(v);
}

static inline float32x4_t vsigmoidq_f32(float32x4_t x) {
	float v[4];
	vst1q_f32(v, x);
	for (int i = 0; i < 4; i++)
		v[i] = 1.0f / (1.0f + expf(-v[i]));
	return vld1q_f32(v);
}

static inline double rmsnorm_sum_sq_neon(const float *x, int n) {
	float64x2_t acc0 = vdupq_n_f64(0.0);
	float64x2_t acc1 = vdupq_n_f64(0.0);
	int			i	 = 0;
	for (; i + 8 <= n; i += 8) {
		float32x4_t v0 = vld1q_f32(x + i);
		float32x4_t v1 = vld1q_f32(x + i + 4);
		v0			   = vmulq_f32(v0, v0);
		v1			   = vmulq_f32(v1, v1);
		acc0		   = vaddq_f64(acc0, vcvt_f64_f32(vget_low_f32(v0)));
		acc1		   = vaddq_f64(acc1, vcvt_high_f64_f32(v0));
		acc0		   = vaddq_f64(acc0, vcvt_f64_f32(vget_low_f32(v1)));
		acc1		   = vaddq_f64(acc1, vcvt_high_f64_f32(v1));
	}
	double sum = vaddvq_f64(vaddq_f64(acc0, acc1));
	for (; i < n; i++)
		sum += (double)(x[i] * x[i]);
	return sum;
}

static inline float32x4_t vsiluq_f32(float32x4_t x) {
	float32x4_t e = vexpq_f32(vnegq_f32(x));
	return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), e));
}

static inline float32x4_t vgeluq_f32(float32x4_t x) {
	float32x4_t x2 = vmulq_f32(x, x);
	float32x4_t inner =
		vmulq_f32(vmulq_f32(x, vfmaq_f32(vdupq_n_f32(1.0f), x2, vdupq_n_f32(0.044715f))),
				  vdupq_n_f32(0.7978845608028654f));
	float32x4_t t = vaddq_f32(vdupq_n_f32(1.0f), vtanhq_f32(inner));
	return vmulq_f32(vmulq_f32(x, vdupq_n_f32(0.5f)), t);
}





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


static inline void neon_zero_f32(float *dst, int n) {
	float32x4_t zero = vdupq_n_f32(0.0f);
	int			d	 = 0;
	for (; d + 32 <= n; d += 32) {
		vst1q_f32(dst + d, zero);
		vst1q_f32(dst + d + 4, zero);
		vst1q_f32(dst + d + 8, zero);
		vst1q_f32(dst + d + 12, zero);
		vst1q_f32(dst + d + 16, zero);
		vst1q_f32(dst + d + 20, zero);
		vst1q_f32(dst + d + 24, zero);
		vst1q_f32(dst + d + 28, zero);
	}
	for (; d + 16 <= n; d += 16) {
		vst1q_f32(dst + d, zero);
		vst1q_f32(dst + d + 4, zero);
		vst1q_f32(dst + d + 8, zero);
		vst1q_f32(dst + d + 12, zero);
	}
	for (; d + 4 <= n; d += 4)
		vst1q_f32(dst + d, zero);
	for (; d < n; d++)
		dst[d] = 0.0f;
}

static inline void scale_f32_vec(float *restrict x, int n, float s) {
	float32x4_t s_v = vdupq_n_f32(s);
	int			d	= 0;
	for (; d + 16 <= n; d += 16) {
		vst1q_f32(x + d, vmulq_f32(vld1q_f32(x + d), s_v));
		vst1q_f32(x + d + 4, vmulq_f32(vld1q_f32(x + d + 4), s_v));
		vst1q_f32(x + d + 8, vmulq_f32(vld1q_f32(x + d + 8), s_v));
		vst1q_f32(x + d + 12, vmulq_f32(vld1q_f32(x + d + 12), s_v));
	}
	for (; d + 4 <= n; d += 4)
		vst1q_f32(x + d, vmulq_f32(vld1q_f32(x + d), s_v));
	for (; d < n; d++)
		x[d] *= s;
}

static inline void scale_store_f32_vec(float *restrict dst, const float *restrict src, int n,
									   float s) {
	float32x4_t s_v = vdupq_n_f32(s);
	int			d	= 0;
	for (; d + 16 <= n; d += 16) {
		vst1q_f32(dst + d, vmulq_f32(vld1q_f32(src + d), s_v));
		vst1q_f32(dst + d + 4, vmulq_f32(vld1q_f32(src + d + 4), s_v));
		vst1q_f32(dst + d + 8, vmulq_f32(vld1q_f32(src + d + 8), s_v));
		vst1q_f32(dst + d + 12, vmulq_f32(vld1q_f32(src + d + 12), s_v));
	}
	for (; d + 4 <= n; d += 4)
		vst1q_f32(dst + d, vmulq_f32(vld1q_f32(src + d), s_v));
	for (; d < n; d++)
		dst[d] = src[d] * s;
}

enum { MATMUL_MULTI_VEC_MAX = 8 };

tpool *cpu_pool_of(backend *self);
status_code matmul_multi_vec(backend *self, const backend_weight *const *w, const float *x,
							 float *const *y, const int *n, int k, int count);
void rmsnorm_inplace_neon(float *x, const float *w, int n, float eps);

#endif
