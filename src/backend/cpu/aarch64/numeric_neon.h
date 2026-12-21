#ifndef NUMERIC_NEON_H
#define NUMERIC_NEON_H

#include "backend/cpu/scalar/numeric.h"

#include <arm_neon.h>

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

#endif
