#ifndef NUMERIC_H
#define NUMERIC_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#define NUM_EXP_LIMIT 88.0f
#define NUM_TANH_LIMIT 10.0f
#define NUM_INV_LN2 1.4426950408889634f
#define NUM_LN2_HI 6.9314718055994529e-01f
#define NUM_LN2_LO (-1.9046542121259336e-09f)
#define NUM_RMS_LANES 256
#define NUM_DOT_LANES 16
#define NUM_ATTN_BLOCK 4

static inline uint32_t num_f32_bits(float f) {
	uint32_t u;
	memcpy(&u, &f, sizeof(u));
	return u;
}

static inline float num_bits_f32(uint32_t u) {
	float f;
	memcpy(&f, &u, sizeof(f));
	return f;
}

static inline float num_exp_poly(float r) {
	const float c0 = 0x1.ffffecp-1f;
	const float c1 = 0x1.fffdb6p-2f;
	const float c2 = 0x1.555e66p-3f;
	const float c3 = 0x1.573e2ep-5f;
	const float c4 = 0x1.0e4020p-7f;
	float		u  = r * r;
	float		p  = fmaf(c2, r, c1);
	float		q  = fmaf(c4, r, c3);
	p			   = fmaf(q, u, p);
	return fmaf(p, u, c0 * r);
}

static inline float num_expf(float x) {
	const float r = 0x1.8p23f;
	float		z = fmaf(x, 0x1.715476p+0f, r);
	float		n = z - r;
	float		b = fmaf(-n, 0x1.62e4p-1f, x);
	b			  = fmaf(-n, 0x1.7f7d1cp-20f, b);
	uint32_t e	  = num_f32_bits(z) << 23;
	float	 k	  = num_bits_f32(e + num_f32_bits(1.0f));
	if (fabsf(n) <= 126.0f)
		return fmaf(k, num_exp_poly(b), k);
	uint32_t d	= (n <= 0.0f) ? 0x82000000u : 0u;
	float	 s1 = num_bits_f32(d + 0x7f000000u);
	float	 s2 = num_bits_f32(e - d);
	float	 j	= num_exp_poly(b);
	if (fabsf(n) > 192.0f)
		return s1 * s1;
	return fmaf(s2, j, s2) * s1;
}

static inline float num_expm1f(float x) {
	return expm1f(x);
}

static inline float num_tanhf(float x) {
	return tanhf(x);
}

static inline float num_sigmoidf(float x) {
	return 1.0f / (1.0f + expf(-x));
}

static inline float num_silu(float x) {
	return x / (1.0f + num_expf(-x));
}

extern float		   num_gelu_table[1u << 16];
static inline uint16_t num_f32_to_f16(float f);

static inline float num_gelu_tanh(float x) {
	if (x <= -10.0f)
		return 0.0f;
	if (x >= 10.0f)
		return x;
	return num_gelu_table[num_f32_to_f16(x)];
}

static inline float num_rms_scale(double sum_sq, int n, float eps) {
	float mean = (float)(sum_sq / (double)n);
	float v	   = mean + eps;
	return v > 0.0f ? 1.0f / sqrtf(v) : 0.0f;
}

static inline float num_f16_to_f32(uint16_t h) {
	uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
	uint32_t exp  = (h >> 10) & 0x1Fu;
	uint32_t mant = h & 0x3FFu;
	uint32_t bits;
	if (exp == 0) {
		if (mant == 0) {
			bits = sign;
		} else {
			int e = -14;
			while ((mant & 0x400u) == 0) {
				mant <<= 1;
				e--;
			}
			mant &= 0x3FFu;
			bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
		}
	} else if (exp == 31) {
		bits = sign | 0x7F800000u | (mant << 13);
	} else {
		bits = sign | ((exp + 112u) << 23) | (mant << 13);
	}
	float f;
	memcpy(&f, &bits, sizeof(f));
	return f;
}

static inline uint16_t num_f32_to_f16(float f) {
	uint32_t bits = num_f32_bits(f);
	uint32_t sign = (bits >> 16) & 0x8000u;
	uint32_t a	  = bits & 0x7FFFFFFFu;
	if (a >= 0x7F800000u)
		return (uint16_t)(sign | (a > 0x7F800000u ? 0x7E00u : 0x7C00u));
	if (a >= 0x477FF000u)
		return (uint16_t)(sign | 0x7C00u);
	if (a <= 0x33000000u)
		return (uint16_t)sign;
	if (a < 0x38800000u) {
		uint32_t shift = 126u - (a >> 23);
		uint32_t m	   = (a & 0x7FFFFFu) | 0x800000u;
		uint32_t h	   = m >> shift;
		uint32_t rem   = m & ((1u << shift) - 1u);
		uint32_t half  = 1u << (shift - 1u);
		if (rem > half || (rem == half && (h & 1u)))
			h++;
		return (uint16_t)(sign | h);
	}
	uint32_t r = a + 0xFFFu + ((a >> 13) & 1u);
	return (uint16_t)(sign | ((r - 0x38000000u) >> 13));
}

#endif
