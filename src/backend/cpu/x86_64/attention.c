#include "backend/cpu/x86_64/attention.h"
#include "backend/backend.h"
#include "backend/cpu/common.h"
#include "common.h"
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

float dot8(const float *restrict a, const float *restrict b, int head_dim) {
	__m256 acc0 = _mm256_setzero_ps();
	__m256 acc1 = _mm256_setzero_ps();
	__m256 acc2 = _mm256_setzero_ps();
	__m256 acc3 = _mm256_setzero_ps();
	int	   d	= 0;

	for (; d + 64 <= head_dim; d += 64) {
		__m256 a0 = _mm256_loadu_ps(a + d);
		__m256 a1 = _mm256_loadu_ps(a + d + 8);
		__m256 a2 = _mm256_loadu_ps(a + d + 16);
		__m256 a3 = _mm256_loadu_ps(a + d + 24);
		__m256 a4 = _mm256_loadu_ps(a + d + 32);
		__m256 a5 = _mm256_loadu_ps(a + d + 40);
		__m256 a6 = _mm256_loadu_ps(a + d + 48);
		__m256 a7 = _mm256_loadu_ps(a + d + 56);

		acc0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(b + d), acc0);
		acc1 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(b + d + 8), acc1);
		acc2 = _mm256_fmadd_ps(a2, _mm256_loadu_ps(b + d + 16), acc2);
		acc3 = _mm256_fmadd_ps(a3, _mm256_loadu_ps(b + d + 24), acc3);
		acc0 = _mm256_fmadd_ps(a4, _mm256_loadu_ps(b + d + 32), acc0);
		acc1 = _mm256_fmadd_ps(a5, _mm256_loadu_ps(b + d + 40), acc1);
		acc2 = _mm256_fmadd_ps(a6, _mm256_loadu_ps(b + d + 48), acc2);
		acc3 = _mm256_fmadd_ps(a7, _mm256_loadu_ps(b + d + 56), acc3);
	}

	for (; d + 32 <= head_dim; d += 32) {
		__m256 a0 = _mm256_loadu_ps(a + d);
		__m256 a1 = _mm256_loadu_ps(a + d + 8);
		__m256 a2 = _mm256_loadu_ps(a + d + 16);
		__m256 a3 = _mm256_loadu_ps(a + d + 24);

		acc0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(b + d), acc0);
		acc1 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(b + d + 8), acc1);
		acc2 = _mm256_fmadd_ps(a2, _mm256_loadu_ps(b + d + 16), acc2);
		acc3 = _mm256_fmadd_ps(a3, _mm256_loadu_ps(b + d + 24), acc3);
	}

	for (; d + 8 <= head_dim; d += 8) {
		acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc0);
	}

	__m256 acc01 = _mm256_add_ps(acc0, acc1);
	__m256 acc23 = _mm256_add_ps(acc2, acc3);
	__m256 acc	 = _mm256_add_ps(acc01, acc23);
	float  s	 = vreduce_add_ps(acc);

	for (; d < head_dim; d++) {
		s += a[d] * b[d];
	}

	return s;
}

float dot8_f16(const float *restrict a, const uint16_t *restrict b, int head_dim) {
	__m256 acc0 = _mm256_setzero_ps();
	__m256 acc1 = _mm256_setzero_ps();
	int	   d	= 0;
	for (; d + 16 <= head_dim; d += 16) {
		acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), loadu_f16x8_to_ps(b + d), acc0);
		acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8), loadu_f16x8_to_ps(b + d + 8), acc1);
	}
	if (d + 8 <= head_dim) {
		acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), loadu_f16x8_to_ps(b + d), acc0);
		d += 8;
	}
	if (d < head_dim) {
		float lane[NUM_DOT_LANES];
		_mm256_storeu_ps(lane, acc0);
		_mm256_storeu_ps(lane + 8, acc1);
		for (; d < head_dim; d++)
			lane[d & (NUM_DOT_LANES - 1)] =
				fmaf(a[d], f16_to_f32_fast(b[d]), lane[d & (NUM_DOT_LANES - 1)]);
		acc0 = _mm256_loadu_ps(lane);
		acc1 = _mm256_loadu_ps(lane + 8);
	}
	__m256 sum8 = _mm256_add_ps(acc0, acc1);
	__m128 sum4 = _mm_add_ps(_mm256_castps256_ps128(sum8), _mm256_extractf128_ps(sum8, 1));
	sum4		= _mm_add_ps(sum4, _mm_movehl_ps(sum4, sum4));
	return _mm_cvtss_f32(_mm_add_ss(sum4, _mm_shuffle_ps(sum4, sum4, 1)));
}

static inline void x86_scale_f32(float *v, int n, float s) {
	__m256 sv = _mm256_set1_ps(s);
	int	   d  = 0;
	for (; d + 8 <= n; d += 8)
		_mm256_storeu_ps(v + d, _mm256_mul_ps(_mm256_loadu_ps(v + d), sv));
	for (; d < n; d++)
		v[d] *= s;
}

static inline void x86_fma_f16(float *acc, const uint16_t *v, float w, int n) {
	__m256 wv = _mm256_set1_ps(w);
	int	   d  = 0;
	for (; d + 8 <= n; d += 8)
		_mm256_storeu_ps(acc + d,
						 _mm256_fmadd_ps(loadu_f16x8_to_ps(v + d), wv, _mm256_loadu_ps(acc + d)));
	for (; d < n; d++)
		acc[d] = fmaf(f16_to_f32_fast(v[d]), w, acc[d]);
}

static void zero_f32_avx(float *out, int n) {
	__m256 zero = _mm256_setzero_ps();
	int	   d	= 0;
	for (; d + 64 <= n; d += 64) {
		_mm256_storeu_ps(out + d, zero);
		_mm256_storeu_ps(out + d + 8, zero);
		_mm256_storeu_ps(out + d + 16, zero);
		_mm256_storeu_ps(out + d + 24, zero);
		_mm256_storeu_ps(out + d + 32, zero);
		_mm256_storeu_ps(out + d + 40, zero);
		_mm256_storeu_ps(out + d + 48, zero);
		_mm256_storeu_ps(out + d + 56, zero);
	}
	for (; d + 32 <= n; d += 32) {
		_mm256_storeu_ps(out + d, zero);
		_mm256_storeu_ps(out + d + 8, zero);
		_mm256_storeu_ps(out + d + 16, zero);
		_mm256_storeu_ps(out + d + 24, zero);
	}
	for (; d + 8 <= n; d += 8)
		_mm256_storeu_ps(out + d, zero);
	for (; d < n; d++)
		out[d] = 0.0f;
}

static void cpu_attention_inner(uint16_t *restrict k_slice, uint16_t *restrict v_slice,
								int kv_stride, const float *qh, float *out_h, int head_dim,
								int n_pos, float scale, int flash_attn, float *restrict scores) {
	if (flash_attn || scores == NULL) {
		float M = -INFINITY;
		float S = 0.0f;
		float VKQ[HEAD_DIM_MAX] __attribute__((aligned(64)));
		memset(VKQ, 0, (size_t)head_dim * sizeof(float));

		int t = 0;
		for (; t + NUM_ATTN_BLOCK <= n_pos; t += NUM_ATTN_BLOCK) {
			float sb[NUM_ATTN_BLOCK];
			for (int i = 0; i < NUM_ATTN_BLOCK; i++)
				sb[i] = dot8_f16(qh, k_slice + ((size_t)(t + i) * kv_stride), head_dim) * scale;
			float bmax	= fmaxf(fmaxf(sb[0], sb[1]), fmaxf(sb[2], sb[3]));
			float M_new = bmax > M ? bmax : M;
			float alpha = (S > 0.0f && bmax > M) ? num_expf(M - M_new) : 1.0f;
			float w[NUM_ATTN_BLOCK];
			for (int i = 0; i < NUM_ATTN_BLOCK; i++)
				w[i] = num_expf(sb[i] - M_new);
			if (alpha != 1.0f)
				x86_scale_f32(VKQ, head_dim, alpha);
			for (int i = 0; i < NUM_ATTN_BLOCK; i++)
				x86_fma_f16(VKQ, v_slice + ((size_t)(t + i) * kv_stride), w[i], head_dim);
			S = fmaf(S, alpha, attn_block_sum4(w));
			M = M_new;
		}
		for (; t < n_pos; t++) {
			float ss	= dot8_f16(qh, k_slice + ((size_t)t * kv_stride), head_dim) * scale;
			float M_new = ss > M ? ss : M;
			float alpha = S > 0.0f ? num_expf(M - M_new) : 1.0f;
			float vs	= num_expf(ss - M_new);
			if (alpha != 1.0f)
				x86_scale_f32(VKQ, head_dim, alpha);
			x86_fma_f16(VKQ, v_slice + ((size_t)t * kv_stride), vs, head_dim);
			S = fmaf(S, alpha, vs);
			M = M_new;
		}

		float S_inv = (S == 0.0f) ? 0.0f : 1.0f / S;
		memcpy(out_h, VKQ, (size_t)head_dim * sizeof(float));
		x86_scale_f32(out_h, head_dim, S_inv);
		return;
	}

	for (int t = 0; t < n_pos; t++) {
		const uint16_t *kt = k_slice + ((size_t)t * kv_stride);
		scores[t]		   = dot8_f16(qh, kt, head_dim) * scale;
	}
	float inv = softmax_masked(scores, n_pos);

	if (n_pos == 0) {
		zero_f32_avx(out_h, head_dim);
		return;
	}

	{
		float			sv	 = scores[0];
		const uint16_t *vt	 = v_slice;
		__m256			sv_v = _mm256_set1_ps(sv);
		int				d	 = 0;
		for (; d + 64 <= head_dim; d += 64) {
			__m256 vt0 = loadu_f16x8_to_ps(vt + d);
			__m256 vt1 = loadu_f16x8_to_ps(vt + d + 8);
			__m256 vt2 = loadu_f16x8_to_ps(vt + d + 16);
			__m256 vt3 = loadu_f16x8_to_ps(vt + d + 24);
			__m256 vt4 = loadu_f16x8_to_ps(vt + d + 32);
			__m256 vt5 = loadu_f16x8_to_ps(vt + d + 40);
			__m256 vt6 = loadu_f16x8_to_ps(vt + d + 48);
			__m256 vt7 = loadu_f16x8_to_ps(vt + d + 56);
			_mm256_storeu_ps(out_h + d, _mm256_mul_ps(sv_v, vt0));
			_mm256_storeu_ps(out_h + d + 8, _mm256_mul_ps(sv_v, vt1));
			_mm256_storeu_ps(out_h + d + 16, _mm256_mul_ps(sv_v, vt2));
			_mm256_storeu_ps(out_h + d + 24, _mm256_mul_ps(sv_v, vt3));
			_mm256_storeu_ps(out_h + d + 32, _mm256_mul_ps(sv_v, vt4));
			_mm256_storeu_ps(out_h + d + 40, _mm256_mul_ps(sv_v, vt5));
			_mm256_storeu_ps(out_h + d + 48, _mm256_mul_ps(sv_v, vt6));
			_mm256_storeu_ps(out_h + d + 56, _mm256_mul_ps(sv_v, vt7));
		}
		for (; d + 32 <= head_dim; d += 32) {
			__m256 vt0 = loadu_f16x8_to_ps(vt + d);
			__m256 vt1 = loadu_f16x8_to_ps(vt + d + 8);
			__m256 vt2 = loadu_f16x8_to_ps(vt + d + 16);
			__m256 vt3 = loadu_f16x8_to_ps(vt + d + 24);
			_mm256_storeu_ps(out_h + d, _mm256_mul_ps(sv_v, vt0));
			_mm256_storeu_ps(out_h + d + 8, _mm256_mul_ps(sv_v, vt1));
			_mm256_storeu_ps(out_h + d + 16, _mm256_mul_ps(sv_v, vt2));
			_mm256_storeu_ps(out_h + d + 24, _mm256_mul_ps(sv_v, vt3));
		}
		for (; d + 16 <= head_dim; d += 16) {
			__m256 vt0 = loadu_f16x8_to_ps(vt + d);
			__m256 vt1 = loadu_f16x8_to_ps(vt + d + 8);
			_mm256_storeu_ps(out_h + d, _mm256_mul_ps(sv_v, vt0));
			_mm256_storeu_ps(out_h + d + 8, _mm256_mul_ps(sv_v, vt1));
		}
		for (; d + 8 <= head_dim; d += 8) {
			__m256 vt0 = loadu_f16x8_to_ps(vt + d);
			_mm256_storeu_ps(out_h + d, _mm256_mul_ps(sv_v, vt0));
		}
		for (; d < head_dim; d++)
			out_h[d] = sv * f16_to_f32_fast(vt[d]);
	}

	for (int t = 1; t < n_pos; t++) {
		float			sv	 = scores[t];
		const uint16_t *vt	 = v_slice + ((size_t)t * kv_stride);
		__m256			sv_v = _mm256_set1_ps(sv);
		int				d	 = 0;
		for (; d + 64 <= head_dim; d += 64) {
			__m256 vt0 = loadu_f16x8_to_ps(vt + d);
			__m256 vt1 = loadu_f16x8_to_ps(vt + d + 8);
			__m256 vt2 = loadu_f16x8_to_ps(vt + d + 16);
			__m256 vt3 = loadu_f16x8_to_ps(vt + d + 24);
			__m256 vt4 = loadu_f16x8_to_ps(vt + d + 32);
			__m256 vt5 = loadu_f16x8_to_ps(vt + d + 40);
			__m256 vt6 = loadu_f16x8_to_ps(vt + d + 48);
			__m256 vt7 = loadu_f16x8_to_ps(vt + d + 56);
			__m256 oh0 = _mm256_loadu_ps(out_h + d);
			__m256 oh1 = _mm256_loadu_ps(out_h + d + 8);
			__m256 oh2 = _mm256_loadu_ps(out_h + d + 16);
			__m256 oh3 = _mm256_loadu_ps(out_h + d + 24);
			__m256 oh4 = _mm256_loadu_ps(out_h + d + 32);
			__m256 oh5 = _mm256_loadu_ps(out_h + d + 40);
			__m256 oh6 = _mm256_loadu_ps(out_h + d + 48);
			__m256 oh7 = _mm256_loadu_ps(out_h + d + 56);
			_mm256_storeu_ps(out_h + d, _mm256_fmadd_ps(vt0, sv_v, oh0));
			_mm256_storeu_ps(out_h + d + 8, _mm256_fmadd_ps(vt1, sv_v, oh1));
			_mm256_storeu_ps(out_h + d + 16, _mm256_fmadd_ps(vt2, sv_v, oh2));
			_mm256_storeu_ps(out_h + d + 24, _mm256_fmadd_ps(vt3, sv_v, oh3));
			_mm256_storeu_ps(out_h + d + 32, _mm256_fmadd_ps(vt4, sv_v, oh4));
			_mm256_storeu_ps(out_h + d + 40, _mm256_fmadd_ps(vt5, sv_v, oh5));
			_mm256_storeu_ps(out_h + d + 48, _mm256_fmadd_ps(vt6, sv_v, oh6));
			_mm256_storeu_ps(out_h + d + 56, _mm256_fmadd_ps(vt7, sv_v, oh7));
		}
		for (; d + 32 <= head_dim; d += 32) {
			__m256 vt0 = loadu_f16x8_to_ps(vt + d);
			__m256 vt1 = loadu_f16x8_to_ps(vt + d + 8);
			__m256 vt2 = loadu_f16x8_to_ps(vt + d + 16);
			__m256 vt3 = loadu_f16x8_to_ps(vt + d + 24);
			_mm256_storeu_ps(out_h + d, _mm256_fmadd_ps(vt0, sv_v, _mm256_loadu_ps(out_h + d)));
			_mm256_storeu_ps(out_h + d + 8,
							 _mm256_fmadd_ps(vt1, sv_v, _mm256_loadu_ps(out_h + d + 8)));
			_mm256_storeu_ps(out_h + d + 16,
							 _mm256_fmadd_ps(vt2, sv_v, _mm256_loadu_ps(out_h + d + 16)));
			_mm256_storeu_ps(out_h + d + 24,
							 _mm256_fmadd_ps(vt3, sv_v, _mm256_loadu_ps(out_h + d + 24)));
		}
		for (; d + 16 <= head_dim; d += 16) {
			__m256 vt0 = loadu_f16x8_to_ps(vt + d);
			__m256 vt1 = loadu_f16x8_to_ps(vt + d + 8);
			_mm256_storeu_ps(out_h + d, _mm256_fmadd_ps(vt0, sv_v, _mm256_loadu_ps(out_h + d)));
			_mm256_storeu_ps(out_h + d + 8,
							 _mm256_fmadd_ps(vt1, sv_v, _mm256_loadu_ps(out_h + d + 8)));
		}
		for (; d + 8 <= head_dim; d += 8) {
			__m256 vt0 = loadu_f16x8_to_ps(vt + d);
			_mm256_storeu_ps(out_h + d, _mm256_fmadd_ps(vt0, sv_v, _mm256_loadu_ps(out_h + d)));
		}
		for (; d < head_dim; d++)
			out_h[d] = fmaf(sv, f16_to_f32_fast(vt[d]), out_h[d]);
	}
	x86_scale_f32(out_h, head_dim, inv);
}

static float dot8_q8_0(const float *restrict a, const uint8_t *restrict block_ptr, int head_dim) {
	int	  n_blocks = (head_dim + KV_Q8_0_BLOCK - 1) / KV_Q8_0_BLOCK;
	float sum	   = 0.0f;
	for (int b = 0; b < n_blocks; b++) {
		const q8_0_block *blk = (const q8_0_block *)(block_ptr + ((size_t)b * KV_Q8_0_BLOCK_BYTES));
		float			  d	  = f16_to_f32_fast(blk->d);
		int				  base = b * KV_Q8_0_BLOCK;
		int				  n	   = head_dim - base;
		if (n > KV_Q8_0_BLOCK)
			n = KV_Q8_0_BLOCK;

		const int8_t *qs   = blk->qs;
		const float	 *av   = a + base;
		int			  j	   = 0;
		__m256		  acc0 = _mm256_setzero_ps();
		__m256		  acc1 = _mm256_setzero_ps();
		__m256		  acc2 = _mm256_setzero_ps();
		__m256		  acc3 = _mm256_setzero_ps();
		for (; j + 32 <= n; j += 32) {
			__m256 a0 = _mm256_loadu_ps(av + j);
			__m256 a1 = _mm256_loadu_ps(av + j + 8);
			__m256 a2 = _mm256_loadu_ps(av + j + 16);
			__m256 a3 = _mm256_loadu_ps(av + j + 24);
			__m256 q0, q1, q2, q3;
			vld16_s8_to_ps(qs + j, &q0, &q1);
			vld16_s8_to_ps(qs + j + 16, &q2, &q3);
			acc0 = _mm256_fmadd_ps(a0, q0, acc0);
			acc1 = _mm256_fmadd_ps(a1, q1, acc1);
			acc2 = _mm256_fmadd_ps(a2, q2, acc2);
			acc3 = _mm256_fmadd_ps(a3, q3, acc3);
		}
		for (; j + 16 <= n; j += 16) {
			__m256 a0 = _mm256_loadu_ps(av + j);
			__m256 a1 = _mm256_loadu_ps(av + j + 8);
			__m256 q0, q1;
			vld16_s8_to_ps(qs + j, &q0, &q1);
			acc0 = _mm256_fmadd_ps(a0, q0, acc0);
			acc1 = _mm256_fmadd_ps(a1, q1, acc1);
		}
		for (; j + 8 <= n; j += 8) {
			__m256 a0 = _mm256_loadu_ps(av + j);
			__m256 q0 = vld8_s8_to_ps(qs + j);
			acc0	  = _mm256_fmadd_ps(a0, q0, acc0);
		}
		__m256 acc01   = _mm256_add_ps(acc0, acc1);
		__m256 acc23   = _mm256_add_ps(acc2, acc3);
		__m256 acc	   = _mm256_add_ps(acc01, acc23);
		float  partial = vreduce_add_ps(acc);
		for (; j < n; j++)
			partial += av[j] * (float)qs[j];
		sum += partial * d;
	}
	return sum;
}

static void accum_v_q8_0(float *restrict out_h, const uint8_t *restrict block_ptr, float weight,
						 int head_dim) {
	int n_blocks = (head_dim + KV_Q8_0_BLOCK - 1) / KV_Q8_0_BLOCK;
	for (int b = 0; b < n_blocks; b++) {
		const q8_0_block *blk = (const q8_0_block *)(block_ptr + ((size_t)b * KV_Q8_0_BLOCK_BYTES));
		float			  d	  = f16_to_f32_fast(blk->d) * weight;
		int				  base = b * KV_Q8_0_BLOCK;
		int				  n	   = head_dim - base;
		if (n > KV_Q8_0_BLOCK)
			n = KV_Q8_0_BLOCK;

		const int8_t *qs  = blk->qs;
		float		 *oh  = out_h + base;
		__m256		  d_v = _mm256_set1_ps(d);
		int			  j	  = 0;
		for (; j + 64 <= n; j += 64) {
			__m256 q0, q1, q2, q3, q4, q5, q6, q7;
			vld16_s8_to_ps(qs + j, &q0, &q1);
			vld16_s8_to_ps(qs + j + 16, &q2, &q3);
			vld16_s8_to_ps(qs + j + 32, &q4, &q5);
			vld16_s8_to_ps(qs + j + 48, &q6, &q7);
			_mm256_storeu_ps(oh + j, _mm256_fmadd_ps(d_v, q0, _mm256_loadu_ps(oh + j)));
			_mm256_storeu_ps(oh + j + 8, _mm256_fmadd_ps(d_v, q1, _mm256_loadu_ps(oh + j + 8)));
			_mm256_storeu_ps(oh + j + 16, _mm256_fmadd_ps(d_v, q2, _mm256_loadu_ps(oh + j + 16)));
			_mm256_storeu_ps(oh + j + 24, _mm256_fmadd_ps(d_v, q3, _mm256_loadu_ps(oh + j + 24)));
			_mm256_storeu_ps(oh + j + 32, _mm256_fmadd_ps(d_v, q4, _mm256_loadu_ps(oh + j + 32)));
			_mm256_storeu_ps(oh + j + 40, _mm256_fmadd_ps(d_v, q5, _mm256_loadu_ps(oh + j + 40)));
			_mm256_storeu_ps(oh + j + 48, _mm256_fmadd_ps(d_v, q6, _mm256_loadu_ps(oh + j + 48)));
			_mm256_storeu_ps(oh + j + 56, _mm256_fmadd_ps(d_v, q7, _mm256_loadu_ps(oh + j + 56)));
		}
		for (; j + 16 <= n; j += 16) {
			__m256 q0, q1;
			vld16_s8_to_ps(qs + j, &q0, &q1);
			_mm256_storeu_ps(oh + j, _mm256_fmadd_ps(d_v, q0, _mm256_loadu_ps(oh + j)));
			_mm256_storeu_ps(oh + j + 8, _mm256_fmadd_ps(d_v, q1, _mm256_loadu_ps(oh + j + 8)));
		}
		for (; j + 8 <= n; j += 8) {
			__m256 q0 = vld8_s8_to_ps(qs + j);
			_mm256_storeu_ps(oh + j, _mm256_fmadd_ps(d_v, q0, _mm256_loadu_ps(oh + j)));
		}
		for (; j < n; j++)
			oh[j] = fmaf((float)qs[j], d, oh[j]);
	}
}

static void cpu_attention_inner_q8_0(const uint8_t *restrict k_slice,
									 const uint8_t *restrict v_slice, int kv_stride,
									 const float *qh, float *out_h, int head_dim, int n_pos,
									 float scale, int flash_attn, float *restrict scores) {
	if (flash_attn || scores == NULL) {
		float M = -INFINITY;
		float S = 0.0f;
		float VKQ[HEAD_DIM_MAX] __attribute__((aligned(64)));
		memset(VKQ, 0, (size_t)head_dim * sizeof(float));
		for (int t = 0; t < n_pos; t++) {
			const uint8_t *kt = k_slice + ((size_t)t * kv_stride);
			float		   ss = dot8_q8_0(qh, kt, head_dim) * scale;

			float vs;
			float ms = 1.0f;
			if (ss > M) {
				float M_old = M;
				M			= ss;
				if (S > 0.0f) {
					ms			= num_expf(M_old - M);
					__m256 ms_v = _mm256_set1_ps(ms);
					int	   d	= 0;
					for (; d + 64 <= head_dim; d += 64) {
						_mm256_storeu_ps(VKQ + d, _mm256_mul_ps(_mm256_loadu_ps(VKQ + d), ms_v));
						_mm256_storeu_ps(VKQ + d + 8,
										 _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 8), ms_v));
						_mm256_storeu_ps(VKQ + d + 16,
										 _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 16), ms_v));
						_mm256_storeu_ps(VKQ + d + 24,
										 _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 24), ms_v));
						_mm256_storeu_ps(VKQ + d + 32,
										 _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 32), ms_v));
						_mm256_storeu_ps(VKQ + d + 40,
										 _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 40), ms_v));
						_mm256_storeu_ps(VKQ + d + 48,
										 _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 48), ms_v));
						_mm256_storeu_ps(VKQ + d + 56,
										 _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 56), ms_v));
					}
					for (; d + 32 <= head_dim; d += 32) {
						_mm256_storeu_ps(VKQ + d, _mm256_mul_ps(_mm256_loadu_ps(VKQ + d), ms_v));
						_mm256_storeu_ps(VKQ + d + 8,
										 _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 8), ms_v));
						_mm256_storeu_ps(VKQ + d + 16,
										 _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 16), ms_v));
						_mm256_storeu_ps(VKQ + d + 24,
										 _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 24), ms_v));
					}
					for (; d + 8 <= head_dim; d += 8)
						_mm256_storeu_ps(VKQ + d, _mm256_mul_ps(_mm256_loadu_ps(VKQ + d), ms_v));
					for (; d < head_dim; d++)
						VKQ[d] *= ms;
				}
				vs = 1.0f;
			} else {
				vs = num_expf(ss - M);
			}

			const uint8_t *vt = v_slice + ((size_t)t * kv_stride);
			accum_v_q8_0(VKQ, vt, vs, head_dim);
			S = (S * ms) + vs;
		}

		float  S_inv = (S == 0.0f) ? 0.0f : 1.0f / S;
		__m256 inv_v = _mm256_set1_ps(S_inv);
		int	   d	 = 0;
		for (; d + 64 <= head_dim; d += 64) {
			_mm256_storeu_ps(out_h + d, _mm256_mul_ps(_mm256_loadu_ps(VKQ + d), inv_v));
			_mm256_storeu_ps(out_h + d + 8, _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 8), inv_v));
			_mm256_storeu_ps(out_h + d + 16, _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 16), inv_v));
			_mm256_storeu_ps(out_h + d + 24, _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 24), inv_v));
			_mm256_storeu_ps(out_h + d + 32, _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 32), inv_v));
			_mm256_storeu_ps(out_h + d + 40, _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 40), inv_v));
			_mm256_storeu_ps(out_h + d + 48, _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 48), inv_v));
			_mm256_storeu_ps(out_h + d + 56, _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 56), inv_v));
		}
		for (; d + 32 <= head_dim; d += 32) {
			_mm256_storeu_ps(out_h + d, _mm256_mul_ps(_mm256_loadu_ps(VKQ + d), inv_v));
			_mm256_storeu_ps(out_h + d + 8, _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 8), inv_v));
			_mm256_storeu_ps(out_h + d + 16, _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 16), inv_v));
			_mm256_storeu_ps(out_h + d + 24, _mm256_mul_ps(_mm256_loadu_ps(VKQ + d + 24), inv_v));
		}
		for (; d + 8 <= head_dim; d += 8)
			_mm256_storeu_ps(out_h + d, _mm256_mul_ps(_mm256_loadu_ps(VKQ + d), inv_v));
		for (; d < head_dim; d++)
			out_h[d] = VKQ[d] * S_inv;
		return;
	}

	for (int t = 0; t < n_pos; t++) {
		const uint8_t *kt = k_slice + ((size_t)t * kv_stride);
		scores[t]		  = dot8_q8_0(qh, kt, head_dim) * scale;
	}
	float inv = softmax_masked(scores, n_pos);

	if (n_pos == 0) {
		zero_f32_avx(out_h, head_dim);
		return;
	}

	memset(out_h, 0, (size_t)head_dim * sizeof(float));
	for (int t = 0; t < n_pos; t++) {
		const uint8_t *vt = v_slice + ((size_t)t * kv_stride);
		accum_v_q8_0(out_h, vt, scores[t], head_dim);
	}
	x86_scale_f32(out_h, head_dim, inv);
}

static void cpu_attn_head_chunk_avx(int begin, int end, int tid, void *ctx) {
	cpu_attn_job *j		 = ctx;
	float		 *scores = j->flash_attn ? NULL : cpu_grow_scores(j->p, tid, j->n_pos);
	for (int h = begin; h < end; h++) {
		int			 kvh   = h / j->n_groups;
		const float *qh	   = j->qf + ((size_t)h * j->head_dim);
		float		*out_h = j->outf + ((size_t)h * j->head_dim);
		if (j->kv_quant == KV_QUANT_Q8_0) {
			const uint8_t *k_slice = (const uint8_t *)j->kl_base + ((size_t)kvh * j->kvh_stride);
			const uint8_t *v_slice = (const uint8_t *)j->vl_base + ((size_t)kvh * j->kvh_stride);
			cpu_attention_inner_q8_0(k_slice, v_slice, j->hd_stride, qh, out_h, j->head_dim,
									 j->n_pos, j->scale, j->flash_attn, scores);
		} else {
			const uint16_t *k_slice = j->kl_base + ((size_t)kvh * j->kvh_stride);
			const uint16_t *v_slice = j->vl_base + ((size_t)kvh * j->kvh_stride);
			if (j->decode_order)
				cpu_attention_decode_f16(k_slice, v_slice, j->hd_stride, qh, out_h, j->head_dim,
										 j->n_pos, j->n_heads, j->scale);
			else
				cpu_attention_inner((uint16_t *)k_slice, (uint16_t *)v_slice, j->hd_stride, qh,
									out_h, j->head_dim, j->n_pos, j->scale, j->flash_attn, scores);
		}
	}
}

static void cpu_attn_kvh_chunk_avx(int begin, int end, int tid, void *ctx) {
	cpu_attn_job *j		 = ctx;
	float		 *scores = j->flash_attn ? NULL : cpu_grow_scores(j->p, tid, j->n_pos);
	for (int kvh = begin; kvh < end; kvh++) {
		int h_start = kvh * j->n_groups;
		int h_end	= h_start + j->n_groups;
		if (h_end > j->n_heads)
			h_end = j->n_heads;
		const void *k_slice;
		const void *v_slice;
		if (j->kv_quant == KV_QUANT_Q8_0) {
			k_slice = (const uint8_t *)j->kl_base + ((size_t)kvh * j->kvh_stride);
			v_slice = (const uint8_t *)j->vl_base + ((size_t)kvh * j->kvh_stride);
		} else {
			k_slice = j->kl_base + ((size_t)kvh * j->kvh_stride);
			v_slice = j->vl_base + ((size_t)kvh * j->kvh_stride);
		}
		for (int h = h_start; h < h_end; h++) {
			const float *qh	   = j->qf + ((size_t)h * j->head_dim);
			float		*out_h = j->outf + ((size_t)h * j->head_dim);
			if (j->kv_quant == KV_QUANT_Q8_0) {
				cpu_attention_inner_q8_0(k_slice, v_slice, j->hd_stride, qh, out_h, j->head_dim,
										 j->n_pos, j->scale, j->flash_attn, scores);
			} else {
				if (j->decode_order) {
					const uint16_t *k16 = (const uint16_t *)k_slice;
					const uint16_t *v16 = (const uint16_t *)v_slice;
					cpu_attention_decode_f16(k16, v16, j->hd_stride, qh, out_h, j->head_dim,
											 j->n_pos, j->n_heads, j->scale);
				} else {
					cpu_attention_inner((uint16_t *)k_slice, (uint16_t *)v_slice, j->hd_stride, qh,
										out_h, j->head_dim, j->n_pos, j->scale, j->flash_attn,
										scores);
				}
			}
		}
	}
}

status_code cpu_attention_impl(backend *self, const buffer *q, const buffer *k_cache,
							   const buffer *v_cache, buffer *out, int layer, int pos, int n_heads,
							   int n_kv_heads, int head_dim, int n_ctx, int flash_attn, float scale,
							   int sliding_window, int n_kv_heads_active) {
	cpu_priv *p		   = self->priv;
	int		  n_active = n_kv_heads_active > 0 ? n_kv_heads_active : n_kv_heads;
	if (n_active <= 0)
		return ERR_INVALID_ARG;

	int			 n_groups = (n_heads + n_active - 1) / n_active;
	const float *qf		  = cpu_cf32(q);
	float		*outf	  = cpu_f32(out);

	int hd_stride_elems = head_dim;

	int attn_start = 0;
	int n_pos	   = pos + 1;
	if (sliding_window > 0 && n_pos > sliding_window) {
		attn_start = n_pos - sliding_window;
		n_pos	   = sliding_window;
	}
	cpu_kv_window_to_slots(p, layer, &attn_start, &n_pos);

	int can_recurse = (tpool_current_tid() < 0);

	if (p->kv_quant == KV_QUANT_Q8_0) {
		size_t n_blocks	   = ((size_t)hd_stride_elems + KV_Q8_0_BLOCK - 1) / KV_Q8_0_BLOCK;
		size_t elem_stride = n_blocks * KV_Q8_0_BLOCK_BYTES;
		size_t kvh_stride  = cpu_kv_layer_rows(p, layer, n_ctx) * elem_stride;

		size_t		   layer_stride = (size_t)n_kv_heads * kvh_stride;
		size_t		   layer_base	= cpu_kv_layer_base(p, layer, layer_stride, 1);
		const uint8_t *kl_base =
			(const uint8_t *)k_cache->handle + layer_base + ((size_t)attn_start * elem_stride);
		const uint8_t *vl_base =
			(const uint8_t *)v_cache->handle + layer_base + ((size_t)attn_start * elem_stride);

		if (can_recurse && p->pool && p->thread_scratch && n_heads > 1 &&
			(size_t)n_heads * (size_t)n_pos * (size_t)head_dim >= ATTN_POOL_MIN_WORK) {
			cpu_attn_job job = {.kl_base	= (const uint16_t *)kl_base,
								.vl_base	= (const uint16_t *)vl_base,
								.qf			= qf,
								.outf		= outf,
								.n_groups	= n_groups,
								.head_dim	= head_dim,
								.hd_stride	= (int)elem_stride,
								.n_pos		= n_pos,
								.flash_attn = flash_attn,
								.n_heads	= n_heads,
								.scale		= scale,
								.kvh_stride = kvh_stride,
								.p			= p,
								.kv_quant	= KV_QUANT_Q8_0};
			if (n_groups > 1)
				tpool_parallel_for(p->pool, n_active, 1, cpu_attn_kvh_chunk_avx, &job);
			else
				tpool_parallel_for(p->pool, n_heads, 1, cpu_attn_head_chunk_avx, &job);
			return OK;
		}

		float *scores = flash_attn ? NULL : cpu_grow_scores(p, -1, n_pos);
		for (int h = 0; h < n_heads; h++) {
			int			   kvh	   = h / n_groups;
			const uint8_t *k_slice = kl_base + ((size_t)kvh * kvh_stride);
			const uint8_t *v_slice = vl_base + ((size_t)kvh * kvh_stride);
			const float	  *qh	   = qf + ((size_t)h * head_dim);
			float		  *out_h   = outf + ((size_t)h * head_dim);
			cpu_attention_inner_q8_0(k_slice, v_slice, (int)elem_stride, qh, out_h, head_dim, n_pos,
									 scale, flash_attn, scores);
		}
		return OK;
	}

	int	   hd_stride  = hd_stride_elems;
	size_t kvh_stride = cpu_kv_layer_rows(p, layer, n_ctx) * hd_stride;

	size_t layer_stride = (size_t)n_kv_heads * kvh_stride;
	size_t layer_base	= cpu_kv_layer_base(p, layer, layer_stride, sizeof(uint16_t));

	uint16_t *kl_base = (uint16_t *)k_cache->handle + layer_base;
	uint16_t *vl_base = (uint16_t *)v_cache->handle + layer_base;
	kl_base += (size_t)attn_start * hd_stride;
	vl_base += (size_t)attn_start * hd_stride;

	if (can_recurse && p->pool && p->thread_scratch && n_heads > 1 &&
		(size_t)n_heads * (size_t)n_pos * (size_t)head_dim >= ATTN_POOL_MIN_WORK) {
		cpu_attn_job job = {.kl_base	  = kl_base,
							.vl_base	  = vl_base,
							.qf			  = qf,
							.outf		  = outf,
							.n_groups	  = n_groups,
							.head_dim	  = head_dim,
							.hd_stride	  = hd_stride,
							.n_pos		  = n_pos,
							.flash_attn	  = flash_attn,
							.n_heads	  = n_heads,
							.decode_order = 1,
							.scale		  = scale,
							.kvh_stride	  = kvh_stride,
							.p			  = p,
							.kv_quant	  = KV_QUANT_F16};
		if (n_groups > 1)
			tpool_parallel_for(p->pool, n_active, 1, cpu_attn_kvh_chunk_avx, &job);
		else
			tpool_parallel_for(p->pool, n_heads, 1, cpu_attn_head_chunk_avx, &job);
		return OK;
	}

	float *scores = flash_attn ? NULL : cpu_grow_scores(p, -1, n_pos);
	for (int h = 0; h < n_heads; h++) {
		int		  kvh	  = h / n_groups;
		uint16_t *k_slice = kl_base + ((size_t)kvh * kvh_stride);
		uint16_t *v_slice = vl_base + ((size_t)kvh * kvh_stride);

		const float *qh	   = qf + ((size_t)h * head_dim);
		float		*out_h = outf + ((size_t)h * head_dim);
		if (p->kv_quant == KV_QUANT_F16)
			cpu_attention_decode_f16(k_slice, v_slice, hd_stride, qh, out_h, head_dim, n_pos,
									 n_heads, scale);
		else
			cpu_attention_inner(k_slice, v_slice, hd_stride, qh, out_h, head_dim, n_pos, scale,
								flash_attn, scores);
	}
	return OK;
}

void cpu_attn_batch_chunk(int begin, int end, int tid, void *ctx) {
	cpu_attn_batch_job *j			= ctx;
	int					need_scores = j->pos_start + j->m;
	if (j->kv_rows && (size_t)need_scores > j->kv_rows)
		need_scores = (int)j->kv_rows;
	float *scores = j->flash_attn ? NULL : cpu_grow_scores(j->p, tid, need_scores);

	for (int idx = begin; idx < end; idx++) {
		int row = idx / j->n_heads;
		int h	= idx % j->n_heads;

		int pos		   = j->pos_start + row;
		int n_pos	   = j->n_keys > 0 ? j->n_keys : pos + 1;
		int attn_start = 0;
		if (j->sliding_window > 0 && n_pos > j->sliding_window) {
			attn_start = n_pos - j->sliding_window;
			n_pos	   = j->sliding_window;
		}
		cpu_kv_window_to_slots_base(j->kv_base, &attn_start, &n_pos);

		int			 kvh   = h / j->n_groups;
		const float *qh	   = j->qf + ((((size_t)row * j->n_heads) + h) * j->head_dim);
		float		*out_h = j->outf + ((((size_t)row * j->n_heads) + h) * j->head_dim);
		if (j->kv_f32) {
			const float *k_slice =
				j->klf_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
			const float *v_slice =
				j->vlf_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
			cpu_attention_inner_f32_fallback(k_slice, v_slice, j->hd_stride, j->key_pos, qh, out_h,
											 j->head_dim, n_pos, j->scale, j->flash_attn, scores);
			continue;
		}
		if (j->decode_order && j->p->kv_quant == KV_QUANT_F16) {
			const uint16_t *k16 =
				j->kl_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
			const uint16_t *v16 =
				j->vl_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
			cpu_attention_decode_f16(k16, v16, j->hd_stride, qh, out_h, j->head_dim, n_pos,
									 j->n_heads, j->scale);
			continue;
		}
		if (j->p->kv_quant == KV_QUANT_Q8_0) {
			const uint8_t *k_slice = (const uint8_t *)j->kl_base + ((size_t)kvh * j->kvh_stride) +
									 ((size_t)attn_start * (size_t)j->hd_stride);
			const uint8_t *v_slice = (const uint8_t *)j->vl_base + ((size_t)kvh * j->kvh_stride) +
									 ((size_t)attn_start * (size_t)j->hd_stride);
			cpu_attention_inner_q8_0(k_slice, v_slice, j->hd_stride, qh, out_h, j->head_dim, n_pos,
									 j->scale, j->flash_attn, scores);
		} else {
			const uint16_t *k_slice =
				j->kl_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
			const uint16_t *v_slice =
				j->vl_base + ((size_t)kvh * j->kvh_stride) + ((size_t)attn_start * j->hd_stride);
			cpu_attention_inner((uint16_t *)k_slice, (uint16_t *)v_slice, j->hd_stride, qh, out_h,
								j->head_dim, n_pos, j->scale, j->flash_attn, scores);
		}
	}
}

status_code cpu_attention_batch_impl(backend *self, const buffer *q, const buffer *k_cache,
									 const buffer *v_cache, buffer *out, int layer, int pos_start,
									 int n_heads, int n_kv_heads, int head_dim, int n_ctx,
									 int flash_attn, float scale, int sliding_window,
									 int n_kv_heads_active, int m) {
	cpu_priv *p		   = self->priv;
	int		  n_active = n_kv_heads_active > 0 ? n_kv_heads_active : n_kv_heads;
	if (n_active <= 0)
		return ERR_INVALID_ARG;
	int n_groups = (n_heads + n_active - 1) / n_active;

	size_t			  rows = cpu_kv_layer_rows(p, layer, n_ctx);
	size_t			  base = p->kv_base_pos ? p->kv_base_pos[layer] : 0;
	cpu_kv_layer_view view =
		cpu_kv_layer_view_get(p, k_cache, v_cache, layer, n_kv_heads, head_dim, rows);

	cpu_attn_batch_job job = {.kl_base		  = view.k_base,
							  .vl_base		  = view.v_base,
							  .qf			  = cpu_cf32(q),
							  .outf			  = cpu_f32(out),
							  .n_groups		  = n_groups,
							  .head_dim		  = head_dim,
							  .hd_stride	  = view.hd_stride,
							  .n_heads		  = n_heads,
							  .pos_start	  = pos_start,
							  .m			  = m,
							  .sliding_window = sliding_window,
							  .flash_attn	  = flash_attn,
							  .decode_order	  = 1,
							  .scale		  = scale,
							  .kvh_stride	  = view.kvh_stride,
							  .p			  = p,
							  .kv_rows		  = rows,
							  .kv_base		  = base};

	int total		= n_heads * m;
	int cur_tid		= tpool_current_tid();
	int can_recurse = (cur_tid < 0);
	if (can_recurse && p->pool && p->thread_scratch && total >= 2) {
		tpool_parallel_for(p->pool, total, 1, cpu_attn_batch_chunk, &job);
	} else {
		cpu_attn_batch_chunk(0, total, 0, &job);
	}
	return OK;
}

void cpu_mla_krot_one(const cpu_mla_krot_job *j, int t) {
	const float *slot		= j->layer_c + ((size_t)t * j->total_dim);
	const float *k_pe		= slot + j->kv_lora;
	const float *t_rope_cos = j->rope_cos_base + ((size_t)t * j->half_rope);
	const float *t_rope_sin = j->rope_sin_base + ((size_t)t * j->half_rope);
	float		*dst		= j->k_pe_rot_all + ((size_t)t * j->qk_rope);

	int jj = 0;
	for (; jj + 2 <= j->half_rope; jj += 2) {
		const float *base = k_pe + 2 * jj;
		__m128		 p	  = _mm_loadu_ps(base);
		__m128		 c	  = _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)(t_rope_cos + jj)));
		__m128		 s	  = _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)(t_rope_sin + jj)));
		__m128		 ev	  = _mm_shuffle_ps(p, p, _MM_SHUFFLE(2, 0, 2, 0));
		__m128		 od	  = _mm_shuffle_ps(p, p, _MM_SHUFFLE(3, 1, 3, 1));
		__m128		 re	  = _mm_fnmadd_ps(od, s, _mm_mul_ps(ev, c));
		__m128		 im	  = _mm_fmadd_ps(od, c, _mm_mul_ps(ev, s));
		_mm_storeu_ps(dst + 2 * jj, _mm_unpacklo_ps(re, im));
	}
	for (; jj < j->half_rope; jj++) {
		float c			  = t_rope_cos[jj];
		float s			  = t_rope_sin[jj];
		float a			  = k_pe[2 * jj];
		float b			  = k_pe[(2 * jj) + 1];
		dst[2 * jj]		  = fmaf(-b, s, a * c);
		dst[(2 * jj) + 1] = fmaf(b, c, a * s);
	}
}

void cpu_mla_krot_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	cpu_mla_krot_job *j = ctx;
	for (int t = begin; t < end; t++)
		cpu_mla_krot_one(j, t);
}

static void cpu_mla_precompute_k_pe_rot(cpu_priv *p, const float *layer_c, float *k_pe_rot_all,
										const float *rope_cos_base, const float *rope_sin_base,
										int total_dim, int kv_lora, int qk_rope, int half_rope,
										int n_pos, int layer) {
	cpu_mla_krot_job job = {.layer_c	   = layer_c,
							.k_pe_rot_all  = k_pe_rot_all,
							.rope_cos_base = rope_cos_base,
							.rope_sin_base = rope_sin_base,
							.total_dim	   = total_dim,
							.kv_lora	   = kv_lora,
							.qk_rope	   = qk_rope,
							.half_rope	   = half_rope};

	int cached_n_pos = p->mla_krot.n_pos_cached;
	int can_incr =
		(cached_n_pos == n_pos - 1) && (p->mla_krot.layer_cached == layer) &&
		(p->mla_krot.layer_c_cached == layer_c) && (p->mla_krot.total_dim_cached == total_dim) &&
		(p->mla_krot.kv_lora_cached == kv_lora) && (p->mla_krot.qk_rope_cached == qk_rope) &&
		(p->mla_krot.half_rope_cached == half_rope);
	if (can_incr && n_pos >= 1) {
		cpu_mla_krot_one(&job, n_pos - 1);
		p->mla_krot.n_pos_cached = n_pos;
		return;
	}

	if (p->pool && n_pos >= MLA_KROT_PARALLEL_MIN_POS) {
		tpool_parallel_for(p->pool, n_pos, 1, cpu_mla_krot_chunk, &job);
	} else {
		cpu_mla_krot_chunk(0, n_pos, 0, &job);
	}
	p->mla_krot.layer_c_cached	 = layer_c;
	p->mla_krot.layer_cached	 = layer;
	p->mla_krot.total_dim_cached = total_dim;
	p->mla_krot.kv_lora_cached	 = kv_lora;
	p->mla_krot.qk_rope_cached	 = qk_rope;
	p->mla_krot.half_rope_cached = half_rope;
	p->mla_krot.n_pos_cached	 = n_pos;
}

status_code cpu_attention_mla(backend *self, const buffer *q, const buffer *kv_cache,
							  const buffer *k_b_w, const buffer *v_b_w, buffer *out, int layer,
							  int pos, int n_heads, int qk_head, int qk_rope, int qk_nope,
							  int v_head, int kv_lora, int n_ctx, const float *rope_cos_base,
							  const float *rope_sin_base, uint32_t k_b_type, uint32_t v_b_type,
							  float scale) {
	cpu_priv	*p			  = self->priv;
	int			 total_dim	  = kv_lora + qk_rope;
	const float *qf			  = cpu_cf32(q);
	float		*outf		  = cpu_f32(out);
	const float *cache		  = cpu_cf32(kv_cache);
	const float *k_b		  = cpu_cf32(k_b_w);
	const float *v_b		  = cpu_cf32(v_b_w);
	size_t		 layer_stride = (size_t)total_dim * (size_t)n_ctx;
	const float *layer_c	  = cache + ((size_t)layer * layer_stride);

	int n_pos	  = pos + 1;
	int half_rope = qk_rope / 2;

	size_t krot_need = (size_t)n_pos * qk_rope * sizeof(float);
	grow_buf_ensure(&p->mla_krot.buf, krot_need, 1);
	float *k_pe_rot_all = p->mla_krot.buf.p;
	cpu_mla_precompute_k_pe_rot(p, layer_c, k_pe_rot_all, rope_cos_base, rope_sin_base, total_dim,
								kv_lora, qk_rope, half_rope, n_pos, layer);

	for (int i = 0; i < n_heads * v_head; i++)
		outf[i] = 0.0f;

	cpu_mla_job job = {.qf			  = qf,
					   .outf		  = outf,
					   .layer_c		  = layer_c,
					   .k_b			  = k_b,
					   .v_b			  = v_b,
					   .k_b_type	  = k_b_type,
					   .v_b_type	  = v_b_type,
					   .k_pe_rot_all  = k_pe_rot_all,
					   .rope_cos_base = rope_cos_base,
					   .rope_sin_base = rope_sin_base,
					   .qk_head		  = qk_head,
					   .qk_rope		  = qk_rope,
					   .qk_nope		  = qk_nope,
					   .v_head		  = v_head,
					   .kv_lora		  = kv_lora,
					   .n_pos		  = n_pos,
					   .half_rope	  = half_rope,
					   .pos			  = pos,
					   .scale		  = scale};

	if (p->pool && n_heads > 1 &&
		(size_t)n_heads * (size_t)n_pos * (size_t)(qk_head + v_head) >= ATTN_POOL_MIN_WORK) {
		tpool_parallel_for(p->pool, n_heads, 1, cpu_attention_mla_head, &job);
	} else {
		cpu_attention_mla_head(0, n_heads, 0, &job);
	}

	return OK;
}

#define ATTN_DEC_WG 64

static inline float attn_dec_score_c(const float *restrict qh, const uint16_t *restrict kt,
									 int dim) {
	__m128 lo = _mm_setzero_ps();
	__m128 hi = _mm_setzero_ps();
	float  k4[8];
	int	   i = 0;
	for (; i + 8 <= dim; i += 8) {
		__m128 k8lo = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(kt + i)));
		__m128 k8hi = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(kt + i + 4)));
		lo			= _mm_fmadd_ps(_mm_loadu_ps(qh + i), k8lo, lo);
		hi			= _mm_fmadd_ps(_mm_loadu_ps(qh + i + 4), k8hi, hi);
	}
	float tlo, thi;
	if (i < dim) {
		float llo[4], lhi[4];
		_mm_storeu_ps(llo, lo);
		_mm_storeu_ps(lhi, hi);
		for (int j = 0; i < dim; i++, j++) {
			float kv = f16_to_f32_fast(kt[i]);
			if (j < 4)
				llo[j] = fmaf(qh[i], kv, llo[j]);
			else
				lhi[j - 4] = fmaf(qh[i], kv, lhi[j - 4]);
		}
		tlo = (llo[0] + llo[1]) + (llo[2] + llo[3]);
		thi = (lhi[0] + lhi[1]) + (lhi[2] + lhi[3]);
		return tlo + thi;
	}
	_mm_storeu_ps(k4, lo);
	tlo = (k4[0] + k4[1]) + (k4[2] + k4[3]);
	_mm_storeu_ps(k4, hi);
	thi = (k4[0] + k4[1]) + (k4[2] + k4[3]);
	return tlo + thi;
}

static inline int attn_dec_split_groups(int pairs) {
	return pairs > ATTN_DEC_WG / 2 ? 1 : ATTN_DEC_WG / pairs;
}

static inline int attn_dec_n_splits(int n_pos, int n_heads) {
	int chunk = (256 + n_heads - 1) / n_heads;
	if (chunk > 64)
		chunk = 64;
	int n_splits = (n_pos + 16 - 1) / 16;
	if (n_splits > chunk)
		n_splits = chunk;
	return n_splits < 1 ? 1 : n_splits;
}

static inline float attn_dec_tile_max(const float *scor) {
	float mp[ATTN_DEC_WG / 4];
	for (int b = 0; b < ATTN_DEC_WG / 4; b++)
		mp[b] =
			fmaxf(fmaxf(scor[b * 4 + 0], scor[b * 4 + 1]), fmaxf(scor[b * 4 + 2], scor[b * 4 + 3]));
	float m_tile = mp[0];
	for (int b = 1; b < ATTN_DEC_WG / 4; b++)
		m_tile = fmaxf(m_tile, mp[b]);
	return m_tile;
}

static inline void attn_dec_collapse_groups(const float *o_g, const float *l_g, int pairs,
											int split_groups, float *o_split, float *l_split) {
	for (int p = 0; p < pairs; p++) {
		float o0 = o_g[p * 2];
		float o1 = o_g[p * 2 + 1];
		for (int g = 1; g < split_groups; g++) {
			o0 += o_g[((size_t)g * pairs + p) * 2];
			o1 += o_g[((size_t)g * pairs + p) * 2 + 1];
		}
		o_split[p * 2]	   = o0;
		o_split[p * 2 + 1] = o1;
	}
	float l = l_g[0];
	for (int g = 1; g < split_groups; g++)
		l += l_g[(size_t)g * pairs];
	*l_split = l;
}

static inline void attn_dec_merge_splits(const float *o_s, const float *l_s, const float *m_s,
										 float *red, int n_splits, int pairs, float *out_h) {
	if (n_splits == 1) {
		float inv = l_s[0] > 0.0f ? 1.0f / l_s[0] : 0.0f;
		for (int p = 0; p < pairs; p++) {
			out_h[2 * p]	 = o_s[p * 2] * inv;
			out_h[2 * p + 1] = o_s[p * 2 + 1] * inv;
		}
		return;
	}
	for (int i = 0; i < ATTN_DEC_WG; i++)
		red[i] = i < n_splits ? m_s[i] : -INFINITY;
	for (int r = ATTN_DEC_WG / 2; r > 0; r >>= 1)
		for (int i = 0; i < r; i++)
			red[i] = fmaxf(red[i], red[i + r]);
	float m_max = red[0];
	float w[64];
	for (int i = 0; i < ATTN_DEC_WG; i++)
		w[i] = (i < n_splits && m_s[i] != -INFINITY && m_max != -INFINITY)
				   ? num_expf(m_s[i] - m_max)
				   : 0.0f;
	for (int i = 0; i < ATTN_DEC_WG; i++)
		red[i] = i < n_splits ? w[i] * l_s[i] : 0.0f;
	for (int r = ATTN_DEC_WG / 2; r > 0; r >>= 1)
		for (int i = 0; i < r; i++)
			red[i] += red[i + r];
	float l		= red[0];
	float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
	for (int p = 0; p < pairs; p++) {
		float o0 = 0.0f;
		float o1 = 0.0f;
		for (int s = 0; s < n_splits; s++) {
			o0 = fmaf(w[s], o_s[((size_t)s * pairs + p) * 2], o0);
			o1 = fmaf(w[s], o_s[((size_t)s * pairs + p) * 2 + 1], o1);
		}
		out_h[2 * p]	 = o0 * inv_l;
		out_h[2 * p + 1] = o1 * inv_l;
	}
}

void cpu_attention_decode_f16(const uint16_t *k_slice, const uint16_t *v_slice, int kv_stride,
							  const float *qh, float *out_h, int head_dim, int n_pos, int n_heads,
							  float scale) {
	int pairs		 = head_dim / 2;
	int split_groups = attn_dec_split_groups(pairs);
	int n_splits	 = attn_dec_n_splits(n_pos, n_heads);
	int chunk_r		 = (n_pos + n_splits - 1) / n_splits;

	static _Thread_local float *dec_scratch		= NULL;
	static _Thread_local size_t dec_scratch_cap = 0;
	size_t need = (size_t)n_splits * (size_t)pairs * 2 + (size_t)n_splits * 2 +
				  (size_t)split_groups * (size_t)pairs * 3 + (size_t)ATTN_DEC_WG * 4;
	if (!dec_scratch || dec_scratch_cap < need) {
		dec_scratch		= xrealloc(dec_scratch, need * sizeof(float));
		dec_scratch_cap = need;
		tlocal_register((void **)&dec_scratch);
	}
	float *o_s	= dec_scratch;
	float *l_s	= o_s + (size_t)n_splits * (size_t)pairs * 2;
	float *m_s	= l_s + n_splits;
	float *o_g	= m_s + n_splits;
	float *l_g	= o_g + (size_t)split_groups * (size_t)pairs * 2;
	float *scor = l_g + (size_t)split_groups * (size_t)pairs;
	float *etl	= scor + ATTN_DEC_WG;
	float *red	= etl + ATTN_DEC_WG;

	for (int split = 0; split < n_splits; split++) {
		int t_begin = split * chunk_r;
		int t_end	= t_begin + chunk_r;
		if (t_end > n_pos)
			t_end = n_pos;
		float m_run = -INFINITY;
		memset(o_g, 0, (size_t)split_groups * (size_t)pairs * 2 * sizeof(float));
		memset(l_g, 0, (size_t)split_groups * (size_t)pairs * sizeof(float));

		for (int t0 = t_begin; t0 < t_end; t0 += ATTN_DEC_WG) {
			int len = t_end - t0;
			if (len > ATTN_DEC_WG)
				len = ATTN_DEC_WG;
			for (int t = len; t < ATTN_DEC_WG; t++)
				scor[t] = -INFINITY;
			for (int t = 0; t < len; t++) {
				const uint16_t *kt = k_slice + ((size_t)(t0 + t) * kv_stride);
				scor[t]			   = attn_dec_score_c(qh, kt, head_dim) * scale;
			}
			float m_new = fmaxf(m_run, attn_dec_tile_max(scor));
			for (int t = 0; t < ATTN_DEC_WG; t++)
				etl[t] = t < len ? num_expf(scor[t] - m_new) : 0.0f;
			float alpha = (m_new == m_run) ? 1.0f : num_expf(m_run - m_new);
			m_run		= m_new;

			const int dim_v = 2 * pairs;
			for (int g = 0; g < split_groups; g++) {
				float *og = o_g + (size_t)g * dim_v;
				float *lg = l_g + (size_t)g * pairs;
				__m256 av = _mm256_set1_ps(alpha);
				int	   j  = 0;
				for (; j + 8 <= dim_v; j += 8)
					_mm256_storeu_ps(og + j, _mm256_mul_ps(_mm256_loadu_ps(og + j), av));
				for (; j < dim_v; j++)
					og[j] *= alpha;
				for (int p = 0; p + 8 <= pairs; p += 8)
					_mm256_storeu_ps(lg + p, _mm256_mul_ps(_mm256_loadu_ps(lg + p), av));
				for (int p = pairs & ~7; p < pairs; p++)
					lg[p] *= alpha;
				for (int t = g; t < len; t += split_groups) {
					float			e  = etl[t];
					const uint16_t *vt = v_slice + ((size_t)(t0 + t) * kv_stride);
					__m256			ev = _mm256_set1_ps(e);
					j				   = 0;
					for (; j + 8 <= dim_v; j += 8)
						_mm256_storeu_ps(og + j, _mm256_fmadd_ps(ev, loadu_f16x8_to_ps(vt + j),
																 _mm256_loadu_ps(og + j)));
					for (; j < dim_v; j++)
						og[j] = fmaf(e, f16_to_f32(vt[j]), og[j]);
					for (int p = 0; p + 8 <= pairs; p += 8)
						_mm256_storeu_ps(lg + p, _mm256_add_ps(_mm256_loadu_ps(lg + p), ev));
					for (int p = pairs & ~7; p < pairs; p++)
						lg[p] += e;
				}
			}
		}

		attn_dec_collapse_groups(o_g, l_g, pairs, split_groups, o_s + (size_t)split * pairs * 2,
								 l_s + split);
		m_s[split] = m_run;
	}

	attn_dec_merge_splits(o_s, l_s, m_s, red, n_splits, pairs, out_h);
}
