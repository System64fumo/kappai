#ifdef CPU_QUANTS_VARIANT

#define CPU_QUANTS_JOIN2(a, b) a##b
#define CPU_QUANTS_JOIN(a, b) CPU_QUANTS_JOIN2(a, b)
#define CPU_QUANTS_SUFFIX CPU_QUANTS_JOIN(__, CPU_QUANTS_VARIANT)
#define CPU_QUANTS_RENAME(x) CPU_QUANTS_JOIN(x, CPU_QUANTS_SUFFIX)

#define add_scale_f32 CPU_QUANTS_RENAME(add_scale_f32)
#define bf16_to_f32 CPU_QUANTS_RENAME(bf16_to_f32)
#define cpu_q8_x4_packing CPU_QUANTS_RENAME(cpu_q8_x4_packing)
#define dequant_bf16_row CPU_QUANTS_RENAME(dequant_bf16_row)
#define dequant_f16_row CPU_QUANTS_RENAME(dequant_f16_row)
#define dequant_iq2_s_row CPU_QUANTS_RENAME(dequant_iq2_s_row)
#define dequant_iq2_xxs_row CPU_QUANTS_RENAME(dequant_iq2_xxs_row)
#define dequant_iq3_s_row CPU_QUANTS_RENAME(dequant_iq3_s_row)
#define dequant_iq3_xxs_row CPU_QUANTS_RENAME(dequant_iq3_xxs_row)
#define dequant_iq4_nl_row CPU_QUANTS_RENAME(dequant_iq4_nl_row)
#define dequant_iq4_xs_row CPU_QUANTS_RENAME(dequant_iq4_xs_row)
#define dequant_q4_0_row CPU_QUANTS_RENAME(dequant_q4_0_row)
#define dequant_q4_1_row CPU_QUANTS_RENAME(dequant_q4_1_row)
#define dequant_q5_0_row CPU_QUANTS_RENAME(dequant_q5_0_row)
#define dequant_q5_1_row CPU_QUANTS_RENAME(dequant_q5_1_row)
#define dequant_q8_0_row CPU_QUANTS_RENAME(dequant_q8_0_row)
#define dot_f32 CPU_QUANTS_RENAME(dot_f32)
#define f16_to_f32 CPU_QUANTS_RENAME(f16_to_f32)
#define f32_to_f16_row CPU_QUANTS_RENAME(f32_to_f16_row)
#define gdn_decay_accum_f32 CPU_QUANTS_RENAME(gdn_decay_accum_f32)
#define gdn_out_norm_f32 CPU_QUANTS_RENAME(gdn_out_norm_f32)
#define gdn_update_accum_f32 CPU_QUANTS_RENAME(gdn_update_accum_f32)
#define iq3s_sign_pattern CPU_QUANTS_RENAME(iq3s_sign_pattern)
#define matmul_bf16_f32 CPU_QUANTS_RENAME(matmul_bf16_f32)
#define matmul_bf16_f32_batch CPU_QUANTS_RENAME(matmul_bf16_f32_batch)
#define matmul_bf16_f32_repacked_batch CPU_QUANTS_RENAME(matmul_bf16_f32_repacked_batch)
#define matmul_f16_f32_repacked_batch CPU_QUANTS_RENAME(matmul_f16_f32_repacked_batch)
#define matmul_f32_f32_repacked_batch CPU_QUANTS_RENAME(matmul_f32_f32_repacked_batch)
#define matmul_bf16_f32_neon CPU_QUANTS_RENAME(matmul_bf16_f32_neon)
#define matmul_f16_f32 CPU_QUANTS_RENAME(matmul_f16_f32)
#define matmul_f16_f32_batch CPU_QUANTS_RENAME(matmul_f16_f32_batch)
#define matmul_f16_f32_neon CPU_QUANTS_RENAME(matmul_f16_f32_neon)
#define matmul_f32_f32 CPU_QUANTS_RENAME(matmul_f32_f32)
#define matmul_f32_f32_batch CPU_QUANTS_RENAME(matmul_f32_f32_batch)
#define matmul_generic_f32 CPU_QUANTS_RENAME(matmul_generic_f32)
#define matmul_iq2_s_q8_k_f32 CPU_QUANTS_RENAME(matmul_iq2_s_q8_k_f32)
#define matmul_iq2_s_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_iq2_s_q8_k_qonly_f32)
#define matmul_iq2_s_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_iq2_s_repacked_q8_k_qonly_f32)
#define matmul_iq2_xxs_q8_k_f32 CPU_QUANTS_RENAME(matmul_iq2_xxs_q8_k_f32)
#define matmul_iq2_xxs_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_iq2_xxs_q8_k_qonly_f32)
#define matmul_iq2_xxs_repacked_q8_k_qonly_f32                                                     \
	CPU_QUANTS_RENAME(matmul_iq2_xxs_repacked_q8_k_qonly_f32)
#define matmul_iq3_s_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_iq3_s_q8_k_qonly_f32)
#define matmul_iq3_s_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_iq3_s_repacked_q8_k_qonly_f32)
#define matmul_iq3_xxs_q8_k_f32 CPU_QUANTS_RENAME(matmul_iq3_xxs_q8_k_f32)
#define matmul_iq3_xxs_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_iq3_xxs_q8_k_qonly_f32)
#define matmul_iq3_xxs_repacked_q8_k_qonly_f32                                                     \
	CPU_QUANTS_RENAME(matmul_iq3_xxs_repacked_q8_k_qonly_f32)
#define matmul_iq4_nl_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_iq4_nl_q8_qonly_f32)
#define matmul_iq4_nl_repacked_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_iq4_nl_repacked_q8_qonly_f32)
#define matmul_iq4_xs_q8_k_f32 CPU_QUANTS_RENAME(matmul_iq4_xs_q8_k_f32)
#define matmul_iq4_xs_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_iq4_xs_q8_k_qonly_f32)
#define matmul_iq4_xs_repacked_q8_k_qonly_f32                                                      \
	CPU_QUANTS_RENAME(matmul_iq4_xs_repacked_q8_k_qonly_f32)
#define matmul_q3_k_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_q3_k_q8_k_qonly_f32)
#define matmul_q3_k_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_q3_k_repacked_q8_k_qonly_f32)
#define matmul_q4_0_repacked_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q4_0_repacked_q8_qonly_f32)
#define matmul_q4_1_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q4_1_q8_qonly_f32)
#define matmul_q4_1_repacked_q8_f32 CPU_QUANTS_RENAME(matmul_q4_1_repacked_q8_f32)
#define matmul_q4_1_repacked_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q4_1_repacked_q8_qonly_f32)
#define matmul_q4_k_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_q4_k_q8_k_qonly_f32)
#define matmul_q4_k_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_q4_k_repacked_q8_k_qonly_f32)
#define matmul_q4_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q4_q8_qonly_f32)
#define matmul_q5_0_q8_f32 CPU_QUANTS_RENAME(matmul_q5_0_q8_f32)
#define matmul_q5_0_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q5_0_q8_qonly_f32)
#define matmul_q5_0_repacked_q8_f32 CPU_QUANTS_RENAME(matmul_q5_0_repacked_q8_f32)
#define matmul_q5_0_repacked_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q5_0_repacked_q8_qonly_f32)
#define matmul_q5_1_q8_f32 CPU_QUANTS_RENAME(matmul_q5_1_q8_f32)
#define matmul_q5_1_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q5_1_q8_qonly_f32)
#define matmul_q5_1_repacked_q8_f32 CPU_QUANTS_RENAME(matmul_q5_1_repacked_q8_f32)
#define matmul_q5_1_repacked_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q5_1_repacked_q8_qonly_f32)
#define matmul_q5_k_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_q5_k_q8_k_qonly_f32)
#define matmul_q5_k_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_q5_k_repacked_q8_k_qonly_f32)
#define matmul_q6_k_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q6_k_q8_qonly_f32)
#define matmul_q6_k_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_q6_k_repacked_q8_k_qonly_f32)
#define matmul_q8_0_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q8_0_q8_qonly_f32)
#define matmul_q8_0_repacked_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q8_0_repacked_q8_qonly_f32)
#define moe_activate_gelu CPU_QUANTS_RENAME(moe_activate_gelu)
#define moe_activate_silu CPU_QUANTS_RENAME(moe_activate_silu)
#define quantize_q8_0 CPU_QUANTS_RENAME(quantize_q8_0)
#define quantize_q8_1 CPU_QUANTS_RENAME(quantize_q8_1)
#define quantize_q8_k CPU_QUANTS_RENAME(quantize_q8_k)
#define rmsnorm CPU_QUANTS_RENAME(rmsnorm)
#define rmsnorm_noweight CPU_QUANTS_RENAME(rmsnorm_noweight)
#define rmsnorm_per_head CPU_QUANTS_RENAME(rmsnorm_per_head)
#define scale_f32 CPU_QUANTS_RENAME(scale_f32)
#define softmax_masked CPU_QUANTS_RENAME(softmax_masked)

#define matmul_q2_k_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_q2_k_repacked_q8_k_qonly_f32)
#define matmul_iq2_xs_repacked_q8_k_qonly_f32                                                      \
	CPU_QUANTS_RENAME(matmul_iq2_xs_repacked_q8_k_qonly_f32)
#define matmul_iq1_s_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_iq1_s_repacked_q8_k_qonly_f32)
#define matmul_iq1_m_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_iq1_m_repacked_q8_k_qonly_f32)
#define matmul_tq1_0_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_tq1_0_repacked_q8_k_qonly_f32)
#define matmul_tq2_0_repacked_q8_k_qonly_f32 CPU_QUANTS_RENAME(matmul_tq2_0_repacked_q8_k_qonly_f32)
#define matmul_q1_0_repacked_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q1_0_repacked_q8_qonly_f32)
#define matmul_q2_0_repacked_q8_qonly_f32 CPU_QUANTS_RENAME(matmul_q2_0_repacked_q8_qonly_f32)

#include "backend/cpu/aarch64/quants.h"
#include "common.h"
#include "loader/gguf.h"
#include "threadpool.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif

static inline int32x4_t dotprod2_s8(int8x16_t a_lo, int8x16_t b_lo, int8x16_t a_hi,
									int8x16_t b_hi) {
#if defined(__ARM_FEATURE_DOTPROD)
	return vdotq_s32(vdotq_s32(vdupq_n_s32(0), a_lo, b_lo), a_hi, b_hi);
#else
	int16x8_t p0  = vmull_s8(vget_low_s8(a_lo), vget_low_s8(b_lo));
	int16x8_t p1  = vmull_s8(vget_high_s8(a_lo), vget_high_s8(b_lo));
	int16x8_t p2  = vmull_s8(vget_low_s8(a_hi), vget_low_s8(b_hi));
	int16x8_t p3  = vmull_s8(vget_high_s8(a_hi), vget_high_s8(b_hi));
	int32x4_t dot = vpaddlq_s16(p0);
	dot			  = vpadalq_s16(dot, p1);
	dot			  = vpadalq_s16(dot, p2);
	dot			  = vpadalq_s16(dot, p3);
	return dot;
#endif
}

static inline int32x4_t widening_dot32_s8(int8x16_t lo, int8x16_t hi, int8x16_t xlo,
										  int8x16_t xhi) {
	int16x8_t p0 = vmull_s8(vget_low_s8(lo), vget_low_s8(xlo));
	p0			 = vmlal_s8(p0, vget_high_s8(lo), vget_high_s8(xlo));
	int16x8_t p1 = vmull_s8(vget_low_s8(hi), vget_low_s8(xhi));
	p1			 = vmlal_s8(p1, vget_high_s8(hi), vget_high_s8(xhi));
	return vpadalq_s16(vpaddlq_s16(p0), p1);
}

static inline int32x4_t q5_dot(int8x16_t lo, int8x16_t hi, int8x16_t xlo, int8x16_t xhi) {
#if defined(__ARM_FEATURE_DOTPROD)
	return vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, xlo), hi, xhi);
#else
	return widening_dot32_s8(lo, hi, xlo, xhi);
#endif
}

static inline void q4_0_unpack(const q4_0_block *b, int8x16_t *lo, int8x16_t *hi) {
	const uint8x16_t q = vld1q_u8(b->qs);
	const int8x16_t	 lo8 =
		vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(0x0F))), vdupq_n_s8(8));
	const int8x16_t hi8 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), vdupq_n_s8(8));
	*lo					= lo8;
	*hi					= hi8;
}

static inline void q5_0_unpack(const q5_0_block *b, int8x16_t *lo, int8x16_t *hi) {
	uint32_t qh;
	memcpy(&qh, b->qh, 4);

	const uint8x16_t qs			 = vld1q_u8(b->qs);
	const uint8x16_t nib_lo		 = vandq_u8(qs, vdupq_n_u8(0x0F));
	const uint8x16_t nib_hi		 = vshrq_n_u8(qs, 4);
	const uint8x16_t qh_lo_bytes = vreinterpretq_u8_u32(vdupq_n_u32(qh));
	const uint8x16_t qh_hi_bytes = vreinterpretq_u8_u32(vdupq_n_u32(qh >> 16));
	const uint8x16_t byte_idx	 = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
	const uint8x16_t bit_in_byte = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
	const uint8x16_t qh_lo_sel	 = vqtbl1q_u8(qh_lo_bytes, byte_idx);
	const uint8x16_t qh_hi_sel	 = vqtbl1q_u8(qh_hi_bytes, byte_idx);
	const int8x16_t	 lshift4	 = vsubq_s8(vdupq_n_s8(4), vreinterpretq_s8_u8(bit_in_byte));
	const uint8x16_t hi_lo_v	 = vandq_u8(vshlq_u8(qh_lo_sel, lshift4), vdupq_n_u8(0x10));
	const uint8x16_t hi_hi_v	 = vandq_u8(vshlq_u8(qh_hi_sel, lshift4), vdupq_n_u8(0x10));
	const uint8x16_t v16		 = vdupq_n_u8(16);
	*lo							 = vreinterpretq_s8_u8(vsubq_u8(vorrq_u8(nib_lo, hi_lo_v), v16));
	*hi							 = vreinterpretq_s8_u8(vsubq_u8(vorrq_u8(nib_hi, hi_hi_v), v16));
}

static inline void q5_1_unpack(const q5_1_block *b, int8x16_t *lo, int8x16_t *hi) {
	uint32_t qh;
	memcpy(&qh, b->qh, 4);

	const uint8x16_t qs			 = vld1q_u8(b->qs);
	const uint8x16_t nib_lo		 = vandq_u8(qs, vdupq_n_u8(0x0F));
	const uint8x16_t nib_hi		 = vshrq_n_u8(qs, 4);
	const uint8x16_t qh_lo_bytes = vreinterpretq_u8_u32(vdupq_n_u32(qh));
	const uint8x16_t qh_hi_bytes = vreinterpretq_u8_u32(vdupq_n_u32(qh >> 16));
	const uint8x16_t byte_idx	 = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
	const uint8x16_t bit_in_byte = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
	const uint8x16_t qh_lo_sel	 = vqtbl1q_u8(qh_lo_bytes, byte_idx);
	const uint8x16_t qh_hi_sel	 = vqtbl1q_u8(qh_hi_bytes, byte_idx);
	const int8x16_t	 lshift4	 = vsubq_s8(vdupq_n_s8(4), vreinterpretq_s8_u8(bit_in_byte));
	const uint8x16_t hi_lo_v	 = vandq_u8(vshlq_u8(qh_lo_sel, lshift4), vdupq_n_u8(0x10));
	const uint8x16_t hi_hi_v	 = vandq_u8(vshlq_u8(qh_hi_sel, lshift4), vdupq_n_u8(0x10));
	*lo							 = vreinterpretq_s8_u8(vorrq_u8(nib_lo, hi_lo_v));
	*hi							 = vreinterpretq_s8_u8(vorrq_u8(nib_hi, hi_hi_v));
}

static inline float mk_a64_q4_0_acc(const void *wb, const void *xb, float acc) {
	const q4_0_block *b = wb;
	const q8_0_block *x = xb;
	int8x16_t		  lo, hi;
	q4_0_unpack(b, &lo, &hi);
	const int32x4_t dot = dotprod2_s8(lo, vld1q_s8(x->qs), hi, vld1q_s8(x->qs + 16));
	return fmaf(f16_to_f32_fast(b->d) * f16_to_f32_fast(x->d), (float)vaddvq_s32(dot), acc);
}

static inline float mk_a64_q4_1_acc(const void *wb, const void *xb, float acc) {
	const q4_1_block *b	  = wb;
	const q8_1_block *x	  = xb;
	const uint8x16_t  q	  = vld1q_u8(b->qs);
	const int8x16_t	  lo  = vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(0x0F)));
	const int8x16_t	  hi  = vreinterpretq_s8_u8(vshrq_n_u8(q, 4));
	const int32x4_t	  dot = q5_dot(lo, hi, vld1q_s8(x->qs), vld1q_s8(x->qs + 16));
	acc					  = fmaf(f16_to_f32_fast(b->m), f16_to_f32_fast(x->s), acc);
	return fmaf(f16_to_f32_fast(b->d) * f16_to_f32_fast(x->d), (float)vaddvq_s32(dot), acc);
}

static inline float mk_a64_q5_0_acc(const void *wb, const void *xb, float acc) {
	const q5_0_block *b = wb;
	const q8_0_block *x = xb;
	int8x16_t		  lo, hi;
	q5_0_unpack(b, &lo, &hi);
	const int32x4_t dot = q5_dot(lo, hi, vld1q_s8(x->qs), vld1q_s8(x->qs + 16));
	return fmaf(f16_to_f32_fast(b->d) * f16_to_f32_fast(x->d), (float)vaddvq_s32(dot), acc);
}

static inline float mk_a64_q5_1_acc(const void *wb, const void *xb, float acc) {
	const q5_1_block *b = wb;
	const q8_1_block *x = xb;
	int8x16_t		  lo, hi;
	q5_1_unpack(b, &lo, &hi);
	const int32x4_t dot = q5_dot(lo, hi, vld1q_s8(x->qs), vld1q_s8(x->qs + 16));
	acc					= fmaf(f16_to_f32_fast(b->m), f16_to_f32_fast(x->s), acc);
	return fmaf(f16_to_f32_fast(b->d) * f16_to_f32_fast(x->d), (float)vaddvq_s32(dot), acc);
}

static inline float mk_a64_q8_0_acc(const void *wb, const void *xb, float acc) {
	const q8_0_block *b = wb;
	const q8_0_block *x = xb;
	const int32x4_t	  dot =
		dotprod2_s8(vld1q_s8(b->qs), vld1q_s8(x->qs), vld1q_s8(b->qs + 16), vld1q_s8(x->qs + 16));
	return fmaf(f16_to_f32_fast(b->d) * f16_to_f32_fast(x->d), (float)vaddvq_s32(dot), acc);
}

static inline float mk_a64_iq4_nl_acc(const void *wb, const void *xb, float acc) {
	const iq4_nl_block *b		  = wb;
	const q8_0_block   *x		  = xb;
	const uint8x16_t	kvalues_u = vreinterpretq_u8_s8(vld1q_s8(kvalues_iq4nl));
	const uint8x16_t	q		  = vld1q_u8(b->qs);
	const int8x16_t lo	= vreinterpretq_s8_u8(vqtbl1q_u8(kvalues_u, vandq_u8(q, vdupq_n_u8(0x0F))));
	const int8x16_t hi	= vreinterpretq_s8_u8(vqtbl1q_u8(kvalues_u, vshrq_n_u8(q, 4)));
	const int32x4_t dot = q5_dot(lo, hi, vld1q_s8(x->qs), vld1q_s8(x->qs + 16));
	float			d	= f16_to_f32_fast(b->d) * f16_to_f32_fast(x->d);
	float			pr	= d * (float)vaddvq_s32(dot);
	__asm__ volatile("" : "+w"(pr));
	return acc + pr;
}

static inline int32x4_t q6_k_group_accum(int32x4_t sum, int8x16_t w, const int8_t *q8, int scale) {
	const int32x4_t dot = dotprod2_s8(w, vld1q_s8(q8), vdupq_n_s8(0), vdupq_n_s8(0));
	return vmlaq_n_s32(sum, dot, scale);
}

static inline float mk_a64_q6_k_acc(const void *wb, const void *xb, float acc) {
	const q6_k_block *b	  = wb;
	const q8_k_block *x	  = xb;
	const uint8_t	 *ql  = b->ql;
	const uint8_t	 *qh  = b->qh;
	const uint8x16_t  m0f = vdupq_n_u8(0x0F);
	const uint8x16_t  m03 = vdupq_n_u8(3);
	const int8x16_t	  off = vdupq_n_s8(32);
	int32x4_t		  sum = vdupq_n_s32(0);
	for (int n_iter = 0; n_iter < 2; n_iter++) {
		for (int h = 0; h < 2; h++) {
			const uint8x16_t ql_a = vld1q_u8(ql + (h * 16));
			const uint8x16_t ql_b = vld1q_u8(ql + 32 + (h * 16));
			const uint8x16_t qhv  = vld1q_u8(qh + (h * 16));
			const uint8x16_t u0 = vorrq_u8(vandq_u8(ql_a, m0f), vshlq_n_u8(vandq_u8(qhv, m03), 4));
			const uint8x16_t u1 =
				vorrq_u8(vandq_u8(ql_b, m0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m03), 4));
			const uint8x16_t u2 =
				vorrq_u8(vshrq_n_u8(ql_a, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m03), 4));
			const uint8x16_t u3 = vorrq_u8(vshrq_n_u8(ql_b, 4), vshlq_n_u8(vshrq_n_u8(qhv, 6), 4));
			const int		 j	= (n_iter * 8) + h;
			sum = q6_k_group_accum(sum, vsubq_s8(vreinterpretq_s8_u8(u0), off), x->qs + (j * 16),
								   b->scales[j]);
			sum = q6_k_group_accum(sum, vsubq_s8(vreinterpretq_s8_u8(u1), off),
								   x->qs + ((j + 2) * 16), b->scales[j + 2]);
			sum = q6_k_group_accum(sum, vsubq_s8(vreinterpretq_s8_u8(u2), off),
								   x->qs + ((j + 4) * 16), b->scales[j + 4]);
			sum = q6_k_group_accum(sum, vsubq_s8(vreinterpretq_s8_u8(u3), off),
								   x->qs + ((j + 6) * 16), b->scales[j + 6]);
		}
		ql += 64;
		qh += 32;
	}
	return fmaf(f16_to_f32_fast(b->d) * x->d, (float)vaddvq_s32(sum), acc);
}

static inline int8x16_t q5_k_with_high_bit(uint8x16_t nibbles, uint8x16_t qh, uint8_t bit) {
	const uint8x16_t high = vandq_u8(vtstq_u8(qh, vdupq_n_u8(bit)), vdupq_n_u8(16));
	return vreinterpretq_s8_u8(vaddq_u8(nibbles, high));
}

static inline float mk_a64_q4_k_acc(const void *wb, const void *xb, float acc) {
	const q4_k_block *b		 = wb;
	const q8_k_block *x		 = xb;
	const float		  d		 = x->d * f16_to_f32_fast(b->d);
	const float		  dmin	 = x->d * f16_to_f32_fast(b->dmin);
	const uint8_t	 *qbytes = b->qs;
	const uint8_t	 *sc	 = b->scales;
	const int8_t	 *xq8	 = x->qs;
	const int16_t	 *bs	 = x->bsums;
	const uint8x16_t  m0f	 = vdupq_n_u8(0x0F);
	int32_t			  summ	 = 0;
	int				  is	 = 0;
	int				  ib	 = 0;
	uint8_t			  scu8;
	uint8_t			  mu8;
	for (int g = 0; g < 4; g++) {
		get_scale_min_k4(is + 0, sc, &scu8, &mu8);
		const int s0 = scu8;
		const int m0 = mu8;
		get_scale_min_k4(is + 1, sc, &scu8, &mu8);
		const int		 s1	 = scu8;
		const int		 m1	 = mu8;
		const uint8_t	*qg	 = qbytes + (ptrdiff_t)(g * 32);
		const int8_t	*xq0 = xq8 + (ptrdiff_t)(g * 64);
		const int8_t	*xq1 = xq8 + (ptrdiff_t)(g * 64) + 32;
		const uint8x16_t q0	 = vld1q_u8(qg);
		const uint8x16_t q1	 = vld1q_u8(qg + 16);
		const int32_t	 dot0 =
			vaddvq_s32(dotprod2_s8(vreinterpretq_s8_u8(vandq_u8(q0, m0f)), vld1q_s8(xq0),
								   vreinterpretq_s8_u8(vandq_u8(q1, m0f)), vld1q_s8(xq0 + 16)));
		const int32_t dot1 =
			vaddvq_s32(dotprod2_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), vld1q_s8(xq1),
								   vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), vld1q_s8(xq1 + 16)));
		acc = fmaf(d, (float)((s0 * dot0) + (s1 * dot1)), acc);
		summ += m0 * (int)(bs[ib] + bs[ib + 1]);
		ib += 2;
		summ += m1 * (int)(bs[ib] + bs[ib + 1]);
		ib += 2;
		is += 2;
	}
	float prod = (float)summ * dmin;
	__asm__ volatile("" : "+w"(prod));
	return acc - prod;
}

static inline float mk_a64_q5_k_acc(const void *wb, const void *xb, float acc) {
	const q5_k_block *b		 = wb;
	const q8_k_block *x		 = xb;
	const float		  d		 = x->d * f16_to_f32_fast(b->d);
	const float		  dmin	 = x->d * f16_to_f32_fast(b->dmin);
	const uint8_t	 *qbytes = b->qs;
	const uint8_t	 *qh	 = b->qh;
	const uint8_t	 *sc	 = b->scales;
	const int8_t	 *xq8	 = x->qs;
	const int16_t	 *bs	 = x->bsums;
	const uint8x16_t  m0f	 = vdupq_n_u8(0x0F);
	const uint8x16_t  qh0	 = vld1q_u8(qh);
	const uint8x16_t  qh1	 = vld1q_u8(qh + 16);
	int32_t			  summ	 = 0;
	int				  is	 = 0;
	int				  ib	 = 0;
	uint8_t			  scu8;
	uint8_t			  mu8;
	uint8_t			  u1 = 1;
	uint8_t			  u2 = 2;
	for (int g = 0; g < 4; g++) {
		get_scale_min_k4(is + 0, sc, &scu8, &mu8);
		const int s0 = scu8;
		const int m0 = mu8;
		get_scale_min_k4(is + 1, sc, &scu8, &mu8);
		const int		 s1	  = scu8;
		const int		 m1	  = mu8;
		const uint8_t	*qsg  = qbytes + (ptrdiff_t)(g * 32);
		const int8_t	*xq0  = xq8 + (ptrdiff_t)(g * 64);
		const int8_t	*xq1  = xq8 + (ptrdiff_t)(g * 64) + 32;
		const uint8x16_t q0	  = vld1q_u8(qsg);
		const uint8x16_t q1	  = vld1q_u8(qsg + 16);
		const int32_t	 dot0 = vaddvq_s32(
			dotprod2_s8(q5_k_with_high_bit(vandq_u8(q0, m0f), qh0, u1), vld1q_s8(xq0),
						q5_k_with_high_bit(vandq_u8(q1, m0f), qh1, u1), vld1q_s8(xq0 + 16)));
		const int32_t dot1 = vaddvq_s32(
			dotprod2_s8(q5_k_with_high_bit(vshrq_n_u8(q0, 4), qh0, u2), vld1q_s8(xq1),
						q5_k_with_high_bit(vshrq_n_u8(q1, 4), qh1, u2), vld1q_s8(xq1 + 16)));
		acc = fmaf(d, (float)((s0 * dot0) + (s1 * dot1)), acc);
		summ += m0 * (int)(bs[ib] + bs[ib + 1]);
		ib += 2;
		summ += m1 * (int)(bs[ib] + bs[ib + 1]);
		ib += 2;
		is += 2;
		u1 <<= 2;
		u2 <<= 2;
	}
	float prod = (float)summ * dmin;
	__asm__ volatile("" : "+w"(prod));
	return acc - prod;
}

static inline int32_t iq3s_block_dot(const iq3s_block *b, const int8_t *restrict q8);

static inline float mk_a64_iq3_s_acc(const void *wb, const void *xb, float acc) {
	const iq3s_block *b = wb;
	const q8_k_block *x = xb;
	return fmaf(f16_to_f32_fast(b->d) * x->d, (float)iq3s_block_dot(b, x->qs), acc);
}

extern uint8_t iq3s_sign_pattern[256][8];

static inline int8x8_t iq_apply_signs8_mask(uint8x8_t grid, uint8_t signs, uint8x8_t km) {
	uint8x8_t m	  = vdup_n_u8(signs);
	uint8x8_t hit = vtst_u8(m, km);
	int8x8_t  g	  = vreinterpret_s8_u8(grid);
	return vbsl_s8(hit, vneg_s8(g), g);
}

static inline int8x8_t iq_apply_signs8(uint8x8_t grid, uint8_t signs) {
	return iq_apply_signs8_mask(grid, signs, vld1_u8(kmask_iq2xs));
}
static inline int32_t neon_dot16(const int8_t *a, const int8_t *b) {
	int8x16_t av = vld1q_s8(a);
	int8x16_t bv = vld1q_s8(b);
	return vaddvq_s32(dotprod2_s8(av, bv, vdupq_n_s8(0), vdupq_n_s8(0)));
}
static inline int32_t neon_dot32(const int8_t *a, const int8_t *b) {
	int8x16_t a0 = vld1q_s8(a);
	int8x16_t a1 = vld1q_s8(a + 16);
	int8x16_t b0 = vld1q_s8(b);
	int8x16_t b1 = vld1q_s8(b + 16);
	return vaddvq_s32(dotprod2_s8(a0, b0, a1, b1));
}
static inline int32_t neon_dot8v(int8x8_t a, int8x8_t b) {
	return vaddvq_s32(vpaddlq_s16(vmull_s8(a, b)));
}
static inline void neon_store_scaled8_s8(int8x8_t s, float *dst, float scale) {
	int16x8_t	e  = vmovl_s8(s);
	float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(e)));
	float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(e)));
	float32x4_t sc = vdupq_n_f32(scale);
	vst1q_f32(dst, vmulq_f32(f0, sc));
	vst1q_f32(dst + 4, vmulq_f32(f1, sc));
}

static inline void neon_store_scaled8(const int8_t *v, float *dst, float scale) {
	neon_store_scaled8_s8(vld1_s8(v), dst, scale);
}
static inline void iq2_s_unpack(const iq2_s_block *b, int8_t *vals, float *scales) {
	const uint8_t *qs	 = b->qs;
	const uint8_t *qh	 = b->qh;
	const uint8_t *signs = qs + 32;
	for (int ib = 0; ib < 8; ib++) {
		scales[2 * ib + 0] = (float)(1 + 2 * (b->scales[ib] & 0xf));
		scales[2 * ib + 1] = (float)(1 + 2 * (b->scales[ib] >> 4));
		for (int l = 0; l < 4; l++) {
			uint8x8_t grid = vld1_u8(
				(const uint8_t *)&ggml_iq2s_grid[qs[l] | ((qh[ib] << (8 - 2 * l)) & 0x300)]);
			vst1_s8(vals + ib * 32 + l * 8, iq_apply_signs8(grid, signs[l]));
		}
		qs += 4;
		signs += 4;
	}
}
static inline void iq2_xxs_unpack(const iq2_xxs_block *b, int8_t *vals, float *scales) {
	uint32_t	   aux[2];
	const uint8_t *a8 = (const uint8_t *)aux;
	for (int ib = 0; ib < 8; ib++) {
		memcpy(aux, b->qs + 4 * ib, 8);
		scales[ib] = (float)(1 + 2 * (aux[1] >> 28));
		for (int l = 0; l < 4; l++) {
			uint8x8_t grid	= vld1_u8((const uint8_t *)&ggml_iq2xxs_grid[a8[l]]);
			uint8_t	  signs = ggml_ksigns_iq2xs[(aux[1] >> (7 * l)) & 127];
			vst1_s8(vals + ib * 32 + l * 8, iq_apply_signs8(grid, signs));
		}
	}
}
static inline void iq3_xxs_unpack(const iq3_xxs_block *b, int8_t *vals, float *scales) {
	uint32_t	   aux;
	const uint8_t *qs = b->qs;
	const uint8_t *ss = qs + 64;
	for (int ib = 0; ib < 8; ib++) {
		memcpy(&aux, ss + 4 * ib, 4);
		scales[ib] = (float)(1 + 2 * (aux >> 28));
		for (int l = 0; l < 4; l++) {
			uint8_t signs = ggml_ksigns_iq2xs[(aux >> (7 * l)) & 127];
			uint8_t tmp[8];
			memcpy(tmp, &ggml_iq3xxs_grid[qs[2 * l + 0]], 4);
			memcpy(tmp + 4, &ggml_iq3xxs_grid[qs[2 * l + 1]], 4);
			int8x8_t w = iq_apply_signs8(vld1_u8(tmp), signs);
			vst1_s8(vals + ib * 32 + l * 8, w);
		}
		qs += 8;
	}
}
static inline void iq4_xs_unpack(const iq4_xs_block *b, int8_t *vals, float *scales) {
	const uint8_t *qs = b->qs;
	for (int ib = 0; ib < 8; ib++) {
		int sl	   = (b->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf;
		int sh	   = (b->scales_h >> (2 * ib)) & 3;
		scales[ib] = (float)((sl | (sh << 4)) - 32);
		for (int j = 0; j < 16; j++) {
			vals[ib * 32 + j]	   = kvalues_iq4nl[qs[j] & 0xf];
			vals[ib * 32 + j + 16] = kvalues_iq4nl[qs[j] >> 4];
		}
		qs += 16;
	}
}
static inline int8x8_t iq3s_flip8(uint8_t q0, uint8_t q1, uint8_t qh, uint8_t sign_byte, int sh0,
								  int sh1) {
	uint32_t   idx0 = q0 | ((qh << sh0) & 256);
	uint32_t   idx1 = q1 | ((qh << sh1) & 256);
	uint32x2_t pk	= {ggml_iq3s_grid[idx0], ggml_iq3s_grid[idx1]};
	uint8x8_t  gr	= vreinterpret_u8_u32(pk);
	uint8x8_t  nm	= vld1_u8(iq3s_sign_pattern[sign_byte]);
	return vreinterpret_s8_u8(vsub_u8(veor_u8(gr, nm), nm));
}
static inline void iq3s_block_decode(const iq3s_block *restrict b, int8x16_t decoded[16]) {
	const uint8_t *restrict qs_p	= b->qs;
	const uint8_t *restrict qh_p	= b->qh;
	const uint8_t *restrict signs_p = b->signs;

	for (int ib32 = 0; ib32 < 8; ib32 += 2) {
		const uint8_t qh0 = qh_p[0];
		const uint8_t qh1 = qh_p[1];
		const int	  vi  = ib32 * 2;

		const int8x8_t f00 = iq3s_flip8(qs_p[0], qs_p[1], qh0, signs_p[0], 8, 7);
		const int8x8_t f01 = iq3s_flip8(qs_p[2], qs_p[3], qh0, signs_p[1], 6, 5);
		const int8x8_t f02 = iq3s_flip8(qs_p[4], qs_p[5], qh0, signs_p[2], 4, 3);
		const int8x8_t f03 = iq3s_flip8(qs_p[6], qs_p[7], qh0, signs_p[3], 2, 1);
		const int8x8_t f10 = iq3s_flip8(qs_p[8], qs_p[9], qh1, signs_p[4], 8, 7);
		const int8x8_t f11 = iq3s_flip8(qs_p[10], qs_p[11], qh1, signs_p[5], 6, 5);
		const int8x8_t f12 = iq3s_flip8(qs_p[12], qs_p[13], qh1, signs_p[6], 4, 3);
		const int8x8_t f13 = iq3s_flip8(qs_p[14], qs_p[15], qh1, signs_p[7], 2, 1);

		decoded[vi + 0] = vcombine_s8(f00, f01);
		decoded[vi + 1] = vcombine_s8(f02, f03);
		decoded[vi + 2] = vcombine_s8(f10, f11);
		decoded[vi + 3] = vcombine_s8(f12, f13);

		qh_p += 2;
		qs_p += 16;
		signs_p += 8;
	}
}
static inline int32_t iq3s_block_dot_decoded(const iq3s_block *restrict b,
											 const int8x16_t decoded[16],
											 const int8_t *restrict q8) {
	int32x4_t acc = vdupq_n_s32(0);
	for (int ib32 = 0; ib32 < 8; ib32 += 2) {
		const int	  g0  = ib32;
		const uint8_t sb  = b->scales[ib32 / 2];
		const int	  sc0 = 1 + (2 * (sb & 0xf));
		const int	  sc1 = 1 + (2 * (sb >> 4));
		const int	  vi  = ib32 * 2;

		const int8x16_t c00 = decoded[vi + 0];
		const int8x16_t c01 = decoded[vi + 1];
		const int8x16_t c10 = decoded[vi + 2];
		const int8x16_t c11 = decoded[vi + 3];

		const int8_t *restrict qg0 = q8 + (g0 * 32);
		const int8_t *restrict qg1 = q8 + ((g0 + 1) * 32);

#if defined(__ARM_FEATURE_DOTPROD)
		int32x4_t a0 =
			vdotq_s32(vdotq_s32(vdupq_n_s32(0), c00, vld1q_s8(qg0)), c01, vld1q_s8(qg0 + 16));
		int32x4_t a1 =
			vdotq_s32(vdotq_s32(vdupq_n_s32(0), c10, vld1q_s8(qg1)), c11, vld1q_s8(qg1 + 16));
#else
		int16x8_t p00 = vmull_s8(vget_low_s8(c00), vget_low_s8(vld1q_s8(qg0)));
		int16x8_t p01 = vmull_s8(vget_high_s8(c00), vget_high_s8(vld1q_s8(qg0)));
		int16x8_t p02 = vmull_s8(vget_low_s8(c01), vget_low_s8(vld1q_s8(qg0 + 16)));
		int16x8_t p03 = vmull_s8(vget_high_s8(c01), vget_high_s8(vld1q_s8(qg0 + 16)));
		int32x4_t a0  = vpaddlq_s16(p00);
		a0			  = vpadalq_s16(a0, p01);
		a0			  = vpadalq_s16(a0, p02);
		a0			  = vpadalq_s16(a0, p03);
		int16x8_t p10 = vmull_s8(vget_low_s8(c10), vget_low_s8(vld1q_s8(qg1)));
		int16x8_t p11 = vmull_s8(vget_high_s8(c10), vget_high_s8(vld1q_s8(qg1)));
		int16x8_t p12 = vmull_s8(vget_low_s8(c11), vget_low_s8(vld1q_s8(qg1 + 16)));
		int16x8_t p13 = vmull_s8(vget_high_s8(c11), vget_high_s8(vld1q_s8(qg1 + 16)));
		int32x4_t a1  = vpaddlq_s16(p10);
		a1			  = vpadalq_s16(a1, p11);
		a1			  = vpadalq_s16(a1, p12);
		a1			  = vpadalq_s16(a1, p13);
#endif
		acc = vmlaq_s32(acc, a0, vdupq_n_s32(sc0));
		acc = vmlaq_s32(acc, a1, vdupq_n_s32(sc1));
	}
	return vaddvq_s32(acc);
}
static inline int32_t iq3s_block_dot(const iq3s_block *restrict b, const int8_t *restrict q8) {
	int8x16_t decoded[16];
	iq3s_block_decode(b, decoded);
	return iq3s_block_dot_decoded(b, decoded, q8);
}
static inline void mk_a64_repacked_sumi(const int8x16_t lo[8], const int8x16_t hi[8], int8x16_t xl,
										int8x16_t xh, int32x4_t corr, int32x4_t *sumi_lo,
										int32x4_t *sumi_hi) {
	int32x4_t acc[8];
	for (int r = 0; r < 8; r++) {
#if defined(__ARM_FEATURE_DOTPROD)
		int32x4_t a = vdotq_s32(vdupq_n_s32(0), lo[r], xl);
		a			= vdotq_s32(a, hi[r], xh);
#else
		int32x4_t a = widening_dot32_s8(lo[r], hi[r], xl, xh);
#endif
		acc[r] = a;
	}
	const int32x4_t sum01 = vpaddq_s32(acc[0], acc[1]);
	const int32x4_t sum23 = vpaddq_s32(acc[2], acc[3]);
	const int32x4_t sum45 = vpaddq_s32(acc[4], acc[5]);
	const int32x4_t sum67 = vpaddq_s32(acc[6], acc[7]);
	*sumi_lo			  = vsubq_s32(vpaddq_s32(sum01, sum23), corr);
	*sumi_hi			  = vsubq_s32(vpaddq_s32(sum45, sum67), corr);
}

static inline void mk_a64_repacked_fma(int32x4_t sumi_lo, int32x4_t sumi_hi, const uint16_t *d_ptr,
									   float d_xq, float32x4_t *acc_lo, float32x4_t *acc_hi) {
	const uint16x8_t d_w_u16 = vld1q_u16(d_ptr);
	float32x4_t		 d_w0	 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(d_w_u16)));
	float32x4_t		 d_w1	 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(d_w_u16)));
	float32x4_t		 d_xq_v	 = vdupq_n_f32(d_xq);

	*acc_lo = vfmaq_f32(*acc_lo, vmulq_f32(d_w0, d_xq_v), vcvtq_f32_s32(sumi_lo));
	*acc_hi = vfmaq_f32(*acc_hi, vmulq_f32(d_w1, d_xq_v), vcvtq_f32_s32(sumi_hi));
}

static inline void mk_a64_repacked_compute(const int8x16_t lo[8], const int8x16_t hi[8],
										   int8x16_t xl, int8x16_t xh, int32x4_t corr,
										   const uint16_t *d_ptr, float d_xq, float32x4_t *acc_lo,
										   float32x4_t *acc_hi) {
	int32x4_t sumi_lo, sumi_hi;
	mk_a64_repacked_sumi(lo, hi, xl, xh, corr, &sumi_lo, &sumi_hi);
	mk_a64_repacked_fma(sumi_lo, sumi_hi, d_ptr, d_xq, acc_lo, acc_hi);
}

static inline void mk_a64_repacked_compute_unfused(const int8x16_t lo[8], const int8x16_t hi[8],
												   int8x16_t xl, int8x16_t xh, int32x4_t corr,
												   const uint16_t *d_ptr, float d_xq,
												   float32x4_t *acc_lo, float32x4_t *acc_hi) {
	int32x4_t sumi_lo, sumi_hi;
	mk_a64_repacked_sumi(lo, hi, xl, xh, corr, &sumi_lo, &sumi_hi);
	const uint16x8_t d_w_u16 = vld1q_u16(d_ptr);
	float32x4_t		 d_w0	 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(d_w_u16)));
	float32x4_t		 d_w1	 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(d_w_u16)));
	float32x4_t		 d_xq_v	 = vdupq_n_f32(d_xq);
	*acc_lo					 = vmlaq_f32(*acc_lo, vmulq_f32(d_w0, d_xq_v), vcvtq_f32_s32(sumi_lo));
	*acc_hi					 = vmlaq_f32(*acc_hi, vmulq_f32(d_w1, d_xq_v), vcvtq_f32_s32(sumi_hi));
}

#if !defined(__ARM_FEATURE_DOTPROD)
static inline int16x8_t q4_0_row_products(const uint8_t *qs, int8x16_t xl, int8x16_t xh) {
	const uint8x16_t q	= vld1q_u8(qs);
	const int8x16_t	 lo = vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(0x0F)));
	const int8x16_t	 hi = vreinterpretq_s8_u8(vshrq_n_u8(q, 4));
	int16x8_t		 p	= vmull_s8(vget_low_s8(lo), vget_low_s8(xl));
	p					= vmlal_s8(p, vget_high_s8(lo), vget_high_s8(xl));
	p					= vmlal_s8(p, vget_low_s8(hi), vget_low_s8(xh));
	return vmlal_s8(p, vget_high_s8(hi), vget_high_s8(xh));
}

static inline int32x4_t q4_0_four_row_sums(const uint8_t *qs, int8x16_t xl, int8x16_t xh) {
	const int16x8_t rows01 =
		vpaddq_s16(q4_0_row_products(qs, xl, xh), q4_0_row_products(qs + 16, xl, xh));
	const int16x8_t rows23 =
		vpaddq_s16(q4_0_row_products(qs + 32, xl, xh), q4_0_row_products(qs + 48, xl, xh));
	return vpaddlq_s16(vpaddq_s16(rows01, rows23));
}
#endif

static inline void q4_0_repacked_block_accum(const uint8_t *blk, float d_xq, const int8_t *xq_qs,
											 float32x4_t *acc_lo, float32x4_t *acc_hi) {
	const int8x16_t xl	   = vld1q_s8(xq_qs);
	const int8x16_t xh	   = vld1q_s8(xq_qs + 16);
	const uint8_t  *qs_ptr = blk + Q4_0_REPACKED_ROWS * sizeof(uint16_t);
	const int32_t	corr   = 8 * ((int32_t)vaddlvq_s8(xl) + (int32_t)vaddlvq_s8(xh));
#if defined(__ARM_FEATURE_DOTPROD)
	int8x16_t lo[8], hi[8];
	for (int r = 0; r < 8; r++) {
		const uint8x16_t q = vld1q_u8(qs_ptr + (size_t)r * 16);
		lo[r]			   = vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(0x0F)));
		hi[r]			   = vreinterpretq_s8_u8(vshrq_n_u8(q, 4));
	}
	mk_a64_repacked_compute(lo, hi, xl, xh, vdupq_n_s32(corr), (const uint16_t *)blk, d_xq, acc_lo,
							acc_hi);
#else
	const int32x4_t corr_v = vdupq_n_s32(corr);
	mk_a64_repacked_fma(vsubq_s32(q4_0_four_row_sums(qs_ptr, xl, xh), corr_v),
						vsubq_s32(q4_0_four_row_sums(qs_ptr + 64, xl, xh), corr_v),
						(const uint16_t *)blk, d_xq, acc_lo, acc_hi);
#endif
}

static inline void iq4_nl_repacked_block_accum(const uint8_t *blk, const uint8x16_t kvalues_u,
											   const uint8x16_t lo_mask, float d_xq,
											   const int8_t *xq_qs, float32x4_t *acc_lo,
											   float32x4_t *acc_hi) {
	const int8x16_t xl	   = vld1q_s8(xq_qs);
	const int8x16_t xh	   = vld1q_s8(xq_qs + 16);
	const uint8_t  *qs_ptr = blk + IQ4_NL_REPACKED_ROWS * sizeof(uint16_t);
	int8x16_t		lo[8], hi[8];
	for (int r = 0; r < 8; r++) {
		const uint8x16_t q = vld1q_u8(qs_ptr + (size_t)r * 16);
		lo[r]			   = vreinterpretq_s8_u8(vqtbl1q_u8(kvalues_u, vandq_u8(q, lo_mask)));
		hi[r]			   = vreinterpretq_s8_u8(vqtbl1q_u8(kvalues_u, vshrq_n_u8(q, 4)));
	}
	mk_a64_repacked_compute_unfused(lo, hi, xl, xh, vdupq_n_s32(0), (const uint16_t *)blk, d_xq,
									acc_lo, acc_hi);
}
static inline void iq3_s_repacked_unpack_group(const uint8_t *idx_ptr, uint8x16_t tbl,
											   int8x16_t *out0, int8x16_t *out1) {
	uint8x16_t packed = vld1q_u8(idx_ptr);
	uint8x16_t lo	  = vandq_u8(packed, vdupq_n_u8(0x0F));
	uint8x16_t hi	  = vshrq_n_u8(packed, 4);

	*out0 = vreinterpretq_s8_u8(vqtbl1q_u8(tbl, lo));
	*out1 = vreinterpretq_s8_u8(vqtbl1q_u8(tbl, hi));
}

static inline void mk_a64_q4_0_rp_decode(const uint8_t *blk, int p, int8x16_t avec[4], float *dwa,
										 float *dwb) {
	const uint16_t *d_ptr  = (const uint16_t *)blk;
	const uint8_t  *qs_ptr = blk + Q4_0_REPACKED_ROWS * sizeof(uint16_t);
	*dwa				   = f16_to_f32_fast(d_ptr[2 * p]);
	*dwb				   = f16_to_f32_fast(d_ptr[(2 * p) + 1]);
	const uint8x16_t q0	   = vld1q_u8(qs_ptr + (size_t)(2 * p) * 16);
	const uint8x16_t q1	   = vld1q_u8(qs_ptr + (size_t)((2 * p) + 1) * 16);
	const uint8x16_t l0	   = vandq_u8(q0, vdupq_n_u8(0x0F));
	const uint8x16_t h0	   = vshrq_n_u8(q0, 4);
	const uint8x16_t l1	   = vandq_u8(q1, vdupq_n_u8(0x0F));
	const uint8x16_t h1	   = vshrq_n_u8(q1, 4);
	avec[0] =
		vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vget_low_u8(l0), vget_low_u8(l1))), vdupq_n_s8(8));
	avec[1] = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vget_high_u8(l0), vget_high_u8(l1))),
					   vdupq_n_s8(8));
	avec[2] =
		vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vget_low_u8(h0), vget_low_u8(h1))), vdupq_n_s8(8));
	avec[3] = vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vget_high_u8(h0), vget_high_u8(h1))),
					   vdupq_n_s8(8));
}

static inline void mk_a64_iq4_nl_rp_decode(const uint8_t *blk, int p, int8x16_t avec[4], float *dwa,
										   float *dwb) {
	const uint16_t	*d_ptr	   = (const uint16_t *)blk;
	const uint8_t	*qs_ptr	   = blk + IQ4_NL_REPACKED_ROWS * sizeof(uint16_t);
	const uint8x16_t kvalues_u = vreinterpretq_u8_s8(vld1q_s8(kvalues_iq4nl));
	const uint8x16_t lo_mask   = vdupq_n_u8(0x0F);
	*dwa					   = f16_to_f32_fast(d_ptr[2 * p]);
	*dwb					   = f16_to_f32_fast(d_ptr[(2 * p) + 1]);
	const uint8x16_t q0		   = vld1q_u8(qs_ptr + (size_t)(2 * p) * 16);
	const uint8x16_t q1		   = vld1q_u8(qs_ptr + (size_t)((2 * p) + 1) * 16);
	const uint8x16_t l0		   = vandq_u8(q0, lo_mask);
	const uint8x16_t h0		   = vshrq_n_u8(q0, 4);
	const uint8x16_t l1		   = vandq_u8(q1, lo_mask);
	const uint8x16_t h1		   = vshrq_n_u8(q1, 4);
	avec[0] =
		vreinterpretq_s8_u8(vqtbl1q_u8(kvalues_u, vcombine_u8(vget_low_u8(l0), vget_low_u8(l1))));
	avec[1] =
		vreinterpretq_s8_u8(vqtbl1q_u8(kvalues_u, vcombine_u8(vget_high_u8(l0), vget_high_u8(l1))));
	avec[2] =
		vreinterpretq_s8_u8(vqtbl1q_u8(kvalues_u, vcombine_u8(vget_low_u8(h0), vget_low_u8(h1))));
	avec[3] =
		vreinterpretq_s8_u8(vqtbl1q_u8(kvalues_u, vcombine_u8(vget_high_u8(h0), vget_high_u8(h1))));
}

static inline float mk_a64_quantize_q8_32(const float *x, int8_t *qs, int32_t *sum_out,
										  uint16_t *d16_out) {
	float32x4_t v0	 = vld1q_f32(x);
	float32x4_t v1	 = vld1q_f32(x + 4);
	float32x4_t v2	 = vld1q_f32(x + 8);
	float32x4_t v3	 = vld1q_f32(x + 12);
	float32x4_t v4	 = vld1q_f32(x + 16);
	float32x4_t v5	 = vld1q_f32(x + 20);
	float32x4_t v6	 = vld1q_f32(x + 24);
	float32x4_t v7	 = vld1q_f32(x + 28);
	float32x4_t a0	 = vabsq_f32(v0);
	float32x4_t a1	 = vabsq_f32(v1);
	float32x4_t a2	 = vabsq_f32(v2);
	float32x4_t a3	 = vabsq_f32(v3);
	float32x4_t a4	 = vabsq_f32(v4);
	float32x4_t a5	 = vabsq_f32(v5);
	float32x4_t a6	 = vabsq_f32(v6);
	float32x4_t a7	 = vabsq_f32(v7);
	float32x4_t m0	 = vmaxq_f32(a0, a1);
	float32x4_t m1	 = vmaxq_f32(a2, a3);
	float32x4_t m2	 = vmaxq_f32(a4, a5);
	float32x4_t m3	 = vmaxq_f32(a6, a7);
	m0				 = vmaxq_f32(m0, m1);
	m2				 = vmaxq_f32(m2, m3);
	m0				 = vmaxq_f32(m0, m2);
	const float amax = vmaxvq_f32(m0);

	const float d  = amax / 127.0f;
	const float id = d > 0 ? 1.0f / d : 0.0f;
	*d16_out	   = f32_to_f16(d);

	const float32x4_t id_v = vdupq_n_f32(id);
	int32x4_t		  q0   = vcvtnq_s32_f32(vmulq_f32(v0, id_v));
	int32x4_t		  q1   = vcvtnq_s32_f32(vmulq_f32(v1, id_v));
	int32x4_t		  q2   = vcvtnq_s32_f32(vmulq_f32(v2, id_v));
	int32x4_t		  q3   = vcvtnq_s32_f32(vmulq_f32(v3, id_v));
	int32x4_t		  q4   = vcvtnq_s32_f32(vmulq_f32(v4, id_v));
	int32x4_t		  q5   = vcvtnq_s32_f32(vmulq_f32(v5, id_v));
	int32x4_t		  q6   = vcvtnq_s32_f32(vmulq_f32(v6, id_v));
	int32x4_t		  q7   = vcvtnq_s32_f32(vmulq_f32(v7, id_v));
	int32x4_t		  s0   = vaddq_s32(q0, q1);
	int32x4_t		  s1   = vaddq_s32(q2, q3);
	int32x4_t		  s2   = vaddq_s32(q4, q5);
	int32x4_t		  s3   = vaddq_s32(q6, q7);
	s0					   = vaddq_s32(s0, s1);
	s2					   = vaddq_s32(s2, s3);
	s0					   = vaddq_s32(s0, s2);
	*sum_out			   = vaddvq_s32(s0);

	int16x4_t n0 = vqmovn_s32(q0);
	int16x4_t n1 = vqmovn_s32(q1);
	int16x4_t n2 = vqmovn_s32(q2);
	int16x4_t n3 = vqmovn_s32(q3);
	int16x4_t n4 = vqmovn_s32(q4);
	int16x4_t n5 = vqmovn_s32(q5);
	int16x4_t n6 = vqmovn_s32(q6);
	int16x4_t n7 = vqmovn_s32(q7);
	int16x8_t h0 = vcombine_s16(n0, n1);
	int16x8_t h1 = vcombine_s16(n2, n3);
	int16x8_t h2 = vcombine_s16(n4, n5);
	int16x8_t h3 = vcombine_s16(n6, n7);
	int8x8_t  b0 = vqmovn_s16(h0);
	int8x8_t  b1 = vqmovn_s16(h1);
	int8x8_t  b2 = vqmovn_s16(h2);
	int8x8_t  b3 = vqmovn_s16(h3);
	vst1_s8(qs, b0);
	vst1_s8(qs + 8, b1);
	vst1_s8(qs + 16, b2);
	vst1_s8(qs + 24, b3);
	return d;
}

static inline int cpu_has_llc(void) {
	return g_cpu_cache.l3_bytes >= ((size_t)1 << 20) || g_cpu_cache.l2_bytes >= ((size_t)1 << 20);
}

#define MK_A64_MATMUL_F16(fn, finish_fn, dot_fn)                                                   \
	void fn(const void *restrict w, const float *restrict x, float *restrict y, int n, int k) {    \
		const uint16_t *Wb = w;                                                                    \
		if (!cpu_has_llc()) {                                                                      \
			for (int i = 0; i < n; i++) {                                                          \
				const uint16_t *row = Wb + ((size_t)i * k);                                        \
				float32x4_t		a0	= vdupq_n_f32(0.0f);                                           \
				float32x4_t		a1	= a0;                                                          \
				float32x4_t		a2	= a0;                                                          \
				float32x4_t		a3	= a0;                                                          \
				int				j	= 0;                                                           \
				for (; j + 32 <= k; j += 32) {                                                     \
					PREFETCH(row + j + 256);                                                       \
					const float16x8_t b0 = vld1q_f16((const float16_t *)(row + j));                \
					const float16x8_t b1 = vld1q_f16((const float16_t *)(row + j + 8));            \
					const float16x8_t b2 = vld1q_f16((const float16_t *)(row + j + 16));           \
					const float16x8_t b3 = vld1q_f16((const float16_t *)(row + j + 24));           \
					a0 = vfmaq_f32(a0, vld1q_f32(x + j), vcvt_f32_f16(vget_low_f16(b0)));          \
					a1 = vfmaq_f32(a1, vld1q_f32(x + j + 4), vcvt_high_f32_f16(b0));               \
					a2 = vfmaq_f32(a2, vld1q_f32(x + j + 8), vcvt_f32_f16(vget_low_f16(b1)));      \
					a3 = vfmaq_f32(a3, vld1q_f32(x + j + 12), vcvt_high_f32_f16(b1));              \
					a0 = vfmaq_f32(a0, vld1q_f32(x + j + 16), vcvt_f32_f16(vget_low_f16(b2)));     \
					a1 = vfmaq_f32(a1, vld1q_f32(x + j + 20), vcvt_high_f32_f16(b2));              \
					a2 = vfmaq_f32(a2, vld1q_f32(x + j + 24), vcvt_f32_f16(vget_low_f16(b3)));     \
					a3 = vfmaq_f32(a3, vld1q_f32(x + j + 28), vcvt_high_f32_f16(b3));              \
				}                                                                                  \
				for (; j + 16 <= k; j += 16) {                                                     \
					PREFETCH(row + j + 256);                                                       \
					const float16x8_t b0 = vld1q_f16((const float16_t *)(row + j));                \
					const float16x8_t b1 = vld1q_f16((const float16_t *)(row + j + 8));            \
					a0 = vfmaq_f32(a0, vld1q_f32(x + j), vcvt_f32_f16(vget_low_f16(b0)));          \
					a1 = vfmaq_f32(a1, vld1q_f32(x + j + 4), vcvt_high_f32_f16(b0));               \
					a2 = vfmaq_f32(a2, vld1q_f32(x + j + 8), vcvt_f32_f16(vget_low_f16(b1)));      \
					a3 = vfmaq_f32(a3, vld1q_f32(x + j + 12), vcvt_high_f32_f16(b1));              \
				}                                                                                  \
				y[i] = finish_fn(a0, a1, a2, a3, x, row, j, k);                                    \
			}                                                                                      \
			return;                                                                                \
		}                                                                                          \
		const int mr = 4;                                                                          \
		int		  i	 = 0;                                                                          \
		for (; i + mr <= n; i += mr) {                                                             \
			const uint16_t *rows[4];                                                               \
			float32x4_t		acc[4][4];                                                             \
			for (int r = 0; r < mr; r++) {                                                         \
				rows[r] = Wb + ((size_t)(i + r) * k);                                              \
				for (int q = 0; q < 4; q++)                                                        \
					acc[r][q] = vdupq_n_f32(0.0f);                                                 \
			}                                                                                      \
			int j = 0;                                                                             \
			for (; j + 16 <= k; j += 16) {                                                         \
				PREFETCH(x + j + PF_ELEMS(128));                                                   \
				float32x4_t xv[4];                                                                 \
				for (int q = 0; q < 4; q++)                                                        \
					xv[q] = vld1q_f32(x + j + (4 * q));                                            \
				for (int r = 0; r < mr; r++) {                                                     \
					PREFETCH(rows[r] + j + PF_ELEMS(128));                                         \
					const float16x8_t b0 = vld1q_f16((const float16_t *)(rows[r] + j));            \
					const float16x8_t b1 = vld1q_f16((const float16_t *)(rows[r] + j + 8));        \
					acc[r][0] = vfmaq_f32(acc[r][0], xv[0], vcvt_f32_f16(vget_low_f16(b0)));       \
					acc[r][1] = vfmaq_f32(acc[r][1], xv[1], vcvt_high_f32_f16(b0));                \
					acc[r][2] = vfmaq_f32(acc[r][2], xv[2], vcvt_f32_f16(vget_low_f16(b1)));       \
					acc[r][3] = vfmaq_f32(acc[r][3], xv[3], vcvt_high_f32_f16(b1));                \
				}                                                                                  \
			}                                                                                      \
			for (int r = 0; r < mr; r++)                                                           \
				y[i + r] =                                                                         \
					finish_fn(acc[r][0], acc[r][1], acc[r][2], acc[r][3], x, rows[r], j, k);       \
		}                                                                                          \
		for (; i < n; i++)                                                                         \
			y[i] = dot_fn(x, Wb + ((size_t)i * k), k);                                             \
	}

#define MK_A64_I8MM_COL_TILES(NC, loop, avec_cache, d_cache, unfused)                              \
	loop {                                                                                         \
		float32x4_t facc[MR / 2][NC / 2];                                                          \
		for (int p = 0; p < MR / 2; p++)                                                           \
			for (int c = 0; c < NC / 2; c++)                                                       \
				facc[p][c] = vdupq_n_f32(0.0f);                                                    \
		const q8_0_block *xrow[NC];                                                                \
		for (int c = 0; c < NC; c++)                                                               \
			xrow[c] = xq + ((size_t)MIN(t + c, m - 1) * xq_row_stride_blocks);                     \
		for (int bi = 0; bi < blocks_per_row; bi++) {                                              \
			if (bi + 4 < blocks_per_row)                                                           \
				for (int c = 0; c < NC; c++)                                                       \
					__builtin_prefetch((const char *)xrow[c] + (bi + 4) * sizeof(q8_0_block), 0,   \
									   3);                                                         \
			int8x16_t xq_lo[NC];                                                                   \
			int8x16_t xq_hi[NC];                                                                   \
			float	  xd[NC];                                                                      \
			for (int c = 0; c < NC; c++) {                                                         \
				xd[c]	 = f16_to_f32_fast(xrow[c][bi].d);                                         \
				xq_lo[c] = vld1q_s8(xrow[c][bi].qs);                                               \
				xq_hi[c] = vld1q_s8(xrow[c][bi].qs + 16);                                          \
			}                                                                                      \
			int8x16_t bvec[NC / 2][4];                                                             \
			for (int cp = 0; cp < NC / 2; cp++) {                                                  \
				const int ca = 2 * cp;                                                             \
				const int cb = 2 * cp + 1;                                                         \
				bvec[cp][0]	 = vcombine_s8(vget_low_s8(xq_lo[ca]), vget_low_s8(xq_lo[cb]));        \
				bvec[cp][1]	 = vcombine_s8(vget_high_s8(xq_lo[ca]), vget_high_s8(xq_lo[cb]));      \
				bvec[cp][2]	 = vcombine_s8(vget_low_s8(xq_hi[ca]), vget_low_s8(xq_hi[cb]));        \
				bvec[cp][3]	 = vcombine_s8(vget_high_s8(xq_hi[ca]), vget_high_s8(xq_hi[cb]));      \
			}                                                                                      \
			for (int p = 0; p < MR / 2; p++) {                                                     \
				const int8x16_t	 *avec = avec_cache[bi][p];                                        \
				const float32x4_t srow =                                                           \
					vcombine_f32(vdup_n_f32(d_cache[bi][p][0]), vdup_n_f32(d_cache[bi][p][1]));    \
				for (int cp = 0; cp < NC / 2; cp++) {                                              \
					const float32x4_t dcol =                                                       \
						vzip1q_f32(vdupq_n_f32(xd[2 * cp]), vdupq_n_f32(xd[(2 * cp) + 1]));        \
					int32x4_t s = vdupq_n_s32(0);                                                  \
					s			= vmmlaq_s32(s, avec[0], bvec[cp][0]);                             \
					s			= vmmlaq_s32(s, avec[1], bvec[cp][1]);                             \
					s			= vmmlaq_s32(s, avec[2], bvec[cp][2]);                             \
					s			= vmmlaq_s32(s, avec[3], bvec[cp][3]);                             \
					facc[p][cp] = i8mm_finish_plain(facc[p][cp], s, srow, dcol, unfused);          \
				}                                                                                  \
			}                                                                                      \
		}                                                                                          \
		for (int p = 0; p < MR / 2; p++) {                                                         \
			for (int cp = 0; cp < NC / 2; cp++) {                                                  \
				float tmp[4];                                                                      \
				vst1q_f32(tmp, facc[p][cp]);                                                       \
				y[((size_t)(t + 2 * cp + 0) * y_row_stride) + (i + 2 * p + 0)] = tmp[0];           \
				if (t + 2 * cp + 1 < m)                                                            \
					y[((size_t)(t + 2 * cp + 1) * y_row_stride) + (i + 2 * p + 0)] = tmp[1];       \
				y[((size_t)(t + 2 * cp + 0) * y_row_stride) + (i + 2 * p + 1)] = tmp[2];           \
				if (t + 2 * cp + 1 < m)                                                            \
					y[((size_t)(t + 2 * cp + 1) * y_row_stride) + (i + 2 * p + 1)] = tmp[3];       \
			}                                                                                      \
		}                                                                                          \
	}

#define MK_A64_REPACKED_I8MM(fn, row_fn, group_bytes, decode_fn, unfused)                          \
	static void fn(const void *w, const q8_0_block *restrict xq, size_t xq_row_stride_blocks,      \
				   float *restrict y, int y_row_stride, int n, int k, int m) {                     \
		const int	   blocks_per_row = k / 32;                                                    \
		const size_t   row_stride	  = (size_t)blocks_per_row * sizeof(q4_0_block);               \
		const uint8_t *Wb			  = w;                                                         \
		static _Thread_local int8x16_t(*avec_cache)[MR / 2][4] = NULL;                             \
		static _Thread_local float (*d_cache)[MR / 2][2]	   = NULL;                             \
		static _Thread_local int cache_cap					   = 0;                                \
		int						 i							   = 0;                                \
		for (; i + MR <= n; i += MR) {                                                             \
			const uint8_t *group = Wb + ((size_t)i * row_stride);                                  \
			if (m < 2) {                                                                           \
				for (int t = 0; t < m; t++)                                                        \
					row_fn(group, xq + ((size_t)t * xq_row_stride_blocks),                         \
						   y + ((size_t)t * y_row_stride) + i, MR, k);                             \
				continue;                                                                          \
			}                                                                                      \
			if (cache_cap < blocks_per_row || !avec_cache) {                                       \
				int grew =                                                                         \
					tls_realloc((void **)&avec_cache, sizeof(*avec_cache), blocks_per_row) &&      \
					tls_realloc((void **)&d_cache, sizeof(*d_cache), blocks_per_row);              \
				if (!grew) {                                                                       \
					for (int t = 0; t < m; t++)                                                    \
						row_fn(group, xq + ((size_t)t * xq_row_stride_blocks),                     \
							   y + ((size_t)t * y_row_stride) + i, MR, k);                         \
					continue;                                                                      \
				}                                                                                  \
				cache_cap = blocks_per_row;                                                        \
				tlocal_register((void **)&avec_cache);                                             \
				tlocal_register((void **)&d_cache);                                                \
			}                                                                                      \
			for (int bi = 0; bi < blocks_per_row; bi++) {                                          \
				const uint8_t *blk = group + (size_t)bi * (group_bytes);                           \
				prefetch_ahead(blk, (group_bytes));                                                \
				for (int p = 0; p < MR / 2; p++)                                                   \
					decode_fn(blk, p, avec_cache[bi][p], &d_cache[bi][p][0], &d_cache[bi][p][1]);  \
			}                                                                                      \
			int t = 0;                                                                             \
			MK_A64_I8MM_COL_TILES(I8MM_NR, for (; t + I8MM_NR <= m; t += I8MM_NR), avec_cache,     \
								  d_cache, unfused)                                                \
			MK_A64_I8MM_COL_TILES(I8MM_NR, for (; t + 3 == m; t += 3), avec_cache, d_cache,        \
								  unfused)                                                         \
			MK_A64_I8MM_COL_TILES(2, for (; t + 2 <= m; t += 2), avec_cache, d_cache, unfused)     \
			for (; t < m; t++)                                                                     \
				row_fn(group, xq + ((size_t)t * xq_row_stride_blocks),                             \
					   y + ((size_t)t * y_row_stride) + i, MR, k);                                 \
		}                                                                                          \
	}

#define MK_A64_ROW_DRIVER(fn, wblk_t, xqblk_t, elems, acc_fn)                                      \
	static void fn(const void *w, const xqblk_t *restrict xq, float *restrict y, int n, int k) {   \
		const int	   bpr		  = k / (elems);                                                   \
		const size_t   row_stride = (size_t)bpr * sizeof(wblk_t);                                  \
		const uint8_t *wb		  = w;                                                             \
		for (int i = 0; i < n; i++) {                                                              \
			float acc = 0.0f;                                                                      \
			for (int bi = 0; bi < bpr; bi++) {                                                     \
				const void *row = wb + ((size_t)i * row_stride) + ((size_t)bi * sizeof(wblk_t));   \
				prefetch_ahead(row, sizeof(wblk_t));                                               \
				acc = acc_fn(row, &xq[bi], acc);                                                   \
			}                                                                                      \
			y[i] = acc;                                                                            \
		}                                                                                          \
	}

static inline int8x16_t load_s8x16_ldr(const int8_t *p) {
	int8x16_t v;
	__asm__("ldr %q0, %1" : "=w"(v) : "m"(*(const int8x16_t *)p));
	return v;
}

static inline float dot_f32_impl(const float *restrict a, const float *restrict b, int n,
								 int prefetch);

#define MR 8
static inline void q4_k_decode_scales(const uint8_t *q, uint8_t s[8], uint8_t m[8]) {
	s[0] = q[0] & 63;
	s[1] = q[1] & 63;
	s[2] = q[2] & 63;
	s[3] = q[3] & 63;
	m[0] = q[4] & 63;
	m[1] = q[5] & 63;
	m[2] = q[6] & 63;
	m[3] = q[7] & 63;
	s[4] = (uint8_t)((q[8] & 0x0F) | ((q[0] >> 6) << 4));
	s[5] = (uint8_t)((q[9] & 0x0F) | ((q[1] >> 6) << 4));
	s[6] = (uint8_t)((q[10] & 0x0F) | ((q[2] >> 6) << 4));
	s[7] = (uint8_t)((q[11] & 0x0F) | ((q[3] >> 6) << 4));
	m[4] = (uint8_t)((q[8] >> 4) | ((q[4] >> 6) << 4));
	m[5] = (uint8_t)((q[9] >> 4) | ((q[5] >> 6) << 4));
	m[6] = (uint8_t)((q[10] >> 4) | ((q[6] >> 6) << 4));
	m[7] = (uint8_t)((q[11] >> 4) | ((q[7] >> 6) << 4));
}

_Static_assert(MR % 4 == 0, "matmul_iq4_nl_q8_qonly_f32 assumes MR is a multiple of 4");

static const uint8_t bit_expand8[256][8] = {
	{0, 0, 0, 0, 0, 0, 0, 0}, {1, 0, 0, 0, 0, 0, 0, 0}, {0, 1, 0, 0, 0, 0, 0, 0},
	{1, 1, 0, 0, 0, 0, 0, 0}, {0, 0, 1, 0, 0, 0, 0, 0}, {1, 0, 1, 0, 0, 0, 0, 0},
	{0, 1, 1, 0, 0, 0, 0, 0}, {1, 1, 1, 0, 0, 0, 0, 0}, {0, 0, 0, 1, 0, 0, 0, 0},
	{1, 0, 0, 1, 0, 0, 0, 0}, {0, 1, 0, 1, 0, 0, 0, 0}, {1, 1, 0, 1, 0, 0, 0, 0},
	{0, 0, 1, 1, 0, 0, 0, 0}, {1, 0, 1, 1, 0, 0, 0, 0}, {0, 1, 1, 1, 0, 0, 0, 0},
	{1, 1, 1, 1, 0, 0, 0, 0}, {0, 0, 0, 0, 1, 0, 0, 0}, {1, 0, 0, 0, 1, 0, 0, 0},
	{0, 1, 0, 0, 1, 0, 0, 0}, {1, 1, 0, 0, 1, 0, 0, 0}, {0, 0, 1, 0, 1, 0, 0, 0},
	{1, 0, 1, 0, 1, 0, 0, 0}, {0, 1, 1, 0, 1, 0, 0, 0}, {1, 1, 1, 0, 1, 0, 0, 0},
	{0, 0, 0, 1, 1, 0, 0, 0}, {1, 0, 0, 1, 1, 0, 0, 0}, {0, 1, 0, 1, 1, 0, 0, 0},
	{1, 1, 0, 1, 1, 0, 0, 0}, {0, 0, 1, 1, 1, 0, 0, 0}, {1, 0, 1, 1, 1, 0, 0, 0},
	{0, 1, 1, 1, 1, 0, 0, 0}, {1, 1, 1, 1, 1, 0, 0, 0}, {0, 0, 0, 0, 0, 1, 0, 0},
	{1, 0, 0, 0, 0, 1, 0, 0}, {0, 1, 0, 0, 0, 1, 0, 0}, {1, 1, 0, 0, 0, 1, 0, 0},
	{0, 0, 1, 0, 0, 1, 0, 0}, {1, 0, 1, 0, 0, 1, 0, 0}, {0, 1, 1, 0, 0, 1, 0, 0},
	{1, 1, 1, 0, 0, 1, 0, 0}, {0, 0, 0, 1, 0, 1, 0, 0}, {1, 0, 0, 1, 0, 1, 0, 0},
	{0, 1, 0, 1, 0, 1, 0, 0}, {1, 1, 0, 1, 0, 1, 0, 0}, {0, 0, 1, 1, 0, 1, 0, 0},
	{1, 0, 1, 1, 0, 1, 0, 0}, {0, 1, 1, 1, 0, 1, 0, 0}, {1, 1, 1, 1, 0, 1, 0, 0},
	{0, 0, 0, 0, 1, 1, 0, 0}, {1, 0, 0, 0, 1, 1, 0, 0}, {0, 1, 0, 0, 1, 1, 0, 0},
	{1, 1, 0, 0, 1, 1, 0, 0}, {0, 0, 1, 0, 1, 1, 0, 0}, {1, 0, 1, 0, 1, 1, 0, 0},
	{0, 1, 1, 0, 1, 1, 0, 0}, {1, 1, 1, 0, 1, 1, 0, 0}, {0, 0, 0, 1, 1, 1, 0, 0},
	{1, 0, 0, 1, 1, 1, 0, 0}, {0, 1, 0, 1, 1, 1, 0, 0}, {1, 1, 0, 1, 1, 1, 0, 0},
	{0, 0, 1, 1, 1, 1, 0, 0}, {1, 0, 1, 1, 1, 1, 0, 0}, {0, 1, 1, 1, 1, 1, 0, 0},
	{1, 1, 1, 1, 1, 1, 0, 0}, {0, 0, 0, 0, 0, 0, 1, 0}, {1, 0, 0, 0, 0, 0, 1, 0},
	{0, 1, 0, 0, 0, 0, 1, 0}, {1, 1, 0, 0, 0, 0, 1, 0}, {0, 0, 1, 0, 0, 0, 1, 0},
	{1, 0, 1, 0, 0, 0, 1, 0}, {0, 1, 1, 0, 0, 0, 1, 0}, {1, 1, 1, 0, 0, 0, 1, 0},
	{0, 0, 0, 1, 0, 0, 1, 0}, {1, 0, 0, 1, 0, 0, 1, 0}, {0, 1, 0, 1, 0, 0, 1, 0},
	{1, 1, 0, 1, 0, 0, 1, 0}, {0, 0, 1, 1, 0, 0, 1, 0}, {1, 0, 1, 1, 0, 0, 1, 0},
	{0, 1, 1, 1, 0, 0, 1, 0}, {1, 1, 1, 1, 0, 0, 1, 0}, {0, 0, 0, 0, 1, 0, 1, 0},
	{1, 0, 0, 0, 1, 0, 1, 0}, {0, 1, 0, 0, 1, 0, 1, 0}, {1, 1, 0, 0, 1, 0, 1, 0},
	{0, 0, 1, 0, 1, 0, 1, 0}, {1, 0, 1, 0, 1, 0, 1, 0}, {0, 1, 1, 0, 1, 0, 1, 0},
	{1, 1, 1, 0, 1, 0, 1, 0}, {0, 0, 0, 1, 1, 0, 1, 0}, {1, 0, 0, 1, 1, 0, 1, 0},
	{0, 1, 0, 1, 1, 0, 1, 0}, {1, 1, 0, 1, 1, 0, 1, 0}, {0, 0, 1, 1, 1, 0, 1, 0},
	{1, 0, 1, 1, 1, 0, 1, 0}, {0, 1, 1, 1, 1, 0, 1, 0}, {1, 1, 1, 1, 1, 0, 1, 0},
	{0, 0, 0, 0, 0, 1, 1, 0}, {1, 0, 0, 0, 0, 1, 1, 0}, {0, 1, 0, 0, 0, 1, 1, 0},
	{1, 1, 0, 0, 0, 1, 1, 0}, {0, 0, 1, 0, 0, 1, 1, 0}, {1, 0, 1, 0, 0, 1, 1, 0},
	{0, 1, 1, 0, 0, 1, 1, 0}, {1, 1, 1, 0, 0, 1, 1, 0}, {0, 0, 0, 1, 0, 1, 1, 0},
	{1, 0, 0, 1, 0, 1, 1, 0}, {0, 1, 0, 1, 0, 1, 1, 0}, {1, 1, 0, 1, 0, 1, 1, 0},
	{0, 0, 1, 1, 0, 1, 1, 0}, {1, 0, 1, 1, 0, 1, 1, 0}, {0, 1, 1, 1, 0, 1, 1, 0},
	{1, 1, 1, 1, 0, 1, 1, 0}, {0, 0, 0, 0, 1, 1, 1, 0}, {1, 0, 0, 0, 1, 1, 1, 0},
	{0, 1, 0, 0, 1, 1, 1, 0}, {1, 1, 0, 0, 1, 1, 1, 0}, {0, 0, 1, 0, 1, 1, 1, 0},
	{1, 0, 1, 0, 1, 1, 1, 0}, {0, 1, 1, 0, 1, 1, 1, 0}, {1, 1, 1, 0, 1, 1, 1, 0},
	{0, 0, 0, 1, 1, 1, 1, 0}, {1, 0, 0, 1, 1, 1, 1, 0}, {0, 1, 0, 1, 1, 1, 1, 0},
	{1, 1, 0, 1, 1, 1, 1, 0}, {0, 0, 1, 1, 1, 1, 1, 0}, {1, 0, 1, 1, 1, 1, 1, 0},
	{0, 1, 1, 1, 1, 1, 1, 0}, {1, 1, 1, 1, 1, 1, 1, 0}, {0, 0, 0, 0, 0, 0, 0, 1},
	{1, 0, 0, 0, 0, 0, 0, 1}, {0, 1, 0, 0, 0, 0, 0, 1}, {1, 1, 0, 0, 0, 0, 0, 1},
	{0, 0, 1, 0, 0, 0, 0, 1}, {1, 0, 1, 0, 0, 0, 0, 1}, {0, 1, 1, 0, 0, 0, 0, 1},
	{1, 1, 1, 0, 0, 0, 0, 1}, {0, 0, 0, 1, 0, 0, 0, 1}, {1, 0, 0, 1, 0, 0, 0, 1},
	{0, 1, 0, 1, 0, 0, 0, 1}, {1, 1, 0, 1, 0, 0, 0, 1}, {0, 0, 1, 1, 0, 0, 0, 1},
	{1, 0, 1, 1, 0, 0, 0, 1}, {0, 1, 1, 1, 0, 0, 0, 1}, {1, 1, 1, 1, 0, 0, 0, 1},
	{0, 0, 0, 0, 1, 0, 0, 1}, {1, 0, 0, 0, 1, 0, 0, 1}, {0, 1, 0, 0, 1, 0, 0, 1},
	{1, 1, 0, 0, 1, 0, 0, 1}, {0, 0, 1, 0, 1, 0, 0, 1}, {1, 0, 1, 0, 1, 0, 0, 1},
	{0, 1, 1, 0, 1, 0, 0, 1}, {1, 1, 1, 0, 1, 0, 0, 1}, {0, 0, 0, 1, 1, 0, 0, 1},
	{1, 0, 0, 1, 1, 0, 0, 1}, {0, 1, 0, 1, 1, 0, 0, 1}, {1, 1, 0, 1, 1, 0, 0, 1},
	{0, 0, 1, 1, 1, 0, 0, 1}, {1, 0, 1, 1, 1, 0, 0, 1}, {0, 1, 1, 1, 1, 0, 0, 1},
	{1, 1, 1, 1, 1, 0, 0, 1}, {0, 0, 0, 0, 0, 1, 0, 1}, {1, 0, 0, 0, 0, 1, 0, 1},
	{0, 1, 0, 0, 0, 1, 0, 1}, {1, 1, 0, 0, 0, 1, 0, 1}, {0, 0, 1, 0, 0, 1, 0, 1},
	{1, 0, 1, 0, 0, 1, 0, 1}, {0, 1, 1, 0, 0, 1, 0, 1}, {1, 1, 1, 0, 0, 1, 0, 1},
	{0, 0, 0, 1, 0, 1, 0, 1}, {1, 0, 0, 1, 0, 1, 0, 1}, {0, 1, 0, 1, 0, 1, 0, 1},
	{1, 1, 0, 1, 0, 1, 0, 1}, {0, 0, 1, 1, 0, 1, 0, 1}, {1, 0, 1, 1, 0, 1, 0, 1},
	{0, 1, 1, 1, 0, 1, 0, 1}, {1, 1, 1, 1, 0, 1, 0, 1}, {0, 0, 0, 0, 1, 1, 0, 1},
	{1, 0, 0, 0, 1, 1, 0, 1}, {0, 1, 0, 0, 1, 1, 0, 1}, {1, 1, 0, 0, 1, 1, 0, 1},
	{0, 0, 1, 0, 1, 1, 0, 1}, {1, 0, 1, 0, 1, 1, 0, 1}, {0, 1, 1, 0, 1, 1, 0, 1},
	{1, 1, 1, 0, 1, 1, 0, 1}, {0, 0, 0, 1, 1, 1, 0, 1}, {1, 0, 0, 1, 1, 1, 0, 1},
	{0, 1, 0, 1, 1, 1, 0, 1}, {1, 1, 0, 1, 1, 1, 0, 1}, {0, 0, 1, 1, 1, 1, 0, 1},
	{1, 0, 1, 1, 1, 1, 0, 1}, {0, 1, 1, 1, 1, 1, 0, 1}, {1, 1, 1, 1, 1, 1, 0, 1},
	{0, 0, 0, 0, 0, 0, 1, 1}, {1, 0, 0, 0, 0, 0, 1, 1}, {0, 1, 0, 0, 0, 0, 1, 1},
	{1, 1, 0, 0, 0, 0, 1, 1}, {0, 0, 1, 0, 0, 0, 1, 1}, {1, 0, 1, 0, 0, 0, 1, 1},
	{0, 1, 1, 0, 0, 0, 1, 1}, {1, 1, 1, 0, 0, 0, 1, 1}, {0, 0, 0, 1, 0, 0, 1, 1},
	{1, 0, 0, 1, 0, 0, 1, 1}, {0, 1, 0, 1, 0, 0, 1, 1}, {1, 1, 0, 1, 0, 0, 1, 1},
	{0, 0, 1, 1, 0, 0, 1, 1}, {1, 0, 1, 1, 0, 0, 1, 1}, {0, 1, 1, 1, 0, 0, 1, 1},
	{1, 1, 1, 1, 0, 0, 1, 1}, {0, 0, 0, 0, 1, 0, 1, 1}, {1, 0, 0, 0, 1, 0, 1, 1},
	{0, 1, 0, 0, 1, 0, 1, 1}, {1, 1, 0, 0, 1, 0, 1, 1}, {0, 0, 1, 0, 1, 0, 1, 1},
	{1, 0, 1, 0, 1, 0, 1, 1}, {0, 1, 1, 0, 1, 0, 1, 1}, {1, 1, 1, 0, 1, 0, 1, 1},
	{0, 0, 0, 1, 1, 0, 1, 1}, {1, 0, 0, 1, 1, 0, 1, 1}, {0, 1, 0, 1, 1, 0, 1, 1},
	{1, 1, 0, 1, 1, 0, 1, 1}, {0, 0, 1, 1, 1, 0, 1, 1}, {1, 0, 1, 1, 1, 0, 1, 1},
	{0, 1, 1, 1, 1, 0, 1, 1}, {1, 1, 1, 1, 1, 0, 1, 1}, {0, 0, 0, 0, 0, 1, 1, 1},
	{1, 0, 0, 0, 0, 1, 1, 1}, {0, 1, 0, 0, 0, 1, 1, 1}, {1, 1, 0, 0, 0, 1, 1, 1},
	{0, 0, 1, 0, 0, 1, 1, 1}, {1, 0, 1, 0, 0, 1, 1, 1}, {0, 1, 1, 0, 0, 1, 1, 1},
	{1, 1, 1, 0, 0, 1, 1, 1}, {0, 0, 0, 1, 0, 1, 1, 1}, {1, 0, 0, 1, 0, 1, 1, 1},
	{0, 1, 0, 1, 0, 1, 1, 1}, {1, 1, 0, 1, 0, 1, 1, 1}, {0, 0, 1, 1, 0, 1, 1, 1},
	{1, 0, 1, 1, 0, 1, 1, 1}, {0, 1, 1, 1, 0, 1, 1, 1}, {1, 1, 1, 1, 0, 1, 1, 1},
	{0, 0, 0, 0, 1, 1, 1, 1}, {1, 0, 0, 0, 1, 1, 1, 1}, {0, 1, 0, 0, 1, 1, 1, 1},
	{1, 1, 0, 0, 1, 1, 1, 1}, {0, 0, 1, 0, 1, 1, 1, 1}, {1, 0, 1, 0, 1, 1, 1, 1},
	{0, 1, 1, 0, 1, 1, 1, 1}, {1, 1, 1, 0, 1, 1, 1, 1}, {0, 0, 0, 1, 1, 1, 1, 1},
	{1, 0, 0, 1, 1, 1, 1, 1}, {0, 1, 0, 1, 1, 1, 1, 1}, {1, 1, 0, 1, 1, 1, 1, 1},
	{0, 0, 1, 1, 1, 1, 1, 1}, {1, 0, 1, 1, 1, 1, 1, 1}, {0, 1, 1, 1, 1, 1, 1, 1},
	{1, 1, 1, 1, 1, 1, 1, 1},
};

static inline void q4_0_rp_decode(const uint8_t *blk, int8x16_t lo[8], int8x16_t hi[8]) {
	const uint8_t  *qs_ptr = blk + Q4_0_REPACKED_ROWS * sizeof(uint16_t);
	const int8x16_t bias   = vdupq_n_s8(8);
	for (int r = 0; r < 8; r++) {
		const uint8x16_t q = vld1q_u8(qs_ptr + (size_t)r * 16);
		lo[r]			   = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(0x0F))), bias);
		hi[r]			   = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), bias);
	}
}

static inline void q4_1_rp_decode(const uint8_t *blk, int8x16_t lo[8], int8x16_t hi[8]) {
	const uint8_t *qs_ptr = blk + Q4_1_REPACKED_OFF_QS;
	for (int r = 0; r < 8; r++) {
		const uint8x16_t q = vld1q_u8(qs_ptr + (size_t)r * 16);
		lo[r]			   = vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(0x0F)));
		hi[r]			   = vreinterpretq_s8_u8(vshrq_n_u8(q, 4));
	}
}

static inline void iq4_nl_rp_panel_decode(const uint8_t *blk, int8x16_t lo[8], int8x16_t hi[8]) {
	const uint8_t	*qs_ptr	 = blk + IQ4_NL_REPACKED_ROWS * sizeof(uint16_t);
	const uint8x16_t kvalues = vreinterpretq_u8_s8(vld1q_s8(kvalues_iq4nl));
	const uint8x16_t lo_mask = vdupq_n_u8(0x0F);
	for (int r = 0; r < 8; r++) {
		const uint8x16_t q = vld1q_u8(qs_ptr + (size_t)r * 16);
		lo[r]			   = vreinterpretq_s8_u8(vqtbl1q_u8(kvalues, vandq_u8(q, lo_mask)));
		hi[r]			   = vreinterpretq_s8_u8(vqtbl1q_u8(kvalues, vshrq_n_u8(q, 4)));
	}
}

static inline void q5_rp_unpack_row(const uint8_t *blk, size_t off_qs, size_t off_qh, int r,
									int8x16_t *lo, int8x16_t *hi) {
	const uint8x16_t q = vld1q_u8(blk + off_qs + (size_t)r * 16);
	uint32_t		 qh;
	memcpy(&qh, blk + off_qh + (size_t)r * 4, 4);
	uint8x8_t  l0 = vld1_u8(bit_expand8[(qh >> 0) & 0xFF]);
	uint8x8_t  l1 = vld1_u8(bit_expand8[(qh >> 8) & 0xFF]);
	uint8x8_t  h0 = vld1_u8(bit_expand8[(qh >> 16) & 0xFF]);
	uint8x8_t  h1 = vld1_u8(bit_expand8[(qh >> 24) & 0xFF]);
	uint8x16_t lb = vcombine_u8(l0, l1);
	uint8x16_t hb = vcombine_u8(h0, h1);
	*lo			  = vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(q, vdupq_n_u8(0x0F)), lb, 4));
	*hi			  = vreinterpretq_s8_u8(vsliq_n_u8(vshrq_n_u8(q, 4), hb, 4));
}

static inline void q5_rp_decode(const uint8_t *blk, size_t off_qs, size_t off_qh, int8x16_t lo[8],
								int8x16_t hi[8]) {
	for (int r = 0; r < 8; r++)
		q5_rp_unpack_row(blk, off_qs, off_qh, r, &lo[r], &hi[r]);
}

static inline void q5_0_rp_decode(const uint8_t *blk, int8x16_t lo[8], int8x16_t hi[8]) {
	q5_rp_decode(blk, Q5_0_REPACKED_OFF_QS, Q5_0_REPACKED_OFF_QH, lo, hi);
	const int8x16_t bias = vdupq_n_s8(16);
	for (int r = 0; r < 8; r++) {
		lo[r] = vsubq_s8(lo[r], bias);
		hi[r] = vsubq_s8(hi[r], bias);
	}
}

static inline void q5_0_rp_decode_u(const uint8_t *blk, int8x16_t lo[8], int8x16_t hi[8]) {
	q5_rp_decode(blk, Q5_0_REPACKED_OFF_QS, Q5_0_REPACKED_OFF_QH, lo, hi);
}

static inline void q5_1_rp_decode(const uint8_t *blk, int8x16_t lo[8], int8x16_t hi[8]) {
	q5_rp_decode(blk, Q5_1_REPACKED_OFF_QS, Q5_1_REPACKED_OFF_QH, lo, hi);
}

static inline void rp_compute_col(const int8x16_t lo[8], const int8x16_t hi[8],
								  const uint16_t *d_ptr, const uint16_t *m_ptr, const int8_t *xq_qs,
								  float d_xq, float s_xq, int corr_scale, float32x4_t *acc_lo,
								  float32x4_t *acc_hi) {
	const int8x16_t xl	 = vld1q_s8(xq_qs);
	const int8x16_t xh	 = vld1q_s8(xq_qs + 16);
	int32x4_t		corr = vdupq_n_s32(0);
	if (corr_scale) {
		int32_t xsum = (int32_t)vaddlvq_s8(xl) + (int32_t)vaddlvq_s8(xh);
		corr		 = vdupq_n_s32(xsum * corr_scale);
	}
	if (m_ptr) {
		const uint16x8_t m_u16 = vld1q_u16(m_ptr);
		float32x4_t		 m0	   = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(m_u16)));
		float32x4_t		 m1	   = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(m_u16)));
		float32x4_t		 sv	   = vdupq_n_f32(s_xq);
		*acc_lo				   = vfmaq_f32(*acc_lo, m0, sv);
		*acc_hi				   = vfmaq_f32(*acc_hi, m1, sv);
	}
	mk_a64_repacked_compute(lo, hi, xl, xh, corr, d_ptr, d_xq, acc_lo, acc_hi);
}

static inline __attribute__((always_inline)) void
rp_compute_col_cached(const int8x16_t lo[8], const int8x16_t hi[8], const float d_w[8],
					  const float *m_w, const int8_t *xq_qs, float d_xq, float s_xq, bool has_m,
					  int corr_scale, bool unfused, float32x4_t *acc_lo, float32x4_t *acc_hi) {
	const int8x16_t xl	 = vld1q_s8(xq_qs);
	const int8x16_t xh	 = vld1q_s8(xq_qs + 16);
	int32x4_t		corr = vdupq_n_s32(0);
	if (corr_scale) {
		int32_t xsum = (int32_t)vaddlvq_s8(xl) + (int32_t)vaddlvq_s8(xh);
		corr		 = vdupq_n_s32(xsum * corr_scale);
	}
	int32x4_t sumi_lo, sumi_hi;
	mk_a64_repacked_sumi(lo, hi, xl, xh, corr, &sumi_lo, &sumi_hi);
	if (has_m) {
		float32x4_t sv = vdupq_n_f32(s_xq);
		*acc_lo		   = vfmaq_f32(*acc_lo, vld1q_f32(m_w), sv);
		*acc_hi		   = vfmaq_f32(*acc_hi, vld1q_f32(m_w + 4), sv);
	}
	float32x4_t d0	= vld1q_f32(d_w);
	float32x4_t d1	= vld1q_f32(d_w + 4);
	float32x4_t dxv = vdupq_n_f32(d_xq);
	if (unfused) {
		*acc_lo = vmlaq_f32(*acc_lo, vmulq_f32(d0, dxv), vcvtq_f32_s32(sumi_lo));
		*acc_hi = vmlaq_f32(*acc_hi, vmulq_f32(d1, dxv), vcvtq_f32_s32(sumi_hi));
	} else {
		*acc_lo = vfmaq_f32(*acc_lo, vmulq_f32(d0, dxv), vcvtq_f32_s32(sumi_lo));
		*acc_hi = vfmaq_f32(*acc_hi, vmulq_f32(d1, dxv), vcvtq_f32_s32(sumi_hi));
	}
}

static inline void q4_1_rp_block_accum(const uint8_t *blk, float d_xq, float s_xq,
									   const int8_t *xq_qs, float32x4_t *acc_lo,
									   float32x4_t *acc_hi) {
	int8x16_t lo[8], hi[8];
	q4_1_rp_decode(blk, lo, hi);
	rp_compute_col(lo, hi, (const uint16_t *)(blk + Q4_1_REPACKED_OFF_D),
				   (const uint16_t *)(blk + Q4_1_REPACKED_OFF_M), xq_qs, d_xq, s_xq, 0, acc_lo,
				   acc_hi);
}

static inline void q5_0_rp_block_accum(const uint8_t *blk, float d_xq, const int8_t *xq_qs,
									   float32x4_t *acc_lo, float32x4_t *acc_hi) {
	int8x16_t lo[8], hi[8];
	q5_0_rp_decode_u(blk, lo, hi);
	rp_compute_col(lo, hi, (const uint16_t *)(blk + Q5_0_REPACKED_OFF_D), NULL, xq_qs, d_xq, 0.0f,
				   16, acc_lo, acc_hi);
}

static inline void q5_1_rp_block_accum(const uint8_t *blk, float d_xq, float s_xq,
									   const int8_t *xq_qs, float32x4_t *acc_lo,
									   float32x4_t *acc_hi) {
	int8x16_t lo[8], hi[8];
	q5_1_rp_decode(blk, lo, hi);
	rp_compute_col(lo, hi, (const uint16_t *)(blk + Q5_1_REPACKED_OFF_D),
				   (const uint16_t *)(blk + Q5_1_REPACKED_OFF_M), xq_qs, d_xq, s_xq, 0, acc_lo,
				   acc_hi);
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
#define I8MM_NR 4

static inline void i8mm_load_x_q8_0(const q8_0_block *const xrow[I8MM_NR], int bi,
									int8x16_t xq_lo[I8MM_NR], int8x16_t xq_hi[I8MM_NR],
									float xd[I8MM_NR]) {
	for (int c = 0; c < I8MM_NR; c++) {
		xd[c]	 = f16_to_f32_fast(xrow[c][bi].d);
		xq_lo[c] = vld1q_s8(xrow[c][bi].qs);
		xq_hi[c] = vld1q_s8(xrow[c][bi].qs + 16);
	}
}

static inline void i8mm_load_x_q8_1(const q8_1_block *const xrow[I8MM_NR], int bi,
									int8x16_t xq_lo[I8MM_NR], int8x16_t xq_hi[I8MM_NR],
									float xd[I8MM_NR], float xs[I8MM_NR]) {
	for (int c = 0; c < I8MM_NR; c++) {
		xd[c]	 = f16_to_f32_fast(xrow[c][bi].d);
		xs[c]	 = f16_to_f32_fast(xrow[c][bi].s);
		xq_lo[c] = vld1q_s8(xrow[c][bi].qs);
		xq_hi[c] = vld1q_s8(xrow[c][bi].qs + 16);
	}
}

static inline void i8mm_make_bvec(const int8x16_t xq_lo[I8MM_NR], const int8x16_t xq_hi[I8MM_NR],
								  int8x16_t bvec[I8MM_NR / 2][4]) {
	for (int cp = 0; cp < I8MM_NR / 2; cp++) {
		const int ca = 2 * cp;
		const int cb = 2 * cp + 1;
		bvec[cp][0]	 = vcombine_s8(vget_low_s8(xq_lo[ca]), vget_low_s8(xq_lo[cb]));
		bvec[cp][1]	 = vcombine_s8(vget_high_s8(xq_lo[ca]), vget_high_s8(xq_lo[cb]));
		bvec[cp][2]	 = vcombine_s8(vget_low_s8(xq_hi[ca]), vget_low_s8(xq_hi[cb]));
		bvec[cp][3]	 = vcombine_s8(vget_high_s8(xq_hi[ca]), vget_high_s8(xq_hi[cb]));
	}
}

static inline float32x4_t i8mm_finish_plain(float32x4_t acc, int32x4_t s, float32x4_t srow,
											float32x4_t dcol, bool unfused) {
	const float32x4_t sv = vcvtq_f32_s32(s);
	const float32x4_t pr = vmulq_f32(srow, dcol);
	if (unfused)
		return vmlaq_f32(acc, sv, pr);
	return vfmaq_f32(acc, sv, pr);
}

static inline void i8mm_accum_plain(float32x4_t		facc[I8MM_NR / 2],
									const int8x16_t bvec[I8MM_NR / 2][4], const int8x16_t avec[4],
									float32x4_t srow, const float xd[I8MM_NR], bool unfused) {
	for (int cp = 0; cp < I8MM_NR / 2; cp++) {
		const float32x4_t dcol = vzip1q_f32(vdupq_n_f32(xd[2 * cp]), vdupq_n_f32(xd[2 * cp + 1]));
		int32x4_t		  s	   = vdupq_n_s32(0);
		s					   = vmmlaq_s32(s, avec[0], bvec[cp][0]);
		s					   = vmmlaq_s32(s, avec[1], bvec[cp][1]);
		s					   = vmmlaq_s32(s, avec[2], bvec[cp][2]);
		s					   = vmmlaq_s32(s, avec[3], bvec[cp][3]);
		facc[cp]			   = i8mm_finish_plain(facc[cp], s, srow, dcol, unfused);
	}
}

static inline void i8mm_accum_affine(float32x4_t	 facc[I8MM_NR / 2],
									 const int8x16_t bvec[I8MM_NR / 2][4], const int8x16_t avec[4],
									 float32x4_t srow, float32x4_t smin, const float xd[I8MM_NR],
									 const float xs[I8MM_NR]) {
	for (int cp = 0; cp < I8MM_NR / 2; cp++) {
		const float32x4_t dcol = vzip1q_f32(vdupq_n_f32(xd[2 * cp]), vdupq_n_f32(xd[2 * cp + 1]));
		const float32x4_t scol = vzip1q_f32(vdupq_n_f32(xs[2 * cp]), vdupq_n_f32(xs[2 * cp + 1]));
		int32x4_t		  s	   = vdupq_n_s32(0);
		s					   = vmmlaq_s32(s, avec[0], bvec[cp][0]);
		s					   = vmmlaq_s32(s, avec[1], bvec[cp][1]);
		s					   = vmmlaq_s32(s, avec[2], bvec[cp][2]);
		s					   = vmmlaq_s32(s, avec[3], bvec[cp][3]);
		facc[cp]			   = vfmaq_f32(facc[cp], scol, smin);
		facc[cp]			   = vfmaq_f32(facc[cp], vcvtq_f32_s32(s), vmulq_f32(srow, dcol));
	}
}

static inline void store_i8mm_acc_2x2(const float32x4_t facc[MR / 2][I8MM_NR / 2],
									  float *restrict y, int y_row_stride, size_t i, size_t t);

static inline __attribute__((always_inline)) int
i8mm_cached_tiles(const q8_0_block *xq, size_t xq_row_stride_blocks, int blocks_per_row,
				  float *restrict y, int y_row_stride, int i, int m,
				  const int8x16_t (*lo_cache)[MR], const int8x16_t (*hi_cache)[MR],
				  const float (*d_w_cache)[MR], bool unfused) {
	int t = 0;
	for (; t + I8MM_NR <= m; t += I8MM_NR) {
		float32x4_t facc[MR / 2][I8MM_NR / 2];
		for (int p = 0; p < MR / 2; p++)
			for (int c = 0; c < I8MM_NR / 2; c++)
				facc[p][c] = vdupq_n_f32(0.0f);

		const q8_0_block *xrow[I8MM_NR];
		for (int c = 0; c < I8MM_NR; c++)
			xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

		for (int bi = 0; bi < blocks_per_row; bi++) {
			int8x16_t xq_lo[I8MM_NR];
			int8x16_t xq_hi[I8MM_NR];
			float	  xd[I8MM_NR];
			i8mm_load_x_q8_0(xrow, bi, xq_lo, xq_hi, xd);

			int8x16_t bvec[I8MM_NR / 2][4];
			i8mm_make_bvec(xq_lo, xq_hi, bvec);

			for (int p = 0; p < MR / 2; p++) {
				const int8x16_t l0		= lo_cache[bi][2 * p];
				const int8x16_t l1		= lo_cache[bi][2 * p + 1];
				const int8x16_t h0		= hi_cache[bi][2 * p];
				const int8x16_t h1		= hi_cache[bi][2 * p + 1];
				const int8x16_t avec[4] = {
					vcombine_s8(vget_low_s8(l0), vget_low_s8(l1)),
					vcombine_s8(vget_high_s8(l0), vget_high_s8(l1)),
					vcombine_s8(vget_low_s8(h0), vget_low_s8(h1)),
					vcombine_s8(vget_high_s8(h0), vget_high_s8(h1)),
				};

				const float32x4_t srow = vcombine_f32(vdup_n_f32(d_w_cache[bi][2 * p]),
													  vdup_n_f32(d_w_cache[bi][2 * p + 1]));

				i8mm_accum_plain(facc[p], bvec, avec, srow, xd, unfused);
			}
		}

		store_i8mm_acc_2x2(facc, y, y_row_stride, i, t);
	}
	return t;
}

static inline void store_i8mm_acc_2x2(const float32x4_t facc[MR / 2][I8MM_NR / 2],
									  float *restrict y, int y_row_stride, size_t i, size_t t) {
	for (int p = 0; p < MR / 2; p++) {
		for (int cp = 0; cp < I8MM_NR / 2; cp++) {
			float tmp[4];
			vst1q_f32(tmp, facc[p][cp]);
			y[((size_t)(t + 2 * cp + 0) * y_row_stride) + (i + 2 * p + 0)] = tmp[0];
			y[((size_t)(t + 2 * cp + 1) * y_row_stride) + (i + 2 * p + 0)] = tmp[1];
			y[((size_t)(t + 2 * cp + 0) * y_row_stride) + (i + 2 * p + 1)] = tmp[2];
			y[((size_t)(t + 2 * cp + 1) * y_row_stride) + (i + 2 * p + 1)] = tmp[3];
		}
	}
}

#endif

#define Q4_0_CACHE_MAX_BLOCKS                                                                      \
	((int)((L1D_SIZE_BYTES * 3 / 4) / (MR * (int)(2 * sizeof(int8x16_t) + sizeof(float)))))

typedef struct {
	float  scales[4];
	int8_t values[128];
} q8_x4_panel;

typedef struct {
	float	scales[4];
	int32_t bsum_lo[4][4];
	int32_t bsum_hi[4][4];
	int8_t	values[1024];
} q4_k_x4_panel;

#if defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
typedef struct {
	const q8_0_block *xq;
	size_t			  row_stride_blocks;
	q8_x4_panel		  panels[];
} q8_x4_input;
#endif

#define IQ4_NL_REPACKED_GROUP_BYTES                                                                \
	(IQ4_NL_REPACKED_ROWS * sizeof(uint16_t) + IQ4_NL_REPACKED_ROWS * 16)

#define IQ3_S_REPACKED_OFF_D 0

#define IQ3_S_REPACKED_OFF_SCALES (IQ3_S_REPACKED_ROWS * sizeof(uint16_t))

#define IQ3_S_REPACKED_OFF_IDX (IQ3_S_REPACKED_OFF_SCALES + IQ3_S_REPACKED_ROWS * 4)

#define IQ_MR 8
#define IQ_NR 4

typedef void (*iq_unpack_fn)(const void *b, int8_t *vals, float *sc);

static inline int tls_realloc(void **ptr, size_t elem_size, int n_elems) {
	grow_buf g = {.p = *ptr};
	*ptr	   = grow_buf_ensure(&g, elem_size * (size_t)n_elems, 0);
	return 1;
}

typedef struct {
	void **ptr;
	size_t elem_size;
} a64_cache_slot;

static int a64_cache_reserve(int *cap, int need, const a64_cache_slot *slots, int n_slots) {
	if (need <= 0)
		return 1;
	int ready = *cap >= need;
	for (int i = 0; i < n_slots; i++)
		if (!*slots[i].ptr)
			ready = 0;
	if (ready)
		return 1;
	for (int i = 0; i < n_slots; i++)
		if (!tls_realloc(slots[i].ptr, slots[i].elem_size, need))
			return 0;
	*cap = need;
	for (int i = 0; i < n_slots; i++)
		tlocal_register(slots[i].ptr);
	return 1;
}

#define A64_CACHE_SLOTS(...)                                                                       \
	(const a64_cache_slot[]){__VA_ARGS__},                                                         \
		(int)(sizeof((const a64_cache_slot[]){__VA_ARGS__}) / sizeof(a64_cache_slot))

#if defined(__ARM_FEATURE_DOTPROD)
static inline void q8_transpose_x4(const int8x16_t rows[4], int8x16_t columns[4]) {
	int32x4_t a = vzip1q_s32(vreinterpretq_s32_s8(rows[0]), vreinterpretq_s32_s8(rows[2]));
	int32x4_t b = vzip1q_s32(vreinterpretq_s32_s8(rows[1]), vreinterpretq_s32_s8(rows[3]));
	int32x4_t c = vzip2q_s32(vreinterpretq_s32_s8(rows[0]), vreinterpretq_s32_s8(rows[2]));
	int32x4_t d = vzip2q_s32(vreinterpretq_s32_s8(rows[1]), vreinterpretq_s32_s8(rows[3]));
	columns[0]	= vreinterpretq_s8_s32(vzip1q_s32(a, b));
	columns[1]	= vreinterpretq_s8_s32(vzip2q_s32(a, b));
	columns[2]	= vreinterpretq_s8_s32(vzip1q_s32(c, d));
	columns[3]	= vreinterpretq_s8_s32(vzip2q_s32(c, d));
}

static inline void q4_dot_x4_lane_rows(const int8x16_t lo[4], const int8x16_t hi[4],
									   const int8x16_t x[8], int32x4_t sums[4]) {
	for (int r = 0; r < 4; r++) {
		sums[r] = vdotq_laneq_s32(vdupq_n_s32(0), x[0], lo[r], 0);
		sums[r] = vdotq_laneq_s32(sums[r], x[1], lo[r], 1);
		sums[r] = vdotq_laneq_s32(sums[r], x[2], lo[r], 2);
		sums[r] = vdotq_laneq_s32(sums[r], x[3], lo[r], 3);
		sums[r] = vdotq_laneq_s32(sums[r], x[4], hi[r], 0);
		sums[r] = vdotq_laneq_s32(sums[r], x[5], hi[r], 1);
		sums[r] = vdotq_laneq_s32(sums[r], x[6], hi[r], 2);
		sums[r] = vdotq_laneq_s32(sums[r], x[7], hi[r], 3);
	}
}

static inline int32x4_t q4_k_dot4_lane(int32x4_t acc, const int8x16_t x[4], int8x16_t w) {
	acc = vdotq_laneq_s32(acc, x[0], w, 0);
	acc = vdotq_laneq_s32(acc, x[1], w, 1);
	acc = vdotq_laneq_s32(acc, x[2], w, 2);
	acc = vdotq_laneq_s32(acc, x[3], w, 3);
	return acc;
}

static inline void q4_rows_dot_x8_lane(const int8_t *weights, const int8x16_t x[8],
									   int32x4_t sums[4]) {
	int8x16_t w[4];
	for (int r = 0; r < 4; r++) {
		w[r]	= vld1q_s8(weights + r * 32);
		sums[r] = vdotq_laneq_s32(vdupq_n_s32(0), x[0], w[r], 0);
	}
	for (int r = 0; r < 4; r++)
		sums[r] = vdotq_laneq_s32(sums[r], x[1], w[r], 1);
	for (int r = 0; r < 4; r++)
		sums[r] = vdotq_laneq_s32(sums[r], x[2], w[r], 2);
	for (int r = 0; r < 4; r++)
		sums[r] = vdotq_laneq_s32(sums[r], x[3], w[r], 3);
	for (int r = 0; r < 4; r++) {
		w[r]	= vld1q_s8(weights + r * 32 + 16);
		sums[r] = vdotq_laneq_s32(sums[r], x[4], w[r], 0);
	}
	for (int r = 0; r < 4; r++)
		sums[r] = vdotq_laneq_s32(sums[r], x[5], w[r], 1);
	for (int r = 0; r < 4; r++)
		sums[r] = vdotq_laneq_s32(sums[r], x[6], w[r], 2);
	for (int r = 0; r < 4; r++)
		sums[r] = vdotq_laneq_s32(sums[r], x[7], w[r], 3);
}
#endif

static inline int32x4_t q4_dot_x4_sumi4(int8x16_t lo, int8x16_t hi, const int8x16_t xq_lo[4],
										const int8x16_t xq_hi[4]) {
#if defined(__ARM_FEATURE_DOTPROD)
	int32x4_t acc0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, xq_lo[0]), hi, xq_hi[0]);
	int32x4_t acc1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, xq_lo[1]), hi, xq_hi[1]);
	int32x4_t acc2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, xq_lo[2]), hi, xq_hi[2]);
	int32x4_t acc3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, xq_lo[3]), hi, xq_hi[3]);

	const int32x4_t sum01 = vpaddq_s32(acc0, acc1);
	const int32x4_t sum23 = vpaddq_s32(acc2, acc3);
	return vpaddq_s32(sum01, sum23);
#else
	int32x4_t accs[4];
	for (int c = 0; c < 4; c++)
		accs[c] = widening_dot32_s8(lo, hi, xq_lo[c], xq_hi[c]);
	const int32x4_t sum01 = vpaddq_s32(accs[0], accs[1]);
	const int32x4_t sum23 = vpaddq_s32(accs[2], accs[3]);
	return vpaddq_s32(sum01, sum23);
#endif
}

static inline int32x4_t dot16_x4(int8x16_t w, const int8x16_t x[4]) {
#if defined(__ARM_FEATURE_DOTPROD)
	int32x4_t columns[4];
	for (int c = 0; c < 4; c++)
		columns[c] = vdotq_s32(vdupq_n_s32(0), w, x[c]);
	return vpaddq_s32(vpaddq_s32(columns[0], columns[1]), vpaddq_s32(columns[2], columns[3]));
#else
	int16x8_t columns[4];
	for (int c = 0; c < 4; c++)
		columns[c] = vmlal_s8(vmull_s8(vget_low_s8(w), vget_low_s8(x[c])), vget_high_s8(w),
							  vget_high_s8(x[c]));
	return vpaddlq_s16(
		vpaddq_s16(vpaddq_s16(columns[0], columns[1]), vpaddq_s16(columns[2], columns[3])));
#endif
}

static inline int32x4_t dot16_x4_quads(int8x16_t w, const int8x16_t x[4]) {
#if defined(__ARM_FEATURE_DOTPROD)
	return dot16_x4(w, x);
#else
	int16x8_t columns[4];
	for (int c = 0; c < 4; c++)
		columns[c] = vmlal_s8(vmull_s8(vget_low_s8(w), vget_low_s8(x[c])), vget_high_s8(w),
							  vget_high_s8(x[c]));
	return vpaddq_s32(vpaddlq_s16(vpaddq_s16(columns[0], columns[1])),
					  vpaddlq_s16(vpaddq_s16(columns[2], columns[3])));
#endif
}

static inline int32x4_t iq3s_dot_x4(int8x16_t d0, int8x16_t d1, const int8_t *restrict const *q8,
									size_t at) {
#if defined(__ARM_FEATURE_DOTPROD)
	int32x4_t columns[4];
	for (int c = 0; c < 4; c++)
		columns[c] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), d0, vld1q_s8(q8[c] + at)), d1,
							   vld1q_s8(q8[c] + at + 16));
	return vpaddq_s32(vpaddq_s32(columns[0], columns[1]), vpaddq_s32(columns[2], columns[3]));
#else
	int16x8_t columns[4];
	for (int c = 0; c < 4; c++) {
		const int8x16_t x0	= vld1q_s8(q8[c] + at);
		const int8x16_t x1	= vld1q_s8(q8[c] + at + 16);
		int16x8_t		sum = vmull_s8(vget_low_s8(d0), vget_low_s8(x0));
		sum					= vmlal_s8(sum, vget_high_s8(d0), vget_high_s8(x0));
		sum					= vmlal_s8(sum, vget_low_s8(d1), vget_low_s8(x1));
		columns[c]			= vmlal_s8(sum, vget_high_s8(d1), vget_high_s8(x1));
	}
	return vpaddlq_s16(
		vpaddq_s16(vpaddq_s16(columns[0], columns[1]), vpaddq_s16(columns[2], columns[3])));
#endif
}

static inline void iq3s_pair_dot(int8x16_t d00, int8x16_t d01, int8x16_t d10, int8x16_t d11,
								 const int8_t *restrict qg0, const int8_t *restrict qg1,
								 int32x4_t *a0_out, int32x4_t *a1_out) {
#if defined(__ARM_FEATURE_DOTPROD)
	int32x4_t a0 =
		vdotq_s32(vdotq_s32(vdupq_n_s32(0), d00, vld1q_s8(qg0)), d01, vld1q_s8(qg0 + 16));
	int32x4_t a1 =
		vdotq_s32(vdotq_s32(vdupq_n_s32(0), d10, vld1q_s8(qg1)), d11, vld1q_s8(qg1 + 16));
#else
	int16x8_t p00 = vmull_s8(vget_low_s8(d00), vget_low_s8(vld1q_s8(qg0)));
	int16x8_t p01 = vmull_s8(vget_high_s8(d00), vget_high_s8(vld1q_s8(qg0)));
	int16x8_t p02 = vmull_s8(vget_low_s8(d01), vget_low_s8(vld1q_s8(qg0 + 16)));
	int16x8_t p03 = vmull_s8(vget_high_s8(d01), vget_high_s8(vld1q_s8(qg0 + 16)));
	int32x4_t a0  = vpaddlq_s16(p00);
	a0			  = vpadalq_s16(a0, p01);
	a0			  = vpadalq_s16(a0, p02);
	a0			  = vpadalq_s16(a0, p03);
	int16x8_t p10 = vmull_s8(vget_low_s8(d10), vget_low_s8(vld1q_s8(qg1)));
	int16x8_t p11 = vmull_s8(vget_high_s8(d10), vget_high_s8(vld1q_s8(qg1)));
	int16x8_t p12 = vmull_s8(vget_low_s8(d11), vget_low_s8(vld1q_s8(qg1 + 16)));
	int16x8_t p13 = vmull_s8(vget_high_s8(d11), vget_high_s8(vld1q_s8(qg1 + 16)));
	int32x4_t a1  = vpaddlq_s16(p10);
	a1			  = vpadalq_s16(a1, p11);
	a1			  = vpadalq_s16(a1, p12);
	a1			  = vpadalq_s16(a1, p13);
#endif
	*a0_out = a0;
	*a1_out = a1;
}

static inline void store_acc_row_mr_nr(const float32x4_t acc_row[MR], float *restrict y,
									   int y_row_stride, size_t i, size_t t, int nr, bool add) {
	for (int r = 0; r < MR; r += 4) {
		float32x4_t a		   = vtrn1q_f32(acc_row[r], acc_row[r + 1]);
		float32x4_t b		   = vtrn2q_f32(acc_row[r], acc_row[r + 1]);
		float32x4_t c		   = vtrn1q_f32(acc_row[r + 2], acc_row[r + 3]);
		float32x4_t d		   = vtrn2q_f32(acc_row[r + 2], acc_row[r + 3]);
		float32x4_t columns[4] = {
			vcombine_f32(vget_low_f32(a), vget_low_f32(c)),
			vcombine_f32(vget_low_f32(b), vget_low_f32(d)),
			vcombine_f32(vget_high_f32(a), vget_high_f32(c)),
			vcombine_f32(vget_high_f32(b), vget_high_f32(d)),
		};
		for (int col = 0; col < nr; col++) {
			float *dst = y + (t + col) * y_row_stride + i + r;
			if (add)
				vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), columns[col]));
			else
				vst1q_f32(dst, columns[col]);
		}
	}
}

static inline int32_t q8_0_block_sum(const int8_t *restrict p) {
	const int8x16_t a = vld1q_s8(p);
	const int8x16_t b = vld1q_s8(p + 16);
	int16x8_t		l = vmovl_s8(vget_low_s8(a));
	int16x8_t		h = vmovl_s8(vget_high_s8(a));
	int16x8_t		m = vmovl_s8(vget_low_s8(b));
	int16x8_t		n = vmovl_s8(vget_high_s8(b));
	int32x4_t		s = vpaddlq_s16(l);
	s				  = vpadalq_s16(s, h);
	s				  = vpadalq_s16(s, m);
	s				  = vpadalq_s16(s, n);
	return vaddvq_s32(s);
}

#if defined(__ARM_FEATURE_SVE)

static void matmul_q4_q8_qonly_f32_sve(const void *w, const q8_0_block *restrict xq,
									   size_t	   xq_row_stride_blocks, float *restrict y,
									   int y_row_stride, int n, int k, int m);

static void matmul_q8_0_q8_qonly_f32_sve(const void *w, const q8_0_block *restrict xq,
										 size_t		 xq_row_stride_blocks, float *restrict y,
										 int y_row_stride, int n, int k, int m);

#endif

#if defined(__ARM_FEATURE_SVE)

static inline int32_t sve_q8_0_block_dot(const q8_0_block *restrict w,
										 const q8_0_block *restrict x) {
	const uint64_t vbytes = svcntb();
	svint32_t	   part	  = svdup_n_s32(0);
	for (int off = 0; off < 32; off += (int)vbytes) {
		svbool_t pg = svwhilelt_b8_u64((uint64_t)off, 32);
		part		= svdot_s32(part, svld1_s8(pg, w->qs + off), svld1_s8(pg, x->qs + off));
	}
	return svaddv_s32(svptrue_b32(), part);
}

static inline int32_t sve_q4_q8_block_dot_raw(const q4_0_block *restrict w,
											  const q8_0_block *restrict x) {
	const uint64_t vbytes = svcntb();
	svint32_t	   part	  = svdup_n_s32(0);

	for (int off = 0; off < 16; off += (int)vbytes) {
		svbool_t  pg   = svwhilelt_b8_u64((uint64_t)off, 16);
		svuint8_t qb   = svld1_u8(pg, w->qs + off);
		svuint8_t lo   = svand_u8_z(pg, qb, svdup_n_u8(0x0F));
		svuint8_t hi   = svlsr_n_u8_z(pg, qb, 4);
		svint8_t  slo  = svsub_n_s8_x(pg, svreinterpret_s8_u8(lo), 8);
		svint8_t  shi  = svsub_n_s8_x(pg, svreinterpret_s8_u8(hi), 8);
		svbool_t  pghi = svwhilelt_b8_u64((uint64_t)(16 + off), 32);
		svint8_t  xlo  = svld1_s8(pg, x->qs + off);
		svint8_t  xhi  = svld1_s8(pghi, x->qs + 16 + off);
		part		   = svdot_s32(part, slo, xlo);
		part		   = svdot_s32(part, shi, xhi);
	}
	return svaddv_s32(svptrue_b32(), part);
}

static inline int32_t sve_q4_q8_block_dot(const q4_0_block *restrict w,
										  const q8_0_block *restrict x) {
	return sve_q4_q8_block_dot_raw(w, x);
}

#endif

void dequant_f16_row(const void *src, int n, float *dst) {
	const uint16_t *s = src;
	int				i = 0;
	for (; i + 8 <= n; i += 8) {
		const float16_t *sp = (const float16_t *)(s + i);
		float32x4_t		 lo = vcvt_f32_f16(vld1_f16(sp));
		float32x4_t		 hi = vcvt_f32_f16(vld1_f16(sp + 4));
		vst1q_f32(dst + i, lo);
		vst1q_f32(dst + i + 4, hi);
	}
	for (; i < n; i++)
		dst[i] = f16_to_f32_fast(s[i]);
}

void dequant_bf16_row(const void *src, int n, float *dst) {
	const uint16_t *s = src;
	int				i = 0;
	for (; i + 8 <= n; i += 8) {
		uint16x8_t v  = vld1q_u16(s + i);
		uint32x4_t lo = vshll_n_u16(vget_low_u16(v), 16);
		uint32x4_t hi = vshll_n_u16(vget_high_u16(v), 16);
		vst1q_f32(dst + i, vreinterpretq_f32_u32(lo));
		vst1q_f32(dst + i + 4, vreinterpretq_f32_u32(hi));
	}
	for (; i < n; i++)
		dst[i] = bf16_to_f32(s[i]);
}

typedef void (*q_unpack_fn)(const void *b, int8x16_t *lo, int8x16_t *hi);

static void dequant_qx0_row(const void *blocks, size_t n_blocks, size_t block_bytes, float *dst,
							q_unpack_fn unpack) {
	const uint8_t *b = blocks;
	for (size_t bi = 0; bi < n_blocks; bi++) {
		const uint8_t *p = b + bi * block_bytes;
		int8x16_t	   lo, hi;
		unpack(p, &lo, &hi);
		const float32x4_t d = vdupq_n_f32(f16_to_f32_fast(*(const uint16_t *)p));
		float			 *o = dst + (bi * 32);
		store_i8x16_scaled(lo, o, d);
		store_i8x16_scaled(hi, o + 16, d);
	}
}

static void dequant_qx1_row(const void *blocks, size_t n_blocks, size_t block_bytes, float *dst,
							bool has_qh) {
	const uint8_t *b = blocks;
	for (size_t bi = 0; bi < n_blocks; bi++) {
		const uint8_t *p = b + bi * block_bytes;
		int8x16_t	   lo, hi;
		if (has_qh) {
			q5_1_unpack((const q5_1_block *)p, &lo, &hi);
		} else {
			const uint8x16_t q	  = vld1q_u8(p + 4);
			const uint8x16_t mask = vdupq_n_u8(0x0F);
			lo					  = vreinterpretq_s8_u8(vandq_u8(q, mask));
			hi					  = vreinterpretq_s8_u8(vshrq_n_u8(q, 4));
		}
		const float32x4_t d = vdupq_n_f32(f16_to_f32_fast(*(const uint16_t *)p));
		const float32x4_t m = vdupq_n_f32(f16_to_f32_fast(*(const uint16_t *)(p + 2)));
		float			 *o = dst + (bi * 32);
		store_i8x16_scaled_add(lo, o, d, m);
		store_i8x16_scaled_add(hi, o + 16, d, m);
	}
}

void dequant_q4_0_row(const void *blocks, size_t n_blocks, float *dst) {
	dequant_qx0_row(blocks, n_blocks, sizeof(q4_0_block), dst, (q_unpack_fn)q4_0_unpack);
}

void dequant_q4_1_row(const void *blocks, size_t n_blocks, float *dst) {
	dequant_qx1_row(blocks, n_blocks, sizeof(q4_1_block), dst, false);
}

void dequant_q5_0_row(const void *blocks, size_t n_blocks, float *dst) {
	dequant_qx0_row(blocks, n_blocks, sizeof(q5_0_block), dst, (q_unpack_fn)q5_0_unpack);
}

void dequant_q5_1_row(const void *blocks, size_t n_blocks, float *dst) {
	dequant_qx1_row(blocks, n_blocks, sizeof(q5_1_block), dst, true);
}

static void matmul_q5_0_q8_qonly_f32_row(const void *w, const q8_0_block *restrict xq,
										 float *restrict y, int n, int k);
void matmul_iq2_xxs_q8_k_f32(const void *w, const float *restrict x, float *restrict y, int n,
							 int k, quant_scratch *qs);
void matmul_iq2_s_q8_k_f32(const void *w, const float *restrict x, float *restrict y, int n, int k,
						   quant_scratch *qs);
void matmul_iq3_xxs_q8_k_f32(const void *w, const float *restrict x, float *restrict y, int n,
							 int k, quant_scratch *qs);
void matmul_iq4_xs_q8_k_f32(const void *w, const float *restrict x, float *restrict y, int n, int k,
							quant_scratch *qs);
static inline void bf16x8_to_f32x2(const uint16_t *p, float32x4_t *o0, float32x4_t *o1);

void matmul_q5_0_q8_f32(const void *w, const float *restrict x, float *restrict y, int n, int k,
						quant_scratch *qs) {
	quant_scratch_ensure(qs, (size_t)(k / 32) * sizeof(q8_0_block));
	quantize_q8_0(x, (q8_0_block *)qs->q8_buf.p, k);
	matmul_q5_0_q8_qonly_f32_row(w, (const q8_0_block *)qs->q8_buf.p, y, n, k);
}

MK_A64_ROW_DRIVER(matmul_q5_1_q8_qonly_f32_row, q5_1_block, q8_1_block, 32, mk_a64_q5_1_acc)

static inline int q4_cached_tiles_nr(const q8_0_block *xq, size_t xq_row_stride_blocks,
									 int blocks_per_row, float *restrict y, int y_row_stride, int i,
									 int m, const int8x16_t (*lo_cache)[MR],
									 const int8x16_t (*hi_cache)[MR], const float (*d_w_cache)[MR],
									 bool unfused) {
	int t = 0;
	for (; t + 4 <= m; t += 4) {
		float32x4_t acc_row[MR];
		for (int r = 0; r < MR; r++)
			acc_row[r] = vdupq_n_f32(0.0f);

		const q8_0_block *xrow[4];
		for (int c = 0; c < 4; c++)
			xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

		for (int bi = 0; bi < blocks_per_row; bi++) {
			float	  xd[4];
			int8x16_t xq_lo[4];
			int8x16_t xq_hi[4];
			for (int c = 0; c < 4; c++) {
				xd[c]	 = f16_to_f32_fast(xrow[c][bi].d);
				xq_lo[c] = vld1q_s8(xrow[c][bi].qs);
				xq_hi[c] = vld1q_s8(xrow[c][bi].qs + 16);
			}
			const float32x4_t xd_vec = vld1q_f32(xd);

			for (int r = 0; r < MR; r++) {
				const int8x16_t lo	= lo_cache[bi][r];
				const int8x16_t hi	= hi_cache[bi][r];
				const float		d_w = d_w_cache[bi][r];

				const int32x4_t	  sumi4	 = q4_dot_x4_sumi4(lo, hi, xq_lo, xq_hi);
				const float32x4_t sumi_f = vcvtq_f32_s32(sumi4);
				if (unfused)
					acc_row[r] = vmlaq_f32(acc_row[r], vmulq_n_f32(xd_vec, d_w), sumi_f);
				else
					acc_row[r] = vfmaq_f32(acc_row[r], vmulq_n_f32(xd_vec, d_w), sumi_f);
			}
		}

		store_acc_row_mr_nr(acc_row, y, y_row_stride, i, t, 4, false);
	}
	return t;
}
#if defined(__ARM_FEATURE_MATMUL_INT8)

static void matmul_q5_1_q8_qonly_f32_i8mm(const void *w, const q8_1_block *restrict xq,
										  size_t	  xq_row_stride_blocks, float *restrict y,
										  int y_row_stride, int n, int k, int m) {
	const int		  blocks_per_row = k / 32;
	const size_t	  row_stride	 = (size_t)blocks_per_row * sizeof(q5_1_block);
	const q5_1_block *Wb			 = w;
	int				  i				 = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		const int n_bi_tiles = (m / I8MM_NR) > 0 ? blocks_per_row : 0;

		static _Thread_local int8x16_t(*lo_cache)[MR] = NULL;
		static _Thread_local int8x16_t(*hi_cache)[MR] = NULL;
		static _Thread_local float (*d_w_cache)[MR]	  = NULL;
		static _Thread_local float (*m_w_cache)[MR]	  = NULL;
		static _Thread_local int cache_cap			  = 0;

		int tile_ok = 1;
		if (n_bi_tiles > 0) {
			tile_ok = a64_cache_reserve(&cache_cap, n_bi_tiles,
										A64_CACHE_SLOTS({(void **)&lo_cache, sizeof(*lo_cache)},
														{(void **)&hi_cache, sizeof(*hi_cache)},
														{(void **)&d_w_cache, sizeof(*d_w_cache)},
														{(void **)&m_w_cache, sizeof(*m_w_cache)}));

			for (int bi = 0; tile_ok && bi < n_bi_tiles; bi++) {
				for (int r = 0; r < MR; r++)
					prefetch_ahead(row_base[r] + ((size_t)bi * sizeof(q5_1_block)),
								   sizeof(q5_1_block));
				for (int r = 0; r < MR; r++) {
					const q5_1_block *b =
						(const q5_1_block *)(row_base[r] + ((size_t)bi * sizeof(q5_1_block)));
					q5_1_unpack(b, &lo_cache[bi][r], &hi_cache[bi][r]);
					d_w_cache[bi][r] = f16_to_f32_fast(b->d);
					m_w_cache[bi][r] = f16_to_f32_fast(b->m);
				}
			}
		}

		int t = 0;
		for (; tile_ok && t + I8MM_NR <= m; t += I8MM_NR) {
			float32x4_t facc[MR / 2][I8MM_NR / 2];
			for (int p = 0; p < MR / 2; p++)
				for (int c = 0; c < I8MM_NR / 2; c++) {
					facc[p][c] = vdupq_n_f32(0.0f);
				}

			const q8_1_block *xrow[I8MM_NR];
			for (int c = 0; c < I8MM_NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				int8x16_t xq_lo[I8MM_NR];
				int8x16_t xq_hi[I8MM_NR];
				float	  xd[I8MM_NR];
				float	  xs[I8MM_NR];
				i8mm_load_x_q8_1(xrow, bi, xq_lo, xq_hi, xd, xs);

				int8x16_t bvec[I8MM_NR / 2][4];
				i8mm_make_bvec(xq_lo, xq_hi, bvec);

				for (int p = 0; p < MR / 2; p++) {
					const int8x16_t l0		= lo_cache[bi][2 * p];
					const int8x16_t l1		= lo_cache[bi][2 * p + 1];
					const int8x16_t h0		= hi_cache[bi][2 * p];
					const int8x16_t h1		= hi_cache[bi][2 * p + 1];
					const int8x16_t avec[4] = {
						vcombine_s8(vget_low_s8(l0), vget_low_s8(l1)),
						vcombine_s8(vget_high_s8(l0), vget_high_s8(l1)),
						vcombine_s8(vget_low_s8(h0), vget_low_s8(h1)),
						vcombine_s8(vget_high_s8(h0), vget_high_s8(h1)),
					};

					const float32x4_t srow = vcombine_f32(vdup_n_f32(d_w_cache[bi][2 * p]),
														  vdup_n_f32(d_w_cache[bi][2 * p + 1]));
					const float32x4_t smin = vcombine_f32(vdup_n_f32(m_w_cache[bi][2 * p]),
														  vdup_n_f32(m_w_cache[bi][2 * p + 1]));

					i8mm_accum_affine(facc[p], bvec, avec, srow, smin, xd, xs);
				}
			}

			store_i8mm_acc_2x2(facc, y, y_row_stride, i, t);
		}

		for (; t < m; t++) {
			matmul_q5_1_q8_qonly_f32_row(row_base[0], xq + ((size_t)t * xq_row_stride_blocks),
										 y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const q5_1_block *row =
			(const q5_1_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			matmul_q5_1_q8_qonly_f32_row(row, xq + ((size_t)t * xq_row_stride_blocks),
										 y + ((size_t)t * y_row_stride) + i, 1, k);
		}
	}
}
#endif

#define NR 4

void matmul_q5_1_q8_qonly_f32(const void *w, const q8_1_block *restrict xq,
							  size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
							  int n, int k, int m) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
	matmul_q5_1_q8_qonly_f32_i8mm(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m);
	return;
#endif
	const int		  blocks_per_row = k / 32;
	const size_t	  row_stride	 = (size_t)blocks_per_row * sizeof(q5_1_block);
	const q5_1_block *Wb			 = w;
	int				  i				 = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		const int n_bi_tiles = (m / NR) > 1 ? blocks_per_row : 0;

		static _Thread_local int8x16_t(*lo_cache)[MR] = NULL;
		static _Thread_local int8x16_t(*hi_cache)[MR] = NULL;
		static _Thread_local float (*d_w_cache)[MR]	  = NULL;
		static _Thread_local float (*m_w_cache)[MR]	  = NULL;
		static _Thread_local int cache_cap			  = 0;

		int tile_ok = 1;
		if (n_bi_tiles > 0) {
			tile_ok = a64_cache_reserve(&cache_cap, n_bi_tiles,
										A64_CACHE_SLOTS({(void **)&lo_cache, sizeof(*lo_cache)},
														{(void **)&hi_cache, sizeof(*hi_cache)},
														{(void **)&d_w_cache, sizeof(*d_w_cache)},
														{(void **)&m_w_cache, sizeof(*m_w_cache)}));

			for (int bi = 0; tile_ok && bi < n_bi_tiles; bi++) {
				for (int r = 0; r < MR; r++)
					prefetch_ahead(row_base[r] + ((size_t)bi * sizeof(q5_1_block)),
								   sizeof(q5_1_block));
				for (int r = 0; r < MR; r++) {
					const q5_1_block *b =
						(const q5_1_block *)(row_base[r] + ((size_t)bi * sizeof(q5_1_block)));
					q5_1_unpack(b, &lo_cache[bi][r], &hi_cache[bi][r]);
					d_w_cache[bi][r] = f16_to_f32_fast(b->d);
					m_w_cache[bi][r] = f16_to_f32_fast(b->m);
				}
			}
		}

		int t = 0;
		for (; tile_ok && n_bi_tiles > 0 && t + NR <= m; t += NR) {
			float32x4_t acc_row[MR];
			for (int r = 0; r < MR; r++)
				acc_row[r] = vdupq_n_f32(0.0f);

			const q8_1_block *xrow[NR];
			for (int c = 0; c < NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				float	  xd[NR];
				float	  xs[NR];
				int8x16_t xq_lo[NR];
				int8x16_t xq_hi[NR];
				for (int c = 0; c < NR; c++) {
					xd[c]	 = f16_to_f32_fast(xrow[c][bi].d);
					xs[c]	 = f16_to_f32_fast(xrow[c][bi].s);
					xq_lo[c] = vld1q_s8(xrow[c][bi].qs);
					xq_hi[c] = vld1q_s8(xrow[c][bi].qs + 16);
				}
				const float32x4_t xd_vec = vld1q_f32(xd);
				const float32x4_t xs_vec = vld1q_f32(xs);

				for (int r = 0; r < MR; r++) {
					const int8x16_t lo	= lo_cache[bi][r];
					const int8x16_t hi	= hi_cache[bi][r];
					const float		d_w = d_w_cache[bi][r];
					const float		m_w = m_w_cache[bi][r];

					const int32x4_t sumi4 = q4_dot_x4_sumi4(lo, hi, xq_lo, xq_hi);

					const float32x4_t sumi_f = vcvtq_f32_s32(sumi4);
					acc_row[r]				 = vfmaq_n_f32(acc_row[r], xs_vec, m_w);
					acc_row[r] = vfmaq_f32(acc_row[r], vmulq_n_f32(xd_vec, d_w), sumi_f);
				}
			}

			for (int r = 0; r < MR; r++) {
				float32x4_t total = acc_row[r];
				float		tmp[4];
				vst1q_f32(tmp, total);
				for (int c = 0; c < NR; c++)
					y[((size_t)(t + c) * y_row_stride) + (i + r)] = tmp[c];
			}
		}

		for (; t < m; t++) {
			matmul_q5_1_q8_qonly_f32_row(row_base[0], xq + ((size_t)t * xq_row_stride_blocks),
										 y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const q5_1_block *row =
			(const q5_1_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			const q8_1_block *xrow = xq + ((size_t)t * xq_row_stride_blocks);
			int8x16_t		  lo, hi;
			float			  sumf = 0.0f;
			for (int bi = 0; bi < blocks_per_row; bi++) {
				q5_1_unpack(&row[bi], &lo, &hi);
				const int8x16_t xlo	 = vld1q_s8(xrow[bi].qs);
				const int8x16_t xhi	 = vld1q_s8(xrow[bi].qs + 16);
				const int32_t	sumi = vaddvq_s32(q5_dot(lo, hi, xlo, xhi));
				const float		d	 = f16_to_f32_fast(row[bi].d) * f16_to_f32_fast(xrow[bi].d);
				sumf = fmaf(d, (float)sumi,
							fmaf(f16_to_f32_fast(row[bi].m), f16_to_f32_fast(xrow[bi].s), sumf));
			}
			y[((size_t)t * y_row_stride) + i] = sumf;
		}
	}
}

#undef NR

void matmul_q5_1_q8_f32(const void *w, const float *restrict x, float *restrict y, int n, int k,
						quant_scratch *qs) {
	quant_scratch_ensure(qs, (size_t)(k / 32) * sizeof(q8_1_block));
	quantize_q8_1(x, qs->q8_buf.p, k);
	matmul_q5_1_q8_qonly_f32_row(w, (const q8_1_block *)qs->q8_buf.p, y, n, k);
}

static void matmul_q5_0_q8_qonly_f32_row(const void *w, const q8_0_block *restrict xq,
										 float *restrict y, int n, int k);

static void matmul_q4_1_repacked_q8_qonly_f32_rows_range(const void *w,
														 const q8_1_block *restrict xq,
														 float *restrict y, int row_begin,
														 int row_end, int k) {
	const int	   bpr		  = k / 32;
	const size_t   row_stride = (size_t)bpr * sizeof(q4_1_block);
	const uint8_t *Wb		  = w;
	int			   i		  = 0;
	for (; i + 8 <= row_end; i += 8) {
		const uint8_t *group  = Wb + (size_t)i * row_stride;
		float32x4_t	   acc_lo = vdupq_n_f32(0.0f), acc_hi = vdupq_n_f32(0.0f);
		int			   bi = 0;
		for (; bi + 1 < bpr; bi += 2) {
			const uint8_t *blk0 = group + (size_t)bi * Q4_1_REPACKED_GROUP_BYTES;
			const uint8_t *blk1 = blk0 + Q4_1_REPACKED_GROUP_BYTES;

			prefetch_ahead(blk0, 2 * Q4_1_REPACKED_GROUP_BYTES);

			q4_1_rp_block_accum(blk0, f16_to_f32_fast(xq[bi].d), f16_to_f32_fast(xq[bi].s),
								xq[bi].qs, &acc_lo, &acc_hi);
			q4_1_rp_block_accum(blk1, f16_to_f32_fast(xq[bi + 1].d), f16_to_f32_fast(xq[bi + 1].s),
								xq[bi + 1].qs, &acc_lo, &acc_hi);
		}
		for (; bi < bpr; bi++)
			q4_1_rp_block_accum(group + (size_t)bi * Q4_1_REPACKED_GROUP_BYTES,
								f16_to_f32_fast(xq[bi].d), f16_to_f32_fast(xq[bi].s), xq[bi].qs,
								&acc_lo, &acc_hi);
		float tmp[8];
		vst1q_f32(tmp, acc_lo);
		vst1q_f32(tmp + 4, acc_hi);
		for (int r = 0; r < 8; r++) {
			int row = i + r;
			if (row >= row_begin && row < row_end)
				y[row] = tmp[r];
		}
	}
	for (int row = i; row < row_end; row++) {
		const uint8_t *group = Wb + (size_t)(row / 8) * bpr * Q4_1_REPACKED_GROUP_BYTES;
		int			   r	 = row % 8;
		float		   sumf	 = 0.0f;
		for (int bi = 0; bi < bpr; bi++) {
			const uint8_t  *dblk  = group + (size_t)bi * Q4_1_REPACKED_GROUP_BYTES;
			const uint16_t *dd	  = (const uint16_t *)(dblk + Q4_1_REPACKED_OFF_D);
			const uint16_t *dm	  = (const uint16_t *)(dblk + Q4_1_REPACKED_OFF_M);
			const uint8_t  *qs	  = dblk + Q4_1_REPACKED_OFF_QS + (size_t)r * 16;
			const int8_t   *xq8	  = xq[bi].qs;
			int32_t			sumi0 = 0, sumi1 = 0;
			for (int j = 0; j < 16; j++) {
				sumi0 += (int32_t)(qs[j] & 0xF) * (int32_t)xq8[j];
				sumi1 += (int32_t)(qs[j] >> 4) * (int32_t)xq8[j + 16];
			}
			sumf = fmaf(f16_to_f32(dd[r]) * f16_to_f32(xq[bi].d), (float)(sumi0 + sumi1),
						fmaf(f16_to_f32(dm[r]), f16_to_f32(xq[bi].s), sumf));
		}
		y[row] = sumf;
	}
}

static void matmul_q5_0_repacked_q8_qonly_f32_rows_range(const void *w,
														 const q8_0_block *restrict xq,
														 float *restrict y, int row_begin,
														 int row_end, int k) {
	const int	   bpr		  = k / 32;
	const size_t   row_stride = (size_t)bpr * sizeof(q5_0_block);
	const uint8_t *Wb		  = w;
	int			   i		  = 0;
	for (; i + 8 <= row_end; i += 8) {
		const uint8_t *group  = Wb + (size_t)i * row_stride;
		float32x4_t	   acc_lo = vdupq_n_f32(0.0f), acc_hi = vdupq_n_f32(0.0f);
		int			   bi = 0;
		for (; bi + 1 < bpr; bi += 2) {
			const uint8_t *blk0 = group + (size_t)bi * Q5_0_REPACKED_GROUP_BYTES;
			const uint8_t *blk1 = blk0 + Q5_0_REPACKED_GROUP_BYTES;

			prefetch_ahead(blk0, 2 * Q5_0_REPACKED_GROUP_BYTES);

			q5_0_rp_block_accum(blk0, f16_to_f32_fast(xq[bi].d), xq[bi].qs, &acc_lo, &acc_hi);
			q5_0_rp_block_accum(blk1, f16_to_f32_fast(xq[bi + 1].d), xq[bi + 1].qs, &acc_lo,
								&acc_hi);
		}
		for (; bi < bpr; bi++)
			q5_0_rp_block_accum(group + (size_t)bi * Q5_0_REPACKED_GROUP_BYTES,
								f16_to_f32_fast(xq[bi].d), xq[bi].qs, &acc_lo, &acc_hi);
		float tmp[8];
		vst1q_f32(tmp, acc_lo);
		vst1q_f32(tmp + 4, acc_hi);
		for (int r = 0; r < 8; r++) {
			int row = i + r;
			if (row >= row_begin && row < row_end)
				y[row] = tmp[r];
		}
	}
	for (int row = i; row < row_end; row++) {
		const uint8_t *group = Wb + (size_t)(row / 8) * bpr * Q5_0_REPACKED_GROUP_BYTES;
		int			   r	 = row % 8;
		float		   sumf	 = 0.0f;
		for (int bi = 0; bi < bpr; bi++) {
			const uint8_t  *dblk = group + (size_t)bi * Q5_0_REPACKED_GROUP_BYTES;
			const uint16_t *dd	 = (const uint16_t *)(dblk + Q5_0_REPACKED_OFF_D);
			const uint8_t  *dqh	 = dblk + Q5_0_REPACKED_OFF_QH + (size_t)r * 4;
			const uint8_t  *qs	 = dblk + Q5_0_REPACKED_OFF_QS + (size_t)r * 16;
			uint32_t		qh;
			memcpy(&qh, dqh, 4);
			const int8_t *xq8	= xq[bi].qs;
			int32_t		  sumi0 = 0, sumi1 = 0;
			for (int j = 0; j < 16; j++) {
				int lo = (qs[j] & 0xF) | ((int)((qh >> j) & 1) << 4);
				int hi = (qs[j] >> 4) | ((int)((qh >> (j + 16)) & 1) << 4);
				sumi0 += (lo - 16) * (int32_t)xq8[j];
				sumi1 += (hi - 16) * (int32_t)xq8[j + 16];
			}
			sumf = fmaf(f16_to_f32(dd[r]) * f16_to_f32(xq[bi].d), (float)(sumi0 + sumi1), sumf);
		}
		y[row] = sumf;
	}
}

static void matmul_q5_1_repacked_q8_qonly_f32_rows_range(const void *w,
														 const q8_1_block *restrict xq,
														 float *restrict y, int row_begin,
														 int row_end, int k) {
	const int	   bpr		  = k / 32;
	const size_t   row_stride = (size_t)bpr * sizeof(q5_1_block);
	const uint8_t *Wb		  = w;
	int			   i		  = 0;
	for (; i + 8 <= row_end; i += 8) {
		const uint8_t *group  = Wb + (size_t)i * row_stride;
		float32x4_t	   acc_lo = vdupq_n_f32(0.0f), acc_hi = vdupq_n_f32(0.0f);
		int			   bi = 0;
		for (; bi + 1 < bpr; bi += 2) {
			const uint8_t *blk0 = group + (size_t)bi * Q5_1_REPACKED_GROUP_BYTES;
			const uint8_t *blk1 = blk0 + Q5_1_REPACKED_GROUP_BYTES;

			prefetch_ahead(blk0, 2 * Q5_1_REPACKED_GROUP_BYTES);

			q5_1_rp_block_accum(blk0, f16_to_f32_fast(xq[bi].d), f16_to_f32_fast(xq[bi].s),
								xq[bi].qs, &acc_lo, &acc_hi);
			q5_1_rp_block_accum(blk1, f16_to_f32_fast(xq[bi + 1].d), f16_to_f32_fast(xq[bi + 1].s),
								xq[bi + 1].qs, &acc_lo, &acc_hi);
		}
		for (; bi < bpr; bi++)
			q5_1_rp_block_accum(group + (size_t)bi * Q5_1_REPACKED_GROUP_BYTES,
								f16_to_f32_fast(xq[bi].d), f16_to_f32_fast(xq[bi].s), xq[bi].qs,
								&acc_lo, &acc_hi);
		float tmp[8];
		vst1q_f32(tmp, acc_lo);
		vst1q_f32(tmp + 4, acc_hi);
		for (int r = 0; r < 8; r++) {
			int row = i + r;
			if (row >= row_begin && row < row_end)
				y[row] = tmp[r];
		}
	}
	for (int row = i; row < row_end; row++) {
		const uint8_t *group = Wb + (size_t)(row / 8) * bpr * Q5_1_REPACKED_GROUP_BYTES;
		int			   r	 = row % 8;
		float		   sumf	 = 0.0f;
		for (int bi = 0; bi < bpr; bi++) {
			const uint8_t  *dblk = group + (size_t)bi * Q5_1_REPACKED_GROUP_BYTES;
			const uint16_t *dd	 = (const uint16_t *)(dblk + Q5_1_REPACKED_OFF_D);
			const uint16_t *dm	 = (const uint16_t *)(dblk + Q5_1_REPACKED_OFF_M);
			const uint8_t  *dqh	 = dblk + Q5_1_REPACKED_OFF_QH + (size_t)r * 4;
			const uint8_t  *qs	 = dblk + Q5_1_REPACKED_OFF_QS + (size_t)r * 16;
			uint32_t		qh;
			memcpy(&qh, dqh, 4);
			const int8_t *xq8	= xq[bi].qs;
			int32_t		  sumi0 = 0, sumi1 = 0;
			for (int j = 0; j < 16; j++) {
				int lo = (qs[j] & 0xF) | ((int)((qh >> j) & 1) << 4);
				int hi = (qs[j] >> 4) | ((int)((qh >> (j + 16)) & 1) << 4);
				sumi0 += lo * (int32_t)xq8[j];
				sumi1 += hi * (int32_t)xq8[j + 16];
			}
			sumf = fmaf(f16_to_f32(dd[r]) * f16_to_f32(xq[bi].d), (float)(sumi0 + sumi1),
						fmaf(f16_to_f32(dm[r]), f16_to_f32(xq[bi].s), sumf));
		}
		y[row] = sumf;
	}
}

typedef struct {
	size_t group_bytes;
	size_t native_bytes;
	size_t off_d;
	size_t off_m;
	size_t xq_block_bytes;
	size_t xq_qs_off;
	int	   has_m;
	int	   xq_has_s;
	int	   corr_scale;
	bool   unfused;
	void (*decode)(const uint8_t *, int8x16_t[8], int8x16_t[8]);
} rp_panel_desc;

typedef struct {
	int8x16_t *lo;
	int8x16_t *hi;
	float	  *d_w;
	float	  *m_w;
	int		   cap;
} rp_panel_cache;

static int rp_panel_cache_reserve(rp_panel_cache *c, int bpr) {
	if (c->cap >= bpr && c->lo && c->hi && c->d_w && c->m_w)
		return 1;
	if (!c->lo || !c->hi || !c->d_w || !c->m_w)
		c->cap = 0;
	if (!tls_realloc((void **)&c->lo, sizeof(int8x16_t) * 8, bpr) ||
		!tls_realloc((void **)&c->hi, sizeof(int8x16_t) * 8, bpr) ||
		!tls_realloc((void **)&c->d_w, sizeof(float) * 8, bpr) ||
		!tls_realloc((void **)&c->m_w, sizeof(float) * 8, bpr))
		return 0;
	c->cap = bpr;
	tlocal_register((void **)&c->lo);
	tlocal_register((void **)&c->hi);
	tlocal_register((void **)&c->d_w);
	tlocal_register((void **)&c->m_w);
	return 1;
}

static void rp_panel_cache_fill(const rp_panel_desc *d, const uint8_t *group, int block_begin,
								int block_count, rp_panel_cache *c) {
	for (int bi = 0; bi < block_count; bi++) {
		const uint8_t *blk = group + (size_t)(block_begin + bi) * d->group_bytes;
		int8x16_t	  *lo  = c->lo + (size_t)bi * 8;
		int8x16_t	  *hi  = c->hi + (size_t)bi * 8;
		d->decode(blk, lo, hi);
		const uint16_t *dp = (const uint16_t *)(blk + d->off_d);
		float		   *dw = c->d_w + (size_t)bi * 8;
		for (int r = 0; r < 8; r++)
			dw[r] = f16_to_f32_fast(dp[r]);
		if (d->has_m) {
			const uint16_t *mp = (const uint16_t *)(blk + d->off_m);
			float		   *mw = c->m_w + (size_t)bi * 8;
			for (int r = 0; r < 8; r++)
				mw[r] = f16_to_f32_fast(mp[r]);
		}
	}
}

#if !defined(__ARM_FEATURE_DOTPROD)
static inline int16x8_t narrow_column_products(int8x16_t lo, int8x16_t hi, int8x16_t xlo,
											   int8x16_t xhi) {
	int16x8_t p = vmull_s8(vget_low_s8(lo), vget_low_s8(xlo));
	p			= vmlal_s8(p, vget_high_s8(lo), vget_high_s8(xlo));
	p			= vmlal_s8(p, vget_low_s8(hi), vget_low_s8(xhi));
	return vmlal_s8(p, vget_high_s8(hi), vget_high_s8(xhi));
}
#endif

static inline int32x4_t narrow_dot_x4_sumi4(int8x16_t lo, int8x16_t hi, const int8x16_t xq_lo[4],
											const int8x16_t xq_hi[4]) {
#if defined(__ARM_FEATURE_DOTPROD)
	return q4_dot_x4_sumi4(lo, hi, xq_lo, xq_hi);
#else
	const int16x8_t columns01 = vpaddq_s16(narrow_column_products(lo, hi, xq_lo[0], xq_hi[0]),
										   narrow_column_products(lo, hi, xq_lo[1], xq_hi[1]));
	const int16x8_t columns23 = vpaddq_s16(narrow_column_products(lo, hi, xq_lo[2], xq_hi[2]),
										   narrow_column_products(lo, hi, xq_lo[3], xq_hi[3]));
	return vpaddlq_s16(vpaddq_s16(columns01, columns23));
#endif
}

static inline __attribute__((always_inline)) void
rp_panel_group4_impl(const rp_panel_desc *d, const rp_panel_cache *c, const uint8_t *xq,
					 size_t xq_stride_bytes, float *restrict y, int y_stride, int bpr, bool add,
					 bool has_m, bool xq_has_s, int corr_scale, bool narrow) {
	float32x4_t acc_row[8];
	for (int r = 0; r < 8; r++)
		acc_row[r] = vdupq_n_f32(0.0f);

	for (int bi = 0; bi < bpr; bi++) {
		if (bi + 1 < bpr) {
			for (int cc = 0; cc < 4; cc++)
				__builtin_prefetch(
					xq + (size_t)cc * xq_stride_bytes + (size_t)(bi + 1) * d->xq_block_bytes, 0, 3);
			__builtin_prefetch(c->lo + (size_t)(bi + 1) * 8, 0, 3);
			__builtin_prefetch(c->lo + (size_t)(bi + 1) * 8 + 4, 0, 3);
			__builtin_prefetch(c->hi + (size_t)(bi + 1) * 8, 0, 3);
			__builtin_prefetch(c->hi + (size_t)(bi + 1) * 8 + 4, 0, 3);
			__builtin_prefetch(c->d_w + (size_t)(bi + 1) * 8, 0, 3);
			if (c->m_w)
				__builtin_prefetch(c->m_w + (size_t)(bi + 1) * 8, 0, 3);
		}
		int8x16_t xql[4], xqh[4];
		float	  xd[4], xs[4];
		for (int cc = 0; cc < 4; cc++) {
			const uint8_t *xb = xq + (size_t)cc * xq_stride_bytes + (size_t)bi * d->xq_block_bytes;
			xd[cc]			  = f16_to_f32_fast(*(const uint16_t *)xb);
			xs[cc]			  = xq_has_s ? f16_to_f32_fast(*(const uint16_t *)(xb + 2)) : 0.0f;
			xql[cc]			  = vld1q_s8((const int8_t *)(xb + d->xq_qs_off));
			xqh[cc]			  = vld1q_s8((const int8_t *)(xb + d->xq_qs_off + 16));
		}
		int32x4_t corr4 = vdupq_n_s32(0);
		if (corr_scale) {
			int32_t corr[4];
			for (int cc = 0; cc < 4; cc++)
				corr[cc] =
					((int32_t)vaddlvq_s8(xql[cc]) + (int32_t)vaddlvq_s8(xqh[cc])) * corr_scale;
			corr4 = vld1q_s32(corr);
		}
		const float32x4_t xd_vec = vld1q_f32(xd);
		const float32x4_t xs_vec = vld1q_f32(xs);
#if defined(__ARM_FEATURE_DOTPROD)
		int8x16_t lane_x[8];
		q8_transpose_x4(xql, lane_x);
		q8_transpose_x4(xqh, lane_x + 4);
		for (int r = 0; r < 8; r += 4) {
			int32x4_t	 sums[4];
			const float *dw = c->d_w + (size_t)bi * 8 + r;
			const float *mw = has_m ? c->m_w + (size_t)bi * 8 + r : NULL;
			q4_dot_x4_lane_rows(c->lo + (size_t)bi * 8 + r, c->hi + (size_t)bi * 8 + r, lane_x,
								sums);
			for (int rr = 0; rr < 4; rr++) {
				int32x4_t sumi4 = sums[rr];
				if (corr_scale)
					sumi4 = vsubq_s32(sumi4, corr4);
				if (has_m)
					acc_row[r + rr] = vfmaq_n_f32(acc_row[r + rr], xs_vec, mw[rr]);
				if (d->unfused)
					acc_row[r + rr] = vmlaq_f32(acc_row[r + rr], vmulq_n_f32(xd_vec, dw[rr]),
												vcvtq_f32_s32(sumi4));
				else
					acc_row[r + rr] = vfmaq_f32(acc_row[r + rr], vmulq_n_f32(xd_vec, dw[rr]),
												vcvtq_f32_s32(sumi4));
			}
		}
#else
		for (int r = 0; r < 8; r++) {
			const int8x16_t lo = c->lo[(size_t)bi * 8 + r];
			const int8x16_t hi = c->hi[(size_t)bi * 8 + r];
			int32x4_t		sumi4 =
				narrow ? narrow_dot_x4_sumi4(lo, hi, xql, xqh) : q4_dot_x4_sumi4(lo, hi, xql, xqh);
			if (corr_scale)
				sumi4 = vsubq_s32(sumi4, corr4);
			if (has_m)
				acc_row[r] = vfmaq_n_f32(acc_row[r], xs_vec, c->m_w[(size_t)bi * 8 + r]);
			if (d->unfused)
				acc_row[r] = vmlaq_f32(acc_row[r], vmulq_n_f32(xd_vec, c->d_w[(size_t)bi * 8 + r]),
									   vcvtq_f32_s32(sumi4));
			else
				acc_row[r] = vfmaq_f32(acc_row[r], vmulq_n_f32(xd_vec, c->d_w[(size_t)bi * 8 + r]),
									   vcvtq_f32_s32(sumi4));
		}
#endif
	}
	store_acc_row_mr_nr(acc_row, y, y_stride, 0, 0, 4, add);
}

static void rp_panel_group4_plain(const rp_panel_desc *d, const rp_panel_cache *c,
								  const uint8_t *xq, size_t xq_stride_bytes, float *restrict y,
								  int y_stride, int bpr, bool add) {
	rp_panel_group4_impl(d, c, xq, xq_stride_bytes, y, y_stride, bpr, add, false, false, false,
						 false);
}

static void rp_panel_group4_affine(const rp_panel_desc *d, const rp_panel_cache *c,
								   const uint8_t *xq, size_t xq_stride_bytes, float *restrict y,
								   int y_stride, int bpr, bool add) {
	rp_panel_group4_impl(d, c, xq, xq_stride_bytes, y, y_stride, bpr, add, true, true, false,
						 false);
}

static void rp_panel_group4_generic(const rp_panel_desc *d, const rp_panel_cache *c,
									const uint8_t *xq, size_t xq_stride_bytes, float *restrict y,
									int y_stride, int bpr, bool add) {
	rp_panel_group4_impl(d, c, xq, xq_stride_bytes, y, y_stride, bpr, add, d->has_m, d->xq_has_s,
						 d->corr_scale, false);
}

static void rp_panel_group4_plain_narrow(const rp_panel_desc *d, const rp_panel_cache *c,
										 const uint8_t *xq, size_t xq_stride_bytes,
										 float *restrict y, int y_stride, int bpr, bool add) {
	rp_panel_group4_impl(d, c, xq, xq_stride_bytes, y, y_stride, bpr, add, false, false, false,
						 true);
}

static void rp_panel_group4_affine_narrow(const rp_panel_desc *d, const rp_panel_cache *c,
										  const uint8_t *xq, size_t xq_stride_bytes,
										  float *restrict y, int y_stride, int bpr, bool add) {
	rp_panel_group4_impl(d, c, xq, xq_stride_bytes, y, y_stride, bpr, add, true, true, false, true);
}

#if !defined(__ARM_FEATURE_DOTPROD)

#define RP_ASM_COLUMN_PRODUCTS(op, lanes)                                                          \
	op " v8.8h, v27." lanes ", v0." lanes "\n\t" op " v12.8h, v28." lanes ", v1." lanes "\n\t" op  \
	   " v9.8h, v27." lanes ", v2." lanes "\n\t" op " v13.8h, v28." lanes ", v3." lanes "\n\t" op  \
	   " v10.8h, v27." lanes ", v4." lanes "\n\t" op " v14.8h, v28." lanes ", v5." lanes "\n\t" op \
	   " v11.8h, v27." lanes ", v6." lanes "\n\t" op " v15.8h, v28." lanes ", v7." lanes "\n\t"

#define RP_ASM_ROW_PRODUCTS                                                                        \
	"ldr q27, [%[lo]], #16\n\t"                                                                    \
	"ldr q28, [%[hi]], #16\n\t" RP_ASM_COLUMN_PRODUCTS("smull", "8b")                              \
		RP_ASM_COLUMN_PRODUCTS("smlal2", "16b")

#define RP_ASM_UNFUSED_ROW(acc, scale)                                                             \
	RP_ASM_ROW_PRODUCTS                                                                            \
	"saddlp v8.4s, v8.8h\n\t"                                                                      \
	"saddlp v9.4s, v9.8h\n\t"                                                                      \
	"saddlp v10.4s, v10.8h\n\t"                                                                    \
	"saddlp v11.4s, v11.8h\n\t"                                                                    \
	"sadalp v8.4s, v12.8h\n\t"                                                                     \
	"sadalp v9.4s, v13.8h\n\t"                                                                     \
	"sadalp v10.4s, v14.8h\n\t"                                                                    \
	"sadalp v11.4s, v15.8h\n\t"                                                                    \
	"addp v8.4s, v8.4s, v9.4s\n\t"                                                                 \
	"addp v10.4s, v10.4s, v11.4s\n\t"                                                              \
	"fmul v29.4s, v24.4s, " scale "\n\t"                                                           \
	"addp v8.4s, v8.4s, v10.4s\n\t"                                                                \
	"scvtf v8.4s, v8.4s\n\t"                                                                       \
	"fmul v8.4s, v8.4s, v29.4s\n\t"                                                                \
	"fadd " acc ".4s, " acc ".4s, v8.4s\n\t"

#define RP_ASM_NARROW_FUSED_ROW(acc, scale)                                                        \
	RP_ASM_ROW_PRODUCTS                                                                            \
	"add v8.8h, v8.8h, v12.8h\n\t"                                                                 \
	"add v9.8h, v9.8h, v13.8h\n\t"                                                                 \
	"add v10.8h, v10.8h, v14.8h\n\t"                                                               \
	"add v11.8h, v11.8h, v15.8h\n\t"                                                               \
	"addp v8.8h, v8.8h, v9.8h\n\t"                                                                 \
	"addp v10.8h, v10.8h, v11.8h\n\t"                                                              \
	"fmul v29.4s, v24.4s, " scale "\n\t"                                                           \
	"addp v8.8h, v8.8h, v10.8h\n\t"                                                                \
	"saddlp v8.4s, v8.8h\n\t"                                                                      \
	"scvtf v8.4s, v8.4s\n\t"                                                                       \
	"fmla " acc ".4s, v8.4s, v29.4s\n\t"

#define RP_ASM_LOAD_COLUMN(lane, pointer, low, high)                                               \
	"ld1 {v24.h}[" lane "], [%[" pointer "]], #2\n\t"                                              \
	"ldp " low ", " high ", [%[" pointer "]], #32\n\t"

_Static_assert(sizeof(q8_0_block) == 34 && offsetof(q8_0_block, qs) == 2,
			   "rp_panel_group4_unfused_asm assumes a packed q8_0_block");

#define DEFINE_RP_GROUP4_ASM(name, ROW)                                                            \
	static void name(const rp_panel_desc *d, const rp_panel_cache *c, const uint8_t *xq,           \
					 size_t xq_stride_bytes, float *restrict y, int y_stride, int bpr, bool add) { \
		(void)d;                                                                                   \
		float32x4_t		 acc_row[8];                                                               \
		const int8x16_t *lo		   = c->lo;                                                        \
		const int8x16_t *hi		   = c->hi;                                                        \
		const float		*d_w	   = c->d_w;                                                       \
		const uint8_t	*x0		   = xq;                                                           \
		const uint8_t	*x1		   = x0 + xq_stride_bytes;                                         \
		const uint8_t	*x2		   = x1 + xq_stride_bytes;                                         \
		const uint8_t	*x3		   = x2 + xq_stride_bytes;                                         \
		long			 remaining = bpr;                                                          \
		__asm__ volatile(                                                                          \
			"movi v16.4s, #0\n\t"                                                                  \
			"movi v17.4s, #0\n\t"                                                                  \
			"movi v18.4s, #0\n\t"                                                                  \
			"movi v19.4s, #0\n\t"                                                                  \
			"movi v20.4s, #0\n\t"                                                                  \
			"movi v21.4s, #0\n\t"                                                                  \
			"movi v22.4s, #0\n\t"                                                                  \
			"movi v23.4s, #0\n\t"                                                                  \
			"1:\n\t" RP_ASM_LOAD_COLUMN("0", "x0", "q0", "q1") RP_ASM_LOAD_COLUMN("1", "x1", "q2", \
																				  "q3")            \
				RP_ASM_LOAD_COLUMN("2", "x2", "q4", "q5") RP_ASM_LOAD_COLUMN(                      \
					"3", "x3", "q6",                                                               \
					"q7") "ldp q25, q26, [%[d_w]], #32\n\t"                                        \
						  "fcvtl v24.4s, v24.4h\n\t"                                               \
						  "prfm pldl1keep, [%[lo], #128]\n\t"                                      \
						  "prfm pldl1keep, [%[hi], #128]\n\t" ROW("v16", "v25.s[0]") ROW(          \
							  "v17", "v25.s[1]") ROW("v18", "v25.s[2]") ROW("v19", "v25.s[3]")     \
							  ROW("v20", "v26.s[0]") ROW("v21", "v26.s[1]") ROW("v22", "v26.s[2]") \
								  ROW("v23", "v26.s[3]") "subs %[remaining], %[remaining], #1\n\t" \
														 "b.ne 1b\n\t"                             \
														 "stp q16, q17, [%[acc_row]]\n\t"          \
														 "stp q18, q19, [%[acc_row], #32]\n\t"     \
														 "stp q20, q21, [%[acc_row], #64]\n\t"     \
														 "stp q22, q23, [%[acc_row], #96]\n\t"     \
			: [lo] "+r"(lo), [hi] "+r"(hi), [d_w] "+r"(d_w), [x0] "+r"(x0), [x1] "+r"(x1),         \
			  [x2] "+r"(x2), [x3] "+r"(x3), [remaining] "+r"(remaining)                            \
			: [acc_row] "r"(acc_row)                                                               \
			: "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",   \
			  "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22",  \
			  "v23", "v24", "v25", "v26", "v27", "v28", "v29");                                    \
		store_acc_row_mr_nr(acc_row, y, y_stride, 0, 0, 4, add);                                   \
	}

DEFINE_RP_GROUP4_ASM(rp_panel_group4_unfused_asm, RP_ASM_UNFUSED_ROW)
DEFINE_RP_GROUP4_ASM(rp_panel_group4_narrow_fused_asm, RP_ASM_NARROW_FUSED_ROW)
#endif

static inline __attribute__((always_inline)) void
rp_panel_cols_impl(const rp_panel_desc *d, const rp_panel_cache *c, const uint8_t *xq,
				   size_t xq_stride_bytes, float *restrict y, int y_stride, int bpr, int m,
				   bool add, bool has_m, bool xq_has_s, int corr_scale) {
	for (int t = 0; t < m; t++) {
		float32x4_t alo = vdupq_n_f32(0.0f), ahi = vdupq_n_f32(0.0f);
		for (int bi = 0; bi < bpr; bi++) {
			const int8x16_t *lo = c->lo + (size_t)bi * 8;
			const int8x16_t *hi = c->hi + (size_t)bi * 8;
			const float		*dw = c->d_w + (size_t)bi * 8;
			const float		*mw = has_m ? c->m_w + (size_t)bi * 8 : NULL;
			const uint8_t	*xb = xq + (size_t)t * xq_stride_bytes + (size_t)bi * d->xq_block_bytes;
			float			 dx = f16_to_f32_fast(*(const uint16_t *)xb);
			float			 sx = xq_has_s ? f16_to_f32_fast(*(const uint16_t *)(xb + 2)) : 0.0f;
			rp_compute_col_cached(lo, hi, dw, mw, (const int8_t *)(xb + d->xq_qs_off), dx, sx,
								  has_m, corr_scale, d->unfused, &alo, &ahi);
		}
		float *yc = y + (size_t)t * y_stride;
		if (add) {
			vst1q_f32(yc, vaddq_f32(vld1q_f32(yc), alo));
			vst1q_f32(yc + 4, vaddq_f32(vld1q_f32(yc + 4), ahi));
		} else {
			vst1q_f32(yc, alo);
			vst1q_f32(yc + 4, ahi);
		}
	}
}

static void rp_panel_cols_plain(const rp_panel_desc *d, const rp_panel_cache *c, const uint8_t *xq,
								size_t xq_stride_bytes, float *restrict y, int y_stride, int bpr,
								int m, bool add) {
	rp_panel_cols_impl(d, c, xq, xq_stride_bytes, y, y_stride, bpr, m, add, false, false, false);
}

static void rp_panel_cols_affine(const rp_panel_desc *d, const rp_panel_cache *c, const uint8_t *xq,
								 size_t xq_stride_bytes, float *restrict y, int y_stride, int bpr,
								 int m, bool add) {
	rp_panel_cols_impl(d, c, xq, xq_stride_bytes, y, y_stride, bpr, m, add, true, true, false);
}

static void rp_panel_cols_generic(const rp_panel_desc *d, const rp_panel_cache *c,
								  const uint8_t *xq, size_t xq_stride_bytes, float *restrict y,
								  int y_stride, int bpr, int m, bool add) {
	rp_panel_cols_impl(d, c, xq, xq_stride_bytes, y, y_stride, bpr, m, add, d->has_m, d->xq_has_s,
					   d->corr_scale);
}

typedef void (*rp_group4_fn)(const rp_panel_desc *, const rp_panel_cache *, const uint8_t *, size_t,
							 float *restrict, int, int, bool);
typedef void (*rp_cols_fn)(const rp_panel_desc *, const rp_panel_cache *, const uint8_t *, size_t,
						   float *restrict, int, int, int, bool);

static void rp_panel_group(const rp_panel_desc *d, const rp_panel_cache *c, const uint8_t *xq,
						   size_t xq_stride_bytes, float *restrict y, int y_stride, int bpr, int m,
						   bool add) {
	rp_group4_fn group4;
	rp_cols_fn	 cols;
	if (!d->corr_scale && d->has_m && d->xq_has_s) {
		group4 = rp_panel_group4_affine;
		cols   = rp_panel_cols_affine;
	} else if (!d->corr_scale && !d->has_m && !d->xq_has_s) {
		group4 = rp_panel_group4_plain;
		cols   = rp_panel_cols_plain;
	} else {
		group4 = rp_panel_group4_generic;
		cols   = rp_panel_cols_generic;
	}
#if !defined(__ARM_FEATURE_DOTPROD)
	if (d->unfused && group4 == rp_panel_group4_plain)
		group4 = rp_panel_group4_unfused_asm;
	if (d->decode == q4_0_rp_decode && group4 == rp_panel_group4_plain)
		group4 = rp_panel_group4_narrow_fused_asm;
	if (d->decode == q5_0_rp_decode && group4 == rp_panel_group4_plain)
		group4 = rp_panel_group4_plain_narrow;
	if (d->decode == q4_1_rp_decode && group4 == rp_panel_group4_affine)
		group4 = rp_panel_group4_affine_narrow;
#endif

	int t = 0;
	for (; t + 4 <= m; t += 4)
		group4(d, c, xq + (size_t)t * xq_stride_bytes, xq_stride_bytes, y + (size_t)t * y_stride,
			   y_stride, bpr, add);
	cols(d, c, xq + (size_t)t * xq_stride_bytes, xq_stride_bytes, y + (size_t)t * y_stride,
		 y_stride, bpr, m - t, add);
}

static int rp_panel_matmul(const rp_panel_desc *d, const void *w, const uint8_t *xq,
						   size_t xq_stride_bytes, float *y, int y_stride, int n, int k, int m) {
	const int							bpr	  = k / 32;
	static _Thread_local rp_panel_cache cache = {0};
	int									chunk = bpr;
	if (!rp_panel_cache_reserve(&cache, chunk))
		return 0;
	const size_t   row_stride = (size_t)bpr * d->native_bytes;
	const uint8_t *Wb		  = w;
	for (int i = 0; i + 8 <= n; i += 8) {
		const uint8_t *group = Wb + (size_t)i * row_stride;
		for (int b0 = 0, first = 1; b0 < bpr; b0 += chunk, first = 0) {
			int nb = MIN(chunk, bpr - b0);
			rp_panel_cache_fill(d, group, b0, nb, &cache);
			rp_panel_group(d, &cache, xq + (size_t)b0 * d->xq_block_bytes, xq_stride_bytes, y + i,
						   y_stride, nb, m, !first);
		}
	}
	return 1;
}

static const rp_panel_desc iq4_nl_rp_desc = {
	.group_bytes	= IQ4_NL_REPACKED_GROUP_BYTES,
	.native_bytes	= sizeof(iq4_nl_block),
	.off_d			= 0,
	.off_m			= 0,
	.xq_block_bytes = sizeof(q8_0_block),
	.xq_qs_off		= offsetof(q8_0_block, qs),
	.has_m			= 0,
	.xq_has_s		= 0,
	.corr_scale		= 0,
	.unfused		= true,
	.decode			= iq4_nl_rp_panel_decode,
};
static const rp_panel_desc q5_0_rp_desc = {
	.group_bytes	= Q5_0_REPACKED_GROUP_BYTES,
	.native_bytes	= sizeof(q5_0_block),
	.off_d			= Q5_0_REPACKED_OFF_D,
	.off_m			= 0,
	.xq_block_bytes = sizeof(q8_0_block),
	.xq_qs_off		= offsetof(q8_0_block, qs),
	.has_m			= 0,
	.xq_has_s		= 0,
	.corr_scale		= 0,
	.decode			= q5_0_rp_decode,
};
#if defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
static void rp_panel_group4_plain_prepacked(const rp_panel_cache *c, const q8_x4_panel *panels,
											int bpr, float *restrict y, int y_stride, bool add,
											bool unfused, int nr) {
	float32x4_t acc_row[8];
	for (int r = 0; r < 8; r++)
		acc_row[r] = vdupq_n_f32(0.0f);
	for (int bi = 0; bi < bpr; bi++) {
		if (bi + 1 < bpr) {
			if (bi + 3 < bpr)
				prefetch_range((const char *)&panels[bi + 3], sizeof(q8_x4_panel), 3, 64);
			prefetch_range((const char *)(c->lo + (size_t)(bi + 1) * 8), 128, 3, 64);
			prefetch_range((const char *)(c->hi + (size_t)(bi + 1) * 8), 128, 3, 64);
			__builtin_prefetch(c->d_w + (size_t)(bi + 1) * 8, 0, 3);
		}
		const q8_x4_panel *panel  = &panels[bi];
		const float32x4_t  xd_vec = vld1q_f32(panel->scales);
		int8x16_t		   packed[8];
		for (int j = 0; j < 8; j++)
			packed[j] = vld1q_s8(panel->values + 16 * j);
		for (int r = 0; r < 8; r += 4) {
			int32x4_t sums[4];
			q4_dot_x4_lane_rows(c->lo + (size_t)bi * 8 + r, c->hi + (size_t)bi * 8 + r, packed,
								sums);
			const float *dw = c->d_w + (size_t)bi * 8 + r;
			for (int rr = 0; rr < 4; rr++) {
				if (unfused)
					acc_row[r + rr] = vmlaq_f32(acc_row[r + rr], vmulq_n_f32(xd_vec, dw[rr]),
												vcvtq_f32_s32(sums[rr]));
				else
					acc_row[r + rr] = vfmaq_f32(acc_row[r + rr], vmulq_n_f32(xd_vec, dw[rr]),
												vcvtq_f32_s32(sums[rr]));
			}
		}
	}
	store_acc_row_mr_nr(acc_row, y, y_stride, 0, 0, nr, add);
}

static void matmul_plain_repacked_q8_prepacked(const rp_panel_desc *desc, const void *w,
											   const q8_x4_input *input, float *restrict y,
											   int y_stride, int n, int k, int m, int col_begin) {
	const int							bpr			= k / 32;
	const size_t						row_stride	= (size_t)bpr * desc->native_bytes;
	static _Thread_local rp_panel_cache cache		= {0};
	const uint8_t					   *Wb			= w;
	const q8_x4_panel				   *panels_base = input->panels + (size_t)(col_begin / 4) * bpr;
	int									i			= 0;
	if (rp_panel_cache_reserve(&cache, bpr)) {
		for (; i + 8 <= n; i += 8) {
			const uint8_t *group = Wb + (size_t)i * row_stride;
			rp_panel_cache_fill(desc, group, 0, bpr, &cache);
			for (int t = 0; t < m; t += 4) {
				const int nr = MIN(4, m - t);
				rp_panel_group4_plain_prepacked(&cache, panels_base + (size_t)(t / 4) * bpr, bpr,
												y + (size_t)t * y_stride + i, y_stride, false,
												desc->unfused, nr);
			}
		}
	}
}

#endif

typedef void (*rp_rows_fn)(const void *w, const void *xq, float *restrict y, int row_begin,
						   int row_end, int k);

static void rp_panel_batch(const rp_panel_desc *d, const void *w, const void *xq,
						   size_t xq_row_stride_blocks, size_t xq_block_bytes, float *restrict y,
						   int y_row_stride, int n, int k, int m, rp_rows_fn rows) {
	const uint8_t *xqb			   = xq;
	size_t		   xq_stride_bytes = xq_row_stride_blocks * xq_block_bytes;
	int			   n_full		   = n - (n % 8);
	if (m < 4) {
		for (int t = 0; t < m; t++)
			rows(w, xqb + (size_t)t * xq_stride_bytes, y + (size_t)t * y_row_stride, 0, n, k);
		return;
	}
	if (!rp_panel_matmul(d, w, xqb, xq_stride_bytes, y, y_row_stride, n_full, k, m)) {
		for (int t = 0; t < m; t++)
			rows(w, xqb + (size_t)t * xq_stride_bytes, y + (size_t)t * y_row_stride, 0, n, k);
		return;
	}
	if (n_full < n)
		for (int t = 0; t < m; t++)
			rows(w, xqb + (size_t)t * xq_stride_bytes, y + (size_t)t * y_row_stride, n_full, n, k);
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
static inline void mk_a64_q4_1_rp_decode(const uint8_t *blk, int p, int8x16_t avec[4], float *dwa,
										 float *dwb, float *mwa, float *mwb) {
	const uint16_t *d_ptr  = (const uint16_t *)(blk + Q4_1_REPACKED_OFF_D);
	const uint16_t *m_ptr  = (const uint16_t *)(blk + Q4_1_REPACKED_OFF_M);
	const uint8_t  *qs_ptr = blk + Q4_1_REPACKED_OFF_QS;
	*dwa				   = f16_to_f32_fast(d_ptr[2 * p]);
	*dwb				   = f16_to_f32_fast(d_ptr[2 * p + 1]);
	*mwa				   = f16_to_f32_fast(m_ptr[2 * p]);
	*mwb				   = f16_to_f32_fast(m_ptr[2 * p + 1]);
	const uint8x16_t q0	   = vld1q_u8(qs_ptr + (size_t)(2 * p) * 16);
	const uint8x16_t q1	   = vld1q_u8(qs_ptr + (size_t)(2 * p + 1) * 16);
	const uint8x16_t l0	   = vandq_u8(q0, vdupq_n_u8(0x0F));
	const uint8x16_t h0	   = vshrq_n_u8(q0, 4);
	const uint8x16_t l1	   = vandq_u8(q1, vdupq_n_u8(0x0F));
	const uint8x16_t h1	   = vshrq_n_u8(q1, 4);
	avec[0]				   = vreinterpretq_s8_u8(vcombine_u8(vget_low_u8(l0), vget_low_u8(l1)));
	avec[1]				   = vreinterpretq_s8_u8(vcombine_u8(vget_high_u8(l0), vget_high_u8(l1)));
	avec[2]				   = vreinterpretq_s8_u8(vcombine_u8(vget_low_u8(h0), vget_low_u8(h1)));
	avec[3]				   = vreinterpretq_s8_u8(vcombine_u8(vget_high_u8(h0), vget_high_u8(h1)));
}

static inline void mk_a64_q5_1_rp_decode(const uint8_t *blk, int p, int8x16_t avec[4], float *dwa,
										 float *dwb, float *mwa, float *mwb) {
	const uint16_t *d_ptr = (const uint16_t *)(blk + Q5_1_REPACKED_OFF_D);
	const uint16_t *m_ptr = (const uint16_t *)(blk + Q5_1_REPACKED_OFF_M);
	*dwa				  = f16_to_f32_fast(d_ptr[2 * p]);
	*dwb				  = f16_to_f32_fast(d_ptr[2 * p + 1]);
	*mwa				  = f16_to_f32_fast(m_ptr[2 * p]);
	*mwb				  = f16_to_f32_fast(m_ptr[2 * p + 1]);
	int8x16_t l0, h0, l1, h1;
	q5_rp_unpack_row(blk, Q5_1_REPACKED_OFF_QS, Q5_1_REPACKED_OFF_QH, 2 * p, &l0, &h0);
	q5_rp_unpack_row(blk, Q5_1_REPACKED_OFF_QS, Q5_1_REPACKED_OFF_QH, 2 * p + 1, &l1, &h1);
	avec[0] = vcombine_s8(vget_low_s8(l0), vget_low_s8(l1));
	avec[1] = vcombine_s8(vget_high_s8(l0), vget_high_s8(l1));
	avec[2] = vcombine_s8(vget_low_s8(h0), vget_low_s8(h1));
	avec[3] = vcombine_s8(vget_high_s8(h0), vget_high_s8(h1));
}

static inline void mk_a64_q5_0_rp_decode(const uint8_t *blk, int p, int8x16_t avec[4], float *dwa,
										 float *dwb, float *mwa, float *mwb) {
	const uint16_t *d_ptr = (const uint16_t *)(blk + Q5_0_REPACKED_OFF_D);
	*dwa				  = f16_to_f32_fast(d_ptr[2 * p]);
	*dwb				  = f16_to_f32_fast(d_ptr[2 * p + 1]);
	*mwa = *mwb = 0.0f;
	int8x16_t l0, h0, l1, h1;
	q5_rp_unpack_row(blk, Q5_0_REPACKED_OFF_QS, Q5_0_REPACKED_OFF_QH, 2 * p, &l0, &h0);
	q5_rp_unpack_row(blk, Q5_0_REPACKED_OFF_QS, Q5_0_REPACKED_OFF_QH, 2 * p + 1, &l1, &h1);
	const int8x16_t bias = vdupq_n_s8(16);
	avec[0]				 = vsubq_s8(vcombine_s8(vget_low_s8(l0), vget_low_s8(l1)), bias);
	avec[1]				 = vsubq_s8(vcombine_s8(vget_high_s8(l0), vget_high_s8(l1)), bias);
	avec[2]				 = vsubq_s8(vcombine_s8(vget_low_s8(h0), vget_low_s8(h1)), bias);
	avec[3]				 = vsubq_s8(vcombine_s8(vget_high_s8(h0), vget_high_s8(h1)), bias);
}

typedef void (*a64_affine_decode_fn)(const uint8_t *, int, int8x16_t[4], float *, float *, float *,
									 float *);

static inline __attribute__((always_inline)) void matmul_repacked_affine_q8_i8mm(
	const void *w, const void *restrict xq, size_t xq_row_stride_blocks, float *restrict y,
	int y_row_stride, int n, int k, int m, size_t group_bytes, size_t xq_block_bytes,
	size_t xq_qs_off, bool has_s, bool has_m, a64_affine_decode_fn decode, rp_rows_fn rows) {
	const int	   blocks_per_row = k / 32;
	const size_t   row_stride	  = (size_t)blocks_per_row * (group_bytes / Q4_1_REPACKED_ROWS);
	const uint8_t *Wb			  = w;

	static _Thread_local int8x16_t(*avec_cache)[MR / 2][4] = NULL;
	static _Thread_local float (*d_cache)[MR / 2][2]	   = NULL;
	static _Thread_local float (*m_cache)[MR / 2][2]	   = NULL;
	static _Thread_local int cache_cap					   = 0;

	int i = 0;
	for (; i + MR <= n; i += MR) {
		const uint8_t *group = Wb + (size_t)i * row_stride;
		if (cache_cap < blocks_per_row || !avec_cache) {
			int grew = tls_realloc((void **)&avec_cache, sizeof(*avec_cache), blocks_per_row) &&
					   tls_realloc((void **)&d_cache, sizeof(*d_cache), blocks_per_row) &&
					   tls_realloc((void **)&m_cache, sizeof(*m_cache), blocks_per_row);
			if (!grew) {
				rows(w, xq, y, i, n, k);
				return;
			}
			cache_cap = blocks_per_row;
			tlocal_register((void **)&avec_cache);
			tlocal_register((void **)&d_cache);
			tlocal_register((void **)&m_cache);
		}
		for (int bi = 0; bi < blocks_per_row; bi++) {
			const uint8_t *blk = group + (size_t)bi * group_bytes;
			prefetch_ahead(blk, group_bytes);
			for (int p = 0; p < MR / 2; p++)
				decode(blk, p, avec_cache[bi][p], &d_cache[bi][p][0], &d_cache[bi][p][1],
					   &m_cache[bi][p][0], &m_cache[bi][p][1]);
		}

		int t = 0;
		for (; t + I8MM_NR <= m; t += I8MM_NR) {
			float32x4_t facc[MR / 2][I8MM_NR / 2];
			for (int p = 0; p < MR / 2; p++)
				for (int c = 0; c < I8MM_NR / 2; c++)
					facc[p][c] = vdupq_n_f32(0.0f);

			const uint8_t *xrow[I8MM_NR];
			for (int c = 0; c < I8MM_NR; c++)
				xrow[c] =
					(const uint8_t *)xq + ((size_t)(t + c) * xq_row_stride_blocks * xq_block_bytes);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				int8x16_t xq_lo[I8MM_NR], xq_hi[I8MM_NR];
				float	  xd[I8MM_NR], xs[I8MM_NR] = {0};
				for (int c = 0; c < I8MM_NR; c++) {
					const uint8_t *xb = xrow[c] + (size_t)bi * xq_block_bytes;
					xd[c]			  = f16_to_f32_fast(*(const uint16_t *)xb);
					if (has_s)
						xs[c] = f16_to_f32_fast(*(const uint16_t *)(xb + 2));
					xq_lo[c] = vld1q_s8((const int8_t *)(xb + xq_qs_off));
					xq_hi[c] = vld1q_s8((const int8_t *)(xb + xq_qs_off + 16));
				}
				int8x16_t bvec[I8MM_NR / 2][4];
				i8mm_make_bvec(xq_lo, xq_hi, bvec);
				for (int p = 0; p < MR / 2; p++) {
					const float32x4_t srow =
						vcombine_f32(vdup_n_f32(d_cache[bi][p][0]), vdup_n_f32(d_cache[bi][p][1]));
					if (has_m) {
						const float32x4_t smin = vcombine_f32(vdup_n_f32(m_cache[bi][p][0]),
															  vdup_n_f32(m_cache[bi][p][1]));
						i8mm_accum_affine(facc[p], bvec, avec_cache[bi][p], srow, smin, xd, xs);
					} else {
						i8mm_accum_plain(facc[p], bvec, avec_cache[bi][p], srow, xd, false);
					}
				}
			}

			for (int p = 0; p < MR / 2; p++) {
				for (int cp = 0; cp < I8MM_NR / 2; cp++) {
					float tmp[4];
					vst1q_f32(tmp, facc[p][cp]);
					y[((size_t)(t + 2 * cp + 0) * y_row_stride) + (i + 2 * p + 0)] = tmp[0];
					y[((size_t)(t + 2 * cp + 1) * y_row_stride) + (i + 2 * p + 0)] = tmp[1];
					y[((size_t)(t + 2 * cp + 0) * y_row_stride) + (i + 2 * p + 1)] = tmp[2];
					y[((size_t)(t + 2 * cp + 1) * y_row_stride) + (i + 2 * p + 1)] = tmp[3];
				}
			}
		}
		for (; t < m; t++)
			rows(group, (const uint8_t *)xq + (size_t)t * xq_row_stride_blocks * xq_block_bytes,
				 y + ((size_t)t * y_row_stride) + i, 0, MR, k);
	}
	if (i < n)
		rows((const uint8_t *)Wb + ((size_t)i * row_stride), xq, y + (size_t)i, 0, n - i, k);
}
#endif

void matmul_q4_1_repacked_q8_qonly_f32(const void *w, const q8_1_block *restrict xq,
									   size_t	   xq_row_stride_blocks, float *restrict y,
									   int y_row_stride, int n, int k, int m) {
	static const rp_panel_desc d = {
		.group_bytes	= Q4_1_REPACKED_GROUP_BYTES,
		.native_bytes	= sizeof(q4_1_block),
		.off_d			= Q4_1_REPACKED_OFF_D,
		.off_m			= Q4_1_REPACKED_OFF_M,
		.xq_block_bytes = sizeof(q8_1_block),
		.xq_qs_off		= offsetof(q8_1_block, qs),
		.has_m			= 1,
		.xq_has_s		= 1,
		.corr_scale		= 0,
		.decode			= q4_1_rp_decode,
	};
#if defined(__ARM_FEATURE_MATMUL_INT8)
	if (m >= I8MM_NR) {
		int n_full = n - (n % Q4_1_REPACKED_ROWS);
		if (n_full < n)
			for (int t = 0; t < m; t++)
				matmul_q4_1_repacked_q8_qonly_f32_rows_range(
					w, xq + (size_t)t * xq_row_stride_blocks, y + (size_t)t * y_row_stride, n_full,
					n, k);
		matmul_repacked_affine_q8_i8mm(w, xq, xq_row_stride_blocks, y, y_row_stride, n_full, k, m,
									   Q4_1_REPACKED_GROUP_BYTES, sizeof(q8_1_block),
									   offsetof(q8_1_block, qs), true, true, mk_a64_q4_1_rp_decode,
									   (rp_rows_fn)matmul_q4_1_repacked_q8_qonly_f32_rows_range);
		return;
	}
#endif
	rp_panel_batch(&d, w, xq, xq_row_stride_blocks, sizeof(q8_1_block), y, y_row_stride, n, k, m,
				   (rp_rows_fn)matmul_q4_1_repacked_q8_qonly_f32_rows_range);
}

void matmul_q5_0_repacked_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
									   size_t	   xq_row_stride_blocks, float *restrict y,
									   int y_row_stride, int n, int k, int m) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
	if (m >= I8MM_NR) {
		int n_full = n - (n % Q5_0_REPACKED_ROWS);
		if (n_full < n)
			for (int t = 0; t < m; t++)
				matmul_q5_0_repacked_q8_qonly_f32_rows_range(
					w, xq + (size_t)t * xq_row_stride_blocks, y + (size_t)t * y_row_stride, n_full,
					n, k);
		matmul_repacked_affine_q8_i8mm(
			w, xq, xq_row_stride_blocks, y, y_row_stride, n_full, k, m, Q5_0_REPACKED_GROUP_BYTES,
			sizeof(q8_0_block), offsetof(q8_0_block, qs), false, false, mk_a64_q5_0_rp_decode,
			(rp_rows_fn)matmul_q5_0_repacked_q8_qonly_f32_rows_range);
		return;
	}
#endif
	rp_panel_batch(&q5_0_rp_desc, w, xq, xq_row_stride_blocks, sizeof(q8_0_block), y, y_row_stride,
				   n, k, m, (rp_rows_fn)matmul_q5_0_repacked_q8_qonly_f32_rows_range);
}

void matmul_q5_1_repacked_q8_qonly_f32(const void *w, const q8_1_block *restrict xq,
									   size_t	   xq_row_stride_blocks, float *restrict y,
									   int y_row_stride, int n, int k, int m) {
	static const rp_panel_desc d = {
		.group_bytes	= Q5_1_REPACKED_GROUP_BYTES,
		.native_bytes	= sizeof(q5_1_block),
		.off_d			= Q5_1_REPACKED_OFF_D,
		.off_m			= Q5_1_REPACKED_OFF_M,
		.xq_block_bytes = sizeof(q8_1_block),
		.xq_qs_off		= offsetof(q8_1_block, qs),
		.has_m			= 1,
		.xq_has_s		= 1,
		.corr_scale		= 0,
		.decode			= q5_1_rp_decode,
	};
#if defined(__ARM_FEATURE_MATMUL_INT8)
	if (m >= I8MM_NR) {
		int n_full = n - (n % Q5_1_REPACKED_ROWS);
		if (n_full < n)
			for (int t = 0; t < m; t++)
				matmul_q5_1_repacked_q8_qonly_f32_rows_range(
					w, xq + (size_t)t * xq_row_stride_blocks, y + (size_t)t * y_row_stride, n_full,
					n, k);
		matmul_repacked_affine_q8_i8mm(w, xq, xq_row_stride_blocks, y, y_row_stride, n_full, k, m,
									   Q5_1_REPACKED_GROUP_BYTES, sizeof(q8_1_block),
									   offsetof(q8_1_block, qs), true, true, mk_a64_q5_1_rp_decode,
									   (rp_rows_fn)matmul_q5_1_repacked_q8_qonly_f32_rows_range);
		return;
	}
#endif
	rp_panel_batch(&d, w, xq, xq_row_stride_blocks, sizeof(q8_1_block), y, y_row_stride, n, k, m,
				   (rp_rows_fn)matmul_q5_1_repacked_q8_qonly_f32_rows_range);
}

MATMUL_Q8_F32(q4_1_repacked_q8, q8_1_block, 32, quantize_q8_1, matmul_q4_1_repacked_q8_qonly_f32)
MATMUL_Q8_F32(q5_0_repacked_q8, q8_0_block, 32, quantize_q8_0, matmul_q5_0_repacked_q8_qonly_f32)
MATMUL_Q8_F32(q5_1_repacked_q8, q8_1_block, 32, quantize_q8_1, matmul_q5_1_repacked_q8_qonly_f32)

void matmul_generic_f32(const void *w, uint32_t w_type, const float *x, float *y, int n, int k) {
	switch (w_type) {
	case GGML_TYPE_Q4_0:
	case GGML_TYPE_Q8_0:
	case GGML_TYPE_Q8_0_REPACKED:
	case GGML_TYPE_Q4_0_REPACKED:
	case GGML_TYPE_IQ4_NL_REPACKED:
	case GGML_TYPE_Q4_1:
	case GGML_TYPE_Q4_1_REPACKED:
	case GGML_TYPE_IQ4_NL:
	case GGML_TYPE_Q6_K:
	case GGML_TYPE_Q4_K:
	case GGML_TYPE_Q5_0:
	case GGML_TYPE_Q5_0_REPACKED:
	case GGML_TYPE_Q5_1:
	case GGML_TYPE_Q5_1_REPACKED:
	case GGML_TYPE_Q5_K:
	case GGML_TYPE_IQ3_S:
	case GGML_TYPE_IQ3_S_REPACKED:
	case GGML_TYPE_IQ2_S:
	case GGML_TYPE_IQ2_XXS:
	case GGML_TYPE_IQ3_XXS:
	case GGML_TYPE_IQ4_XS: {
		static _Thread_local quant_scratch qs = {NULL, 0};
		if (!qs.q8_buf.p)
			tlocal_register((void **)&qs.q8_buf.p);
		switch (w_type) {
		case GGML_TYPE_Q4_0:
			matmul_q4_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q8_0:
			matmul_q8_0_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q8_0_REPACKED:
			matmul_q8_0_repacked_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q4_0_REPACKED:
			matmul_q4_0_repacked_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_IQ4_NL_REPACKED:
			matmul_iq4_nl_repacked_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q4_1:
			matmul_q4_1_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q4_1_REPACKED:
			matmul_q4_1_repacked_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_IQ4_NL:
			matmul_iq4_nl_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q6_K:
			matmul_q6_k_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q4_K:
			matmul_q4_k_q8_k_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q5_K:
			matmul_q5_k_q8_k_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q5_0:
			matmul_q5_0_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q5_0_REPACKED:
			matmul_q5_0_repacked_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q5_1:
			matmul_q5_1_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_Q5_1_REPACKED:
			matmul_q5_1_repacked_q8_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_IQ3_S:
			matmul_iq3_s_q8_k_f32(w, x, y, n, k, &qs);
			break;
			break;
		case GGML_TYPE_IQ3_S_REPACKED:
			matmul_iq3_s_repacked_q8_k_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_IQ2_S:
			matmul_iq2_s_q8_k_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_IQ2_XXS:
			matmul_iq2_xxs_q8_k_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_IQ3_XXS:
			matmul_iq3_xxs_q8_k_f32(w, x, y, n, k, &qs);
			break;
		case GGML_TYPE_IQ4_XS:
			matmul_iq4_xs_q8_k_f32(w, x, y, n, k, &qs);
			break;
		}
		return;
	}
	case GGML_TYPE_F32:
		matmul_f32_f32(w, x, y, n, k);
		return;
	case GGML_TYPE_F16:
		matmul_f16_f32(w, x, y, n, k);
		return;
	case GGML_TYPE_BF16:
		matmul_bf16_f32(w, x, y, n, k);
		return;
	default:
		break;
	}

	static _Thread_local float *row_buf		= NULL;
	static _Thread_local size_t row_buf_cap = 0;
	if (!row_buf || (size_t)k > row_buf_cap) {
		row_buf		= xrealloc(row_buf, (size_t)k * sizeof(float));
		row_buf_cap = (size_t)k;
		tlocal_register((void **)&row_buf);
	}

	for (int i = 0; i < n; i++) {
		if (dequant_row_any(w_type, w, i, k, row_buf) != OK)
			memset(row_buf, 0, (size_t)k * sizeof(float));
		y[i] = dot_f32_impl(row_buf, x, k, 0);
	}
}

void quantize_q8_0(const float *x, q8_0_block *dst, int n) {
	int nb = n / 32;
	for (int i = 0; i < nb; i++) {
		int32_t sum;
		mk_a64_quantize_q8_32(x, dst[i].qs, &sum, &dst[i].d);
		x += 32;
	}
}

void quantize_q8_1(const float *x, void *dst, int n) {
	int			nb = n / 32;
	q8_1_block *y  = dst;
	for (int i = 0; i < nb; i++) {
		int32_t sum;
		float	d = mk_a64_quantize_q8_32(x, y[i].qs, &sum, &y[i].d);
		if (sum > 127 * 32)
			sum = 127 * 32;
		if (sum < -127 * 32)
			sum = -127 * 32;
		y[i].s = f32_to_f16(d * (float)sum);
		x += 32;
	}
}

void quantize_q8_k(const float *x, q8_k_block *y, int n) {
	int nb = n / 256;
	for (int i = 0; i < nb; i++) {
		float32x4_t amax_v0 = vdupq_n_f32(0.0f);
		float32x4_t amax_v1 = vdupq_n_f32(0.0f);
		float32x4_t amax_v2 = vdupq_n_f32(0.0f);
		float32x4_t amax_v3 = vdupq_n_f32(0.0f);
		float32x4_t max_v0	= vdupq_n_f32(0.0f);
		float32x4_t max_v1	= vdupq_n_f32(0.0f);
		float32x4_t max_v2	= vdupq_n_f32(0.0f);
		float32x4_t max_v3	= vdupq_n_f32(0.0f);
		for (int j = 0; j < 256; j += 16) {
			float32x4_t v0 = vld1q_f32(x + j);
			float32x4_t v1 = vld1q_f32(x + j + 4);
			float32x4_t v2 = vld1q_f32(x + j + 8);
			float32x4_t v3 = vld1q_f32(x + j + 12);
			float32x4_t a0 = vabsq_f32(v0), a1 = vabsq_f32(v1);
			float32x4_t a2 = vabsq_f32(v2), a3 = vabsq_f32(v3);
			uint32x4_t	c0 = vcgtq_f32(a0, amax_v0), c1 = vcgtq_f32(a1, amax_v1);
			uint32x4_t	c2 = vcgtq_f32(a2, amax_v2), c3 = vcgtq_f32(a3, amax_v3);
			amax_v0 = vmaxq_f32(amax_v0, a0);
			amax_v1 = vmaxq_f32(amax_v1, a1);
			amax_v2 = vmaxq_f32(amax_v2, a2);
			amax_v3 = vmaxq_f32(amax_v3, a3);
			max_v0	= vbslq_f32(c0, v0, max_v0);
			max_v1	= vbslq_f32(c1, v1, max_v1);
			max_v2	= vbslq_f32(c2, v2, max_v2);
			max_v3	= vbslq_f32(c3, v3, max_v3);
		}
		uint32x4_t	a01			 = vcgtq_f32(amax_v1, amax_v0);
		uint32x4_t	a23			 = vcgtq_f32(amax_v3, amax_v2);
		float32x4_t amax01		 = vbslq_f32(a01, amax_v1, amax_v0);
		float32x4_t amax23		 = vbslq_f32(a23, amax_v3, amax_v2);
		float32x4_t max01		 = vbslq_f32(a01, max_v1, max_v0);
		float32x4_t max23		 = vbslq_f32(a23, max_v3, max_v2);
		uint32x4_t	combine_mask = vcgtq_f32(amax23, amax01);
		float32x4_t amax_v		 = vmaxq_f32(amax01, amax23);
		float32x4_t max_v		 = vbslq_f32(combine_mask, max23, max01);
		float		amax_lanes[4] __attribute__((aligned(16)));
		float		max_lanes[4] __attribute__((aligned(16)));
		vst1q_f32(amax_lanes, amax_v);
		vst1q_f32(max_lanes, max_v);
		float amax = amax_lanes[0];
		float max  = max_lanes[0];
		for (int lane = 1; lane < 4; lane++) {
			if (amax_lanes[lane] > amax) {
				amax = amax_lanes[lane];
				max	 = max_lanes[lane];
			}
		}
		if (!amax) {
			y[i].d = 0;
			memset(y[i].qs, 0, 256);
			memset(y[i].bsums, 0, 16 * sizeof(int16_t));
			x += 256;
			continue;
		}
		float			  iscale = -127.0f / max;
		float32x4_t		  is_v	 = vdupq_n_f32(iscale);
		int8_t			 *qsp	 = y[i].qs;
		const float		 *xp	 = x;
		const float32x4_t magic	 = vdupq_n_f32(12582912.0f);
		const int32x4_t	  mask	 = vdupq_n_s32(0x7FFFFF);
		const int32x4_t	  base	 = vdupq_n_s32(0x400000);
		const int32x4_t	  lo	 = vdupq_n_s32(-127);
		for (int outer = 0; outer < 4; outer++) {
			for (int sub = 0; sub < 4; sub++) {
				float32x4_t v0 = vld1q_f32(xp);
				float32x4_t v1 = vld1q_f32(xp + 4);
				float32x4_t v2 = vld1q_f32(xp + 8);
				float32x4_t v3 = vld1q_f32(xp + 12);
				int32x4_t	q0 = vreinterpretq_s32_f32(vfmaq_f32(magic, v0, is_v));
				int32x4_t	q1 = vreinterpretq_s32_f32(vfmaq_f32(magic, v1, is_v));
				int32x4_t	q2 = vreinterpretq_s32_f32(vfmaq_f32(magic, v2, is_v));
				int32x4_t	q3 = vreinterpretq_s32_f32(vfmaq_f32(magic, v3, is_v));
				q0			   = vmaxq_s32(vsubq_s32(vandq_s32(q0, mask), base), lo);
				q1			   = vmaxq_s32(vsubq_s32(vandq_s32(q1, mask), base), lo);
				q2			   = vmaxq_s32(vsubq_s32(vandq_s32(q2, mask), base), lo);
				q3			   = vmaxq_s32(vsubq_s32(vandq_s32(q3, mask), base), lo);
				int16x8_t h0   = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
				int16x8_t h1   = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
				int8x8_t  b0   = vqmovn_s16(h0);
				int8x8_t  b1   = vqmovn_s16(h1);
				vst1_s8(qsp, b0);
				vst1_s8(qsp + 8, b1);
				y[i].bsums[(outer * 4) + sub] = vaddlvq_s8(vcombine_s8(b0, b1));
				qsp += 16;
				xp += 16;
			}
		}
		y[i].d = 1.0f / iscale;
		x += 256;
	}
}

MK_A64_ROW_DRIVER(matmul_q4_q8_qonly_f32_row, q4_0_block, q8_0_block, 32, mk_a64_q4_0_acc)

#if defined(__ARM_FEATURE_MATMUL_INT8)
static void matmul_q4_q8_qonly_f32_i8mm(const void *w, const q8_0_block *restrict xq,
										size_t		xq_row_stride_blocks, float *restrict y,
										int y_row_stride, int n, int k, int m) {
	const int		  blocks_per_row = k / 32;
	const size_t	  row_stride	 = (size_t)blocks_per_row * sizeof(q4_0_block);
	const q4_0_block *Wb			 = w;
	int				  i				 = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		int t = 0;
		for (; t + I8MM_NR <= m; t += I8MM_NR) {
			float32x4_t facc[MR / 2][I8MM_NR / 2];
			for (int p = 0; p < MR / 2; p++)
				for (int c = 0; c < I8MM_NR / 2; c++)
					facc[p][c] = vdupq_n_f32(0.0f);

			const q8_0_block *xrow[I8MM_NR];
			for (int c = 0; c < I8MM_NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				for (int r = 0; r < MR; r++)
					prefetch_ahead(row_base[r] + ((size_t)bi * sizeof(q4_0_block)),
								   sizeof(q4_0_block));

				int8x16_t xq_lo[I8MM_NR];
				int8x16_t xq_hi[I8MM_NR];
				float	  xd[I8MM_NR];
				i8mm_load_x_q8_0(xrow, bi, xq_lo, xq_hi, xd);

				int8x16_t bvec[I8MM_NR / 2][4];
				i8mm_make_bvec(xq_lo, xq_hi, bvec);

				for (int p = 0; p < MR / 2; p++) {
					const q4_0_block *b0 =
						(const q4_0_block *)(row_base[2 * p] + ((size_t)bi * sizeof(q4_0_block)));
					const q4_0_block *b1  = (const q4_0_block *)(row_base[2 * p + 1] +
																 ((size_t)bi * sizeof(q4_0_block)));
					const float		  dwa = f16_to_f32_fast(b0->d);
					const float		  dwb = f16_to_f32_fast(b1->d);

					const uint8x16_t q0		 = vld1q_u8(b0->qs);
					const uint8x16_t q1		 = vld1q_u8(b1->qs);
					const uint8x16_t l0		 = vandq_u8(q0, vdupq_n_u8(0x0F));
					const uint8x16_t h0		 = vshrq_n_u8(q0, 4);
					const uint8x16_t l1		 = vandq_u8(q1, vdupq_n_u8(0x0F));
					const uint8x16_t h1		 = vshrq_n_u8(q1, 4);
					const int8x16_t	 avec[4] = {
						vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vget_low_u8(l0), vget_low_u8(l1))),
								 vdupq_n_s8(8)),
						vsubq_s8(
							vreinterpretq_s8_u8(vcombine_u8(vget_high_u8(l0), vget_high_u8(l1))),
							vdupq_n_s8(8)),
						vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vget_low_u8(h0), vget_low_u8(h1))),
								 vdupq_n_s8(8)),
						vsubq_s8(
							vreinterpretq_s8_u8(vcombine_u8(vget_high_u8(h0), vget_high_u8(h1))),
							vdupq_n_s8(8)),
					};

					const float32x4_t srow = vcombine_f32(vdup_n_f32(dwa), vdup_n_f32(dwb));

					i8mm_accum_plain(facc[p], bvec, avec, srow, xd, false);
				}
			}

			store_i8mm_acc_2x2(facc, y, y_row_stride, i, t);
		}

		for (; t < m; t++) {
			matmul_q4_q8_qonly_f32_row(row_base[0], xq + ((size_t)t * xq_row_stride_blocks),
									   y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const q4_0_block *row =
			(const q4_0_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			matmul_q4_q8_qonly_f32_row(row, xq + ((size_t)t * xq_row_stride_blocks),
									   y + ((size_t)t * y_row_stride) + i, 1, k);
		}
	}
}
#endif

#define NR 4

void matmul_q4_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
							size_t xq_row_stride_blocks, float *restrict y, int y_row_stride, int n,
							int k, int m) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
	matmul_q4_q8_qonly_f32_i8mm(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m);
	return;
#endif
#if defined(__ARM_FEATURE_SVE)
	matmul_q4_q8_qonly_f32_sve(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m);
	return;
#endif
	const int		  blocks_per_row = k / 32;
	const size_t	  row_stride	 = (size_t)blocks_per_row * sizeof(q4_0_block);
	const q4_0_block *Wb			 = w;
	int				  i				 = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		const int use_cache = (m / NR) > 1 && blocks_per_row <= Q4_0_CACHE_MAX_BLOCKS;

		static _Thread_local int8x16_t(*lo_cache)[MR] = NULL;
		static _Thread_local int8x16_t(*hi_cache)[MR] = NULL;
		static _Thread_local float (*d_w_cache)[MR]	  = NULL;
		static _Thread_local int cache_cap			  = 0;

		int tile_ok = 1;
		if (use_cache) {
			tile_ok = a64_cache_reserve(&cache_cap, blocks_per_row,
										A64_CACHE_SLOTS({(void **)&lo_cache, sizeof(*lo_cache)},
														{(void **)&hi_cache, sizeof(*hi_cache)},
														{(void **)&d_w_cache, sizeof(*d_w_cache)}));
			for (int bi = 0; tile_ok && bi < blocks_per_row; bi++) {
				for (int r = 0; r < MR; r++)
					prefetch_ahead(row_base[r] + ((size_t)bi * sizeof(q4_0_block)),
								   sizeof(q4_0_block));
				for (int r = 0; r < MR; r++) {
					const q4_0_block *b =
						(const q4_0_block *)(row_base[r] + ((size_t)bi * sizeof(q4_0_block)));
					q4_0_unpack(b, &lo_cache[bi][r], &hi_cache[bi][r]);
					d_w_cache[bi][r] = f16_to_f32_fast(b->d);
				}
			}
		}

		int t = 0;
		for (; tile_ok && t + NR <= m; t += NR) {
			float32x4_t acc_row[MR];
			for (int r = 0; r < MR; r++)
				acc_row[r] = vdupq_n_f32(0.0f);

			const q8_0_block *xrow[NR];
			for (int c = 0; c < NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				float	  xd[NR];
				int8x16_t xq_lo[NR];
				int8x16_t xq_hi[NR];
				for (int c = 0; c < NR; c++) {
					xd[c]	 = f16_to_f32_fast(xrow[c][bi].d);
					xq_lo[c] = vld1q_s8(xrow[c][bi].qs);
					xq_hi[c] = vld1q_s8(xrow[c][bi].qs + 16);
				}
				const float32x4_t xd_vec = vld1q_f32(xd);

				if (!use_cache) {
					for (int r = 0; r < MR; r++)
						prefetch_ahead(row_base[r] + ((size_t)bi * sizeof(q4_0_block)),
									   sizeof(q4_0_block));
				}

				for (int r = 0; r < MR; r++) {
					int8x16_t lo, hi;
					float	  d_w;
					if (use_cache) {
						lo	= lo_cache[bi][r];
						hi	= hi_cache[bi][r];
						d_w = d_w_cache[bi][r];
					} else {
						const q4_0_block *b =
							(const q4_0_block *)(row_base[r] + ((size_t)bi * sizeof(q4_0_block)));
						q4_0_unpack(b, &lo, &hi);
						d_w = f16_to_f32_fast(b->d);
					}

					const int32x4_t	  sumi4	 = q4_dot_x4_sumi4(lo, hi, xq_lo, xq_hi);
					const float32x4_t sumi_f = vcvtq_f32_s32(sumi4);
					const float32x4_t dwv	 = vmulq_n_f32(xd_vec, d_w);

					acc_row[r] = vfmaq_f32(acc_row[r], dwv, sumi_f);
				}
			}

			store_acc_row_mr_nr(acc_row, y, y_row_stride, i, t, NR, false);
		}

		for (; t < m; t++) {
			matmul_q4_q8_qonly_f32_row(row_base[0], xq + ((size_t)t * xq_row_stride_blocks),
									   y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const q4_0_block *row =
			(const q4_0_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			const q8_0_block *xrow = xq + ((size_t)t * xq_row_stride_blocks);
			float			  sumf = 0.0f;
			for (int bi = 0; bi < blocks_per_row; bi++) {
				const uint8_t *restrict qs = row[bi].qs;
				const int8_t *restrict xq8 = xrow[bi].qs;
				int sumi0				   = 0;
				int sumi1				   = 0;
				for (int j = 0; j < 16; j++) {
					sumi0 += ((int)(qs[j] & 0xF) - 8) * (int)xq8[j];
					sumi1 += ((int)(qs[j] >> 4) - 8) * (int)xq8[j + 16];
				}
				float d = f16_to_f32_fast(row[bi].d) * f16_to_f32_fast(xrow[bi].d);
				sumf	= fmaf(d, (float)(sumi0 + sumi1), sumf);
			}
			y[((size_t)t * y_row_stride) + i] = sumf;
		}
	}
}

#undef NR

MK_A64_ROW_DRIVER(matmul_q4_1_q8_qonly_f32_row, q4_1_block, q8_1_block, 32, mk_a64_q4_1_acc)

#if defined(__ARM_FEATURE_MATMUL_INT8)
static void matmul_q4_1_q8_qonly_f32_i8mm(const void *w, const q8_1_block *restrict xq,
										  size_t	  xq_row_stride_blocks, float *restrict y,
										  int y_row_stride, int n, int k, int m) {
	const int		  blocks_per_row = k / 32;
	const size_t	  row_stride	 = (size_t)blocks_per_row * sizeof(q4_1_block);
	const q4_1_block *Wb			 = w;
	int				  i				 = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		int t = 0;
		for (; t + I8MM_NR <= m; t += I8MM_NR) {
			float32x4_t facc[MR / 2][I8MM_NR / 2];
			for (int p = 0; p < MR / 2; p++)
				for (int c = 0; c < I8MM_NR / 2; c++) {
					facc[p][c] = vdupq_n_f32(0.0f);
				}

			const q8_1_block *xrow[I8MM_NR];
			for (int c = 0; c < I8MM_NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				for (int r = 0; r < MR; r++)
					prefetch_ahead(row_base[r] + ((size_t)bi * sizeof(q4_1_block)),
								   sizeof(q4_1_block));

				int8x16_t xq_lo[I8MM_NR];
				int8x16_t xq_hi[I8MM_NR];
				float	  xd[I8MM_NR];
				float	  xs[I8MM_NR];
				i8mm_load_x_q8_1(xrow, bi, xq_lo, xq_hi, xd, xs);

				int8x16_t bvec[I8MM_NR / 2][4];
				i8mm_make_bvec(xq_lo, xq_hi, bvec);

				for (int p = 0; p < MR / 2; p++) {
					const q4_1_block *b0 =
						(const q4_1_block *)(row_base[2 * p] + ((size_t)bi * sizeof(q4_1_block)));
					const q4_1_block *b1 = (const q4_1_block *)(row_base[2 * p + 1] +
																((size_t)bi * sizeof(q4_1_block)));

					const uint8x16_t q0		 = vld1q_u8(b0->qs);
					const uint8x16_t q1		 = vld1q_u8(b1->qs);
					const uint8x16_t l0		 = vandq_u8(q0, vdupq_n_u8(0x0F));
					const uint8x16_t h0		 = vshrq_n_u8(q0, 4);
					const uint8x16_t l1		 = vandq_u8(q1, vdupq_n_u8(0x0F));
					const uint8x16_t h1		 = vshrq_n_u8(q1, 4);
					const int8x16_t	 avec[4] = {
						vreinterpretq_s8_u8(vcombine_u8(vget_low_u8(l0), vget_low_u8(l1))),
						vreinterpretq_s8_u8(vcombine_u8(vget_high_u8(l0), vget_high_u8(l1))),
						vreinterpretq_s8_u8(vcombine_u8(vget_low_u8(h0), vget_low_u8(h1))),
						vreinterpretq_s8_u8(vcombine_u8(vget_high_u8(h0), vget_high_u8(h1))),
					};

					const float32x4_t srow = vcombine_f32(vdup_n_f32(f16_to_f32_fast(b0->d)),
														  vdup_n_f32(f16_to_f32_fast(b1->d)));
					const float32x4_t smin = vcombine_f32(vdup_n_f32(f16_to_f32_fast(b0->m)),
														  vdup_n_f32(f16_to_f32_fast(b1->m)));

					i8mm_accum_affine(facc[p], bvec, avec, srow, smin, xd, xs);
				}
			}

			store_i8mm_acc_2x2(facc, y, y_row_stride, i, t);
		}

		for (; t < m; t++) {
			matmul_q4_1_q8_qonly_f32_row(row_base[0], xq + ((size_t)t * xq_row_stride_blocks),
										 y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const q4_1_block *row =
			(const q4_1_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			matmul_q4_1_q8_qonly_f32_row(row, xq + ((size_t)t * xq_row_stride_blocks),
										 y + ((size_t)t * y_row_stride) + i, 1, k);
		}
	}
}
#endif

#define NR 4

void matmul_q4_1_q8_qonly_f32(const void *w, const q8_1_block *restrict xq,
							  size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
							  int n, int k, int m) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
	matmul_q4_1_q8_qonly_f32_i8mm(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m);
	return;
#endif
	const int		  blocks_per_row = k / 32;
	const size_t	  row_stride	 = (size_t)blocks_per_row * sizeof(q4_1_block);
	const q4_1_block *Wb			 = w;
	int				  i				 = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		int t = 0;
		for (; t + NR <= m; t += NR) {
			float32x4_t acc_dot[MR];
			for (int r = 0; r < MR; r++)
				acc_dot[r] = vdupq_n_f32(0.0f);

			const q8_1_block *xrow[NR];
			for (int c = 0; c < NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				float	  xd[NR];
				float	  xs[NR];
				int8x16_t xq_lo[NR];
				int8x16_t xq_hi[NR];
				for (int c = 0; c < NR; c++) {
					xd[c]	 = f16_to_f32_fast(xrow[c][bi].d);
					xs[c]	 = f16_to_f32_fast(xrow[c][bi].s);
					xq_lo[c] = vld1q_s8(xrow[c][bi].qs);
					xq_hi[c] = vld1q_s8(xrow[c][bi].qs + 16);
				}
				const float32x4_t xd_vec = vld1q_f32(xd);
				const float32x4_t xs_vec = vld1q_f32(xs);

				for (int r = 0; r < MR; r++)
					prefetch_ahead(row_base[r] + ((size_t)bi * sizeof(q4_1_block)),
								   sizeof(q4_1_block));

				for (int r = 0; r < MR; r++) {
					const q4_1_block *b =
						(const q4_1_block *)(row_base[r] + ((size_t)bi * sizeof(q4_1_block)));
					const uint8x16_t q	  = vld1q_u8(b->qs);
					const uint8x16_t lo_u = vandq_u8(q, vdupq_n_u8(0x0F));
					const uint8x16_t hi_u = vshrq_n_u8(q, 4);
					const int8x16_t	 lo	  = vreinterpretq_s8_u8(lo_u);
					const int8x16_t	 hi	  = vreinterpretq_s8_u8(hi_u);
					const float		 d_w  = f16_to_f32_fast(b->d);
					const float		 m_w  = f16_to_f32_fast(b->m);

					const int32x4_t	  sumi4	 = q4_dot_x4_sumi4(lo, hi, xq_lo, xq_hi);
					const float32x4_t sumi_f = vcvtq_f32_s32(sumi4);
					acc_dot[r]				 = vfmaq_f32(acc_dot[r], xs_vec, vdupq_n_f32(m_w));
					acc_dot[r] = vfmaq_f32(acc_dot[r], vmulq_n_f32(xd_vec, d_w), sumi_f);
				}
			}

			for (int r = 0; r < MR; r++) {
				float32x4_t total = acc_dot[r];
				float		tmp[4];
				vst1q_f32(tmp, total);
				for (int c = 0; c < NR; c++)
					y[((size_t)(t + c) * y_row_stride) + (i + r)] = tmp[c];
			}
		}

		for (; t < m; t++) {
			matmul_q4_1_q8_qonly_f32_row(row_base[0], xq + ((size_t)t * xq_row_stride_blocks),
										 y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const q4_1_block *row =
			(const q4_1_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			const q8_1_block *xrow = xq + ((size_t)t * xq_row_stride_blocks);
			float			  sumf = 0.0f;
			for (int bi = 0; bi < blocks_per_row; bi++) {
				const uint8_t *restrict qs = row[bi].qs;
				const int8_t *restrict xq8 = xrow[bi].qs;
				int sumi0 = 0, sumi1 = 0;
				for (int j = 0; j < 16; j++) {
					sumi0 += (int)(qs[j] & 0xF) * (int)xq8[j];
					sumi1 += (int)(qs[j] >> 4) * (int)xq8[j + 16];
				}
				float d	 = f16_to_f32_fast(row[bi].d) * f16_to_f32_fast(xrow[bi].d);
				float mw = f16_to_f32_fast(row[bi].m);
				float sx = f16_to_f32_fast(xrow[bi].s);
				sumf	 = fmaf(d, (float)(sumi0 + sumi1), fmaf(mw, sx, sumf));
			}
			y[((size_t)t * y_row_stride) + i] = sumf;
		}
	}
}

#undef NR

MK_A64_ROW_DRIVER(matmul_q5_0_q8_qonly_f32_row, q5_0_block, q8_0_block, 32, mk_a64_q5_0_acc)

#if defined(__ARM_FEATURE_MATMUL_INT8)
static void matmul_q5_0_q8_qonly_f32_i8mm(const void *w, const q8_0_block *restrict xq,
										  size_t	  xq_row_stride_blocks, float *restrict y,
										  int y_row_stride, int n, int k, int m) {
	const int		  blocks_per_row = k / 32;
	const size_t	  row_stride	 = (size_t)blocks_per_row * sizeof(q5_0_block);
	const q5_0_block *Wb			 = w;
	int				  i				 = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		const int n_bi_tiles = (m / I8MM_NR) > 0 ? blocks_per_row : 0;

		static _Thread_local int8x16_t(*lo_cache)[MR] = NULL;
		static _Thread_local int8x16_t(*hi_cache)[MR] = NULL;
		static _Thread_local float (*d_w_cache)[MR]	  = NULL;
		static _Thread_local int cache_cap			  = 0;

		int tile_ok = 1;
		if (n_bi_tiles > 0) {
			tile_ok = a64_cache_reserve(&cache_cap, n_bi_tiles,
										A64_CACHE_SLOTS({(void **)&lo_cache, sizeof(*lo_cache)},
														{(void **)&hi_cache, sizeof(*hi_cache)},
														{(void **)&d_w_cache, sizeof(*d_w_cache)}));

			for (int bi = 0; tile_ok && bi < n_bi_tiles; bi++) {
				for (int r = 0; r < MR; r++)
					prefetch_ahead(row_base[r] + ((size_t)bi * sizeof(q5_0_block)),
								   sizeof(q5_0_block));
				for (int r = 0; r < MR; r++) {
					const q5_0_block *b =
						(const q5_0_block *)(row_base[r] + ((size_t)bi * sizeof(q5_0_block)));
					q5_0_unpack(b, &lo_cache[bi][r], &hi_cache[bi][r]);
					d_w_cache[bi][r] = f16_to_f32_fast(b->d);
				}
			}
		}

		int t = 0;
		if (tile_ok)
			t = i8mm_cached_tiles(xq, xq_row_stride_blocks, blocks_per_row, y, y_row_stride, i, m,
								  lo_cache, hi_cache, d_w_cache, false);

		for (; t < m; t++) {
			matmul_q5_0_q8_qonly_f32_row(row_base[0], xq + ((size_t)t * xq_row_stride_blocks),
										 y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const q5_0_block *row =
			(const q5_0_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			matmul_q5_0_q8_qonly_f32_row(row, xq + ((size_t)t * xq_row_stride_blocks),
										 y + ((size_t)t * y_row_stride) + i, 1, k);
		}
	}
}
#endif

#define NR 4

void matmul_q5_0_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
							  size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
							  int n, int k, int m) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
	matmul_q5_0_q8_qonly_f32_i8mm(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m);
	return;
#endif
	const int		  blocks_per_row = k / 32;
	const size_t	  row_stride	 = (size_t)blocks_per_row * sizeof(q5_0_block);
	const q5_0_block *Wb			 = w;
	int				  i				 = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		const int n_bi_tiles = (m / NR) > 1 ? blocks_per_row : 0;

		static _Thread_local int8x16_t(*lo_cache)[MR] = NULL;
		static _Thread_local int8x16_t(*hi_cache)[MR] = NULL;
		static _Thread_local float (*d_w_cache)[MR]	  = NULL;
		static _Thread_local int cache_cap			  = 0;

		int tile_ok = 1;
		if (n_bi_tiles > 0) {
			tile_ok = a64_cache_reserve(&cache_cap, n_bi_tiles,
										A64_CACHE_SLOTS({(void **)&lo_cache, sizeof(*lo_cache)},
														{(void **)&hi_cache, sizeof(*hi_cache)},
														{(void **)&d_w_cache, sizeof(*d_w_cache)}));

			for (int bi = 0; tile_ok && bi < n_bi_tiles; bi++) {
				for (int r = 0; r < MR; r++)
					prefetch_ahead(row_base[r] + ((size_t)bi * sizeof(q5_0_block)),
								   sizeof(q5_0_block));
				for (int r = 0; r < MR; r++) {
					const q5_0_block *b =
						(const q5_0_block *)(row_base[r] + ((size_t)bi * sizeof(q5_0_block)));
					q5_0_unpack(b, &lo_cache[bi][r], &hi_cache[bi][r]);
					d_w_cache[bi][r] = f16_to_f32_fast(b->d);
				}
			}
		}

		int t = 0;
		if (tile_ok && n_bi_tiles > 0)
			t = q4_cached_tiles_nr(xq, xq_row_stride_blocks, blocks_per_row, y, y_row_stride, i, m,
								   lo_cache, hi_cache, d_w_cache, false);

		for (; t < m; t++) {
			matmul_q5_0_q8_qonly_f32_row(row_base[0], xq + ((size_t)t * xq_row_stride_blocks),
										 y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const q5_0_block *row =
			(const q5_0_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			const q8_0_block *xrow = xq + ((size_t)t * xq_row_stride_blocks);
			int8x16_t		  lo, hi;
			float			  sumf = 0.0f;
			for (int bi = 0; bi < blocks_per_row; bi++) {
				q5_0_unpack(&row[bi], &lo, &hi);
				const int8x16_t xlo	 = vld1q_s8(xrow[bi].qs);
				const int8x16_t xhi	 = vld1q_s8(xrow[bi].qs + 16);
				const int32_t	sumi = vaddvq_s32(q5_dot(lo, hi, xlo, xhi));
				const float		d	 = f16_to_f32_fast(row[bi].d) * f16_to_f32_fast(xrow[bi].d);
				sumf				 = fmaf(d, (float)sumi, sumf);
			}
			y[((size_t)t * y_row_stride) + i] = sumf;
		}
	}
}

#undef NR

MK_A64_ROW_DRIVER(matmul_q8_0_q8_qonly_f32_row, q8_0_block, q8_0_block, 32, mk_a64_q8_0_acc)

#if defined(__ARM_FEATURE_MATMUL_INT8)
static void matmul_q8_0_q8_qonly_f32_i8mm(const void *w, const q8_0_block *restrict xq,
										  size_t	  xq_row_stride_blocks, float *restrict y,
										  int y_row_stride, int n, int k, int m) {
	const int		  blocks_per_row = k / 32;
	const size_t	  row_stride	 = (size_t)blocks_per_row * sizeof(q8_0_block);
	const q8_0_block *Wb			 = w;
	int				  i				 = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		int t = 0;
		for (; t + I8MM_NR <= m; t += I8MM_NR) {
			float32x4_t facc[MR / 2][I8MM_NR / 2];
			for (int p = 0; p < MR / 2; p++)
				for (int c = 0; c < I8MM_NR / 2; c++)
					facc[p][c] = vdupq_n_f32(0.0f);

			const q8_0_block *xrow[I8MM_NR];
			for (int c = 0; c < I8MM_NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				for (int r = 0; r < MR; r++)
					prefetch_ahead(row_base[r] + ((size_t)bi * sizeof(q8_0_block)),
								   sizeof(q8_0_block));

				int8x16_t xq_lo[I8MM_NR];
				int8x16_t xq_hi[I8MM_NR];
				float	  xd[I8MM_NR];
				i8mm_load_x_q8_0(xrow, bi, xq_lo, xq_hi, xd);

				int8x16_t bvec[I8MM_NR / 2][4];
				i8mm_make_bvec(xq_lo, xq_hi, bvec);

				for (int p = 0; p < MR / 2; p++) {
					const q8_0_block *b0 =
						(const q8_0_block *)(row_base[2 * p] + ((size_t)bi * sizeof(q8_0_block)));
					const q8_0_block *b1  = (const q8_0_block *)(row_base[2 * p + 1] +
																 ((size_t)bi * sizeof(q8_0_block)));
					const float		  dwa = f16_to_f32_fast(b0->d);
					const float		  dwb = f16_to_f32_fast(b1->d);

					const int8x16_t w0		= vld1q_s8(b0->qs);
					const int8x16_t w1		= vld1q_s8(b1->qs);
					const int8x16_t wh0		= vld1q_s8(b0->qs + 16);
					const int8x16_t wh1		= vld1q_s8(b1->qs + 16);
					const int8x16_t avec[4] = {
						vcombine_s8(vget_low_s8(w0), vget_low_s8(w1)),
						vcombine_s8(vget_high_s8(w0), vget_high_s8(w1)),
						vcombine_s8(vget_low_s8(wh0), vget_low_s8(wh1)),
						vcombine_s8(vget_high_s8(wh0), vget_high_s8(wh1)),
					};

					const float32x4_t srow = vcombine_f32(vdup_n_f32(dwa), vdup_n_f32(dwb));

					i8mm_accum_plain(facc[p], bvec, avec, srow, xd, false);
				}
			}

			store_i8mm_acc_2x2(facc, y, y_row_stride, i, t);
		}

		for (; t < m; t++) {
			matmul_q8_0_q8_qonly_f32_row(row_base[0], xq + ((size_t)t * xq_row_stride_blocks),
										 y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const q8_0_block *row =
			(const q8_0_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			matmul_q8_0_q8_qonly_f32_row(row, xq + ((size_t)t * xq_row_stride_blocks),
										 y + ((size_t)t * y_row_stride) + i, 1, k);
		}
	}
}
#endif

#define NR 4

void matmul_q8_0_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
							  size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
							  int n, int k, int m) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
	matmul_q8_0_q8_qonly_f32_i8mm(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m);
	return;
#endif
#if defined(__ARM_FEATURE_SVE)
	matmul_q8_0_q8_qonly_f32_sve(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m);
	return;
#endif
	const int		  blocks_per_row = k / 32;
	const size_t	  row_stride	 = (size_t)blocks_per_row * sizeof(q8_0_block);
	const q8_0_block *Wb			 = w;
	int				  i				 = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		int t = 0;
		for (; t + NR <= m; t += NR) {
			float32x4_t acc_row[MR];
			for (int r = 0; r < MR; r++)
				acc_row[r] = vdupq_n_f32(0.0f);

			const q8_0_block *xrow[NR];
			for (int c = 0; c < NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				float	  xd[NR];
				int8x16_t xq_lo[NR];
				int8x16_t xq_hi[NR];
				for (int c = 0; c < NR; c++) {
					xd[c]	 = f16_to_f32_fast(xrow[c][bi].d);
					xq_lo[c] = vld1q_s8(xrow[c][bi].qs);
					xq_hi[c] = vld1q_s8(xrow[c][bi].qs + 16);
				}
				const float32x4_t xd_vec = vld1q_f32(xd);

				for (int r = 0; r < MR; r++)
					prefetch_ahead(row_base[r] + ((size_t)bi * sizeof(q8_0_block)),
								   sizeof(q8_0_block));

				for (int r = 0; r < MR; r++) {
					const q8_0_block *b =
						(const q8_0_block *)(row_base[r] + ((size_t)bi * sizeof(q8_0_block)));
					const float		d_w = f16_to_f32_fast(b->d);
					const int8x16_t lo	= vld1q_s8(b->qs);
					const int8x16_t hi	= vld1q_s8(b->qs + 16);

					const int32x4_t	  sumi4	 = q4_dot_x4_sumi4(lo, hi, xq_lo, xq_hi);
					const float32x4_t sumi_f = vcvtq_f32_s32(sumi4);
					acc_row[r] = vfmaq_f32(acc_row[r], vmulq_n_f32(xd_vec, d_w), sumi_f);
				}
			}

			store_acc_row_mr_nr(acc_row, y, y_row_stride, i, t, NR, false);
		}

		for (; t < m; t++) {
			matmul_q8_0_q8_qonly_f32_row(row_base[0], xq + ((size_t)t * xq_row_stride_blocks),
										 y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const q8_0_block *row =
			(const q8_0_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			const q8_0_block *xrow = xq + ((size_t)t * xq_row_stride_blocks);
			float			  sumf = 0.0f;
			for (int bi = 0; bi < blocks_per_row; bi++) {
				const int8_t *restrict qs  = row[bi].qs;
				const int8_t *restrict xq8 = xrow[bi].qs;
				const int8x16_t qs_lo	   = vld1q_s8(qs);
				const int8x16_t qs_hi	   = vld1q_s8(qs + 16);
				const int8x16_t x_lo	   = vld1q_s8(xq8);
				const int8x16_t x_hi	   = vld1q_s8(xq8 + 16);

#if defined(__ARM_FEATURE_DOTPROD)
				int32x4_t dot  = vdotq_s32(vdotq_s32(vdupq_n_s32(0), qs_lo, x_lo), qs_hi, x_hi);
				int32_t	  sumi = vaddvq_s32(dot);
#else
				int16x8_t p0  = vmull_s8(vget_low_s8(qs_lo), vget_low_s8(x_lo));
				int16x8_t p1  = vmull_s8(vget_high_s8(qs_lo), vget_high_s8(x_lo));
				int16x8_t p2  = vmull_s8(vget_low_s8(qs_hi), vget_low_s8(x_hi));
				int16x8_t p3  = vmull_s8(vget_high_s8(qs_hi), vget_high_s8(x_hi));
				int32x4_t dot = vpaddlq_s16(p0);
				dot			  = vpadalq_s16(dot, p1);
				dot			  = vpadalq_s16(dot, p2);
				dot			  = vpadalq_s16(dot, p3);
				int32_t sumi  = vaddvq_s32(dot);
#endif
				float d = f16_to_f32_fast(row[bi].d) * f16_to_f32_fast(xrow[bi].d);
				sumf	= fmaf(d, (float)sumi, sumf);
			}
			y[((size_t)t * y_row_stride) + i] = sumf;
		}
	}
}

#undef NR

MK_A64_ROW_DRIVER(matmul_q4_k_q8_k_qonly_f32_row, q4_k_block, q8_k_block, 256, mk_a64_q4_k_acc)

#define NR 4

void matmul_q4_k_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
								size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
								int n, int k, int m) {
	int				  blocks_per_row = k / 256;
	size_t			  row_stride	 = (size_t)blocks_per_row * sizeof(q4_k_block);
	const q4_k_block *Wb			 = w;
	int				  i				 = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		const int n_bi_tiles = (m / NR) > 1 ? blocks_per_row : 0;

		static _Thread_local uint8x16_t(*wlo_cache)[MR][4][2] = NULL;
		static _Thread_local uint8x16_t(*whi_cache)[MR][4][2] = NULL;
		static _Thread_local int32x4_t(*s_lo_cache)[MR][4]	  = NULL;
		static _Thread_local int32x4_t(*s_hi_cache)[MR][4]	  = NULL;
		static _Thread_local int32_t (*m_lo_cache)[MR][4]	  = NULL;
		static _Thread_local int32_t (*m_hi_cache)[MR][4]	  = NULL;
		static _Thread_local float (*d_w_cache)[MR]			  = NULL;
		static _Thread_local float (*dmin_w_cache)[MR]		  = NULL;
		static _Thread_local int cache_cap					  = 0;

		int tile_ok = 1;
		if (n_bi_tiles > 0) {
			tile_ok =
				a64_cache_reserve(&cache_cap, n_bi_tiles,
								  A64_CACHE_SLOTS({(void **)&wlo_cache, sizeof(*wlo_cache)},
												  {(void **)&whi_cache, sizeof(*whi_cache)},
												  {(void **)&s_lo_cache, sizeof(*s_lo_cache)},
												  {(void **)&s_hi_cache, sizeof(*s_hi_cache)},
												  {(void **)&m_lo_cache, sizeof(*m_lo_cache)},
												  {(void **)&m_hi_cache, sizeof(*m_hi_cache)},
												  {(void **)&d_w_cache, sizeof(*d_w_cache)},
												  {(void **)&dmin_w_cache, sizeof(*dmin_w_cache)}));

			for (int bi = 0; tile_ok && bi < n_bi_tiles; bi++) {
				for (int r = 0; r < MR; r++)
					prefetch_ahead(row_base[r] + ((size_t)bi * sizeof(q4_k_block)),
								   sizeof(q4_k_block));
				for (int r = 0; r < MR; r++) {
					const q4_k_block *restrict b =
						(const q4_k_block *)(row_base[r] + ((size_t)bi * sizeof(q4_k_block)));
					d_w_cache[bi][r]			   = f16_to_f32_fast(b->d);
					dmin_w_cache[bi][r]			   = f16_to_f32_fast(b->dmin);
					const uint8_t *restrict qbytes = b->qs;
					const uint8_t *restrict sc	   = b->scales;

					int is = 0;
					for (int g = 0; g < 4; g++) {
						uint8_t scu8;
						uint8_t mu8;
						get_scale_min_k4(is + 0, sc, &scu8, &mu8);
						s_lo_cache[bi][r][g] = vdupq_n_s32((int32_t)scu8);
						m_lo_cache[bi][r][g] = (int32_t)mu8;
						get_scale_min_k4(is + 1, sc, &scu8, &mu8);
						s_hi_cache[bi][r][g] = vdupq_n_s32((int32_t)scu8);
						m_hi_cache[bi][r][g] = (int32_t)mu8;
						is += 2;

						const uint8_t *restrict qg = qbytes + (g * 32);
						for (int half = 0; half < 2; half++) {
							uint8x16_t qg_v			  = vld1q_u8(qg + half * 16);
							wlo_cache[bi][r][g][half] = vandq_u8(qg_v, vdupq_n_u8(0x0F));
							whi_cache[bi][r][g][half] = vshrq_n_u8(qg_v, 4);
						}
					}
				}
			}
		}

		int t = 0;
		for (; tile_ok && n_bi_tiles > 0 && t + NR <= m; t += NR) {
			float32x4_t acc_row[MR];
			for (int r = 0; r < MR; r++)
				acc_row[r] = vdupq_n_f32(0.0f);

			const q8_k_block *xrow[NR];
			for (int c = 0; c < NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				uint8x16_t(*wlo)[4][2] = wlo_cache[bi];
				uint8x16_t(*whi)[4][2] = whi_cache[bi];
				int32x4_t(*s_lo)[4]	   = s_lo_cache[bi];
				int32x4_t(*s_hi)[4]	   = s_hi_cache[bi];
				int32_t (*m_lo)[4]	   = m_lo_cache[bi];
				int32_t (*m_hi)[4]	   = m_hi_cache[bi];
				float *d_w			   = d_w_cache[bi];
				float *dmin_w		   = dmin_w_cache[bi];

				float	  xd_arr[NR];
				int32_t	  bsum_pre[NR][8];
				int8x16_t xq_cache[NR][4][2][2];

				for (int c = 0; c < NR; c++) {
					const q8_k_block *restrict xb = &xrow[c][bi];
					xd_arr[c]					  = xb->d;
					const int8_t *restrict xq8	  = xb->qs;
					const int16_t *restrict bs	  = xb->bsums;

					for (int g = 0; g < 4; g++) {
						int ib					 = g * 4;
						bsum_pre[c][g * 2]		 = (int32_t)bs[ib] + (int32_t)bs[ib + 1];
						bsum_pre[c][(g * 2) + 1] = (int32_t)bs[ib + 2] + (int32_t)bs[ib + 3];
					}

					for (int g = 0; g < 4; g++) {
						const int8_t *xq0 = xq8 + (g * 64);
						const int8_t *xq1 = xq8 + (g * 64) + 32;
						for (int half = 0; half < 2; half++) {
							xq_cache[c][g][half][0] = vld1q_s8(xq0 + half * 16);
							xq_cache[c][g][half][1] = vld1q_s8(xq1 + half * 16);
						}
					}
				}

				const float32x4_t xd_vec = vld1q_f32(xd_arr);

				for (int r = 0; r < MR; r++) {
					const float32x4_t d_vec	   = vmulq_f32(xd_vec, vdupq_n_f32(d_w[r]));
					int32x4_t		  summ_vec = vdupq_n_s32(0);
					for (int g = 0; g < 4; g++) {
						int32x4_t d0_c[NR];
						int32x4_t d1_c[NR];
						for (int c = 0; c < NR; c++) {
							d0_c[c] = vdupq_n_s32(0);
							d1_c[c] = vdupq_n_s32(0);
						}
						for (int half = 0; half < 2; half++) {
							int8x16_t wlo_s = vreinterpretq_s8_u8(wlo[r][g][half]);
							int8x16_t whi_s = vreinterpretq_s8_u8(whi[r][g][half]);
							for (int c = 0; c < NR; c++) {
#if defined(__ARM_FEATURE_DOTPROD)
								d0_c[c] = vdotq_s32(d0_c[c], wlo_s, xq_cache[c][g][half][0]);
								d1_c[c] = vdotq_s32(d1_c[c], whi_s, xq_cache[c][g][half][1]);
#else
								int8x16_t xq0_v = xq_cache[c][g][half][0];
								int8x16_t xq1_v = xq_cache[c][g][half][1];
								int16x8_t p0_lo = vmull_s8(vget_low_s8(wlo_s), vget_low_s8(xq0_v));
								int16x8_t p0_hi =
									vmull_s8(vget_high_s8(wlo_s), vget_high_s8(xq0_v));
								int16x8_t p1_lo = vmull_s8(vget_low_s8(whi_s), vget_low_s8(xq1_v));
								int16x8_t p1_hi =
									vmull_s8(vget_high_s8(whi_s), vget_high_s8(xq1_v));
								d0_c[c] = vpadalq_s16(d0_c[c], p0_lo);
								d0_c[c] = vpadalq_s16(d0_c[c], p0_hi);
								d1_c[c] = vpadalq_s16(d1_c[c], p1_lo);
								d1_c[c] = vpadalq_s16(d1_c[c], p1_hi);
#endif
							}
						}
						const int32x4_t d0_01		= vpaddq_s32(d0_c[0], d0_c[1]);
						const int32x4_t d0_23		= vpaddq_s32(d0_c[2], d0_c[3]);
						const int32x4_t d0_pack		= vpaddq_s32(d0_01, d0_23);
						const int32x4_t d1_01		= vpaddq_s32(d1_c[0], d1_c[1]);
						const int32x4_t d1_23		= vpaddq_s32(d1_c[2], d1_c[3]);
						const int32x4_t d1_pack		= vpaddq_s32(d1_01, d1_23);
						int32_t			s_lo_scalar = vgetq_lane_s32(s_lo[r][g], 0);
						int32_t			s_hi_scalar = vgetq_lane_s32(s_hi[r][g], 0);
						int32x4_t		sumi_vec	= vmulq_n_s32(d0_pack, s_lo_scalar);
						sumi_vec					= vmlaq_n_s32(sumi_vec, d1_pack, s_hi_scalar);
						float32x4_t d_vec			= vmulq_f32(xd_vec, vdupq_n_f32(d_w[r]));
						acc_row[r] = vfmaq_f32(acc_row[r], d_vec, vcvtq_f32_s32(sumi_vec));
						int32x4_t bsum_lo_vec = {bsum_pre[0][g * 2], bsum_pre[1][g * 2],
												 bsum_pre[2][g * 2], bsum_pre[3][g * 2]};
						int32x4_t bsum_hi_vec = {bsum_pre[0][g * 2 + 1], bsum_pre[1][g * 2 + 1],
												 bsum_pre[2][g * 2 + 1], bsum_pre[3][g * 2 + 1]};
						summ_vec			  = vmlaq_n_s32(summ_vec, bsum_lo_vec, m_lo[r][g]);
						summ_vec			  = vmlaq_n_s32(summ_vec, bsum_hi_vec, m_hi[r][g]);
					}
					float32x4_t dm_vec = vmulq_f32(xd_vec, vdupq_n_f32(dmin_w[r]));
					float32x4_t prod   = vmulq_f32(vcvtq_f32_s32(summ_vec), dm_vec);
					acc_row[r]		   = vsubq_f32(acc_row[r], prod);
				}
			}

			store_acc_row_mr_nr(acc_row, y, y_row_stride, i, t, NR, false);
		}

		for (; t < m; t++) {
			matmul_q4_k_q8_k_qonly_f32_row((const uint8_t *)Wb + ((size_t)i * row_stride),
										   xq + ((size_t)t * xq_row_stride_blocks),
										   y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const q4_k_block *row =
			(const q4_k_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			const q8_k_block *xrow = xq + ((size_t)t * xq_row_stride_blocks);
			float			  sumf = 0.0f;
			for (int bi = 0; bi < blocks_per_row; bi++) {
				const q4_k_block *restrict b   = &row[bi];
				const q8_k_block *restrict xb  = &xrow[bi];
				float d						   = xb->d * f16_to_f32_fast(b->d);
				float dmin					   = xb->d * f16_to_f32_fast(b->dmin);
				const uint8_t *restrict qbytes = b->qs;
				const uint8_t *restrict sc	   = b->scales;
				const int8_t *restrict xq8	   = xb->qs;
				const int16_t *restrict bs	   = xb->bsums;
				int32_t summ				   = 0;
				int		is					   = 0;
				int		ib					   = 0;
				uint8_t scu8;
				uint8_t mu8;
				for (int g = 0; g < 4; g++) {
					get_scale_min_k4(is + 0, sc, &scu8, &mu8);
					int s0 = scu8;
					int m0 = mu8;
					get_scale_min_k4(is + 1, sc, &scu8, &mu8);
					int s1					   = scu8;
					int m1					   = mu8;
					const uint8_t *restrict qg = qbytes + (g * 32);
					const int8_t *restrict xq0 = xq8 + (g * 64);
					const int8_t *restrict xq1 = xq8 + (g * 64) + 32;
					int32_t dot0			   = 0;
					int32_t dot1			   = 0;
					for (int l = 0; l < 32; l++) {
						uint8_t byte = qg[l];
						dot0 += (int32_t)(byte & 0xF) * (int32_t)xq0[l];
						dot1 += (int32_t)(byte >> 4) * (int32_t)xq1[l];
					}
					sumf = fmaf(d, (float)((s0 * dot0) + (s1 * dot1)), sumf);
					summ += m0 * (int)(bs[ib] + bs[ib + 1]);
					ib += 2;
					summ += m1 * (int)(bs[ib] + bs[ib + 1]);
					ib += 2;
					is += 2;
				}
				float prod = (float)summ * dmin;
				__asm__ volatile("" : "+w"(prod));
				sumf = sumf - prod;
			}
			y[((size_t)t * y_row_stride) + i] = sumf;
		}
	}
}

#undef NR

MK_A64_ROW_DRIVER(matmul_q5_k_q8_k_qonly_f32_row, q5_k_block, q8_k_block, 256, mk_a64_q5_k_acc)

#define NR 4

static inline __attribute__((always_inline)) void
q5k_accum_block(int8x16_t (*lo_cache)[MATMUL_MR][4][2], int8x16_t (*hi_cache)[MATMUL_MR][4][2],
				int32_t (*s0_cache)[MATMUL_MR][4], int32_t (*s1_cache)[MATMUL_MR][4],
				int32_t (*m0_cache)[MATMUL_MR][4], int32_t (*m1_cache)[MATMUL_MR][4],
				float (*d_cache)[MATMUL_MR], float (*dmin_cache)[MATMUL_MR],
				const q8_k_block *const xrow[NR], int bi, float32x4_t acc_row[MATMUL_MR]) {
	int8x16_t(*lo)[4][2] = lo_cache[bi];
	int8x16_t(*hi)[4][2] = hi_cache[bi];
	int32_t (*s0)[4]	 = s0_cache[bi];
	int32_t (*s1)[4]	 = s1_cache[bi];
	int32_t (*m0)[4]	 = m0_cache[bi];
	int32_t (*m1)[4]	 = m1_cache[bi];
	float *d			 = d_cache[bi];
	float *dmin			 = dmin_cache[bi];

	float xd_arr[NR];

	int32_t bsum_lo[4][NR];
	int32_t bsum_hi[4][NR];

	for (int c = 0; c < NR; c++) {
		const q8_k_block *restrict xb = &xrow[c][bi];
		xd_arr[c]					  = xb->d;
		const int16_t *restrict bs	  = xb->bsums;
		for (int g = 0; g < 4; g++) {
			int ib		  = g * 4;
			bsum_lo[g][c] = (int32_t)bs[ib] + (int32_t)bs[ib + 1];
			bsum_hi[g][c] = (int32_t)bs[ib + 2] + (int32_t)bs[ib + 3];
		}
	}

	const float32x4_t xd_vec = vld1q_f32(xd_arr);

	for (int r = 0; r < MATMUL_MR; r++) {
		const float32x4_t d_vec	   = vmulq_f32(xd_vec, vdupq_n_f32(d[r]));
		int32x4_t		  summ_vec = vdupq_n_s32(0);

		for (int g = 0; g < 4; g++) {
			int32x4_t d0_c[NR];
			int32x4_t d1_c[NR];
			for (int c = 0; c < NR; c++) {
				d0_c[c] = vdupq_n_s32(0);
				d1_c[c] = vdupq_n_s32(0);
			}

			for (int half = 0; half < 2; half++) {
				int8x16_t lo_v = lo[r][g][half];
				int8x16_t hi_v = hi[r][g][half];
				for (int c = 0; c < NR; c++) {
					const int8_t *xq8	= xrow[c][bi].qs + g * 64 + half * 16;
					int8x16_t	  xq0_v = load_s8x16_ldr(xq8);
					int8x16_t	  xq1_v = load_s8x16_ldr(xq8 + 32);
#if defined(__ARM_FEATURE_DOTPROD)
					d0_c[c] = vdotq_s32(d0_c[c], lo_v, xq0_v);
					d1_c[c] = vdotq_s32(d1_c[c], hi_v, xq1_v);
#else
					int16x8_t p0_lo = vmull_s8(vget_low_s8(lo_v), vget_low_s8(xq0_v));
					int16x8_t p0_hi = vmull_s8(vget_high_s8(lo_v), vget_high_s8(xq0_v));
					d0_c[c]			= vpadalq_s16(d0_c[c], p0_lo);
					d0_c[c]			= vpadalq_s16(d0_c[c], p0_hi);

					int16x8_t p1_lo = vmull_s8(vget_low_s8(hi_v), vget_low_s8(xq1_v));
					int16x8_t p1_hi = vmull_s8(vget_high_s8(hi_v), vget_high_s8(xq1_v));
					d1_c[c]			= vpadalq_s16(d1_c[c], p1_lo);
					d1_c[c]			= vpadalq_s16(d1_c[c], p1_hi);
#endif
				}
			}

			const int32x4_t d0_01	 = vpaddq_s32(d0_c[0], d0_c[1]);
			const int32x4_t d0_23	 = vpaddq_s32(d0_c[2], d0_c[3]);
			const int32x4_t dot0_vec = vpaddq_s32(d0_01, d0_23);
			const int32x4_t d1_01	 = vpaddq_s32(d1_c[0], d1_c[1]);
			const int32x4_t d1_23	 = vpaddq_s32(d1_c[2], d1_c[3]);
			const int32x4_t dot1_vec = vpaddq_s32(d1_01, d1_23);

			int32x4_t sumi_vec = vmulq_n_s32(dot0_vec, s0[r][g]);
			sumi_vec		   = vmlaq_n_s32(sumi_vec, dot1_vec, s1[r][g]);
			acc_row[r]		   = vfmaq_f32(acc_row[r], d_vec, vcvtq_f32_s32(sumi_vec));

			int32x4_t bsum_lo_vec = vld1q_s32(&bsum_lo[g][0]);
			int32x4_t bsum_hi_vec = vld1q_s32(&bsum_hi[g][0]);
			summ_vec			  = vmlaq_n_s32(summ_vec, bsum_lo_vec, m0[r][g]);
			summ_vec			  = vmlaq_n_s32(summ_vec, bsum_hi_vec, m1[r][g]);
		}

		float32x4_t dm_vec = vmulq_f32(xd_vec, vdupq_n_f32(dmin[r]));
		float32x4_t prod   = vmulq_f32(vcvtq_f32_s32(summ_vec), dm_vec);
		acc_row[r]		   = vsubq_f32(acc_row[r], prod);
	}
}

void matmul_q5_k_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
								size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
								int n, int k, int m) {
	int				  blocks_per_row = k / 256;
	size_t			  row_stride	 = (size_t)blocks_per_row * sizeof(q5_k_block);
	const q5_k_block *Wb			 = w;
	int				  i				 = 0;

	const uint8x16_t mask_0F  = vdupq_n_u8(0x0F);
	const uint8x16_t mask_16  = vdupq_n_u8(16);
	const uint8x16_t zero_vec = vdupq_n_u8(0);

	for (; i + MATMUL_MR <= n; i += MATMUL_MR) {
		const uint8_t *row_base[MATMUL_MR];
		for (int r = 0; r < MATMUL_MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		const int n_bi_tiles = (m / NR) > 1 ? blocks_per_row : 0;

		static _Thread_local int8x16_t(*lo_cache)[MATMUL_MR][4][2] = NULL;
		static _Thread_local int8x16_t(*hi_cache)[MATMUL_MR][4][2] = NULL;
		static _Thread_local int32_t (*s0_cache)[MATMUL_MR][4]	   = NULL;
		static _Thread_local int32_t (*s1_cache)[MATMUL_MR][4]	   = NULL;
		static _Thread_local int32_t (*m0_cache)[MATMUL_MR][4]	   = NULL;
		static _Thread_local int32_t (*m1_cache)[MATMUL_MR][4]	   = NULL;
		static _Thread_local float (*d_cache)[MATMUL_MR]		   = NULL;
		static _Thread_local float (*dmin_cache)[MATMUL_MR]		   = NULL;
		static _Thread_local int cache_cap						   = 0;

		int tile_ok = 1;
		if (n_bi_tiles > 0) {
			tile_ok =
				a64_cache_reserve(&cache_cap, n_bi_tiles,
								  A64_CACHE_SLOTS({(void **)&lo_cache, sizeof(*lo_cache)},
												  {(void **)&hi_cache, sizeof(*hi_cache)},
												  {(void **)&s0_cache, sizeof(*s0_cache)},
												  {(void **)&s1_cache, sizeof(*s1_cache)},
												  {(void **)&m0_cache, sizeof(*m0_cache)},
												  {(void **)&m1_cache, sizeof(*m1_cache)},
												  {(void **)&d_cache, sizeof(*d_cache)},
												  {(void **)&dmin_cache, sizeof(*dmin_cache)}));

			for (int bi = 0; tile_ok && bi < n_bi_tiles; bi++) {
				for (int r = 0; r < MATMUL_MR; r++)
					prefetch_ahead(row_base[r] + ((size_t)bi * sizeof(q5_k_block)),
								   sizeof(q5_k_block));

				for (int r = 0; r < MATMUL_MR; r++) {
					const q5_k_block *restrict b =
						(const q5_k_block *)(row_base[r] + ((size_t)bi * sizeof(q5_k_block)));
					d_cache[bi][r]				   = f16_to_f32_fast(b->d);
					dmin_cache[bi][r]			   = f16_to_f32_fast(b->dmin);
					const uint8_t *restrict qbytes = b->qs;
					const uint8_t *restrict qh	   = b->qh;
					const uint8_t *restrict sc	   = b->scales;

					int		   is	  = 0;
					uint8x16_t u1_vec = vdupq_n_u8(1);
					uint8x16_t u2_vec = vdupq_n_u8(2);

					for (int g = 0; g < 4; g++) {
						uint8_t scu8;
						uint8_t mu8;
						get_scale_min_k4(is + 0, sc, &scu8, &mu8);
						s0_cache[bi][r][g] = (int32_t)scu8;
						m0_cache[bi][r][g] = (int32_t)mu8;
						get_scale_min_k4(is + 1, sc, &scu8, &mu8);
						s1_cache[bi][r][g] = (int32_t)scu8;
						m1_cache[bi][r][g] = (int32_t)mu8;
						is += 2;

						const uint8_t *restrict qsg = qbytes + (g * 32);

						for (int half = 0; half < 2; half++) {
							uint8x16_t qg_v = vld1q_u8(qsg + half * 16);
							uint8x16_t qh_v = vld1q_u8(qh + half * 16);

							uint8x16_t lo_nibble = vandq_u8(qg_v, mask_0F);
							uint8x16_t hi_nibble = vshrq_n_u8(qg_v, 4);

							uint8x16_t bit0 = vandq_u8(qh_v, u1_vec);
							uint8x16_t bit1 = vandq_u8(qh_v, u2_vec);

							uint8x16_t nz0	= vceqq_u8(bit0, zero_vec);
							uint8x16_t nz1	= vceqq_u8(bit1, zero_vec);
							uint8x16_t add0 = vandq_u8(vmvnq_u8(nz0), mask_16);
							uint8x16_t add1 = vandq_u8(vmvnq_u8(nz1), mask_16);

							uint8x16_t lo_u = vaddq_u8(lo_nibble, add0);
							uint8x16_t hi_u = vaddq_u8(hi_nibble, add1);

							lo_cache[bi][r][g][half] = vreinterpretq_s8_u8(lo_u);
							hi_cache[bi][r][g][half] = vreinterpretq_s8_u8(hi_u);
						}

						u1_vec = vshlq_n_u8(u1_vec, 2);
						u2_vec = vshlq_n_u8(u2_vec, 2);
					}
				}
			}
		}

		int t = 0;
		for (; tile_ok && n_bi_tiles > 0 && t + NR <= m; t += NR) {
			float32x4_t acc_row[MATMUL_MR];
			for (int r = 0; r < MATMUL_MR; r++)
				acc_row[r] = vdupq_n_f32(0.0f);

			const q8_k_block *xrow[NR];
			for (int c = 0; c < NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++)
				q5k_accum_block(lo_cache, hi_cache, s0_cache, s1_cache, m0_cache, m1_cache, d_cache,
								dmin_cache, xrow, bi, acc_row);

			for (int r = 0; r < MATMUL_MR; r++) {
				float tmp[4];
				vst1q_f32(tmp, acc_row[r]);
				for (int c = 0; c < NR; c++)
					y[((size_t)(t + c) * y_row_stride) + (i + r)] = tmp[c];
			}
		}

		for (; t < m; t++) {
			matmul_q5_k_q8_k_qonly_f32_row(row_base[0], xq + ((size_t)t * xq_row_stride_blocks),
										   y + ((size_t)t * y_row_stride) + i, MATMUL_MR, k);
		}
	}

	for (; i < n; i++) {
		const q5_k_block *row =
			(const q5_k_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			matmul_q5_k_q8_k_qonly_f32_row(row, xq + ((size_t)t * xq_row_stride_blocks),
										   y + ((size_t)t * y_row_stride) + i, 1, k);
		}
	}
}

#undef NR

static inline void q6_k_unpack_2blk(const uint8_t *restrict ql, const uint8_t *restrict qh,
									int8_t *restrict a) {
	const uint8x16_t mask_0F = vdupq_n_u8(0x0F);
	const uint8x16_t mask_03 = vdupq_n_u8(0x03);
	const uint8x16_t mask_0C = vdupq_n_u8(0x0C);
	const uint8x16_t mask_30 = vdupq_n_u8(0x30);
	const uint8x16_t mask_C0 = vdupq_n_u8(0xC0);
	const int8x16_t	 bias_32 = vdupq_n_s8(32);
	for (int n_iter = 0; n_iter < 2; n_iter++) {
		uint8x16_t ql_v0 = vld1q_u8(ql);
		uint8x16_t ql_v1 = vld1q_u8(ql + 16);
		uint8x16_t ql_v2 = vld1q_u8(ql + 32);
		uint8x16_t ql_v3 = vld1q_u8(ql + 48);
		uint8x16_t qh_v0 = vld1q_u8(qh);
		uint8x16_t qh_v1 = vld1q_u8(qh + 16);

		uint8x16_t q0 = vorrq_u8(vandq_u8(ql_v0, mask_0F), vshlq_n_u8(vandq_u8(qh_v0, mask_03), 4));
		uint8x16_t q1 = vorrq_u8(vandq_u8(ql_v1, mask_0F), vshlq_n_u8(vandq_u8(qh_v1, mask_03), 4));
		uint8x16_t q2 = vorrq_u8(vandq_u8(ql_v2, mask_0F), vshlq_n_u8(vandq_u8(qh_v0, mask_0C), 2));
		uint8x16_t q3 = vorrq_u8(vandq_u8(ql_v3, mask_0F), vshlq_n_u8(vandq_u8(qh_v1, mask_0C), 2));
		uint8x16_t q4 = vorrq_u8(vshrq_n_u8(ql_v0, 4), vandq_u8(qh_v0, mask_30));
		uint8x16_t q5 = vorrq_u8(vshrq_n_u8(ql_v1, 4), vandq_u8(qh_v1, mask_30));
		uint8x16_t q6 = vorrq_u8(vshrq_n_u8(ql_v2, 4), vshrq_n_u8(vandq_u8(qh_v0, mask_C0), 2));
		uint8x16_t q7 = vorrq_u8(vshrq_n_u8(ql_v3, 4), vshrq_n_u8(vandq_u8(qh_v1, mask_C0), 2));
		vst1q_s8(a, vsubq_s8(vreinterpretq_s8_u8(q0), bias_32));
		vst1q_s8(a + 16, vsubq_s8(vreinterpretq_s8_u8(q1), bias_32));
		vst1q_s8(a + 32, vsubq_s8(vreinterpretq_s8_u8(q2), bias_32));
		vst1q_s8(a + 48, vsubq_s8(vreinterpretq_s8_u8(q3), bias_32));
		vst1q_s8(a + 64, vsubq_s8(vreinterpretq_s8_u8(q4), bias_32));
		vst1q_s8(a + 80, vsubq_s8(vreinterpretq_s8_u8(q5), bias_32));
		vst1q_s8(a + 96, vsubq_s8(vreinterpretq_s8_u8(q6), bias_32));
		vst1q_s8(a + 112, vsubq_s8(vreinterpretq_s8_u8(q7), bias_32));
		a += 128;
		ql += 64;
		qh += 32;
	}
}

MK_A64_ROW_DRIVER(matmul_q6_k_q8_qonly_f32_row, q6_k_block, q8_k_block, 256, mk_a64_q6_k_acc)

#if defined(__ARM_FEATURE_MATMUL_INT8)
static void matmul_q6_k_q8_qonly_f32_i8mm(const void *w, const q8_k_block *restrict xq,
										  size_t	  xq_row_stride_blocks, float *restrict y,
										  int y_row_stride, int n, int k, int m) {
	int				  blocks_per_row = k / 256;
	size_t			  row_stride	 = (size_t)blocks_per_row * sizeof(q6_k_block);
	const q6_k_block *Wb			 = w;
	int				  i				 = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		const int n_bi_tiles = (m / I8MM_NR) > 0 ? blocks_per_row : 0;

		static _Thread_local int8_t (*q_unpack_cache)[MR][256] = NULL;
		static _Thread_local float (*d_w_cache)[MR]			   = NULL;
		static _Thread_local int cache_cap					   = 0;

		int tile_ok = 1;
		if (n_bi_tiles > 0) {
			tile_ok = a64_cache_reserve(
				&cache_cap, n_bi_tiles,
				A64_CACHE_SLOTS({(void **)&q_unpack_cache, sizeof(*q_unpack_cache)},
								{(void **)&d_w_cache, sizeof(*d_w_cache)}));

			for (int bi = 0; tile_ok && bi < n_bi_tiles; bi++) {
				for (int r = 0; r < MR; r++)
					prefetch_ahead(row_base[r] + ((size_t)bi * sizeof(q6_k_block)),
								   sizeof(q6_k_block));
				for (int r = 0; r < MR; r++) {
					const q6_k_block *restrict b =
						(const q6_k_block *)(row_base[r] + ((size_t)bi * sizeof(q6_k_block)));
					d_w_cache[bi][r] = f16_to_f32_fast(b->d);

					const uint8_t *restrict ql = b->ql;
					const uint8_t *restrict qh = b->qh;
					int8_t *restrict a		   = q_unpack_cache[bi][r];
					q6_k_unpack_2blk(ql, qh, a);
				}
			}
		}

		int t = 0;
		for (; tile_ok && t + I8MM_NR <= m; t += I8MM_NR) {
			float32x4_t facc[MR / 2][I8MM_NR / 2];
			for (int p = 0; p < MR / 2; p++)
				for (int c = 0; c < I8MM_NR / 2; c++)
					facc[p][c] = vdupq_n_f32(0.0f);

			const q8_k_block *xrow[I8MM_NR];
			for (int c = 0; c < I8MM_NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				float d_xq_arr[I8MM_NR];
				const int8_t *restrict q8p[I8MM_NR];
				for (int c = 0; c < I8MM_NR; c++) {
					d_xq_arr[c] = xrow[c][bi].d;
					q8p[c]		= xrow[c][bi].qs;
				}

				int32x4_t iacc[MR / 2][I8MM_NR / 2];
				for (int p = 0; p < MR / 2; p++)
					for (int c = 0; c < I8MM_NR / 2; c++)
						iacc[p][c] = vdupq_n_s32(0);

				for (int j = 0; j < 16; j++) {
					int8x16_t bvec[I8MM_NR / 2][2];
					for (int cp = 0; cp < I8MM_NR / 2; cp++) {
						const int8_t   *xca = q8p[2 * cp] + 16 * j;
						const int8_t   *xcb = q8p[2 * cp + 1] + 16 * j;
						const int8x16_t xl	= vld1q_s8(xca);
						const int8x16_t xh	= vld1q_s8(xcb);
						bvec[cp][0]			= vcombine_s8(vget_low_s8(xl), vget_low_s8(xh));
						bvec[cp][1]			= vcombine_s8(vget_high_s8(xl), vget_high_s8(xh));
					}

					for (int p = 0; p < MR / 2; p++) {
						const int8_t   *wa = q_unpack_cache[bi][2 * p] + 16 * j;
						const int8_t   *wb = q_unpack_cache[bi][2 * p + 1] + 16 * j;
						const int8x16_t wl = vld1q_s8(wa);
						const int8x16_t wh = vld1q_s8(wb);
						const int8x16_t a0 = vcombine_s8(vget_low_s8(wl), vget_low_s8(wh));
						const int8x16_t a1 = vcombine_s8(vget_high_s8(wl), vget_high_s8(wh));

						const q6_k_block *b0 =
							(const q6_k_block *)(row_base[2 * p] +
												 ((size_t)bi * sizeof(q6_k_block)));
						const q6_k_block *b1 =
							(const q6_k_block *)(row_base[2 * p + 1] +
												 ((size_t)bi * sizeof(q6_k_block)));
						const int32x4_t sv =
							vcombine_s32(vdup_n_s32(b0->scales[j]), vdup_n_s32(b1->scales[j]));

						for (int cp = 0; cp < I8MM_NR / 2; cp++) {
							int32x4_t tt = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a0, bvec[cp][0]),
													  a1, bvec[cp][1]);
							iacc[p][cp]	 = vmlaq_s32(iacc[p][cp], tt, sv);
						}
					}
				}

				for (int p = 0; p < MR / 2; p++) {
					const float32x4_t srow = vcombine_f32(vdup_n_f32(d_w_cache[bi][2 * p]),
														  vdup_n_f32(d_w_cache[bi][2 * p + 1]));
					for (int cp = 0; cp < I8MM_NR / 2; cp++) {
						const float32x4_t dcol = vzip1q_f32(vdupq_n_f32(d_xq_arr[2 * cp]),
															vdupq_n_f32(d_xq_arr[2 * cp + 1]));
						facc[p][cp]			   = vfmaq_f32(facc[p][cp], vcvtq_f32_s32(iacc[p][cp]),
														   vmulq_f32(srow, dcol));
					}
				}
			}

			store_i8mm_acc_2x2(facc, y, y_row_stride, i, t);
		}

		for (; t < m; t++) {
			matmul_q6_k_q8_qonly_f32_row(row_base[0], xq + ((size_t)t * xq_row_stride_blocks),
										 y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const q6_k_block *bx = (const q6_k_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			matmul_q6_k_q8_qonly_f32_row(bx, xq + ((size_t)t * xq_row_stride_blocks),
										 y + ((size_t)t * y_row_stride) + i, 1, k);
		}
	}
}
#endif

#define NR 4

void matmul_q6_k_q8_qonly_f32(const void *w, const q8_k_block *restrict xq,
							  size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
							  int n, int k, int m) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
	matmul_q6_k_q8_qonly_f32_i8mm(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m);
	return;
#endif
	int				  blocks_per_row = k / 256;
	size_t			  row_stride	 = (size_t)blocks_per_row * sizeof(q6_k_block);
	const q6_k_block *Wb			 = w;
	int				  i				 = 0;
	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		const int n_bi_tiles = (m / NR) > 1 ? blocks_per_row : 0;

		static _Thread_local int8_t (*q_unpack_cache)[MR][256] = NULL;
		static _Thread_local float (*d_w_cache)[MR]			   = NULL;
		static _Thread_local int cache_cap					   = 0;

		int tile_ok = 1;
		if (n_bi_tiles > 0) {
			tile_ok = a64_cache_reserve(
				&cache_cap, n_bi_tiles,
				A64_CACHE_SLOTS({(void **)&q_unpack_cache, sizeof(*q_unpack_cache)},
								{(void **)&d_w_cache, sizeof(*d_w_cache)}));

			for (int bi = 0; tile_ok && bi < n_bi_tiles; bi++) {
				for (int r = 0; r < MR; r++)
					prefetch_ahead(row_base[r] + ((size_t)bi * sizeof(q6_k_block)),
								   sizeof(q6_k_block));
				for (int r = 0; r < MR; r++) {
					const q6_k_block *restrict b =
						(const q6_k_block *)(row_base[r] + ((size_t)bi * sizeof(q6_k_block)));
					d_w_cache[bi][r] = f16_to_f32_fast(b->d);

					const uint8_t *restrict ql = b->ql;
					const uint8_t *restrict qh = b->qh;
					int8_t *restrict a		   = q_unpack_cache[bi][r];
					q6_k_unpack_2blk(ql, qh, a);
				}
			}
		}

		int t = 0;
		for (; tile_ok && n_bi_tiles > 0 && t + NR <= m; t += NR) {
			float32x4_t acc_row[MR];
			for (int r = 0; r < MR; r++)
				acc_row[r] = vdupq_n_f32(0.0f);

			const q8_k_block *xrow[NR];
			for (int c = 0; c < NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				float *d_w = d_w_cache[bi];

				for (int r = 0; r < MR; r++) {
					const q6_k_block *restrict b =
						(const q6_k_block *)(row_base[r] + ((size_t)bi * sizeof(q6_k_block)));
					const int8_t *restrict sc = b->scales;
					const int8_t *restrict a  = q_unpack_cache[bi][r];

					float d_xq_arr[NR];
					const int8_t *restrict q8p[NR];
					for (int c = 0; c < NR; c++) {
						const q8_k_block *restrict yb = &xrow[c][bi];
						d_xq_arr[c]					  = yb->d;
						q8p[c]						  = yb->qs;
					}

#if defined(__ARM_FEATURE_DOTPROD)
					int32x4_t acc[NR];
					for (int c = 0; c < NR; c++)
						acc[c] = vdupq_n_s32(0);
					const int8_t *restrict aa = a;
					const int8_t *qq8[NR];
					for (int c = 0; c < NR; c++)
						qq8[c] = q8p[c];
					for (int j = 0; j < 16; j++) {
						int32x4_t s_v = vdupq_n_s32((int32_t)sc[j]);
						int8x16_t a_v = vld1q_s8(aa);
						for (int c = 0; c < NR; c++) {
							int8x16_t q8_v = vld1q_s8(qq8[c]);
							int32x4_t d	   = vdotq_s32(vdupq_n_s32(0), q8_v, a_v);
							acc[c]		   = vmlaq_s32(acc[c], s_v, d);
							qq8[c] += 16;
						}
						aa += 16;
					}
					const int32x4_t p01		  = vpaddq_s32(acc[0], acc[1]);
					const int32x4_t p23		  = vpaddq_s32(acc[2], acc[3]);
					const int32x4_t total_vec = vpaddq_s32(p01, p23);
#else
					int32x4_t acc[NR];
					for (int c = 0; c < NR; c++)
						acc[c] = vdupq_n_s32(0);
					const int8_t *restrict aa = a;
					const int8_t *qq8[NR];
					for (int c = 0; c < NR; c++)
						qq8[c] = q8p[c];
					for (int j = 0; j < 16; j++) {
						int32x4_t s_v = vdupq_n_s32((int32_t)sc[j]);
						int8x16_t a_v = vld1q_s8(aa);
						for (int c = 0; c < NR; c++) {
							int8x16_t q8_v = vld1q_s8(qq8[c]);
							int16x8_t p0   = vmull_s8(vget_low_s8(q8_v), vget_low_s8(a_v));
							int32x4_t p_32 = vpaddlq_s16(p0);
							int16x8_t p1   = vmull_s8(vget_high_s8(q8_v), vget_high_s8(a_v));
							p_32		   = vpadalq_s16(p_32, p1);
							acc[c]		   = vmlaq_s32(acc[c], s_v, p_32);
							qq8[c] += 16;
						}
						aa += 16;
					}
					const int32x4_t p01		  = vpaddq_s32(acc[0], acc[1]);
					const int32x4_t p23		  = vpaddq_s32(acc[2], acc[3]);
					const int32x4_t total_vec = vpaddq_s32(p01, p23);
#endif

					float32x4_t total_f = vcvtq_f32_s32(total_vec);
					float32x4_t xd_vec	= vld1q_f32(d_xq_arr);
					acc_row[r] = vfmaq_f32(acc_row[r], vmulq_n_f32(xd_vec, d_w[r]), total_f);
				}
			}

			store_acc_row_mr_nr(acc_row, y, y_row_stride, i, t, NR, false);
		}

		for (; t < m; t++) {
			matmul_q6_k_q8_qonly_f32_row(row_base[0], xq + ((size_t)t * xq_row_stride_blocks),
										 y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const q6_k_block *bx = (const q6_k_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			const q8_k_block *xrow = xq + ((size_t)t * xq_row_stride_blocks);
			float			  sumf = 0.0f;
			for (int bi = 0; bi < blocks_per_row; bi++) {
				const q6_k_block *restrict b  = &bx[bi];
				const q8_k_block *restrict yb = &xrow[bi];
				float d						  = f16_to_f32_fast(b->d) * yb->d;

				const uint8_t *restrict ql = b->ql;
				const uint8_t *restrict qh = b->qh;
				int8_t a[256];
				int8_t *restrict ap = a;
				q6_k_unpack_2blk(ql, qh, ap);

				const int8_t *restrict q8 = yb->qs;
				const int8_t *restrict sc = b->scales;
				int32_t acc0			  = 0;
				int32_t acc1			  = 0;
				for (int j = 0; j < 16; j++) {
					int		s  = sc[j];
					int32_t l0 = 0;
					int32_t l1 = 0;
					for (int l = 0; l < 8; l++) {
						l0 += (int)q8[l] * (int)ap[l];
						l1 += (int)q8[l + 8] * (int)ap[l + 8];
					}
					acc0 += s * l0;
					acc1 += s * l1;
					q8 += 16;
					ap += 16;
				}
				sumf = fmaf(d, (float)(acc0 + acc1), sumf);
			}
			y[((size_t)t * y_row_stride) + i] = sumf;
		}
	}
}

#undef NR

void dequant_iq4_nl_row(const void *blocks, size_t n_blocks, float *dst) {
	const iq4_nl_block *b		  = blocks;
	const uint8x16_t	kvalues_u = vreinterpretq_u8_s8(vld1q_s8(kvalues_iq4nl));
	const uint8x16_t	lo_mask	  = vdupq_n_u8(0x0F);

	for (size_t bi = 0; bi < n_blocks; bi++) {
		const float		  d		 = f16_to_f32_fast(b[bi].d);
		const float32x4_t d_vec	 = vdupq_n_f32(d);
		const uint8x16_t  q		 = vld1q_u8(b[bi].qs);
		const uint8x16_t  lo_idx = vandq_u8(q, lo_mask);
		const uint8x16_t  hi_idx = vshrq_n_u8(q, 4);
		const int8x16_t	  lo	 = vreinterpretq_s8_u8(vqtbl1q_u8(kvalues_u, lo_idx));
		const int8x16_t	  hi	 = vreinterpretq_s8_u8(vqtbl1q_u8(kvalues_u, hi_idx));

		float *dst_lo = dst + (bi * 32);
		float *dst_hi = dst_lo + 16;

		int16x8_t lo_s16_0 = vmovl_s8(vget_low_s8(lo));
		int16x8_t lo_s16_1 = vmovl_s8(vget_high_s8(lo));
		int16x8_t hi_s16_0 = vmovl_s8(vget_low_s8(hi));
		int16x8_t hi_s16_1 = vmovl_s8(vget_high_s8(hi));

		vst1q_f32(dst_lo + 0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_s16_0))), d_vec));
		vst1q_f32(dst_lo + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_s16_0))), d_vec));
		vst1q_f32(dst_lo + 8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_s16_1))), d_vec));
		vst1q_f32(dst_lo + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_s16_1))), d_vec));

		vst1q_f32(dst_hi + 0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_s16_0))), d_vec));
		vst1q_f32(dst_hi + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_s16_0))), d_vec));
		vst1q_f32(dst_hi + 8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_s16_1))), d_vec));
		vst1q_f32(dst_hi + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_s16_1))), d_vec));
	}
}

MK_A64_ROW_DRIVER(matmul_iq4_nl_q8_qonly_f32_row, iq4_nl_block, q8_0_block, 32, mk_a64_iq4_nl_acc)

#define NR 4

#if defined(__ARM_FEATURE_SVE)

static inline void q4_proc_single_8(const q8_0_block *xrow, int bi,
									const uint8_t *const row_base[8], svbool_t pg, svfloat32_t dw_v,
									svfloat32_t dw_v_hi, svfloat32_t *acc_lo, svfloat32_t *acc_hi) {
	const q8_0_block *xb  = &xrow[bi];
	const float		  d_x = f16_to_f32_fast(xb->d);
	int32_t			  dots_lo[4], dots_hi[4];
	for (int r = 0; r < 4; r++) {
		const q4_0_block *wb =
			(const q4_0_block *)(row_base[r] + ((size_t)bi * sizeof(q4_0_block)));
		dots_lo[r] = sve_q4_q8_block_dot_raw(wb, xb);
	}
	for (int r = 0; r < 4; r++) {
		const q4_0_block *wb =
			(const q4_0_block *)(row_base[r + 4] + ((size_t)bi * sizeof(q4_0_block)));
		dots_hi[r] = sve_q4_q8_block_dot_raw(wb, xb);
	}
	svfloat32_t dotf_lo = svcvt_f32_s32_x(pg, svld1_s32(pg, dots_lo));
	svfloat32_t dotf_hi = svcvt_f32_s32_x(pg, svld1_s32(pg, dots_hi));
	svfloat32_t dxdw_lo = svmul_f32_x(pg, dw_v, svdup_n_f32(d_x));
	svfloat32_t dxdw_hi = svmul_f32_x(pg, dw_v_hi, svdup_n_f32(d_x));
	(*acc_lo)			= svmla_f32_x(pg, (*acc_lo), dotf_lo, dxdw_lo);
	(*acc_hi)			= svmla_f32_x(pg, (*acc_hi), dotf_hi, dxdw_hi);
}

static void matmul_q4_q8_qonly_f32_sve(const void *w, const q8_0_block *restrict xq,
									   size_t	   xq_row_stride_blocks, float *restrict y,
									   int y_row_stride, int n, int k, int m) {
	const int		  blocks_per_row = k / 32;
	const size_t	  row_stride	 = (size_t)blocks_per_row * sizeof(q4_0_block);
	const q4_0_block *Wb			 = w;
	svbool_t		  pg			 = svptrue_b32();
	int				  i				 = 0;

	for (; i + 8 <= n; i += 8) {
		const uint8_t *row_base[8];
		for (int r = 0; r < 8; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		int t = 0;
		for (; t + 4 <= m; t += 4) {
			const q8_0_block *xrow0 = xq + ((size_t)(t + 0) * xq_row_stride_blocks);
			const q8_0_block *xrow1 = xq + ((size_t)(t + 1) * xq_row_stride_blocks);
			const q8_0_block *xrow2 = xq + ((size_t)(t + 2) * xq_row_stride_blocks);
			const q8_0_block *xrow3 = xq + ((size_t)(t + 3) * xq_row_stride_blocks);

			svfloat32_t acc0_lo = svdup_n_f32(0.0f), acc0_hi = svdup_n_f32(0.0f);
			svfloat32_t acc1_lo = svdup_n_f32(0.0f), acc1_hi = svdup_n_f32(0.0f);
			svfloat32_t acc2_lo = svdup_n_f32(0.0f), acc2_hi = svdup_n_f32(0.0f);
			svfloat32_t acc3_lo = svdup_n_f32(0.0f), acc3_hi = svdup_n_f32(0.0f);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				prefetch_ahead(row_base[0] + ((size_t)bi * sizeof(q4_0_block)), sizeof(q4_0_block));
				prefetch_ahead(row_base[7] + ((size_t)bi * sizeof(q4_0_block)), sizeof(q4_0_block));
				float dw_data[4];
				for (int r = 0; r < 4; r++) {
					const q4_0_block *wb =
						(const q4_0_block *)(row_base[r] + ((size_t)bi * sizeof(q4_0_block)));
					dw_data[r] = f16_to_f32_fast(wb->d);
				}
				svfloat32_t dw_v = svld1_f32(pg, dw_data);
				float		dw_data_hi[4];
				for (int r = 0; r < 4; r++) {
					const q4_0_block *wb =
						(const q4_0_block *)(row_base[r + 4] + ((size_t)bi * sizeof(q4_0_block)));
					dw_data_hi[r] = f16_to_f32_fast(wb->d);
				}
				svfloat32_t dw_v_hi = svld1_f32(pg, dw_data_hi);
				q4_proc_single_8(xrow0, bi, row_base, pg, dw_v, dw_v_hi, &acc0_lo, &acc0_hi);
				q4_proc_single_8(xrow1, bi, row_base, pg, dw_v, dw_v_hi, &acc1_lo, &acc1_hi);
				q4_proc_single_8(xrow2, bi, row_base, pg, dw_v, dw_v_hi, &acc2_lo, &acc2_hi);
				q4_proc_single_8(xrow3, bi, row_base, pg, dw_v, dw_v_hi, &acc3_lo, &acc3_hi);
			}
			svst1_f32(pg, y + ((size_t)(t + 0) * y_row_stride) + i, acc0_lo);
			svst1_f32(pg, y + ((size_t)(t + 0) * y_row_stride) + i + 4, acc0_hi);
			svst1_f32(pg, y + ((size_t)(t + 1) * y_row_stride) + i, acc1_lo);
			svst1_f32(pg, y + ((size_t)(t + 1) * y_row_stride) + i + 4, acc1_hi);
			svst1_f32(pg, y + ((size_t)(t + 2) * y_row_stride) + i, acc2_lo);
			svst1_f32(pg, y + ((size_t)(t + 2) * y_row_stride) + i + 4, acc2_hi);
			svst1_f32(pg, y + ((size_t)(t + 3) * y_row_stride) + i, acc3_lo);
			svst1_f32(pg, y + ((size_t)(t + 3) * y_row_stride) + i + 4, acc3_hi);
		}
		for (; t < m; t++) {
			const q8_0_block *restrict xrow = xq + ((size_t)t * xq_row_stride_blocks);
			svfloat32_t acc_lo = svdup_n_f32(0.0f), acc_hi = svdup_n_f32(0.0f);
			for (int bi = 0; bi < blocks_per_row; bi++) {
				const q8_0_block *restrict xb = &xrow[bi];
				const float d_x				  = f16_to_f32_fast(xb->d);
				float		dw_data[4];
				int32_t		dots_lo[4];
				for (int r = 0; r < 4; r++) {
					const q4_0_block *restrict wb =
						(const q4_0_block *)(row_base[r] + ((size_t)bi * sizeof(q4_0_block)));
					dw_data[r] = f16_to_f32_fast(wb->d);
					dots_lo[r] = sve_q4_q8_block_dot_raw(wb, xb);
				}
				float	dw_data_hi[4];
				int32_t dots_hi[4];
				for (int r = 0; r < 4; r++) {
					const q4_0_block *restrict wb =
						(const q4_0_block *)(row_base[r + 4] + ((size_t)bi * sizeof(q4_0_block)));
					dw_data_hi[r] = f16_to_f32_fast(wb->d);
					dots_hi[r]	  = sve_q4_q8_block_dot_raw(wb, xb);
				}
				svfloat32_t dotf_lo = svcvt_f32_s32_x(pg, svld1_s32(pg, dots_lo));
				svfloat32_t dotf_hi = svcvt_f32_s32_x(pg, svld1_s32(pg, dots_hi));
				svfloat32_t dwv_lo	= svld1_f32(pg, dw_data);
				svfloat32_t dwv_hi	= svld1_f32(pg, dw_data_hi);
				svfloat32_t dxdw_lo = svmul_f32_x(pg, dwv_lo, svdup_n_f32(d_x));
				svfloat32_t dxdw_hi = svmul_f32_x(pg, dwv_hi, svdup_n_f32(d_x));
				acc_lo				= svmla_f32_x(pg, acc_lo, dotf_lo, dxdw_lo);
				acc_hi				= svmla_f32_x(pg, acc_hi, dotf_hi, dxdw_hi);
			}
			svst1_f32(pg, y + ((size_t)t * y_row_stride) + i, acc_lo);
			svst1_f32(pg, y + ((size_t)t * y_row_stride) + i + 4, acc_hi);
		}
	}
	for (; i < n; i++) {
		const q4_0_block *row =
			(const q4_0_block *)(((const uint8_t *)Wb) + (size_t)i * row_stride);
		for (int t = 0; t < m; t++) {
			const q8_0_block *restrict xrow = xq + ((size_t)t * xq_row_stride_blocks);
			float sumf						= 0.0f;
			for (int bi = 0; bi < blocks_per_row; bi++) {
				const float d = f16_to_f32_fast(row[bi].d) * f16_to_f32_fast(xrow[bi].d);
				sumf		  = fmaf(d, (float)sve_q4_q8_block_dot(&row[bi], &xrow[bi]), sumf);
			}
			y[((size_t)t * y_row_stride) + i] = sumf;
		}
	}
}

static inline void q8_0_proc_single_8(const q8_0_block *xrow, int bi,
									  const uint8_t *const row_base[8], svbool_t pg,
									  svfloat32_t *acc_lo, svfloat32_t *acc_hi) {
	const q8_0_block *xb  = &xrow[bi];
	const float		  d_x = f16_to_f32_fast(xb->d);
	int32_t			  dots_lo[4], dots_hi[4];
	float			  dw_lo[4], dw_hi[4];
	for (int r = 0; r < 4; r++) {
		const q8_0_block *wb =
			(const q8_0_block *)(row_base[r] + ((size_t)bi * sizeof(q8_0_block)));
		dw_lo[r]   = f16_to_f32_fast(wb->d);
		dots_lo[r] = sve_q8_0_block_dot(wb, xb);
	}
	for (int r = 0; r < 4; r++) {
		const q8_0_block *wb =
			(const q8_0_block *)(row_base[r + 4] + ((size_t)bi * sizeof(q8_0_block)));
		dw_hi[r]   = f16_to_f32_fast(wb->d);
		dots_hi[r] = sve_q8_0_block_dot(wb, xb);
	}
	svfloat32_t dotf_lo = svcvt_f32_s32_x(pg, svld1_s32(pg, dots_lo));
	svfloat32_t dotf_hi = svcvt_f32_s32_x(pg, svld1_s32(pg, dots_hi));
	svfloat32_t dwv_lo	= svld1_f32(pg, dw_lo);
	svfloat32_t dwv_hi	= svld1_f32(pg, dw_hi);
	svfloat32_t dxdw_lo = svmul_f32_x(pg, dwv_lo, svdup_n_f32(d_x));
	svfloat32_t dxdw_hi = svmul_f32_x(pg, dwv_hi, svdup_n_f32(d_x));
	(*acc_lo)			= svmla_f32_x(pg, (*acc_lo), dotf_lo, dxdw_lo);
	(*acc_hi)			= svmla_f32_x(pg, (*acc_hi), dotf_hi, dxdw_hi);
}

static void matmul_q8_0_q8_qonly_f32_sve(const void *w, const q8_0_block *restrict xq,
										 size_t		 xq_row_stride_blocks, float *restrict y,
										 int y_row_stride, int n, int k, int m) {
	const int		  blocks_per_row = k / 32;
	const size_t	  row_stride	 = (size_t)blocks_per_row * sizeof(q8_0_block);
	const q8_0_block *Wb			 = w;
	svbool_t		  pg			 = svptrue_b32();
	int				  i				 = 0;

	for (; i + 8 <= n; i += 8) {
		const uint8_t *row_base[8];
		for (int r = 0; r < 8; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		int t = 0;
		for (; t + 4 <= m; t += 4) {
			const q8_0_block *xrow0 = xq + ((size_t)(t + 0) * xq_row_stride_blocks);
			const q8_0_block *xrow1 = xq + ((size_t)(t + 1) * xq_row_stride_blocks);
			const q8_0_block *xrow2 = xq + ((size_t)(t + 2) * xq_row_stride_blocks);
			const q8_0_block *xrow3 = xq + ((size_t)(t + 3) * xq_row_stride_blocks);

			svfloat32_t acc0_lo = svdup_n_f32(0.0f), acc0_hi = svdup_n_f32(0.0f);
			svfloat32_t acc1_lo = svdup_n_f32(0.0f), acc1_hi = svdup_n_f32(0.0f);
			svfloat32_t acc2_lo = svdup_n_f32(0.0f), acc2_hi = svdup_n_f32(0.0f);
			svfloat32_t acc3_lo = svdup_n_f32(0.0f), acc3_hi = svdup_n_f32(0.0f);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				prefetch_ahead(row_base[0] + ((size_t)bi * sizeof(q8_0_block)), sizeof(q8_0_block));
				prefetch_ahead(row_base[7] + ((size_t)bi * sizeof(q8_0_block)), sizeof(q8_0_block));
				q8_0_proc_single_8(xrow0, bi, row_base, pg, &acc0_lo, &acc0_hi);
				q8_0_proc_single_8(xrow1, bi, row_base, pg, &acc1_lo, &acc1_hi);
				q8_0_proc_single_8(xrow2, bi, row_base, pg, &acc2_lo, &acc2_hi);
				q8_0_proc_single_8(xrow3, bi, row_base, pg, &acc3_lo, &acc3_hi);
			}
			svst1_f32(pg, y + ((size_t)(t + 0) * y_row_stride) + i, acc0_lo);
			svst1_f32(pg, y + ((size_t)(t + 0) * y_row_stride) + i + 4, acc0_hi);
			svst1_f32(pg, y + ((size_t)(t + 1) * y_row_stride) + i, acc1_lo);
			svst1_f32(pg, y + ((size_t)(t + 1) * y_row_stride) + i + 4, acc1_hi);
			svst1_f32(pg, y + ((size_t)(t + 2) * y_row_stride) + i, acc2_lo);
			svst1_f32(pg, y + ((size_t)(t + 2) * y_row_stride) + i + 4, acc2_hi);
			svst1_f32(pg, y + ((size_t)(t + 3) * y_row_stride) + i, acc3_lo);
			svst1_f32(pg, y + ((size_t)(t + 3) * y_row_stride) + i + 4, acc3_hi);
		}
		for (; t < m; t++) {
			const q8_0_block *restrict xrow = xq + ((size_t)t * xq_row_stride_blocks);
			svfloat32_t acc_lo = svdup_n_f32(0.0f), acc_hi = svdup_n_f32(0.0f);
			for (int bi = 0; bi < blocks_per_row; bi++) {
				const q8_0_block *xrow_single = xrow;
				q8_0_proc_single_8(xrow_single, bi, row_base, pg, &acc_lo, &acc_hi);
			}
			svst1_f32(pg, y + ((size_t)t * y_row_stride) + i, acc_lo);
			svst1_f32(pg, y + ((size_t)t * y_row_stride) + i + 4, acc_hi);
		}
	}
	for (; i < n; i++) {
		const q8_0_block *row =
			(const q8_0_block *)(((const uint8_t *)Wb) + (size_t)i * row_stride);
		for (int t = 0; t < m; t++) {
			const q8_0_block *restrict xrow = xq + ((size_t)t * xq_row_stride_blocks);
			float sumf						= 0.0f;
			for (int bi = 0; bi < blocks_per_row; bi++) {
				const float d = f16_to_f32_fast(row[bi].d) * f16_to_f32_fast(xrow[bi].d);
				sumf		  = fmaf(d, (float)sve_q8_0_block_dot(&row[bi], &xrow[bi]), sumf);
			}
			y[((size_t)t * y_row_stride) + i] = sumf;
		}
	}
}

#endif

#if defined(__ARM_FEATURE_MATMUL_INT8)
static void matmul_iq4_nl_q8_qonly_f32_i8mm(const void *w, const q8_0_block *restrict xq,
											size_t		xq_row_stride_blocks, float *restrict y,
											int y_row_stride, int n, int k, int m) {
	const int			blocks_per_row = k / 32;
	const size_t		row_stride	   = (size_t)blocks_per_row * sizeof(iq4_nl_block);
	const iq4_nl_block *Wb			   = w;
	const uint8x16_t	kvalues_u	   = vreinterpretq_u8_s8(vld1q_s8(kvalues_iq4nl));
	const uint8x16_t	lo_mask		   = vdupq_n_u8(0x0F);
	int					i			   = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		const int n_bi_tiles = (m / I8MM_NR) > 0 ? blocks_per_row : 0;

		static _Thread_local int8x16_t(*lo_cache)[MR] = NULL;
		static _Thread_local int8x16_t(*hi_cache)[MR] = NULL;
		static _Thread_local float (*d_w_cache)[MR]	  = NULL;
		static _Thread_local int cache_cap			  = 0;

		int tile_ok = 1;
		if (n_bi_tiles > 0) {
			tile_ok = a64_cache_reserve(&cache_cap, n_bi_tiles,
										A64_CACHE_SLOTS({(void **)&lo_cache, sizeof(*lo_cache)},
														{(void **)&hi_cache, sizeof(*hi_cache)},
														{(void **)&d_w_cache, sizeof(*d_w_cache)}));

			for (int bi = 0; tile_ok && bi < n_bi_tiles; bi++) {
				for (int r = 0; r < MR; r++)
					prefetch_ahead(row_base[r] + ((size_t)bi * sizeof(iq4_nl_block)),
								   sizeof(iq4_nl_block));
				for (int r = 0; r < MR; r++) {
					const iq4_nl_block *b =
						(const iq4_nl_block *)(row_base[r] + ((size_t)bi * sizeof(iq4_nl_block)));
					d_w_cache[bi][r]		= f16_to_f32_fast(b->d);
					const uint8x16_t q		= vld1q_u8(b->qs);
					const uint8x16_t lo_idx = vandq_u8(q, lo_mask);
					const uint8x16_t hi_idx = vshrq_n_u8(q, 4);
					lo_cache[bi][r]			= vreinterpretq_s8_u8(vqtbl1q_u8(kvalues_u, lo_idx));
					hi_cache[bi][r]			= vreinterpretq_s8_u8(vqtbl1q_u8(kvalues_u, hi_idx));
				}
			}
		}

		int t = 0;
		if (tile_ok)
			t = i8mm_cached_tiles(xq, xq_row_stride_blocks, blocks_per_row, y, y_row_stride, i, m,
								  lo_cache, hi_cache, d_w_cache, true);

		for (; t < m; t++) {
			matmul_iq4_nl_q8_qonly_f32_row(row_base[0], xq + ((size_t)t * xq_row_stride_blocks),
										   y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const iq4_nl_block *row =
			(const iq4_nl_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			matmul_iq4_nl_q8_qonly_f32_row(row, xq + ((size_t)t * xq_row_stride_blocks),
										   y + ((size_t)t * y_row_stride) + i, 1, k);
		}
	}
}
#endif

void matmul_iq4_nl_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
								size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
								int n, int k, int m) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
	matmul_iq4_nl_q8_qonly_f32_i8mm(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m);
	return;
#endif
	const int			blocks_per_row = k / 32;
	const size_t		row_stride	   = (size_t)blocks_per_row * sizeof(iq4_nl_block);
	const iq4_nl_block *Wb			   = w;
	const uint8x16_t	kvalues_u	   = vreinterpretq_u8_s8(vld1q_s8(kvalues_iq4nl));
	const uint8x16_t	lo_mask		   = vdupq_n_u8(0x0F);
	int					i			   = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		const int n_bi_tiles = (m / NR) > 1 ? blocks_per_row : 0;

		static _Thread_local int8x16_t(*lo_cache)[MR] = NULL;
		static _Thread_local int8x16_t(*hi_cache)[MR] = NULL;
		static _Thread_local float (*d_w_cache)[MR]	  = NULL;
		static _Thread_local int cache_cap			  = 0;

		int tile_ok = 1;
		if (n_bi_tiles > 0) {
			tile_ok = a64_cache_reserve(&cache_cap, n_bi_tiles,
										A64_CACHE_SLOTS({(void **)&lo_cache, sizeof(*lo_cache)},
														{(void **)&hi_cache, sizeof(*hi_cache)},
														{(void **)&d_w_cache, sizeof(*d_w_cache)}));

			for (int bi = 0; tile_ok && bi < n_bi_tiles; bi++) {
				for (int r = 0; r < MR; r++)
					prefetch_ahead(row_base[r] + ((size_t)bi * sizeof(iq4_nl_block)),
								   sizeof(iq4_nl_block));
				for (int r = 0; r < MR; r++) {
					const iq4_nl_block *b =
						(const iq4_nl_block *)(row_base[r] + ((size_t)bi * sizeof(iq4_nl_block)));
					d_w_cache[bi][r]		= f16_to_f32_fast(b->d);
					const uint8x16_t q		= vld1q_u8(b->qs);
					const uint8x16_t lo_idx = vandq_u8(q, lo_mask);
					const uint8x16_t hi_idx = vshrq_n_u8(q, 4);
					lo_cache[bi][r]			= vreinterpretq_s8_u8(vqtbl1q_u8(kvalues_u, lo_idx));
					hi_cache[bi][r]			= vreinterpretq_s8_u8(vqtbl1q_u8(kvalues_u, hi_idx));
				}
			}
		}

		int t = 0;
		if (tile_ok && n_bi_tiles > 0)
			t = q4_cached_tiles_nr(xq, xq_row_stride_blocks, blocks_per_row, y, y_row_stride, i, m,
								   lo_cache, hi_cache, d_w_cache, true);

		for (; t < m; t++) {
			matmul_iq4_nl_q8_qonly_f32_row(row_base[0], xq + ((size_t)t * xq_row_stride_blocks),
										   y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const iq4_nl_block *row =
			(const iq4_nl_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			const q8_0_block *xrow = xq + ((size_t)t * xq_row_stride_blocks);
			float			  sumf = 0.0f;
			for (int bi = 0; bi < blocks_per_row; bi++) {
				const uint8x16_t q		   = vld1q_u8(row[bi].qs);
				const uint8x16_t lo_idx	   = vandq_u8(q, lo_mask);
				const uint8x16_t hi_idx	   = vshrq_n_u8(q, 4);
				const int8x16_t	 lo		   = vreinterpretq_s8_u8(vqtbl1q_u8(kvalues_u, lo_idx));
				const int8x16_t	 hi		   = vreinterpretq_s8_u8(vqtbl1q_u8(kvalues_u, hi_idx));
				const int8x16_t	 xq_lo_vec = vld1q_s8(xrow[bi].qs);
				const int8x16_t	 xq_hi_vec = vld1q_s8(xrow[bi].qs + 16);

#if defined(__ARM_FEATURE_DOTPROD)
				int32x4_t acc	   = vdotq_s32(vdupq_n_s32(0), lo, xq_lo_vec);
				acc				   = vdotq_s32(acc, hi, xq_hi_vec);
				const int32_t sumi = vaddvq_s32(acc);
#else
				int16x8_t p0	   = vmull_s8(vget_low_s8(lo), vget_low_s8(xq_lo_vec));
				int16x8_t p1	   = vmull_s8(vget_high_s8(lo), vget_high_s8(xq_lo_vec));
				int16x8_t p2	   = vmull_s8(vget_low_s8(hi), vget_low_s8(xq_hi_vec));
				int16x8_t p3	   = vmull_s8(vget_high_s8(hi), vget_high_s8(xq_hi_vec));
				int32x4_t acc	   = vpaddlq_s16(p0);
				acc				   = vpadalq_s16(acc, p1);
				acc				   = vpadalq_s16(acc, p2);
				acc				   = vpadalq_s16(acc, p3);
				const int32_t sumi = vaddvq_s32(acc);
#endif
				const float d  = f16_to_f32_fast(row[bi].d) * f16_to_f32_fast(xrow[bi].d);
				float		pr = d * (float)sumi;
				__asm__ volatile("" : "+w"(pr));
				sumf = sumf + pr;
			}
			y[((size_t)t * y_row_stride) + i] = sumf;
		}
	}
}

#undef NR

void dequant_iq3_s_row(const void *blocks, size_t n_blocks, float *dst) {
	const iq3s_block *b = blocks;

	const int32x4_t	 mask_vals_low	= {kmask_iq2xs[0], kmask_iq2xs[1], kmask_iq2xs[2],
									   kmask_iq2xs[3]};
	const int32x4_t	 mask_vals_high = {kmask_iq2xs[4], kmask_iq2xs[5], kmask_iq2xs[6],
									   kmask_iq2xs[7]};
	const uint32x4_t zero			= vdupq_n_u32(0);

	for (size_t bi = 0; bi < n_blocks; bi++) {
		const float	   d	 = f16_to_f32_fast(b[bi].d);
		const uint8_t *qs	 = b[bi].qs;
		const uint8_t *qh	 = b[bi].qh;
		const uint8_t *signs = b[bi].signs;
		float		  *y	 = dst + (bi * 256);

		for (int ib32 = 0; ib32 < 8; ib32 += 2) {
			const uint8_t scales_byte = b[bi].scales[ib32 / 2];
			const float	  db1		  = d * (1.0f + (2.0f * (scales_byte & 0xf)));
			const float	  db2		  = d * (1.0f + (2.0f * (scales_byte >> 4)));

			float32x4_t db1_vec = vdupq_n_f32(db1);
			float32x4_t db2_vec = vdupq_n_f32(db2);
			float32x4_t neg_db1 = vnegq_f32(db1_vec);
			float32x4_t neg_db2 = vnegq_f32(db2_vec);

			uint8x8_t qh_vals = vld1_u8(qh);
			uint8_t	  qh0	  = vget_lane_u8(qh_vals, 0);
			uint8_t	  qh1	  = vget_lane_u8(qh_vals, 1);

			for (int l = 0; l < 4; l++) {
				uint8_t	 q0	  = qs[2 * l];
				uint8_t	 q1	  = qs[(2 * l) + 1];
				uint32_t idx0 = q0 | ((qh0 << (8 - (2 * l))) & 256);
				uint32_t idx1 = q1 | ((qh0 << (7 - (2 * l))) & 256);

				uint32x2_t packed = {ggml_iq3s_grid[idx0], ggml_iq3s_grid[idx1]};
				uint8x8_t  bytes  = vreinterpret_u8_u32(packed);
				uint16x8_t u16	  = vmovl_u8(bytes);
				uint32x4_t u32_0  = vmovl_u16(vget_low_u16(u16));
				uint32x4_t u32_1  = vmovl_u16(vget_high_u16(u16));

				float32x4_t grid_0 = vcvtq_f32_u32(u32_0);
				float32x4_t grid_1 = vcvtq_f32_u32(u32_1);

				int32x4_t sign_vec = vdupq_n_s32(signs[l]);

				uint32x4_t test_low	 = vandq_u32(vreinterpretq_u32_s32(sign_vec),
												 vreinterpretq_u32_s32(mask_vals_low));
				uint32x4_t test_high = vandq_u32(vreinterpretq_u32_s32(sign_vec),
												 vreinterpretq_u32_s32(mask_vals_high));
				uint32x4_t mask_low	 = vcgtq_u32(test_low, zero);
				uint32x4_t mask_high = vcgtq_u32(test_high, zero);

				vst1q_f32(y, vmulq_f32(vbslq_f32(mask_low, neg_db1, db1_vec), grid_0));
				vst1q_f32(y + 4, vmulq_f32(vbslq_f32(mask_high, neg_db1, db1_vec), grid_1));
				y += 8;
			}
			qs += 8;
			signs += 4;

			for (int l = 0; l < 4; l++) {
				uint8_t	 q0	  = qs[2 * l];
				uint8_t	 q1	  = qs[(2 * l) + 1];
				uint32_t idx0 = q0 | ((qh1 << (8 - (2 * l))) & 256);
				uint32_t idx1 = q1 | ((qh1 << (7 - (2 * l))) & 256);

				uint32x2_t packed = {ggml_iq3s_grid[idx0], ggml_iq3s_grid[idx1]};
				uint8x8_t  bytes  = vreinterpret_u8_u32(packed);
				uint16x8_t u16	  = vmovl_u8(bytes);
				uint32x4_t u32_0  = vmovl_u16(vget_low_u16(u16));
				uint32x4_t u32_1  = vmovl_u16(vget_high_u16(u16));

				float32x4_t grid_0 = vcvtq_f32_u32(u32_0);
				float32x4_t grid_1 = vcvtq_f32_u32(u32_1);

				int32x4_t sign_vec = vdupq_n_s32(signs[l]);

				uint32x4_t test_low	 = vandq_u32(vreinterpretq_u32_s32(sign_vec),
												 vreinterpretq_u32_s32(mask_vals_low));
				uint32x4_t test_high = vandq_u32(vreinterpretq_u32_s32(sign_vec),
												 vreinterpretq_u32_s32(mask_vals_high));
				uint32x4_t mask_low	 = vcgtq_u32(test_low, zero);
				uint32x4_t mask_high = vcgtq_u32(test_high, zero);

				vst1q_f32(y, vmulq_f32(vbslq_f32(mask_low, neg_db2, db2_vec), grid_0));
				vst1q_f32(y + 4, vmulq_f32(vbslq_f32(mask_high, neg_db2, db2_vec), grid_1));
				y += 8;
			}
			qh += 2;
			qs += 8;
			signs += 4;
		}
	}
}

uint8_t iq3s_sign_pattern[256][8];

static void __attribute__((constructor)) iq3s_sign_pattern_init(void) {
	for (int byte = 0; byte < 256; byte++) {
		for (int j = 0; j < 8; j++) {
			iq3s_sign_pattern[byte][j] = (byte & (1 << j)) ? 0xFF : 0x00;
		}
	}
}

MK_A64_ROW_DRIVER(matmul_iq3_s_q8_k_qonly_f32_row, iq3s_block, q8_k_block, 256, mk_a64_iq3_s_acc)

#define NR 4

void matmul_iq3_s_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
								 size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
								 int n, int k, int m) {
	int				  blocks_per_row = k / 256;
	size_t			  row_stride	 = (size_t)blocks_per_row * sizeof(iq3s_block);
	const iq3s_block *Wb			 = w;
	int				  i				 = 0;

	static _Thread_local int8x16_t *decoded_cache = NULL;
	static _Thread_local int32_t   *sc0_cache	  = NULL;
	static _Thread_local int32_t   *sc1_cache	  = NULL;
	static _Thread_local float	   *d_w_cache	  = NULL;
	static _Thread_local int		cache_cap	  = 0;

	if (m >= 2 * NR && blocks_per_row > 0) {
		if (cache_cap < blocks_per_row &&
			!(tls_realloc((void **)&decoded_cache, sizeof(int8x16_t) * (size_t)MR * 16,
						  blocks_per_row) &&
			  tls_realloc((void **)&sc0_cache, sizeof(int32_t) * (size_t)MR * 4, blocks_per_row) &&
			  tls_realloc((void **)&sc1_cache, sizeof(int32_t) * (size_t)MR * 4, blocks_per_row) &&
			  tls_realloc((void **)&d_w_cache, sizeof(float) * (size_t)MR, blocks_per_row)))
			oom_abort((size_t)blocks_per_row *
					  (sizeof(int8x16_t) * (size_t)MR * 16 + 2 * sizeof(int32_t) * (size_t)MR * 4 +
					   sizeof(float) * (size_t)MR));
		cache_cap = blocks_per_row;
		tlocal_register((void **)&decoded_cache);
		tlocal_register((void **)&d_w_cache);
		tlocal_register((void **)&sc0_cache);
		tlocal_register((void **)&sc1_cache);
	} else {
		decoded_cache = NULL;
		sc0_cache	  = NULL;
		sc1_cache	  = NULL;
		d_w_cache	  = NULL;
	}

	for (; i + MR <= n; i += MR) {
		const uint8_t *row_base[MR];
		for (int r = 0; r < MR; r++)
			row_base[r] = (const uint8_t *)Wb + ((size_t)(i + r) * row_stride);

		if (decoded_cache) {
			for (int bi = 0; bi < blocks_per_row; bi++) {
				int8x16_t *dcache = decoded_cache + (size_t)bi * MR * 16;
				int32_t	  *sc0c	  = sc0_cache + (size_t)bi * MR * 4;
				int32_t	  *sc1c	  = sc1_cache + (size_t)bi * MR * 4;
				float	  *dwc	  = d_w_cache + (size_t)bi * MR;

				for (int r = 0; r < MR; r++) {
					const iq3s_block *restrict b =
						(const iq3s_block *)(row_base[r] + ((size_t)bi * sizeof(iq3s_block)));
					dwc[r] = f16_to_f32_fast(b->d);

					const uint8_t *restrict qs	  = b->qs;
					const uint8_t *restrict qh	  = b->qh;
					const uint8_t *restrict signs = b->signs;
					int8x16_t *restrict decoded_r = dcache + (size_t)r * 16;

					for (int ib32 = 0; ib32 < 8; ib32 += 2) {
						const uint8_t sb	   = b->scales[ib32 / 2];
						sc0c[r * 4 + ib32 / 2] = 1 + (2 * (sb & 0xf));
						sc1c[r * 4 + ib32 / 2] = 1 + (2 * (sb >> 4));

						const uint8_t qh0 = qh[0];
						const uint8_t qh1 = qh[1];
						const int	  vi  = ib32 * 2;

						const int8x8_t f00 = iq3s_flip8(qs[0], qs[1], qh0, signs[0], 8, 7);
						const int8x8_t f01 = iq3s_flip8(qs[2], qs[3], qh0, signs[1], 6, 5);
						const int8x8_t f02 = iq3s_flip8(qs[4], qs[5], qh0, signs[2], 4, 3);
						const int8x8_t f03 = iq3s_flip8(qs[6], qs[7], qh0, signs[3], 2, 1);
						const int8x8_t f10 = iq3s_flip8(qs[8], qs[9], qh1, signs[4], 8, 7);
						const int8x8_t f11 = iq3s_flip8(qs[10], qs[11], qh1, signs[5], 6, 5);
						const int8x8_t f12 = iq3s_flip8(qs[12], qs[13], qh1, signs[6], 4, 3);
						const int8x8_t f13 = iq3s_flip8(qs[14], qs[15], qh1, signs[7], 2, 1);

						decoded_r[vi + 0] = vcombine_s8(f00, f01);
						decoded_r[vi + 1] = vcombine_s8(f02, f03);
						decoded_r[vi + 2] = vcombine_s8(f10, f11);
						decoded_r[vi + 3] = vcombine_s8(f12, f13);

						qh += 2;
						qs += 16;
						signs += 8;
					}
				}
			}
		}

		int t = 0;
		for (; t + NR <= m; t += NR) {
			float32x4_t acc_row[MR];
			for (int r = 0; r < MR; r++)
				acc_row[r] = vdupq_n_f32(0.0f);

			const q8_k_block *xrow[NR];
			for (int c = 0; c < NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				int8x16_t local_decoded[MR][16];
				int32_t	  local_sc0[MR][4];
				int32_t	  local_sc1[MR][4];
				float	  local_d_w[MR];

				int8x16_t(*decoded)[16];
				int32_t (*sc0)[4];
				int32_t (*sc1)[4];
				float *d_w;

				if (decoded_cache) {
					decoded = (int8x16_t(*)[16])(decoded_cache + (size_t)bi * MR * 16);
					sc0		= (int32_t (*)[4])(sc0_cache + (size_t)bi * MR * 4);
					sc1		= (int32_t (*)[4])(sc1_cache + (size_t)bi * MR * 4);
					d_w		= d_w_cache + (size_t)bi * MR;
				} else {
					decoded = local_decoded;
					sc0		= local_sc0;
					sc1		= local_sc1;
					d_w		= local_d_w;

					for (int r = 0; r < MR; r++) {
						const iq3s_block *restrict b =
							(const iq3s_block *)(row_base[r] + ((size_t)bi * sizeof(iq3s_block)));
						d_w[r] = f16_to_f32_fast(b->d);

						const uint8_t *restrict qs	  = b->qs;
						const uint8_t *restrict qh	  = b->qh;
						const uint8_t *restrict signs = b->signs;

						for (int ib32 = 0; ib32 < 8; ib32 += 2) {
							const uint8_t sb = b->scales[ib32 / 2];
							sc0[r][ib32 / 2] = 1 + (2 * (sb & 0xf));
							sc1[r][ib32 / 2] = 1 + (2 * (sb >> 4));

							const uint8_t qh0 = qh[0];
							const uint8_t qh1 = qh[1];
							const int	  vi  = ib32 * 2;

							const int8x8_t f00 = iq3s_flip8(qs[0], qs[1], qh0, signs[0], 8, 7);
							const int8x8_t f01 = iq3s_flip8(qs[2], qs[3], qh0, signs[1], 6, 5);
							const int8x8_t f02 = iq3s_flip8(qs[4], qs[5], qh0, signs[2], 4, 3);
							const int8x8_t f03 = iq3s_flip8(qs[6], qs[7], qh0, signs[3], 2, 1);
							const int8x8_t f10 = iq3s_flip8(qs[8], qs[9], qh1, signs[4], 8, 7);
							const int8x8_t f11 = iq3s_flip8(qs[10], qs[11], qh1, signs[5], 6, 5);
							const int8x8_t f12 = iq3s_flip8(qs[12], qs[13], qh1, signs[6], 4, 3);
							const int8x8_t f13 = iq3s_flip8(qs[14], qs[15], qh1, signs[7], 2, 1);

							decoded[r][vi + 0] = vcombine_s8(f00, f01);
							decoded[r][vi + 1] = vcombine_s8(f02, f03);
							decoded[r][vi + 2] = vcombine_s8(f10, f11);
							decoded[r][vi + 3] = vcombine_s8(f12, f13);

							qh += 2;
							qs += 16;
							signs += 8;
						}
					}
				}

				float xd[NR];
				const int8_t *restrict q8p[NR];
				for (int c = 0; c < NR; c++) {
					xd[c]  = xrow[c][bi].d;
					q8p[c] = xrow[c][bi].qs;
				}
				const float32x4_t xd_vec = vld1q_f32(xd);

				for (int r = 0; r < MR; r++) {
					int32x4_t total4 = vdupq_n_s32(0);

					for (int ib32 = 0; ib32 < 8; ib32 += 2) {
						const int8x16_t c00 = decoded[r][(ib32 * 2) + 0];
						const int8x16_t c01 = decoded[r][(ib32 * 2) + 1];
						const int8x16_t c10 = decoded[r][(ib32 * 2) + 2];
						const int8x16_t c11 = decoded[r][(ib32 * 2) + 3];

						const int8_t *restrict qg0_0 = q8p[0] + (ib32 * 32);
						const int8_t *restrict qg0_1 = q8p[1] + (ib32 * 32);
						const int8_t *restrict qg0_2 = q8p[2] + (ib32 * 32);
						const int8_t *restrict qg0_3 = q8p[3] + (ib32 * 32);

						const int8_t *restrict qg1_0 = q8p[0] + ((ib32 + 1) * 32);
						const int8_t *restrict qg1_1 = q8p[1] + ((ib32 + 1) * 32);
						const int8_t *restrict qg1_2 = q8p[2] + ((ib32 + 1) * 32);
						const int8_t *restrict qg1_3 = q8p[3] + ((ib32 + 1) * 32);

						int32x4_t a0_c0, a0_c1, a0_c2, a0_c3;
						int32x4_t a1_c0, a1_c1, a1_c2, a1_c3;
						iq3s_pair_dot(c00, c01, c10, c11, qg0_0, qg1_0, &a0_c0, &a1_c0);
						iq3s_pair_dot(c00, c01, c10, c11, qg0_1, qg1_1, &a0_c1, &a1_c1);
						iq3s_pair_dot(c00, c01, c10, c11, qg0_2, qg1_2, &a0_c2, &a1_c2);
						iq3s_pair_dot(c00, c01, c10, c11, qg0_3, qg1_3, &a0_c3, &a1_c3);
						int32x4_t a0_s01	= vpaddq_s32(a0_c0, a0_c1);
						int32x4_t a0_s23	= vpaddq_s32(a0_c2, a0_c3);
						int32x4_t a0_packed = vpaddq_s32(a0_s01, a0_s23);

						int32x4_t a1_s01	= vpaddq_s32(a1_c0, a1_c1);
						int32x4_t a1_s23	= vpaddq_s32(a1_c2, a1_c3);
						int32x4_t a1_packed = vpaddq_s32(a1_s01, a1_s23);

						total4 = vmlaq_n_s32(total4, a0_packed, sc0[r][ib32 / 2]);
						total4 = vmlaq_n_s32(total4, a1_packed, sc1[r][ib32 / 2]);
					}

					float32x4_t total4f = vcvtq_f32_s32(total4);
					acc_row[r] = vfmaq_f32(acc_row[r], vmulq_n_f32(xd_vec, d_w[r]), total4f);
				}
			}

			store_acc_row_mr_nr(acc_row, y, y_row_stride, i, t, NR, false);
		}

		for (; t < m; t++) {
			matmul_iq3_s_q8_k_qonly_f32_row((const uint8_t *)Wb + ((size_t)i * row_stride),
											xq + ((size_t)t * xq_row_stride_blocks),
											y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i++) {
		const iq3s_block *row =
			(const iq3s_block *)((const uint8_t *)Wb + ((size_t)i * row_stride));
		for (int t = 0; t < m; t++) {
			const q8_k_block *xrow = xq + ((size_t)t * xq_row_stride_blocks);
			float			  sumf = 0.0f;
			for (int bi = 0; bi < blocks_per_row; bi++) {
				const iq3s_block *restrict b  = &row[bi];
				const q8_k_block *restrict xb = &xrow[bi];
				const float d				  = f16_to_f32_fast(b->d) * xb->d;
				int32_t		total			  = iq3s_block_dot(b, xb->qs);
				sumf						  = fmaf(d, (float)total, sumf);
			}
			y[((size_t)t * y_row_stride) + i] = sumf;
		}
	}
}

#undef NR

static __attribute__((noinline, aligned(64))) void
matmul_q4_0_repacked_q8_qonly_f32_row(const void *w, const q8_0_block *restrict xq,
									  float *restrict y, int n, int k) {
	const int	   blocks_per_row = k / 32;
	const size_t   row_stride	  = (size_t)blocks_per_row * sizeof(q4_0_block);
	const uint8_t *Wb			  = w;
	int			   i			  = 0;

	for (; i + MR <= n; i += MR) {
		float32x4_t acc_lo = vdupq_n_f32(0.0f);
		float32x4_t acc_hi = vdupq_n_f32(0.0f);

		const uint8_t *group = Wb + ((size_t)i * row_stride);

		int bi = 0;
		for (; bi + 1 < blocks_per_row; bi += 2) {
			const uint8_t *blk0 = group + (size_t)bi * Q4_0_REPACKED_GROUP_BYTES;
			const uint8_t *blk1 = blk0 + Q4_0_REPACKED_GROUP_BYTES;

			prefetch_ahead(blk0, 2 * Q4_0_REPACKED_GROUP_BYTES);

			q4_0_repacked_block_accum(blk0, f16_to_f32_fast(xq[bi].d), xq[bi].qs, &acc_lo, &acc_hi);
			q4_0_repacked_block_accum(blk1, f16_to_f32_fast(xq[bi + 1].d), xq[bi + 1].qs, &acc_lo,
									  &acc_hi);
		}
		for (; bi < blocks_per_row; bi++) {
			const uint8_t *blk = group + (size_t)bi * Q4_0_REPACKED_GROUP_BYTES;

			q4_0_repacked_block_accum(blk, f16_to_f32_fast(xq[bi].d), xq[bi].qs, &acc_lo, &acc_hi);
		}
		vst1q_f32(y + i, acc_lo);
		vst1q_f32(y + i + 4, acc_hi);
	}
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
MK_A64_REPACKED_I8MM(matmul_q4_0_repacked_q8_qonly_f32_i8mm, matmul_q4_0_repacked_q8_qonly_f32_row,
					 Q4_0_REPACKED_GROUP_BYTES, mk_a64_q4_0_rp_decode, false)
#endif

#define NR 4

void matmul_q4_0_repacked_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
									   size_t	   xq_row_stride_blocks, float *restrict y,
									   int y_row_stride, int n, int k, int m) {
	{
		int n_full = n - (n % Q4_0_REPACKED_ROWS);
		if (n_full < n) {
			for (int t = 0; t < m; t++)
				matmul_q4_0_repacked_q8_qonly_f32_rows_range(
					w, xq + ((size_t)t * xq_row_stride_blocks), y + ((size_t)t * y_row_stride),
					n_full, n, k);
		}
		n = n_full;
	}
#if defined(__ARM_FEATURE_MATMUL_INT8)
	matmul_q4_0_repacked_q8_qonly_f32_i8mm(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m);
	return;
#else
	if (m >= 4) {
		static const rp_panel_desc d = {
			.group_bytes	= Q4_0_REPACKED_GROUP_BYTES,
			.native_bytes	= sizeof(q4_0_block),
			.off_d			= 0,
			.off_m			= 0,
			.xq_block_bytes = sizeof(q8_0_block),
			.xq_qs_off		= offsetof(q8_0_block, qs),
			.has_m			= 0,
			.xq_has_s		= 0,
			.corr_scale		= 0,
			.decode			= q4_0_rp_decode,
		};
		if (rp_panel_matmul(&d, w, (const uint8_t *)xq, xq_row_stride_blocks * sizeof(q8_0_block),
							y, y_row_stride, n, k, m))
			return;
	}
#endif
	const int	   blocks_per_row = k / 32;
	const size_t   row_stride	  = (size_t)blocks_per_row * sizeof(q4_0_block);
	const uint8_t *Wb			  = w;
	int			   i			  = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *group = Wb + ((size_t)i * row_stride);

		int t = 0;
		for (; t + NR <= m; t += NR) {
			float32x4_t acc_row[MR];
			for (int r = 0; r < MR; r++)
				acc_row[r] = vdupq_n_f32(0.0f);

			const q8_0_block *xrow[NR];
			for (int c = 0; c < NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				const uint8_t *blk = group + (size_t)bi * Q4_0_REPACKED_GROUP_BYTES;

				prefetch_ahead(blk, Q4_0_REPACKED_GROUP_BYTES);

				float	  xd[NR];
				int8x16_t xq_lo[NR];
				int8x16_t xq_hi[NR];
				for (int c = 0; c < NR; c++) {
					xd[c]	 = f16_to_f32_fast(xrow[c][bi].d);
					xq_lo[c] = vld1q_s8(xrow[c][bi].qs);
					xq_hi[c] = vld1q_s8(xrow[c][bi].qs + 16);
				}
				const float32x4_t xd_vec = vld1q_f32(xd);

				const uint16_t	 *d_ptr	 = (const uint16_t *)blk;
				const uint8_t	 *qs_ptr = blk + Q4_0_REPACKED_ROWS * sizeof(uint16_t);
				const uint16x8_t  dw_all = vld1q_u16(d_ptr);
				const float32x4_t dw_vec0 =
					vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(dw_all)));
				const float32x4_t dw_vec1 =
					vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(dw_all)));
				float dw[Q4_0_REPACKED_ROWS];
				vst1q_f32(dw, dw_vec0);
				vst1q_f32(dw + 4, dw_vec1);

				for (int r = 0; r < MR; r++) {
					const float		 d_w = dw[r];
					const uint8x16_t q	 = vld1q_u8(qs_ptr + (size_t)r * 16);
					const int8x16_t	 lo =
						vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(0x0F))), vdupq_n_s8(8));
					const int8x16_t hi =
						vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), vdupq_n_s8(8));

					const int32x4_t	  sumi4	 = q4_dot_x4_sumi4(lo, hi, xq_lo, xq_hi);
					const float32x4_t sumi_f = vcvtq_f32_s32(sumi4);
					acc_row[r] = vfmaq_f32(acc_row[r], vmulq_n_f32(xd_vec, d_w), sumi_f);
				}
			}

			store_acc_row_mr_nr(acc_row, y, y_row_stride, i, t, NR, false);
		}

		for (; t < m; t++) {
			matmul_q4_0_repacked_q8_qonly_f32_row(group, xq + ((size_t)t * xq_row_stride_blocks),
												  y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}
}

#undef NR

static void matmul_q8_0_repacked_q8_qonly_f32_row(const void *w, const q8_0_block *restrict xq,
												  float *restrict y, int n, int k) {
	const int	   blocks_per_row = k / 32;
	const size_t   row_stride	  = (size_t)blocks_per_row * sizeof(q8_0_block);
	const uint8_t *Wb			  = w;
	int			   i			  = 0;

	for (; i + MR <= n; i += MR) {
		float32x4_t acc_lo = vdupq_n_f32(0.0f);
		float32x4_t acc_hi = vdupq_n_f32(0.0f);

		const uint8_t *group = Wb + ((size_t)i * row_stride);

		int bi = 0;
		for (; bi + 1 < blocks_per_row; bi += 2) {
			const uint8_t *blk0 = group + (size_t)bi * Q8_0_REPACKED_GROUP_BYTES;
			const uint8_t *blk1 = group + (size_t)(bi + 1) * Q8_0_REPACKED_GROUP_BYTES;

			prefetch_ahead(group + (size_t)bi * Q8_0_REPACKED_GROUP_BYTES,
						   2 * Q8_0_REPACKED_GROUP_BYTES);

			const float		d_xq0 = f16_to_f32_fast(xq[bi].d);
			const float		d_xq1 = f16_to_f32_fast(xq[bi + 1].d);
			const int8x16_t xl0	  = vld1q_s8(xq[bi].qs);
			const int8x16_t xh0	  = vld1q_s8(xq[bi].qs + 16);
			const int8x16_t xl1	  = vld1q_s8(xq[bi + 1].qs);
			const int8x16_t xh1	  = vld1q_s8(xq[bi + 1].qs + 16);

			const uint16_t *d_ptr0 = (const uint16_t *)blk0;
			const uint16_t *d_ptr1 = (const uint16_t *)blk1;
			const int8_t   *qs0	   = (const int8_t *)(blk0 + Q8_0_REPACKED_ROWS * sizeof(uint16_t));
			const int8_t   *qs1	   = (const int8_t *)(blk1 + Q8_0_REPACKED_ROWS * sizeof(uint16_t));

			int32x4_t p0a =
				dotprod2_s8(vld1q_s8(qs0 + 0 * 32), xl0, vld1q_s8(qs0 + 0 * 32 + 16), xh0);

			int32x4_t p0b =
				dotprod2_s8(vld1q_s8(qs1 + 0 * 32), xl1, vld1q_s8(qs1 + 0 * 32 + 16), xh1);

			int32x4_t p1a =
				dotprod2_s8(vld1q_s8(qs0 + 1 * 32), xl0, vld1q_s8(qs0 + 1 * 32 + 16), xh0);
			int32x4_t p1b =
				dotprod2_s8(vld1q_s8(qs1 + 1 * 32), xl1, vld1q_s8(qs1 + 1 * 32 + 16), xh1);

			int32x4_t p2a =
				dotprod2_s8(vld1q_s8(qs0 + 2 * 32), xl0, vld1q_s8(qs0 + 2 * 32 + 16), xh0);
			int32x4_t p2b =
				dotprod2_s8(vld1q_s8(qs1 + 2 * 32), xl1, vld1q_s8(qs1 + 2 * 32 + 16), xh1);

			int32x4_t p3a =
				dotprod2_s8(vld1q_s8(qs0 + 3 * 32), xl0, vld1q_s8(qs0 + 3 * 32 + 16), xh0);
			int32x4_t p3b =
				dotprod2_s8(vld1q_s8(qs1 + 3 * 32), xl1, vld1q_s8(qs1 + 3 * 32 + 16), xh1);

			int32x4_t p4a =
				dotprod2_s8(vld1q_s8(qs0 + 4 * 32), xl0, vld1q_s8(qs0 + 4 * 32 + 16), xh0);
			int32x4_t p4b =
				dotprod2_s8(vld1q_s8(qs1 + 4 * 32), xl1, vld1q_s8(qs1 + 4 * 32 + 16), xh1);

			int32x4_t p5a =
				dotprod2_s8(vld1q_s8(qs0 + 5 * 32), xl0, vld1q_s8(qs0 + 5 * 32 + 16), xh0);
			int32x4_t p5b =
				dotprod2_s8(vld1q_s8(qs1 + 5 * 32), xl1, vld1q_s8(qs1 + 5 * 32 + 16), xh1);

			int32x4_t p6a =
				dotprod2_s8(vld1q_s8(qs0 + 6 * 32), xl0, vld1q_s8(qs0 + 6 * 32 + 16), xh0);
			int32x4_t p6b =
				dotprod2_s8(vld1q_s8(qs1 + 6 * 32), xl1, vld1q_s8(qs1 + 6 * 32 + 16), xh1);

			int32x4_t p7a =
				dotprod2_s8(vld1q_s8(qs0 + 7 * 32), xl0, vld1q_s8(qs0 + 7 * 32 + 16), xh0);
			int32x4_t p7b =
				dotprod2_s8(vld1q_s8(qs1 + 7 * 32), xl1, vld1q_s8(qs1 + 7 * 32 + 16), xh1);

			const int32x4_t sum01a	 = vpaddq_s32(p0a, p1a);
			const int32x4_t sum23a	 = vpaddq_s32(p2a, p3a);
			const int32x4_t sumi_loa = vpaddq_s32(sum01a, sum23a);
			const int32x4_t sum45a	 = vpaddq_s32(p4a, p5a);
			const int32x4_t sum67a	 = vpaddq_s32(p6a, p7a);
			const int32x4_t sumi_hia = vpaddq_s32(sum45a, sum67a);

			const int32x4_t sum01b	 = vpaddq_s32(p0b, p1b);
			const int32x4_t sum23b	 = vpaddq_s32(p2b, p3b);
			const int32x4_t sumi_lob = vpaddq_s32(sum01b, sum23b);
			const int32x4_t sum45b	 = vpaddq_s32(p4b, p5b);
			const int32x4_t sum67b	 = vpaddq_s32(p6b, p7b);
			const int32x4_t sumi_hib = vpaddq_s32(sum45b, sum67b);

			const uint16x8_t d_u16_0   = vld1q_u16(d_ptr0);
			const uint16x8_t d_u16_1   = vld1q_u16(d_ptr1);
			float32x4_t		 d_f32_lo0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(d_u16_0)));
			float32x4_t		 d_f32_hi0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(d_u16_0)));
			float32x4_t		 d_f32_lo1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(d_u16_1)));
			float32x4_t		 d_f32_hi1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(d_u16_1)));

			float32x4_t d_xq_v0 = vdupq_n_f32(d_xq0);
			float32x4_t d_xq_v1 = vdupq_n_f32(d_xq1);
			float32x4_t dw_lo0	= vmulq_f32(d_f32_lo0, d_xq_v0);
			float32x4_t dw_hi0	= vmulq_f32(d_f32_hi0, d_xq_v0);
			float32x4_t dw_lo1	= vmulq_f32(d_f32_lo1, d_xq_v1);
			float32x4_t dw_hi1	= vmulq_f32(d_f32_hi1, d_xq_v1);

			acc_lo = vfmaq_f32(acc_lo, vcvtq_f32_s32(sumi_loa), dw_lo0);
			acc_hi = vfmaq_f32(acc_hi, vcvtq_f32_s32(sumi_hia), dw_hi0);
			acc_lo = vfmaq_f32(acc_lo, vcvtq_f32_s32(sumi_lob), dw_lo1);
			acc_hi = vfmaq_f32(acc_hi, vcvtq_f32_s32(sumi_hib), dw_hi1);
		}

		for (; bi < blocks_per_row; bi++) {
			const uint8_t *blk = group + (size_t)bi * Q8_0_REPACKED_GROUP_BYTES;

			const float		d_xq = f16_to_f32_fast(xq[bi].d);
			const int8x16_t xl	 = vld1q_s8(xq[bi].qs);
			const int8x16_t xh	 = vld1q_s8(xq[bi].qs + 16);

			const uint16_t *d_ptr  = (const uint16_t *)blk;
			const int8_t   *qs_ptr = (const int8_t *)(blk + Q8_0_REPACKED_ROWS * sizeof(uint16_t));

			int32x4_t p0 =
				dotprod2_s8(vld1q_s8(qs_ptr + 0 * 32), xl, vld1q_s8(qs_ptr + 0 * 32 + 16), xh);
			int32x4_t p1 =
				dotprod2_s8(vld1q_s8(qs_ptr + 1 * 32), xl, vld1q_s8(qs_ptr + 1 * 32 + 16), xh);
			int32x4_t p2 =
				dotprod2_s8(vld1q_s8(qs_ptr + 2 * 32), xl, vld1q_s8(qs_ptr + 2 * 32 + 16), xh);
			int32x4_t p3 =
				dotprod2_s8(vld1q_s8(qs_ptr + 3 * 32), xl, vld1q_s8(qs_ptr + 3 * 32 + 16), xh);
			int32x4_t p4 =
				dotprod2_s8(vld1q_s8(qs_ptr + 4 * 32), xl, vld1q_s8(qs_ptr + 4 * 32 + 16), xh);
			int32x4_t p5 =
				dotprod2_s8(vld1q_s8(qs_ptr + 5 * 32), xl, vld1q_s8(qs_ptr + 5 * 32 + 16), xh);
			int32x4_t p6 =
				dotprod2_s8(vld1q_s8(qs_ptr + 6 * 32), xl, vld1q_s8(qs_ptr + 6 * 32 + 16), xh);
			int32x4_t p7 =
				dotprod2_s8(vld1q_s8(qs_ptr + 7 * 32), xl, vld1q_s8(qs_ptr + 7 * 32 + 16), xh);

			const int32x4_t sum01	= vpaddq_s32(p0, p1);
			const int32x4_t sum23	= vpaddq_s32(p2, p3);
			const int32x4_t sumi_lo = vpaddq_s32(sum01, sum23);
			const int32x4_t sum45	= vpaddq_s32(p4, p5);
			const int32x4_t sum67	= vpaddq_s32(p6, p7);
			const int32x4_t sumi_hi = vpaddq_s32(sum45, sum67);

			const uint16x8_t d_u16	  = vld1q_u16(d_ptr);
			float32x4_t		 d_f32_lo = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(d_u16)));
			float32x4_t		 d_f32_hi = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(d_u16)));

			float32x4_t d_xq_v = vdupq_n_f32(d_xq);
			float32x4_t dw_lo  = vmulq_f32(d_f32_lo, d_xq_v);
			float32x4_t dw_hi  = vmulq_f32(d_f32_hi, d_xq_v);

			acc_lo = vfmaq_f32(acc_lo, vcvtq_f32_s32(sumi_lo), dw_lo);
			acc_hi = vfmaq_f32(acc_hi, vcvtq_f32_s32(sumi_hi), dw_hi);
		}

		y[i + 0] = vgetq_lane_f32(acc_lo, 0);
		y[i + 1] = vgetq_lane_f32(acc_lo, 1);
		y[i + 2] = vgetq_lane_f32(acc_lo, 2);
		y[i + 3] = vgetq_lane_f32(acc_lo, 3);
		y[i + 4] = vgetq_lane_f32(acc_hi, 0);
		y[i + 5] = vgetq_lane_f32(acc_hi, 1);
		y[i + 6] = vgetq_lane_f32(acc_hi, 2);
		y[i + 7] = vgetq_lane_f32(acc_hi, 3);
	}
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
_Static_assert(I8MM_NR == 4, "repacked q8_0 i8mm kernel assumes 4 columns per tile");

static void matmul_q8_0_repacked_q8_qonly_f32_i8mm(const void *w, const q8_0_block *restrict xq,
												   size_t xq_row_stride_blocks, float *restrict y,
												   int y_row_stride, int n, int k, int m) {
	const int	   blocks_per_row = k / 32;
	const size_t   row_stride	  = (size_t)blocks_per_row * sizeof(q8_0_block);
	const uint8_t *Wb			  = w;
	int			   i			  = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *group = Wb + ((size_t)i * row_stride);

		int t = 0;
		for (; t + I8MM_NR <= m; t += I8MM_NR) {
			float32x4_t facc[MR / 2][I8MM_NR / 2];
			for (int p = 0; p < MR / 2; p++)
				for (int c = 0; c < I8MM_NR / 2; c++)
					facc[p][c] = vdupq_n_f32(0.0f);

			const q8_0_block *xrow[I8MM_NR];
			for (int c = 0; c < I8MM_NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				const uint8_t *blk = group + (size_t)bi * Q8_0_REPACKED_GROUP_BYTES;

				prefetch_ahead(blk, Q8_0_REPACKED_GROUP_BYTES);

				int8x16_t xq_lo[I8MM_NR];
				int8x16_t xq_hi[I8MM_NR];
				for (int c = 0; c < I8MM_NR; c++) {
					xq_lo[c] = vld1q_s8(xrow[c][bi].qs);
					xq_hi[c] = vld1q_s8(xrow[c][bi].qs + 16);
				}

				const uint16_t	  xdh_raw[4] = {xrow[0][bi].d, xrow[1][bi].d, xrow[2][bi].d,
												xrow[3][bi].d};
				const float32x4_t xd4	  = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(xdh_raw)));
				const float32x4_t dcol[2] = {vcombine_f32(vget_low_f32(xd4), vget_low_f32(xd4)),
											 vcombine_f32(vget_high_f32(xd4), vget_high_f32(xd4))};

				int8x16_t bvec[I8MM_NR / 2][4];
				i8mm_make_bvec(xq_lo, xq_hi, bvec);

				const uint16x8_t  dw_u16 = vld1q_u16((const uint16_t *)blk);
				const float32x4_t dw_lo	 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(dw_u16)));
				const float32x4_t dw_hi = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(dw_u16)));
				const float32x4_t srow[MR / 2] = {
					vzip1q_f32(dw_lo, dw_lo), vzip2q_f32(dw_lo, dw_lo), vzip1q_f32(dw_hi, dw_hi),
					vzip2q_f32(dw_hi, dw_hi)};
				const int8_t *qs_ptr =
					(const int8_t *)(blk + Q8_0_REPACKED_ROWS * sizeof(uint16_t));

				for (int p = 0; p < MR / 2; p++) {
					const int8x16_t w0		= vld1q_s8(qs_ptr + (size_t)(2 * p) * 32);
					const int8x16_t wh0		= vld1q_s8(qs_ptr + (size_t)(2 * p) * 32 + 16);
					const int8x16_t w1		= vld1q_s8(qs_ptr + (size_t)(2 * p + 1) * 32);
					const int8x16_t wh1		= vld1q_s8(qs_ptr + (size_t)(2 * p + 1) * 32 + 16);
					const int8x16_t avec[4] = {
						vcombine_s8(vget_low_s8(w0), vget_low_s8(w1)),
						vcombine_s8(vget_high_s8(w0), vget_high_s8(w1)),
						vcombine_s8(vget_low_s8(wh0), vget_low_s8(wh1)),
						vcombine_s8(vget_high_s8(wh0), vget_high_s8(wh1)),
					};

					for (int cp = 0; cp < I8MM_NR / 2; cp++) {
						int32x4_t s = vdupq_n_s32(0);
						s			= vmmlaq_s32(s, avec[0], bvec[cp][0]);
						s			= vmmlaq_s32(s, avec[1], bvec[cp][1]);
						s			= vmmlaq_s32(s, avec[2], bvec[cp][2]);
						s			= vmmlaq_s32(s, avec[3], bvec[cp][3]);
						facc[p][cp] =
							vfmaq_f32(facc[p][cp], vcvtq_f32_s32(s), vmulq_f32(srow[p], dcol[cp]));
					}
				}
			}

			store_i8mm_acc_2x2(facc, y, y_row_stride, i, t);
		}

		for (; t < m; t++) {
			matmul_q8_0_repacked_q8_qonly_f32_row(group, xq + ((size_t)t * xq_row_stride_blocks),
												  y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}
}
#endif

#define NR 4

#if defined(__ARM_FEATURE_DOTPROD)
#if !defined(__ARM_FEATURE_MATMUL_INT8)
static void q4_k_pack_panel_from_blocks(q4_k_x4_panel *out, const q8_k_block *xb[4]) {
	for (int j = 0; j < 4; j++) {
		if (xb[j]) {
			out->scales[j] = xb[j]->d;
			for (int g = 0; g < 4; g++) {
				int ib			   = g * 4;
				out->bsum_lo[g][j] = (int32_t)xb[j]->bsums[ib] + xb[j]->bsums[ib + 1];
				out->bsum_hi[g][j] = (int32_t)xb[j]->bsums[ib + 2] + xb[j]->bsums[ib + 3];
			}
		} else {
			out->scales[j] = 0.0f;
			for (int g = 0; g < 4; g++) {
				out->bsum_lo[g][j] = 0;
				out->bsum_hi[g][j] = 0;
			}
		}
	}
	for (int g = 0; g < 4; g++) {
		for (int half = 0; half < 2; half++) {
			for (int kind = 0; kind < 2; kind++) {
				int8x16_t r[4], lanes[4];
				for (int j = 0; j < 4; j++) {
					if (xb[j])
						r[j] = vld1q_s8(xb[j]->qs + g * 64 + half * 16 + kind * 32);
					else
						r[j] = vdupq_n_s8(0);
				}
				q8_transpose_x4(r, lanes);
				const int base = (g * 2 + half) * 8 + kind * 4;
				for (int lane = 0; lane < 4; lane++)
					vst1q_s8(out->values + (size_t)(base + lane) * 16, lanes[lane]);
			}
		}
	}
}

typedef struct {
	q4_k_x4_panel	 *panels;
	const q8_k_block *xq;
	size_t			  stride;
	int				  blocks;
	int				  rows;
} q4_k_pack_x4_job;

static void q4_k_pack_x4_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	const q4_k_pack_x4_job *job = ctx;
	for (int grp = begin; grp < end; grp++) {
		const int row = grp * 4;
		for (int bi = 0; bi < job->blocks; bi++) {
			const q8_k_block *xb[4] = {NULL, NULL, NULL, NULL};
			for (int j = 0; j < 4; j++)
				if (row + j < job->rows)
					xb[j] = &job->xq[(size_t)(row + j) * job->stride + bi];
			q4_k_pack_panel_from_blocks(&job->panels[(size_t)grp * job->blocks + bi], xb);
		}
	}
}

static void q4_k_pack_x4_rows(q4_k_x4_panel *panels, const q8_k_block *xq, size_t stride,
							  int blocks, int rows, tpool *pool) {
	q4_k_pack_x4_job job	= {panels, xq, stride, blocks, rows};
	int				 groups = (rows + 3) / 4;
	if (pool && groups > 1)
		tpool_parallel_for(pool, groups, 1, q4_k_pack_x4_chunk, &job);
	else
		q4_k_pack_x4_chunk(0, groups, 0, &job);
}

typedef struct {
	q4_k_x4_panel *panels;
	const float	  *x;
	int			   k;
	int			   blocks;
	int			   rows;
} q4_k_pack_fused_job;

static void q4_k_pack_fused_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	const q4_k_pack_fused_job *job = ctx;
	for (int grp = begin; grp < end; grp++) {
		const int row = grp * 4;
		for (int bi = 0; bi < job->blocks; bi++) {
			q8_k_block		  local[4];
			const q8_k_block *xb[4] = {NULL, NULL, NULL, NULL};
			for (int j = 0; j < 4; j++) {
				if (row + j < job->rows) {
					quantize_q8_k(job->x + (size_t)(row + j) * job->k + (size_t)bi * 256, &local[j],
								  256);
					xb[j] = &local[j];
				}
			}
			q4_k_pack_panel_from_blocks(&job->panels[(size_t)grp * job->blocks + bi], xb);
		}
	}
}

static void q4_k_pack_fused_rows(q4_k_x4_panel *panels, const float *x, int k, int blocks, int rows,
								 tpool *pool) {
	q4_k_pack_fused_job job	   = {panels, x, k, blocks, rows};
	int					groups = (rows + 3) / 4;
	if (pool && groups > 1)
		tpool_parallel_for(pool, groups, 1, q4_k_pack_fused_chunk, &job);
	else
		q4_k_pack_fused_chunk(0, groups, 0, &job);
}

static void matmul_q4_k_repacked_q8_prepacked(const void *w, const q8_x4_input *input,
											  float *restrict y, int y_stride, int n, int k, int m,
											  int col_begin) {
	const int	 bpr		= k / 256;
	const size_t row_stride = (size_t)bpr * (Q4_K_REPACKED_GROUP_BYTES / Q4_K_REPACKED_ROWS);
	static _Thread_local uint8_t (*se_cache)[MR][4][4]	  = NULL;
	static _Thread_local float (*d_w_cache)[MR]			  = NULL;
	static _Thread_local float (*dmin_w_cache)[MR]		  = NULL;
	static _Thread_local int8x16_t(*w_cache)[4][2][MR][2] = NULL;
	static _Thread_local int cache_cap					  = 0;
	const q4_k_x4_panel		*panels =
		(const q4_k_x4_panel *)input->panels + (size_t)(col_begin / 4) * bpr;
	const uint8_t *Wb		 = w;
	const int	   groups	 = (m + 3) / 4;
	size_t		   l1		 = L1D_SIZE_BYTES ? L1D_SIZE_BYTES : 32768;
	size_t		   ws_bytes	 = (size_t)2 * groups * MR * sizeof(float32x4_t);
	size_t		   l1_budget = l1 * 7 / 8;
	size_t		   avail = (l1_budget > ws_bytes + sizeof(q4_k_x4_panel)) ? l1_budget - ws_bytes
																		  : sizeof(q4_k_x4_panel);
	size_t per_block	 = (size_t)2 * (MR * (4 * 2 * 2 * 16 + 4 * 4 + 8)) + sizeof(q4_k_x4_panel);
	int	   chunk		 = (int)(avail / per_block);
	if (chunk < 1)
		chunk = 1;
	if (chunk > bpr)
		chunk = bpr;
	float32x4_t(*acc_ws)[MR] = xmalloc((size_t)2 * groups * sizeof(*acc_ws));
	const int cache_need	 = 2 * chunk;
	if (a64_cache_reserve(&cache_cap, cache_need,
						  A64_CACHE_SLOTS({(void **)&se_cache, sizeof(*se_cache)},
										  {(void **)&d_w_cache, sizeof(*d_w_cache)},
										  {(void **)&dmin_w_cache, sizeof(*dmin_w_cache)},
										  {(void **)&w_cache, sizeof(*w_cache)}))) {
		for (int i = 0; i + 8 <= n;) {
			const int nrg = (i + 16 <= n) ? 2 : 1;
			for (int b0 = 0; b0 < bpr; b0 += chunk) {
				const int nb = MIN(chunk, bpr - b0);
				for (int rg = 0; rg < nrg; rg++) {
					const uint8_t *group = Wb + (size_t)(i + rg * 8) * row_stride;
					for (int bi = 0; bi < nb; bi++) {
						const int slot = rg * chunk + bi;
						const uint8_t *restrict dblk =
							group + (size_t)(b0 + bi) * Q4_K_REPACKED_GROUP_BYTES;
						const uint16_t *restrict ds =
							(const uint16_t *)(dblk + Q4_K_REPACKED_OFF_D);
						const uint16_t *restrict ms =
							(const uint16_t *)(dblk + Q4_K_REPACKED_OFF_DMIN);
						if (b0 + bi + 1 < bpr)
							prefetch_range((const char *)(dblk + Q4_K_REPACKED_GROUP_BYTES),
										   Q4_K_REPACKED_GROUP_BYTES, 3, 64);
						for (int r = 0; r < MR; r++) {
							d_w_cache[slot][r]	  = f16_to_f32_fast(ds[r]);
							dmin_w_cache[slot][r] = f16_to_f32_fast(ms[r]);
							const uint8_t *restrict se =
								dblk + Q4_K_REPACKED_OFF_SE + (size_t)r * 12;
							uint8_t ss[8], mm[8];
							q4_k_decode_scales(se, ss, mm);
							for (int g = 0; g < 4; g++) {
								se_cache[slot][r][g][0] = ss[2 * g];
								se_cache[slot][r][g][1] = mm[2 * g];
								se_cache[slot][r][g][2] = ss[2 * g + 1];
								se_cache[slot][r][g][3] = mm[2 * g + 1];
							}
							const uint8_t *restrict qrow =
								dblk + Q4_K_REPACKED_OFF_QS + (size_t)r * 128;
							for (int g = 0; g < 4; g++) {
								for (int half = 0; half < 2; half++) {
									const uint8x16_t qv = vld1q_u8(qrow + g * 32 + half * 16);
									w_cache[slot][g][half][r][0] =
										vreinterpretq_s8_u8(vandq_u8(qv, vdupq_n_u8(0x0F)));
									w_cache[slot][g][half][r][1] =
										vreinterpretq_s8_u8(vshrq_n_u8(qv, 4));
								}
							}
						}
					}
				}
				for (int tg = 0; tg < groups; tg++) {
					for (int rg = 0; rg < nrg; rg++) {
						float32x4_t acc_row[8];
						if (b0 == 0) {
							for (int r = 0; r < 8; r++)
								acc_row[r] = vdupq_n_f32(0.0f);
						} else {
							for (int r = 0; r < 8; r++)
								acc_row[r] = acc_ws[rg * groups + tg][r];
						}
						for (int bi = 0; bi < nb; bi++) {
							if (rg == 0 && b0 + bi + 1 < bpr)
								prefetch_range(
									(const char *)&panels[(size_t)tg * bpr + b0 + bi + 1],
									sizeof(q4_k_x4_panel), 3, 64);
							const int			 slot	= rg * chunk + bi;
							const q4_k_x4_panel *panel	= &panels[(size_t)tg * bpr + b0 + bi];
							const float32x4_t	 xd_vec = vld1q_f32(panel->scales);
							const int8x16_t		*xvals	= (const int8x16_t *)panel->values;
							for (int r0 = 0; r0 < 8; r0 += 4) {
								int32x4_t summ[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
													 vdupq_n_s32(0)};
								for (int g = 0; g < 4; g++) {
									int32x4_t slo[4] = {vdupq_n_s32(0), vdupq_n_s32(0),
														vdupq_n_s32(0), vdupq_n_s32(0)};
									int32x4_t shi[4] = {vdupq_n_s32(0), vdupq_n_s32(0),
														vdupq_n_s32(0), vdupq_n_s32(0)};
									for (int half = 0; half < 2; half++) {
										const int		base	= (g * 2 + half) * 8;
										const int8x16_t xlow[4] = {xvals[base + 0], xvals[base + 1],
																   xvals[base + 2],
																   xvals[base + 3]};
										const int8x16_t xhigh[4] = {
											xvals[base + 4], xvals[base + 5], xvals[base + 6],
											xvals[base + 7]};
										for (int rr = 0; rr < 4; rr++) {
											const int		 r	= r0 + rr;
											const int8x16_t *wp = w_cache[slot][g][half][r];
											slo[rr] = q4_k_dot4_lane(slo[rr], xlow, wp[0]);
											shi[rr] = q4_k_dot4_lane(shi[rr], xhigh, wp[1]);
										}
									}
									const int32x4_t bsum_lo_vec = vld1q_s32(panel->bsum_lo[g]);
									const int32x4_t bsum_hi_vec = vld1q_s32(panel->bsum_hi[g]);
									for (int rr = 0; rr < 4; rr++) {
										const int		r	= r0 + rr;
										const uint8_t  *scv = se_cache[slot][r][g];
										const int32x4_t sumi =
											vmlaq_n_s32(vmulq_n_s32(slo[rr], (int32_t)scv[0]),
														shi[rr], (int32_t)scv[2]);
										acc_row[r] = vfmaq_f32(
											acc_row[r], vmulq_n_f32(xd_vec, d_w_cache[slot][r]),
											vcvtq_f32_s32(sumi));
										summ[rr] =
											vmlaq_n_s32(summ[rr], bsum_lo_vec, (int32_t)scv[1]);
										summ[rr] =
											vmlaq_n_s32(summ[rr], bsum_hi_vec, (int32_t)scv[3]);
									}
								}
								for (int rr = 0; rr < 4; rr++) {
									const int r = r0 + rr;
									acc_row[r]	= vsubq_f32(
										acc_row[r],
										vmulq_f32(vcvtq_f32_s32(summ[rr]),
												  vmulq_n_f32(xd_vec, dmin_w_cache[slot][r])));
								}
							}
						}
						for (int r = 0; r < 8; r++)
							acc_ws[rg * groups + tg][r] = acc_row[r];
					}
				}
			}
			for (int rg = 0; rg < nrg; rg++) {
				for (int tg = 0; tg < groups; tg++) {
					const int	t  = tg * 4;
					const int	nr = MIN(4, m - t);
					float32x4_t acc_row[8];
					for (int r = 0; r < 8; r++)
						acc_row[r] = acc_ws[rg * groups + tg][r];
					store_acc_row_mr_nr(acc_row, y + (size_t)t * y_stride + i + rg * 8, y_stride, 0,
										0, nr, false);
				}
			}
			i += nrg * 8;
		}
	}
	xfree(acc_ws);
}
static void matmul_q5_k_repacked_q8_prepacked(const void *w, const q8_x4_input *input,
											  float *restrict y, int y_stride, int n, int k, int m,
											  int col_begin) {
	const int	 bpr		= k / 256;
	const size_t row_stride = (size_t)bpr * (Q5_K_REPACKED_GROUP_BYTES / Q5_K_REPACKED_ROWS);
	static _Thread_local uint8_t (*se_cache)[4][MR][4]	  = NULL;
	static _Thread_local float (*d_w_cache)[MR]			  = NULL;
	static _Thread_local float (*dmin_w_cache)[MR]		  = NULL;
	static _Thread_local int8x16_t(*w_cache)[4][2][MR][2] = NULL;
	static _Thread_local int cache_cap					  = 0;
	const q4_k_x4_panel		*panels =
		(const q4_k_x4_panel *)input->panels + (size_t)(col_begin / 4) * bpr;
	const uint8_t	*Wb		= w;
	const uint8x16_t mask0F = vdupq_n_u8(0x0F);
	const uint8x16_t mask16 = vdupq_n_u8(16);
	size_t			 l1		= L1D_SIZE_BYTES ? L1D_SIZE_BYTES : 32768;
	int				 chunk =
		(int)((l1 * 3 / 4) / ((size_t)MR * (4 * 2 * 2 * 16 + 4 * 4 + 8) + sizeof(q4_k_x4_panel)));
	if (chunk < 1)
		chunk = 1;
	if (chunk > bpr)
		chunk = bpr;
	const int groups		 = (m + 3) / 4;
	float32x4_t(*acc_ws)[MR] = xmalloc((size_t)groups * sizeof(*acc_ws));
	int i					 = 0;
	if (a64_cache_reserve(&cache_cap, chunk,
						  A64_CACHE_SLOTS({(void **)&se_cache, sizeof(*se_cache)},
										  {(void **)&d_w_cache, sizeof(*d_w_cache)},
										  {(void **)&dmin_w_cache, sizeof(*dmin_w_cache)},
										  {(void **)&w_cache, sizeof(*w_cache)}))) {
		for (; i + 8 <= n; i += 8) {
			const uint8_t *group = Wb + (size_t)i * row_stride;
			for (int b0 = 0; b0 < bpr; b0 += chunk) {
				const int nb = MIN(chunk, bpr - b0);
				for (int bi = 0; bi < nb; bi++) {
					const uint8_t *restrict dblk =
						group + (size_t)(b0 + bi) * Q5_K_REPACKED_GROUP_BYTES;
					const uint16_t *restrict ds = (const uint16_t *)(dblk + Q5_K_REPACKED_OFF_D);
					const uint16_t *restrict ms = (const uint16_t *)(dblk + Q5_K_REPACKED_OFF_DMIN);
					if (b0 + bi + 1 < bpr)
						prefetch_range((const char *)(dblk + Q5_K_REPACKED_GROUP_BYTES),
									   Q5_K_REPACKED_GROUP_BYTES, 3, 64);
					for (int r = 0; r < MR; r++) {
						d_w_cache[bi][r]		   = f16_to_f32_fast(ds[r]);
						dmin_w_cache[bi][r]		   = f16_to_f32_fast(ms[r]);
						const uint8_t *restrict se = dblk + Q5_K_REPACKED_OFF_SE + (size_t)r * 16;
						for (int g = 0; g < 4; g++) {
							se_cache[bi][g][r][0] = se[g * 4 + 0];
							se_cache[bi][g][r][1] = se[g * 4 + 1];
							se_cache[bi][g][r][2] = se[g * 4 + 2];
							se_cache[bi][g][r][3] = se[g * 4 + 3];
						}
						const uint8_t *restrict qsrow =
							dblk + Q5_K_REPACKED_OFF_QS + (size_t)r * 128;
						const uint8_t *restrict qhrow =
							dblk + Q5_K_REPACKED_OFF_QH + (size_t)r * 32;
						for (int g = 0; g < 4; g++) {
							const uint8x16_t u1_mask = vdupq_n_u8((uint8_t)(1u << (2 * g)));
							const uint8x16_t u2_mask = vdupq_n_u8((uint8_t)(2u << (2 * g)));
							for (int half = 0; half < 2; half++) {
								const uint8x16_t qg		   = vld1q_u8(qsrow + g * 32 + half * 16);
								const uint8x16_t qh		   = vld1q_u8(qhrow + half * 16);
								w_cache[bi][g][half][r][0] = vreinterpretq_s8_u8(vaddq_u8(
									vandq_u8(qg, mask0F), vandq_u8(vtstq_u8(qh, u1_mask), mask16)));
								w_cache[bi][g][half][r][1] = vreinterpretq_s8_u8(vaddq_u8(
									vshrq_n_u8(qg, 4), vandq_u8(vtstq_u8(qh, u2_mask), mask16)));
							}
						}
					}
				}
				for (int tg = 0; tg < groups; tg++) {
					const int	t  = tg * 4;
					const int	nr = MIN(4, m - t);
					float32x4_t acc_row[8];
					if (b0 == 0) {
						for (int r = 0; r < 8; r++)
							acc_row[r] = vdupq_n_f32(0.0f);
					} else {
						for (int r = 0; r < 8; r++)
							acc_row[r] = acc_ws[tg][r];
					}
					for (int bi = 0; bi < nb; bi++) {
						if (b0 + bi + 1 < bpr)
							prefetch_range((const char *)&panels[(size_t)tg * bpr + b0 + bi + 1],
										   sizeof(q4_k_x4_panel), 3, 64);
						const q4_k_x4_panel *panel	= &panels[(size_t)tg * bpr + b0 + bi];
						const float32x4_t	 xd_vec = vld1q_f32(panel->scales);
						const int8x16_t		*xvals	= (const int8x16_t *)panel->values;
						for (int r0 = 0; r0 < 8; r0 += 4) {
							int32x4_t summ[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
												 vdupq_n_s32(0)};
							for (int g = 0; g < 4; g++) {
								int32x4_t slo[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
													vdupq_n_s32(0)};
								int32x4_t shi[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
													vdupq_n_s32(0)};
								for (int half = 0; half < 2; half++) {
									const int		base	 = (g * 2 + half) * 8;
									const int8x16_t xlow[4]	 = {xvals[base + 0], xvals[base + 1],
																xvals[base + 2], xvals[base + 3]};
									const int8x16_t xhigh[4] = {xvals[base + 4], xvals[base + 5],
																xvals[base + 6], xvals[base + 7]};
									for (int rr = 0; rr < 4; rr++) {
										const int		 r	= r0 + rr;
										const int8x16_t *wp = w_cache[bi][g][half][r];
										slo[rr]				= q4_k_dot4_lane(slo[rr], xlow, wp[0]);
										shi[rr]				= q4_k_dot4_lane(shi[rr], xhigh, wp[1]);
									}
								}
								const int32x4_t bsum_lo_vec = vld1q_s32(panel->bsum_lo[g]);
								const int32x4_t bsum_hi_vec = vld1q_s32(panel->bsum_hi[g]);
								for (int rr = 0; rr < 4; rr++) {
									const int		r	= r0 + rr;
									const uint8_t  *scv = se_cache[bi][g][r];
									const int32x4_t sumi =
										vmlaq_n_s32(vmulq_n_s32(slo[rr], (int32_t)scv[0]), shi[rr],
													(int32_t)scv[2]);
									acc_row[r] =
										vfmaq_f32(acc_row[r], vmulq_n_f32(xd_vec, d_w_cache[bi][r]),
												  vcvtq_f32_s32(sumi));
									summ[rr] = vmlaq_n_s32(summ[rr], bsum_lo_vec, (int32_t)scv[1]);
									summ[rr] = vmlaq_n_s32(summ[rr], bsum_hi_vec, (int32_t)scv[3]);
								}
							}
							for (int rr = 0; rr < 4; rr++) {
								const int r = r0 + rr;
								acc_row[r] =
									vsubq_f32(acc_row[r],
											  vmulq_f32(vcvtq_f32_s32(summ[rr]),
														vmulq_n_f32(xd_vec, dmin_w_cache[bi][r])));
							}
						}
					}
					for (int r = 0; r < 8; r++)
						acc_ws[tg][r] = acc_row[r];
				}
			}
			for (int tg = 0; tg < groups; tg++) {
				const int	t  = tg * 4;
				const int	nr = MIN(4, m - t);
				float32x4_t acc_row[8];
				for (int r = 0; r < 8; r++)
					acc_row[r] = acc_ws[tg][r];
				store_acc_row_mr_nr(acc_row, y + (size_t)t * y_stride + i, y_stride, 0, 0, nr,
									false);
			}
		}
	}
	xfree(acc_ws);
}
static void matmul_q6_k_repacked_q8_prepacked(const void *w, const q8_x4_input *input,
											  float *restrict y, int y_stride, int n, int k, int m,
											  int col_begin) {
	const int	 bpr									 = k / 256;
	const size_t row_stride								 = (size_t)bpr * sizeof(q6_k_block);
	static _Thread_local int8_t (*unpack_cache)[MR][256] = NULL;
	static _Thread_local int8_t (*sc_cache)[MR][16]		 = NULL;
	static _Thread_local float (*d_w_cache)[MR]			 = NULL;
	static _Thread_local int cache_cap					 = 0;
	const q4_k_x4_panel		*panels =
		(const q4_k_x4_panel *)input->panels + (size_t)(col_begin / 4) * bpr;
	const uint8_t *Wb = w;
	size_t		   l1 = L1D_SIZE_BYTES ? L1D_SIZE_BYTES : 32768;
	int chunk		  = (int)((l1 * 3 / 4) / ((size_t)MR * (256 + 16 + 4) + sizeof(q4_k_x4_panel)));
	if (chunk < 1)
		chunk = 1;
	if (chunk > bpr)
		chunk = bpr;
	const int groups		 = (m + 3) / 4;
	float32x4_t(*acc_ws)[MR] = xmalloc((size_t)groups * sizeof(*acc_ws));
	int i					 = 0;
	if (a64_cache_reserve(&cache_cap, chunk,
						  A64_CACHE_SLOTS({(void **)&unpack_cache, sizeof(*unpack_cache)},
										  {(void **)&sc_cache, sizeof(*sc_cache)},
										  {(void **)&d_w_cache, sizeof(*d_w_cache)}))) {
		for (; i + 8 <= n; i += 8) {
			const uint8_t *group = Wb + (size_t)i * row_stride;
			for (int b0 = 0; b0 < bpr; b0 += chunk) {
				const int nb = MIN(chunk, bpr - b0);
				for (int bi = 0; bi < nb; bi++) {
					const uint8_t *restrict dblk =
						group + (size_t)(b0 + bi) * Q6_K_REPACKED_GROUP_BYTES;
					const uint16_t *restrict ds = (const uint16_t *)(dblk + Q6_K_REPACKED_OFF_D);
					if (b0 + bi + 1 < bpr)
						prefetch_range((const char *)(dblk + Q6_K_REPACKED_GROUP_BYTES),
									   Q6_K_REPACKED_GROUP_BYTES, 3, 64);
					for (int r = 0; r < MR; r++) {
						d_w_cache[bi][r]  = f16_to_f32_fast(ds[r]);
						const uint8_t *ql = dblk + Q6_K_REPACKED_OFF_QL + (size_t)r * 128;
						const uint8_t *qh = dblk + Q6_K_REPACKED_OFF_QH + (size_t)r * 64;
						q6_k_unpack_2blk(ql, qh, unpack_cache[bi][r]);
						vst1q_s8(sc_cache[bi][r],
								 vld1q_s8((const int8_t *)(dblk + Q6_K_REPACKED_OFF_SCALES +
														   (size_t)r * 16)));
					}
				}
				for (int tg = 0; tg < groups; tg++) {
					const int	t  = tg * 4;
					const int	nr = MIN(4, m - t);
					float32x4_t acc_row[8];
					if (b0 == 0) {
						for (int r = 0; r < 8; r++)
							acc_row[r] = vdupq_n_f32(0.0f);
					} else {
						for (int r = 0; r < 8; r++)
							acc_row[r] = acc_ws[tg][r];
					}
					for (int bi = 0; bi < nb; bi++) {
						if (b0 + bi + 1 < bpr)
							prefetch_range((const char *)&panels[(size_t)tg * bpr + b0 + bi + 1],
										   sizeof(q4_k_x4_panel), 3, 64);
						const q4_k_x4_panel *panel	= &panels[(size_t)tg * bpr + b0 + bi];
						const float32x4_t	 xd_vec = vld1q_f32(panel->scales);
						const int8x16_t		*xvals	= (const int8x16_t *)panel->values;
						for (int r0 = 0; r0 < 8; r0 += 4) {
							int32x4_t total4[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
												   vdupq_n_s32(0)};
							const int8_t *scp[4];
							const int8_t *ap[4];
							for (int rr = 0; rr < 4; rr++) {
								const int r = r0 + rr;
								scp[rr]		= sc_cache[bi][r];
								ap[rr]		= unpack_cache[bi][r];
							}
							for (int j = 0; j < 16; j++) {
								const int		 g	  = j / 4;
								const int		 sub  = j & 3;
								const int		 base = (g * 2 + (sub & 1)) * 8 + (sub >> 1) * 4;
								const int8x16_t *xp	  = xvals + base;
								for (int rr = 0; rr < 4; rr++) {
									const int8x16_t wv = vld1q_s8(ap[rr] + 16 * j);
									const int32x4_t d  = q4_k_dot4_lane(vdupq_n_s32(0), xp, wv);
									total4[rr] = vmlaq_n_s32(total4[rr], d, (int32_t)scp[rr][j]);
								}
							}
							for (int rr = 0; rr < 4; rr++) {
								const int r = r0 + rr;
								acc_row[r] =
									vfmaq_f32(acc_row[r], vmulq_n_f32(xd_vec, d_w_cache[bi][r]),
											  vcvtq_f32_s32(total4[rr]));
							}
						}
					}
					for (int r = 0; r < 8; r++)
						acc_ws[tg][r] = acc_row[r];
				}
			}
			for (int tg = 0; tg < groups; tg++) {
				const int	t  = tg * 4;
				const int	nr = MIN(4, m - t);
				float32x4_t acc_row[8];
				for (int r = 0; r < 8; r++)
					acc_row[r] = acc_ws[tg][r];
				store_acc_row_mr_nr(acc_row, y + (size_t)t * y_stride + i, y_stride, 0, 0, nr,
									false);
			}
		}
	}
	xfree(acc_ws);
}
static void matmul_q3_k_repacked_q8_prepacked(const void *w, const q8_x4_input *input,
											  float *restrict y, int y_stride, int n, int k, int m,
											  int col_begin);

typedef struct {
	q8_x4_panel		 *panels;
	const q8_0_block *xq;
	size_t			  stride;
	int				  blocks;
	int				  rows;
} q8_pack_x4_job;

static void q8_pack_x4_chunk(int begin, int end, int tid, void *ctx) {
	UNUSED(tid);
	const q8_pack_x4_job *job = ctx;
	for (int grp = begin; grp < end; grp++) {
		const int row = grp * 4;
		for (int bi = 0; bi < job->blocks; bi++) {
			q8_x4_panel *out = &job->panels[(size_t)grp * job->blocks + bi];
			int8x16_t	 lo[4], hi[4], packed[8];
			for (int j = 0; j < 4; j++) {
				if (row + j < job->rows) {
					const q8_0_block *in = &job->xq[(size_t)(row + j) * job->stride + bi];
					out->scales[j]		 = f16_to_f32_fast(in->d);
					lo[j]				 = vld1q_s8(in->qs);
					hi[j]				 = vld1q_s8(in->qs + 16);
				} else {
					out->scales[j] = 0.0f;
					lo[j]		   = vdupq_n_s8(0);
					hi[j]		   = vdupq_n_s8(0);
				}
			}
			q8_transpose_x4(lo, packed);
			q8_transpose_x4(hi, packed + 4);
			for (int j = 0; j < 8; j++)
				vst1q_s8(out->values + 16 * j, packed[j]);
		}
	}
}

static void q8_pack_x4_rows(q8_x4_panel *panels, const q8_0_block *xq, size_t stride, int blocks,
							int rows, tpool *pool) {
	q8_pack_x4_job job	  = {panels, xq, stride, blocks, rows};
	int			   groups = (rows + 3) / 4;
	if (pool && groups > 1)
		tpool_parallel_for(pool, groups, 1, q8_pack_x4_chunk, &job);
	else
		q8_pack_x4_chunk(0, groups, 0, &job);
}

static const q8_x4_panel *q8_pack_x4(const q8_0_block *xq, size_t stride, int blocks, int rows) {
	static _Thread_local q8_x4_panel *panels;
	static _Thread_local size_t		  capacity;
	size_t							  need = (size_t)((rows + 3) / 4) * blocks;
	if (!panels || capacity < need) {
		int first = panels == NULL;
		panels	  = xrealloc(panels, need * sizeof(*panels));
		capacity  = need;
		if (first)
			tlocal_register((void **)&panels);
	}
	q8_pack_x4_rows(panels, xq, stride, blocks, rows, NULL);
	return panels;
}
#endif

static inline void q8_dot_x4_rows(const int8_t *weights, const int8x16_t x[8], int32x4_t sums[4]) {
	q4_rows_dot_x8_lane(weights, x, sums);
}
#endif

static void matmul_q8_0_repacked_batch(const void *w, const q8_0_block *restrict xq,
									   size_t	   xq_row_stride_blocks, float *restrict y,
									   int y_row_stride, int n, int k, int m,
									   const q8_x4_panel *panels) {
#if !defined(__ARM_FEATURE_DOTPROD)
	UNUSED(panels);
#endif
	{
		int n_full = n - (n % Q8_0_REPACKED_ROWS);
		if (n_full < n) {
			for (int t = 0; t < m; t++)
				matmul_q8_0_repacked_q8_qonly_f32_rows_range(
					w, xq + ((size_t)t * xq_row_stride_blocks), y + ((size_t)t * y_row_stride),
					n_full, n, k);
		}
		n = n_full;
	}
#if defined(__ARM_FEATURE_MATMUL_INT8)
	matmul_q8_0_repacked_q8_qonly_f32_i8mm(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m);
	return;
#endif
	const int	   blocks_per_row = k / 32;
	const size_t   row_stride	  = (size_t)blocks_per_row * sizeof(q8_0_block);
	const uint8_t *Wb			  = w;
	int			   i			  = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *group = Wb + ((size_t)i * row_stride);

		for (int t = 0; t < m; t += NR) {
			const int	nr = MIN(NR, m - t);
			float32x4_t acc_row[MR];
			for (int r = 0; r < MR; r++)
				acc_row[r] = vdupq_n_f32(0.0f);

#if !defined(__ARM_FEATURE_DOTPROD)
			const q8_0_block *xrow[NR];
			for (int c = 0; c < NR; c++)
				xrow[c] = xq + ((size_t)MIN(t + c, m - 1) * xq_row_stride_blocks);
#endif

			for (int bi = 0; bi < blocks_per_row; bi++) {
				const uint8_t *blk = group + (size_t)bi * Q8_0_REPACKED_GROUP_BYTES;

				prefetch_ahead(blk, Q8_0_REPACKED_GROUP_BYTES);

#if defined(__ARM_FEATURE_DOTPROD)
				const q8_x4_panel *panel  = &panels[(size_t)(t / 4) * blocks_per_row + bi];
				const float32x4_t  xd_vec = vld1q_f32(panel->scales);
				int8x16_t		   packed[8];
				for (int j = 0; j < 8; j++)
					packed[j] = vld1q_s8(panel->values + 16 * j);
#else
				float	  xd[NR];
				int8x16_t xq_lo[NR], xq_hi[NR];
				for (int c = 0; c < NR; c++) {
					xd[c]	 = f16_to_f32_fast(xrow[c][bi].d);
					xq_lo[c] = vld1q_s8(xrow[c][bi].qs);
					xq_hi[c] = vld1q_s8(xrow[c][bi].qs + 16);
				}
				const float32x4_t xd_vec = vld1q_f32(xd);
#endif

				const uint16_t *d_ptr = (const uint16_t *)blk;
				const int8_t   *qs_ptr =
					(const int8_t *)(blk + Q8_0_REPACKED_ROWS * sizeof(uint16_t));

#if defined(__ARM_FEATURE_DOTPROD)
				for (int r = 0; r < MR; r += 4) {
					int32x4_t sums[4];
					q8_dot_x4_rows(qs_ptr + (size_t)r * 32, packed, sums);
					float32x4_t dw = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d_ptr + r)));
					acc_row[r]	   = vfmaq_f32(acc_row[r], vmulq_laneq_f32(xd_vec, dw, 0),
											   vcvtq_f32_s32(sums[0]));
					acc_row[r + 1] = vfmaq_f32(acc_row[r + 1], vmulq_laneq_f32(xd_vec, dw, 1),
											   vcvtq_f32_s32(sums[1]));
					acc_row[r + 2] = vfmaq_f32(acc_row[r + 2], vmulq_laneq_f32(xd_vec, dw, 2),
											   vcvtq_f32_s32(sums[2]));
					acc_row[r + 3] = vfmaq_f32(acc_row[r + 3], vmulq_laneq_f32(xd_vec, dw, 3),
											   vcvtq_f32_s32(sums[3]));
				}
#else
				for (int r = 0; r < MR; r++) {
					const float		d_w = f16_to_f32_fast(d_ptr[r]);
					const int8x16_t lo	= vld1q_s8(qs_ptr + (size_t)r * 32);
					const int8x16_t hi	= vld1q_s8(qs_ptr + (size_t)r * 32 + 16);

					const int32x4_t	  sumi4	 = q4_dot_x4_sumi4(lo, hi, xq_lo, xq_hi);
					const float32x4_t sumi_f = vcvtq_f32_s32(sumi4);
					acc_row[r] = vfmaq_f32(acc_row[r], vmulq_n_f32(xd_vec, d_w), sumi_f);
				}
#endif
			}

			store_acc_row_mr_nr(acc_row, y, y_row_stride, i, t, nr, false);
		}
	}
}

void matmul_q8_0_repacked_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
									   size_t	   xq_row_stride_blocks, float *restrict y,
									   int y_row_stride, int n, int k, int m) {
	if (m < NR) {
		const int n_full = n - (n % Q8_0_REPACKED_ROWS);
		for (int t = 0; t < m; t++) {
			if (n_full > 0)
				matmul_q8_0_repacked_q8_qonly_f32_row(w, xq + (size_t)t * xq_row_stride_blocks,
													  y + (size_t)t * y_row_stride, n_full, k);
			if (n_full < n)
				matmul_q8_0_repacked_q8_qonly_f32_rows_range(
					w, xq + (size_t)t * xq_row_stride_blocks, y + (size_t)t * y_row_stride, n_full,
					n, k);
		}
		return;
	}
	const q8_x4_panel *panels = NULL;
#if defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
	if (n >= MR && m >= NR)
		panels = q8_pack_x4(xq, xq_row_stride_blocks, k / 32, m);
#endif
	matmul_q8_0_repacked_batch(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, panels);
}

#if defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
static status_code q8_prepare_x4(tpool *pool, const void *xq, size_t stride, int k, int m,
								 uint32_t w_type, void **out, size_t *capacity) {
	if (cpu_is_qk_repacked(w_type)) {
		if (m < 4 || k < 256 || k % 256)
			return ERR_UNSUPPORTED;
		int	   blocks = k / 256;
		size_t need = sizeof(q8_x4_input) + (size_t)((m + 3) / 4) * blocks * sizeof(q4_k_x4_panel);
		grow_buf g	= {.p = *out, .cap = *capacity};
		*out		= grow_buf_ensure(&g, need, 64);
		*capacity	= g.cap;
		q8_x4_input *input		 = *out;
		input->xq				 = xq;
		input->row_stride_blocks = stride;
		q4_k_pack_x4_rows((q4_k_x4_panel *)input->panels, xq, stride, blocks, m, pool);
		return OK;
	}
	if (m < NR || k < 32 || k % 32)
		return ERR_UNSUPPORTED;
	size_t need =
		sizeof(q8_x4_input) + (size_t)((m + NR - 1) / NR) * (k / 32) * sizeof(q8_x4_panel);
	grow_buf g				 = {.p = *out, .cap = *capacity};
	*out					 = grow_buf_ensure(&g, need, 64);
	*capacity				 = g.cap;
	q8_x4_input *input		 = *out;
	input->xq				 = xq;
	input->row_stride_blocks = stride;
	q8_pack_x4_rows(input->panels, xq, stride, k / 32, m, pool);
	return OK;
}

static status_code q8_prepare_x4_f32(tpool *pool, const float *x, int k, int m, uint32_t w_type,
									 void **out, size_t *capacity) {
	if (!cpu_is_qk_repacked(w_type))
		return ERR_UNSUPPORTED;
	if (m < 4 || k < 256 || k % 256)
		return ERR_UNSUPPORTED;
	int		 blocks = k / 256;
	size_t	 need	= sizeof(q8_x4_input) + (size_t)((m + 3) / 4) * blocks * sizeof(q4_k_x4_panel);
	grow_buf g		= {.p = *out, .cap = *capacity};
	*out			= grow_buf_ensure(&g, need, 64);
	*capacity		= g.cap;
	q8_x4_input *input		 = *out;
	input->xq				 = NULL;
	input->row_stride_blocks = 0;
	q4_k_pack_fused_rows((q4_k_x4_panel *)input->panels, x, k, blocks, m, pool);
	return OK;
}

static void q8_matmul_x4(const void *w, const void *packed, float *y, int y_row_stride, int n,
						 int k, int m, uint32_t w_type, int col_begin) {
	const q8_x4_input *input = packed;
	if (w_type == GGML_TYPE_Q4_0_REPACKED) {
		static const rp_panel_desc q4_0_rp_desc = {
			.group_bytes	= Q4_0_REPACKED_GROUP_BYTES,
			.native_bytes	= sizeof(q4_0_block),
			.xq_block_bytes = sizeof(q8_0_block),
			.xq_qs_off		= offsetof(q8_0_block, qs),
			.decode			= q4_0_rp_decode,
		};
		matmul_plain_repacked_q8_prepacked(&q4_0_rp_desc, w, input, y, y_row_stride, n, k, m,
										   col_begin);
		return;
	}
	if (w_type == GGML_TYPE_Q5_0_REPACKED) {
		matmul_plain_repacked_q8_prepacked(&q5_0_rp_desc, w, input, y, y_row_stride, n, k, m,
										   col_begin);
		return;
	}
	if (w_type == GGML_TYPE_Q4_K_REPACKED) {
		matmul_q4_k_repacked_q8_prepacked(w, input, y, y_row_stride, n, k, m, col_begin);
		return;
	}
	if (w_type == GGML_TYPE_Q5_K_REPACKED) {
		matmul_q5_k_repacked_q8_prepacked(w, input, y, y_row_stride, n, k, m, col_begin);
		return;
	}
	if (w_type == GGML_TYPE_Q6_K_REPACKED) {
		matmul_q6_k_repacked_q8_prepacked(w, input, y, y_row_stride, n, k, m, col_begin);
		return;
	}
	if (w_type == GGML_TYPE_Q3_K_REPACKED) {
		matmul_q3_k_repacked_q8_prepacked(w, input, y, y_row_stride, n, k, m, col_begin);
		return;
	}
	const int bpr = k / 32;
	matmul_q8_0_repacked_batch(
		w, (const q8_0_block *)input->xq + (size_t)col_begin * input->row_stride_blocks,
		input->row_stride_blocks, y, y_row_stride, n, k, m,
		input->panels + (size_t)(col_begin / 4) * bpr);
}

static const uint32_t q8_x4_w_types[] = {
	GGML_TYPE_Q8_0_REPACKED, GGML_TYPE_Q4_0_REPACKED, GGML_TYPE_Q4_K_REPACKED,
	GGML_TYPE_Q5_K_REPACKED, GGML_TYPE_Q6_K_REPACKED, GGML_TYPE_Q3_K_REPACKED,
	GGML_TYPE_Q5_0_REPACKED,
};

const cpu_matmul_packing cpu_q8_x4_packing = {
	.w_types	 = q8_x4_w_types,
	.n_w_types	 = (int)(sizeof(q8_x4_w_types) / sizeof(q8_x4_w_types[0])),
	.prepare	 = q8_prepare_x4,
	.prepare_f32 = q8_prepare_x4_f32,
	.matmul		 = q8_matmul_x4,
};
#endif

#undef NR

static __attribute__((noinline, aligned(64))) void
matmul_iq4_nl_repacked_q8_qonly_f32_row(const void *w, const q8_0_block *restrict xq,
										float *restrict y, int n, int k) {
	const int		 blocks_per_row = k / 32;
	const size_t	 row_stride		= (size_t)blocks_per_row * sizeof(iq4_nl_block);
	const uint8_t	*Wb				= w;
	const uint8x16_t kvalues_u		= vreinterpretq_u8_s8(vld1q_s8(kvalues_iq4nl));
	const uint8x16_t lo_mask		= vdupq_n_u8(0x0F);
	int				 i				= 0;

	for (; i + MR <= n; i += MR) {
		float32x4_t acc_lo = vdupq_n_f32(0.0f);
		float32x4_t acc_hi = vdupq_n_f32(0.0f);

		const uint8_t *group = Wb + ((size_t)i * row_stride);

		int bi = 0;
		for (; bi + 1 < blocks_per_row; bi += 2) {
			const uint8_t *blk0 = group + (size_t)bi * IQ4_NL_REPACKED_GROUP_BYTES;
			const uint8_t *blk1 = blk0 + IQ4_NL_REPACKED_GROUP_BYTES;

			prefetch_ahead(blk0, 2 * IQ4_NL_REPACKED_GROUP_BYTES);

			iq4_nl_repacked_block_accum(blk0, kvalues_u, lo_mask, f16_to_f32_fast(xq[bi].d),
										xq[bi].qs, &acc_lo, &acc_hi);
			iq4_nl_repacked_block_accum(blk1, kvalues_u, lo_mask, f16_to_f32_fast(xq[bi + 1].d),
										xq[bi + 1].qs, &acc_lo, &acc_hi);
		}
		for (; bi < blocks_per_row; bi++) {
			const uint8_t *blk = group + (size_t)bi * IQ4_NL_REPACKED_GROUP_BYTES;

			iq4_nl_repacked_block_accum(blk, kvalues_u, lo_mask, f16_to_f32_fast(xq[bi].d),
										xq[bi].qs, &acc_lo, &acc_hi);
		}
		vst1q_f32(y + i, acc_lo);
		vst1q_f32(y + i + 4, acc_hi);
	}
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
MK_A64_REPACKED_I8MM(matmul_iq4_nl_repacked_q8_qonly_f32_i8mm,
					 matmul_iq4_nl_repacked_q8_qonly_f32_row, IQ4_NL_REPACKED_GROUP_BYTES,
					 mk_a64_iq4_nl_rp_decode, true)
#endif

#define IQ4_XS_RP_VEC_PER_BLOCK (IQ4_XS_REPACKED_ROWS * 8 * 2)
#define IQ4_XS_RP_SC_PER_BLOCK (IQ4_XS_REPACKED_ROWS * 16)

typedef struct {
	int8x16_t *vals;
	int8_t	  *scales;
	float	  *d_w;
	int		   cap;
} iq4_xs_rp_cache;

static int iq4_xs_rp_cache_reserve(iq4_xs_rp_cache *c, int bpr) {
	if (c->cap >= bpr && c->vals && c->scales && c->d_w)
		return 1;
	if (!c->vals || !c->scales || !c->d_w)
		c->cap = 0;
	if (!tls_realloc((void **)&c->vals, sizeof(int8x16_t) * IQ4_XS_RP_VEC_PER_BLOCK, bpr) ||
		!tls_realloc((void **)&c->scales, sizeof(int8_t) * IQ4_XS_RP_SC_PER_BLOCK, bpr) ||
		!tls_realloc((void **)&c->d_w, sizeof(float) * IQ4_XS_REPACKED_ROWS, bpr))
		return 0;
	c->cap = bpr;
	tlocal_register((void **)&c->vals);
	tlocal_register((void **)&c->scales);
	tlocal_register((void **)&c->d_w);
	return 1;
}

static void iq4b_rp_cache_fill(const uint8_t *group, int block_begin, int block_count,
							   iq4_xs_rp_cache *c, const int8_t *cb, size_t row_bytes,
							   size_t off_scales, size_t off_qs, int nscales) {
	const size_t	 group_bytes = row_bytes * IQ4_XS_REPACKED_ROWS;
	const uint8x16_t kv			 = vreinterpretq_u8_s8(vld1q_s8(cb));
	const uint8x16_t mask		 = vdupq_n_u8(0x0F);
	for (int bi = 0; bi < block_count; bi++) {
		const uint8_t  *blk	   = group + (size_t)(block_begin + bi) * group_bytes;
		const uint16_t *dp	   = (const uint16_t *)(blk + IQ4_XS_REPACKED_OFF_D);
		const int8_t   *scp	   = (const int8_t *)(blk + off_scales);
		const uint8_t  *qs_all = blk + off_qs;
		for (int r = 0; r < IQ4_XS_REPACKED_ROWS; r++) {
			c->d_w[(size_t)bi * 8 + r] = f16_to_f32_fast(dp[r]);
			const uint8_t *qrow		   = qs_all + (size_t)r * 128;
			for (int g = 0; g < 8; g++) {
				const uint8x16_t q	 = vld1q_u8(qrow + g * 16);
				size_t			 idx = (((size_t)bi * 8 + r) * 8 + g) * 2;
				c->vals[idx]		 = vreinterpretq_s8_u8(vqtbl1q_u8(kv, vandq_u8(q, mask)));
				c->vals[idx + 1]	 = vreinterpretq_s8_u8(vqtbl1q_u8(kv, vshrq_n_u8(q, 4)));
			}
			for (int i = 0; i < nscales; i++)
				c->scales[((size_t)bi * 8 + r) * 16 + i] = scp[r * nscales + i];
		}
	}
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
static inline __attribute__((always_inline)) void
iq4b_rp_group4_i8mm_impl(const iq4_xs_rp_cache *c, const q8_k_block *xq, size_t xq_stride_blocks,
						 float *restrict y, int y_stride, int bpr, float factor, bool sixteen,
						 bool add, bool fused) {
	float32x4_t facc[4][2];
	for (int p = 0; p < 4; p++)
		for (int cp = 0; cp < 2; cp++)
			facc[p][cp] = vdupq_n_f32(0.0f);

	for (int bi = 0; bi < bpr; bi++) {
		const int8_t *q8p[4];
		float		  xd[4];
		for (int cc = 0; cc < 4; cc++) {
			const q8_k_block *xb = xq + (size_t)cc * xq_stride_blocks + bi;
			q8p[cc]				 = xb->qs;
			xd[cc]				 = xb->d;
		}

		int32x4_t iacc[4][2];
		for (int p = 0; p < 4; p++)
			for (int cp = 0; cp < 2; cp++)
				iacc[p][cp] = vdupq_n_s32(0);

		for (int j = 0; j < 16; j++) {
			int8x16_t bvec[2][2];
			for (int cp = 0; cp < 2; cp++) {
				const int8x16_t xl = vld1q_s8(q8p[2 * cp] + 16 * j);
				const int8x16_t xh = vld1q_s8(q8p[2 * cp + 1] + 16 * j);
				bvec[cp][0]		   = vcombine_s8(vget_low_s8(xl), vget_low_s8(xh));
				bvec[cp][1]		   = vcombine_s8(vget_high_s8(xl), vget_high_s8(xh));
			}

			for (int p = 0; p < 4; p++) {
				const int	  r0 = 2 * p;
				const int	  r1 = r0 + 1;
				const int	  g	 = j / 2;
				const int	  h	 = j % 2;
				const int8_t *wa =
					(const int8_t *)&c->vals[(((size_t)(bi * 8 + r0) * 8 + g) * 2) + h];
				const int8_t *wb =
					(const int8_t *)&c->vals[(((size_t)(bi * 8 + r1) * 8 + g) * 2) + h];
				const int8x16_t wl = vld1q_s8(wa);
				const int8x16_t wh = vld1q_s8(wb);
				const int8x16_t a0 = vcombine_s8(vget_low_s8(wl), vget_low_s8(wh));
				const int8x16_t a1 = vcombine_s8(vget_high_s8(wl), vget_high_s8(wh));

				const int		sc_idx = sixteen ? j : j / 2;
				const int		sc0	   = c->scales[((size_t)(bi * 8 + r0) * 16) + sc_idx];
				const int		sc1	   = c->scales[((size_t)(bi * 8 + r1) * 16) + sc_idx];
				const int32x4_t sv	   = vcombine_s32(vdup_n_s32(sc0), vdup_n_s32(sc1));

				for (int cp = 0; cp < 2; cp++) {
					int32x4_t tt = vmmlaq_s32(vdupq_n_s32(0), a0, bvec[cp][0]);
					tt			 = vmmlaq_s32(tt, a1, bvec[cp][1]);
					iacc[p][cp]	 = vmlaq_s32(iacc[p][cp], tt, sv);
				}
			}
		}

		for (int p = 0; p < 4; p++) {
			const float32x4_t srow =
				vcombine_f32(vdup_n_f32(c->d_w[(size_t)bi * 8 + 2 * p] * factor),
							 vdup_n_f32(c->d_w[(size_t)bi * 8 + 2 * p + 1] * factor));
			for (int cp = 0; cp < 2; cp++) {
				const float32x4_t dcol =
					vzip1q_f32(vdupq_n_f32(xd[2 * cp]), vdupq_n_f32(xd[2 * cp + 1]));
				if (fused) {
					facc[p][cp] =
						vfmaq_f32(facc[p][cp], vcvtq_f32_s32(iacc[p][cp]), vmulq_f32(srow, dcol));
				} else {
					float32x4_t prod = vmulq_f32(vmulq_f32(srow, dcol), vcvtq_f32_s32(iacc[p][cp]));
					__asm__ volatile("" : "+w"(prod));
					facc[p][cp] = vaddq_f32(facc[p][cp], prod);
				}
			}
		}
	}

	for (int p = 0; p < 4; p++) {
		for (int cp = 0; cp < 2; cp++) {
			float tmp[4];
			vst1q_f32(tmp, facc[p][cp]);
			float *d0 = y + ((size_t)(2 * cp + 0) * y_stride) + (2 * p + 0);
			float *d1 = y + ((size_t)(2 * cp + 1) * y_stride) + (2 * p + 0);
			float *d2 = y + ((size_t)(2 * cp + 0) * y_stride) + (2 * p + 1);
			float *d3 = y + ((size_t)(2 * cp + 1) * y_stride) + (2 * p + 1);
			if (add) {
				*d0 += tmp[0];
				*d1 += tmp[1];
				*d2 += tmp[2];
				*d3 += tmp[3];
			} else {
				*d0 = tmp[0];
				*d1 = tmp[1];
				*d2 = tmp[2];
				*d3 = tmp[3];
			}
		}
	}
}
#endif

static inline __attribute__((always_inline)) void
iq4b_rp_group4_impl(const iq4_xs_rp_cache *c, const q8_k_block *xq, size_t xq_stride_blocks,
					float *restrict y, int y_stride, int bpr, float factor, bool sixteen,
					bool add) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
	iq4b_rp_group4_i8mm_impl(c, xq, xq_stride_blocks, y, y_stride, bpr, factor, sixteen, add, true);
	return;
#endif
	float32x4_t acc_row[8];
	for (int r = 0; r < 8; r++)
		acc_row[r] = vdupq_n_f32(0.0f);

	for (int bi = 0; bi < bpr; bi++) {
		if (bi + 1 < bpr) {
			prefetch_range((const char *)&c->vals[(size_t)(bi + 1) * IQ4_XS_RP_VEC_PER_BLOCK],
						   (size_t)IQ4_XS_RP_VEC_PER_BLOCK * sizeof(int8x16_t), 3, 64);
			prefetch_range((const char *)&c->scales[(size_t)(bi + 1) * IQ4_XS_RP_SC_PER_BLOCK],
						   IQ4_XS_RP_SC_PER_BLOCK, 3, 64);
			prefetch_range((const char *)&c->d_w[(size_t)(bi + 1) * 8],
						   IQ4_XS_REPACKED_ROWS * sizeof(float), 3, 64);
			for (int cc = 0; cc < 4; cc++)
				prefetch_range((const char *)(xq + (size_t)cc * xq_stride_blocks + bi + 1),
							   sizeof(q8_k_block), 3, 64);
		}
		const q8_k_block *xb[4];
		float			  xd[4];
		for (int cc = 0; cc < 4; cc++) {
			xb[cc] = xq + (size_t)cc * xq_stride_blocks + bi;
			xd[cc] = xb[cc]->d;
		}
		int32x4_t iacc[8];
		for (int r = 0; r < 8; r++)
			iacc[r] = vdupq_n_s32(0);
		for (int g = 0; g < 8; g++) {
			int8x16_t xql[4], xqh[4];
			for (int cc = 0; cc < 4; cc++) {
				const int8_t *q8 = xb[cc]->qs + g * 32;
				xql[cc]			 = vld1q_s8(q8);
				xqh[cc]			 = vld1q_s8(q8 + 16);
			}
#if defined(__ARM_FEATURE_DOTPROD)
			int8x16_t lanes[8];
			q8_transpose_x4(xql, lanes);
			q8_transpose_x4(xqh, lanes + 4);
#endif
			for (int r = 0; r < 8; r++) {
				size_t		  vidx = (((size_t)bi * 8 + r) * 8 + g) * 2;
				int8x16_t	  lo   = c->vals[vidx];
				int8x16_t	  hi   = c->vals[vidx + 1];
				const int8_t *sc   = &c->scales[((size_t)bi * 8 + r) * 16];
				if (sixteen) {
#if defined(__ARM_FEATURE_DOTPROD)
					const int32x4_t dlo = q4_k_dot4_lane(vdupq_n_s32(0), lanes, lo);
					const int32x4_t dhi = q4_k_dot4_lane(vdupq_n_s32(0), lanes + 4, hi);
#else
					const int32x4_t dlo = dot16_x4_quads(lo, xql);
					const int32x4_t dhi = dot16_x4_quads(hi, xqh);
#endif
					iacc[r] = vmlaq_n_s32(iacc[r], dlo, (int32_t)sc[2 * g + 0]);
					iacc[r] = vmlaq_n_s32(iacc[r], dhi, (int32_t)sc[2 * g + 1]);
				} else {
#if defined(__ARM_FEATURE_DOTPROD)
					const int32x4_t dot4 =
						q4_k_dot4_lane(q4_k_dot4_lane(vdupq_n_s32(0), lanes, lo), lanes + 4, hi);
#else
					const int32x4_t dot4 = q4_dot_x4_sumi4(lo, hi, xql, xqh);
#endif
					iacc[r] = vmlaq_n_s32(iacc[r], dot4, (int32_t)sc[g]);
				}
			}
		}
		const float32x4_t xd_vec = vld1q_f32(xd);
		for (int r = 0; r < 8; r++) {
			float		fd = factor * c->d_w[(size_t)bi * 8 + r];
			float32x4_t dx = vmulq_n_f32(xd_vec, fd);
			acc_row[r]	   = vfmaq_f32(acc_row[r], dx, vcvtq_f32_s32(iacc[r]));
		}
	}
	store_acc_row_mr_nr(acc_row, y, y_stride, 0, 0, 4, add);
}

static void iq4b_rp_group4_8(const iq4_xs_rp_cache *c, const q8_k_block *xq,
							 size_t xq_stride_blocks, float *restrict y, int y_stride, int bpr,
							 float factor, bool add) {
	iq4b_rp_group4_impl(c, xq, xq_stride_blocks, y, y_stride, bpr, factor, false, add);
}

static void iq4b_rp_group4_16(const iq4_xs_rp_cache *c, const q8_k_block *xq,
							  size_t xq_stride_blocks, float *restrict y, int y_stride, int bpr,
							  float factor, bool add) {
	iq4b_rp_group4_impl(c, xq, xq_stride_blocks, y, y_stride, bpr, factor, true, add);
}

typedef void (*iq4b_group4_fn)(const iq4_xs_rp_cache *, const q8_k_block *, size_t, float *, int,
							   int, float, bool);

static inline int32x4_t dot_s8x16(int8x16_t a, int8x16_t b) {
#if defined(__ARM_FEATURE_DOTPROD)
	return vdotq_s32(vdupq_n_s32(0), a, b);
#else
	return vpadalq_s16(vpaddlq_s16(vmull_s8(vget_low_s8(a), vget_low_s8(b))),
					   vmull_s8(vget_high_s8(a), vget_high_s8(b)));
#endif
}

static inline int32x4_t dot_s8x16_acc(int32x4_t acc, int8x16_t a, int8x16_t b) {
#if defined(__ARM_FEATURE_DOTPROD)
	return vdotq_s32(acc, a, b);
#else
	return vaddq_s32(acc, dot_s8x16(a, b));
#endif
}

static inline __attribute__((always_inline)) void
iq4b_rp_rows_range_impl(const void *w, const q8_k_block *restrict xq, float *restrict y,
						int row_begin, int row_end, int k, const int8_t *cb, float factor,
						size_t row_bytes, size_t off_scales, size_t off_qs, int nscales,
						bool sixteen) {
	const int		 bpr   = k / 256;
	const size_t	 group = row_bytes * IQ4_XS_REPACKED_ROWS;
	const uint8_t	*wb	   = w;
	const uint8x16_t kv	   = vreinterpretq_u8_s8(vld1q_s8(cb));
	const uint8x16_t mask  = vdupq_n_u8(0x0F);
	for (int g = row_begin - (row_begin % IQ4_XS_REPACKED_ROWS); g < row_end;
		 g += IQ4_XS_REPACKED_ROWS) {
		const uint8_t *dgroup = wb + (size_t)(g / IQ4_XS_REPACKED_ROWS) * bpr * group;
		float		   acc[IQ4_XS_REPACKED_ROWS] = {0};
		for (int bi = 0; bi < bpr; bi++) {
			const uint8_t	 *blk	 = dgroup + (size_t)bi * group;
			const uint16_t	 *dp	 = (const uint16_t *)(blk + IQ4_XS_REPACKED_OFF_D);
			const int8_t	 *scales = (const int8_t *)(blk + off_scales);
			const uint8_t	 *qs_all = blk + off_qs;
			const q8_k_block *xb	 = &xq[bi];
			const float		  dx	 = xb->d;
			int8x16_t		  xv[16];
			for (int i = 0; i < 16; i++)
				xv[i] = vld1q_s8(xb->qs + (i * 16));
			for (int r = 0; r < IQ4_XS_REPACKED_ROWS; r++) {
				const uint8_t *qrow	 = qs_all + (size_t)r * 128;
				const int8_t  *sc	 = scales + r * nscales;
				int32x4_t	   tot_v = vdupq_n_s32(0);
				for (int ib = 0; ib < 8; ib++) {
					const uint8x16_t q	= vld1q_u8(qrow + ib * 16);
					const int8x16_t	 lo = vreinterpretq_s8_u8(vqtbl1q_u8(kv, vandq_u8(q, mask)));
					const int8x16_t	 hi = vreinterpretq_s8_u8(vqtbl1q_u8(kv, vshrq_n_u8(q, 4)));
					if (sixteen) {
						tot_v = vmlaq_n_s32(tot_v, dot_s8x16(lo, xv[2 * ib]), sc[2 * ib + 0]);
						tot_v = vmlaq_n_s32(tot_v, dot_s8x16(hi, xv[2 * ib + 1]), sc[2 * ib + 1]);
					} else {
						tot_v = vmlaq_n_s32(tot_v, dotprod2_s8(lo, xv[2 * ib], hi, xv[2 * ib + 1]),
											sc[ib]);
					}
				}
				float d = f16_to_f32(dp[r]);
				acc[r]	= fmaf((factor * d) * dx, (float)vaddvq_s32(tot_v), acc[r]);
			}
		}
		for (int r = 0; r < IQ4_XS_REPACKED_ROWS; r++) {
			int row = g + r;
			if (row >= row_begin && row < row_end)
				y[row] = acc[r];
		}
	}
}

static void iq4b_rp_rows_range_8(const void *w, const q8_k_block *restrict xq, float *restrict y,
								 int row_begin, int row_end, int k, const int8_t *cb, float factor,
								 size_t row_bytes, size_t off_scales, size_t off_qs) {
	iq4b_rp_rows_range_impl(w, xq, y, row_begin, row_end, k, cb, factor, row_bytes, off_scales,
							off_qs, 8, false);
}

static void iq4b_rp_rows_range_16(const void *w, const q8_k_block *restrict xq, float *restrict y,
								  int row_begin, int row_end, int k, const int8_t *cb, float factor,
								  size_t row_bytes, size_t off_scales, size_t off_qs) {
	iq4b_rp_rows_range_impl(w, xq, y, row_begin, row_end, k, cb, factor, row_bytes, off_scales,
							off_qs, 16, true);
}

typedef void (*iq4b_rows_fn)(const void *, const q8_k_block *, float *, int, int, int,
							 const int8_t *, float, size_t, size_t, size_t);

static void iq4b_rp_matmul(const void *w, const q8_k_block *restrict xq,
						   size_t xq_row_stride_blocks, float *restrict y, int y_row_stride, int n,
						   int k, int m, const int8_t *cb, float factor, size_t row_bytes,
						   size_t off_scales, size_t off_qs, int nscales) {
	const bool	   sixteen = nscales == 16;
	iq4b_group4_fn group4  = sixteen ? iq4b_rp_group4_16 : iq4b_rp_group4_8;
	iq4b_rows_fn   rows	   = sixteen ? iq4b_rp_rows_range_16 : iq4b_rp_rows_range_8;

	if (m < 4) {
		for (int t = 0; t < m; t++)
			rows(w, xq + (size_t)t * xq_row_stride_blocks, y + (size_t)t * y_row_stride, 0, n, k,
				 cb, factor, row_bytes, off_scales, off_qs);
		return;
	}

	const int							 bpr   = k / 256;
	static _Thread_local iq4_xs_rp_cache cache = {0};
	const size_t bpb   = (size_t)IQ4_XS_RP_VEC_PER_BLOCK * sizeof(int8x16_t) +
						 IQ4_XS_RP_SC_PER_BLOCK + IQ4_XS_REPACKED_ROWS * sizeof(float);
	int			 chunk = bpr;
	if ((size_t)bpr * bpb > (size_t)L1D_SIZE_BYTES * 3 / 4) {
		chunk = (int)(((size_t)L1D_SIZE_BYTES / 2) / bpb);
		if (chunk < 2)
			chunk = MIN(2, bpr);
	}
	if (!iq4_xs_rp_cache_reserve(&cache, chunk)) {
		for (int t = 0; t < m; t++)
			rows(w, xq + (size_t)t * xq_row_stride_blocks, y + (size_t)t * y_row_stride, 0, n, k,
				 cb, factor, row_bytes, off_scales, off_qs);
		return;
	}

	const size_t   row_stride = (size_t)bpr * row_bytes;
	const uint8_t *Wb		  = w;
	const int	   n_full	  = n - (n % IQ4_XS_REPACKED_ROWS);
	for (int i = 0; i < n_full; i += IQ4_XS_REPACKED_ROWS) {
		const uint8_t *group = Wb + (size_t)i * row_stride;
		for (int b0 = 0, first = 1; b0 < bpr; b0 += chunk, first = 0) {
			int nb = MIN(chunk, bpr - b0);
			iq4b_rp_cache_fill(group, b0, nb, &cache, cb, row_bytes, off_scales, off_qs, nscales);
			int t = 0;
			for (; t + 4 <= m; t += 4)
				group4(&cache, xq + (size_t)t * xq_row_stride_blocks + (size_t)b0,
					   xq_row_stride_blocks, y + (size_t)t * y_row_stride + i, y_row_stride, nb,
					   factor, !first);
		}
		for (int t = m & ~3; t < m; t++)
			rows(w, xq + (size_t)t * xq_row_stride_blocks, y + (size_t)t * y_row_stride, i,
				 i + IQ4_XS_REPACKED_ROWS, k, cb, factor, row_bytes, off_scales, off_qs);
	}
	if (n_full < n)
		for (int t = 0; t < m; t++)
			rows(w, xq + (size_t)t * xq_row_stride_blocks, y + (size_t)t * y_row_stride, n_full, n,
				 k, cb, factor, row_bytes, off_scales, off_qs);
}

void matmul_iq2_xxs_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
											size_t		xq_row_stride_blocks, float *restrict y,
											int y_row_stride, int n, int k, int m) {
	iq4b_rp_matmul(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, iq2_repacked_decode,
				   0.125f, IQ2_XXS_REPACKED_ROW_BYTES, IQ2_XXS_REPACKED_OFF_SCALES,
				   IQ2_XXS_REPACKED_OFF_QS, 8);
}

void matmul_iq2_s_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										  size_t	  xq_row_stride_blocks, float *restrict y,
										  int y_row_stride, int n, int k, int m) {
	iq4b_rp_matmul(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, iq2_repacked_decode,
				   0.125f, IQ2_S_REPACKED_ROW_BYTES, IQ2_S_REPACKED_OFF_SCALES,
				   IQ2_S_REPACKED_OFF_QS, 16);
}

void matmul_iq3_xxs_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
											size_t		xq_row_stride_blocks, float *restrict y,
											int y_row_stride, int n, int k, int m) {
	iq4b_rp_matmul(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, iq3_xxs_repacked_decode,
				   0.25f, IQ3_XXS_REPACKED_ROW_BYTES, IQ3_XXS_REPACKED_OFF_SCALES,
				   IQ3_XXS_REPACKED_OFF_QS, 8);
}

void matmul_iq4_xs_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										   size_t	   xq_row_stride_blocks, float *restrict y,
										   int y_row_stride, int n, int k, int m) {
	iq4b_rp_matmul(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, kvalues_iq4nl, 1.0f,
				   IQ4_XS_REPACKED_ROW_BYTES, IQ4_XS_REPACKED_OFF_SCALES, IQ4_XS_REPACKED_OFF_QS,
				   8);
}

static void q3k_rp_cache_fill(const uint8_t *group, int block_count, iq4_xs_rp_cache *c) {
	const uint8x16_t zero  = vdupq_n_u8(0);
	const uint8x16_t mask4 = vdupq_n_u8(4);
	for (int bi = 0; bi < block_count; bi++) {
		const uint8_t  *blk = group + (size_t)bi * Q3_K_REPACKED_GROUP_BYTES;
		const uint16_t *dp	= (const uint16_t *)(blk + Q3_K_REPACKED_OFF_D);
		for (int r = 0; r < Q3_K_REPACKED_ROWS; r++) {
			c->d_w[(size_t)bi * 8 + r] = f16_to_f32_fast(dp[r]);
			q3_k_repacked_unpack_scales(blk + Q3_K_REPACKED_OFF_SCALES + (size_t)r * 12,
										&c->scales[((size_t)bi * 8 + r) * 16]);
			const uint8_t *hm  = blk + Q3_K_REPACKED_OFF_HM + (size_t)r * 32;
			const uint8_t *qs  = blk + Q3_K_REPACKED_OFF_QS + (size_t)r * 64;
			int8x16_t	  *dst = &c->vals[((size_t)bi * 8 + r) * 16];
			for (int half = 0; half < 2; half++) {
				const uint8x16_t q0	 = vld1q_u8(qs + half * 32);
				const uint8x16_t q1	 = vld1q_u8(qs + half * 32 + 16);
				const uint8x16_t hm0 = vld1q_u8(hm);
				const uint8x16_t hm1 = vld1q_u8(hm + 16);
				for (int j = 0; j < 4; j++) {
					const uint8x16_t mb = vdupq_n_u8((uint8_t)(1u << (j + 4 * half)));
					const uint8x16_t v0 = vandq_u8(vshrq_n_u8(q0, 2 * j), vdupq_n_u8(3));
					const uint8x16_t v1 = vandq_u8(vshrq_n_u8(q1, 2 * j), vdupq_n_u8(3));
					const uint8x16_t s0 = vandq_u8(vceqq_u8(vandq_u8(hm0, mb), zero), mask4);
					const uint8x16_t s1 = vandq_u8(vceqq_u8(vandq_u8(hm1, mb), zero), mask4);
					dst[half * 8 + 2 * j] =
						vsubq_s8(vreinterpretq_s8_u8(v0), vreinterpretq_s8_u8(s0));
					dst[half * 8 + 2 * j + 1] =
						vsubq_s8(vreinterpretq_s8_u8(v1), vreinterpretq_s8_u8(s1));
				}
			}
		}
	}
}

#if defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
static void matmul_q3_k_repacked_q8_prepacked(const void *w, const q8_x4_input *input,
											  float *restrict y, int y_stride, int n, int k, int m,
											  int col_begin) {
	const int	 bpr		= k / 256;
	const size_t row_stride = (size_t)bpr * Q3_K_REPACKED_GROUP_BYTES / Q3_K_REPACKED_ROWS;
	static _Thread_local iq4_xs_rp_cache cache = {0};
	const q4_k_x4_panel					*panels =
		(const q4_k_x4_panel *)input->panels + (size_t)(col_begin / 4) * bpr;
	const uint8_t *Wb = w;
	int			   i  = 0;
	if (iq4_xs_rp_cache_reserve(&cache, bpr)) {
		for (; i + 8 <= n; i += 8) {
			const uint8_t *group =
				Wb + ((size_t)(i / Q3_K_REPACKED_ROWS)) * (size_t)bpr * Q3_K_REPACKED_GROUP_BYTES;
			q3k_rp_cache_fill(group, bpr, &cache);
			for (int t = 0; t < m; t += 4) {
				const int	nr = MIN(4, m - t);
				float32x4_t acc_row[8];
				for (int r = 0; r < 8; r++)
					acc_row[r] = vdupq_n_f32(0.0f);
				for (int bi = 0; bi < bpr; bi++) {
					if (bi + 1 < bpr)
						prefetch_range((const char *)&panels[(size_t)(t / 4) * bpr + bi + 1],
									   sizeof(q4_k_x4_panel), 3, 64);
					const q4_k_x4_panel *panel	= &panels[(size_t)(t / 4) * bpr + bi];
					const float32x4_t	 xd_vec = vld1q_f32(panel->scales);
					const int8x16_t		*xvals	= (const int8x16_t *)panel->values;
					for (int r0 = 0; r0 < 8; r0 += 4) {
						int32x4_t total4[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
											   vdupq_n_s32(0)};
						for (int j = 0; j < 16; j++) {
							const int		 g	  = j / 4;
							const int		 sub  = j & 3;
							const int		 base = (g * 2 + (sub & 1)) * 8 + (sub >> 1) * 4;
							const int8x16_t *xp	  = xvals + base;
							for (int rr = 0; rr < 4; rr++) {
								const int		r  = r0 + rr;
								const int8x16_t wv = cache.vals[((size_t)bi * 8 + r) * 16 + j];
								const int		sc = cache.scales[((size_t)bi * 8 + r) * 16 + j];
								const int32x4_t d  = q4_k_dot4_lane(vdupq_n_s32(0), xp, wv);
								total4[rr]		   = vmlaq_n_s32(total4[rr], d, (int32_t)sc);
							}
						}
						for (int rr = 0; rr < 4; rr++) {
							const int	r = r0 + rr;
							float32x4_t prod =
								vmulq_f32(vcvtq_f32_s32(total4[rr]),
										  vmulq_n_f32(xd_vec, cache.d_w[(size_t)bi * 8 + r]));
							__asm__ volatile("" : "+w"(prod));
							acc_row[r] = vaddq_f32(acc_row[r], prod);
						}
					}
				}
				store_acc_row_mr_nr(acc_row, y + (size_t)t * y_stride + i, y_stride, 0, 0, nr,
									false);
			}
		}
	}
}
#endif

#if defined(__ARM_FEATURE_MATMUL_INT8)
static void matmul_q3_k_repacked_i8mm(const void *w, const q8_k_block *restrict xq,
									  size_t	  xq_row_stride_blocks, float *restrict y,
									  int y_row_stride, int n, int k, int m) {
	const int							 blocks_per_row = k / 256;
	const uint8_t						*Wb				= w;
	static _Thread_local iq4_xs_rp_cache cache			= {0};
	if (!iq4_xs_rp_cache_reserve(&cache, blocks_per_row)) {
		for (int t = 0; t < m; t++)
			q3_k_repacked_q8_k_rows_generic(Wb, xq + (size_t)t * xq_row_stride_blocks,
											y + (size_t)t * y_row_stride, 0, n, k);
		return;
	}
	int n_full = n - (n % Q3_K_REPACKED_ROWS);
	for (int i = 0; i < n_full; i += Q3_K_REPACKED_ROWS) {
		const uint8_t *group = Wb + ((size_t)(i / Q3_K_REPACKED_ROWS)) * (size_t)blocks_per_row *
										Q3_K_REPACKED_GROUP_BYTES;
		q3k_rp_cache_fill(group, blocks_per_row, &cache);
		int t = 0;
		for (; t + 4 <= m; t += 4) {
			iq4b_rp_group4_i8mm_impl(&cache, xq + (size_t)t * xq_row_stride_blocks,
									 xq_row_stride_blocks, y + (size_t)t * y_row_stride + i,
									 y_row_stride, blocks_per_row, 1.0f, true, false, false);
		}
		for (; t < m; t++)
			q3_k_repacked_q8_k_rows_generic(Wb, xq + (size_t)t * xq_row_stride_blocks,
											y + (size_t)t * y_row_stride, i, i + Q3_K_REPACKED_ROWS,
											k);
	}
	if (n_full < n)
		for (int t = 0; t < m; t++)
			q3_k_repacked_q8_k_rows_generic(Wb, xq + (size_t)t * xq_row_stride_blocks,
											y + (size_t)t * y_row_stride, n_full, n, k);
}

#endif

static inline int32x4_t q3_k_dot(int8x16_t w, int8x16_t x) {
#if defined(__ARM_FEATURE_DOTPROD)
	return vdotq_s32(vdupq_n_s32(0), w, x);
#else
	const int16x8_t low	 = vmull_s8(vget_low_s8(w), vget_low_s8(x));
	const int16x8_t high = vmull_s8(vget_high_s8(w), vget_high_s8(x));
	return vpaddlq_s16(vpaddq_s16(low, high));
#endif
}

static inline int8x16_t q3_k_weights(uint8x16_t shifted, uint8x16_t inverted_high, uint8x16_t bit) {
	return vreinterpretq_s8_u8(vbslq_u8(vdupq_n_u8(0x03), shifted, vtstq_u8(inverted_high, bit)));
}

static void matmul_q3_k_repacked_neon_stream(const void *w, const q8_k_block *restrict xq,
											 float *restrict y, int n, int k) {
	const int	   blocks_per_row = k / 256;
	const uint8_t *Wb			  = w;
	int			   i			  = 0;
	for (; i + Q3_K_REPACKED_ROWS <= n;) {
		const int	   nrg	 = (i + 2 * Q3_K_REPACKED_ROWS <= n) ? 2 : 1;
		const int	   rmax0 = Q3_K_REPACKED_ROWS;
		const int	   rmax1 = nrg > 1 ? Q3_K_REPACKED_ROWS : 0;
		const uint8_t *groups[2];
		groups[0] = Wb + ((size_t)(i / Q3_K_REPACKED_ROWS)) * (size_t)blocks_per_row *
							 Q3_K_REPACKED_GROUP_BYTES;
		groups[1] =
			nrg > 1 ? groups[0] + (size_t)blocks_per_row * Q3_K_REPACKED_GROUP_BYTES : groups[0];
		float sumf[2][Q3_K_REPACKED_ROWS] = {{0.0f}, {0.0f}};
		for (int bi = 0; bi < blocks_per_row; bi++) {
			const q8_k_block *restrict xb = &xq[bi];
			const float dx				  = xb->d;
			if (bi + 1 < blocks_per_row) {
				prefetch_range((const char *)&xq[bi + 1], sizeof(q8_k_block), 3, 64);
				prefetch_range(
					(const char *)(groups[0] + (size_t)(bi + 1) * Q3_K_REPACKED_GROUP_BYTES),
					Q3_K_REPACKED_GROUP_BYTES, 3, 64);
				if (nrg > 1)
					prefetch_range(
						(const char *)(groups[1] + (size_t)(bi + 1) * Q3_K_REPACKED_GROUP_BYTES),
						Q3_K_REPACKED_GROUP_BYTES, 3, 64);
			}
			int8x16_t xvec[2][4][2];
			for (int half = 0; half < 2; half++)
				for (int j = 0; j < 4; j++) {
					const int8_t *xp = xb->qs + half * 128 + j * 32;
					xvec[half][j][0] = vld1q_s8(xp);
					xvec[half][j][1] = vld1q_s8(xp + 16);
				}
			for (int rg = 0; rg < nrg; rg++) {
				const uint8_t *restrict blk = groups[rg] + (size_t)bi * Q3_K_REPACKED_GROUP_BYTES;
				const int rmax				= rg == 0 ? rmax0 : rmax1;
				for (int r = 0; r < rmax; r++) {
					const uint8_t *restrict hm = blk + Q3_K_REPACKED_OFF_HM + (size_t)r * 32;
					const uint8_t *restrict qb = blk + Q3_K_REPACKED_OFF_QS + (size_t)r * 64;
					const uint8_t *restrict sb = blk + Q3_K_REPACKED_OFF_SCALES + (size_t)r * 12;
					int8_t scales[16];
					q3_k_repacked_unpack_scales(sb, scales);
					const uint8x16_t hm0   = vmvnq_u8(vld1q_u8(hm));
					const uint8x16_t hm1   = vmvnq_u8(vld1q_u8(hm + 16));
					int32x4_t		 tot_v = vdupq_n_s32(0);
					for (int half = 0; half < 2; half++) {
						const uint8x16_t qv0 = vld1q_u8(qb + half * 32);
						const uint8x16_t qv1 = vld1q_u8(qb + half * 32 + 16);
#pragma GCC unroll 4
						for (int j = 0; j < 4; j++) {
							const uint8x16_t bitv = vdupq_n_u8((uint8_t)(1u << (j + 4 * half)));
							const int8x16_t	 w0	  = q3_k_weights(vshrq_n_u8(qv0, 2 * j), hm0, bitv);
							const int8x16_t	 w1	  = q3_k_weights(vshrq_n_u8(qv1, 2 * j), hm1, bitv);
							const int32x4_t	 d0	  = q3_k_dot(w0, xvec[half][j][0]);
							const int32x4_t	 d1	  = q3_k_dot(w1, xvec[half][j][1]);
							const int		 si	  = half * 8 + 2 * j;
							tot_v				  = vmlaq_n_s32(tot_v, d0, (int32_t)scales[si]);
							tot_v				  = vmlaq_n_s32(tot_v, d1, (int32_t)scales[si + 1]);
						}
					}
					const int32_t total = vaddvq_s32(tot_v);
					const float	  dw	= f16_to_f32_fast(
						*(const uint16_t *)(blk + Q3_K_REPACKED_OFF_D + (size_t)r * 2));
					float prod = (dw * dx) * (float)total;
					__asm__ volatile("" : "+w"(prod));
					sumf[rg][r] += prod;
				}
			}
		}
		for (int rg = 0; rg < nrg; rg++) {
			const int rmax = rg == 0 ? rmax0 : rmax1;
			for (int r = 0; r < rmax; r++)
				y[i + rg * Q3_K_REPACKED_ROWS + r] = sumf[rg][r];
		}
		i += nrg * Q3_K_REPACKED_ROWS;
	}
	for (; i < n; i += Q3_K_REPACKED_ROWS) {
		const int	   rmax	 = MIN(Q3_K_REPACKED_ROWS, n - i);
		const uint8_t *group = Wb + ((size_t)(i / Q3_K_REPACKED_ROWS)) * (size_t)blocks_per_row *
										Q3_K_REPACKED_GROUP_BYTES;
		float		   sumf[Q3_K_REPACKED_ROWS] = {0.0f};
		for (int bi = 0; bi < blocks_per_row; bi++) {
			const uint8_t *restrict blk	  = group + (size_t)bi * Q3_K_REPACKED_GROUP_BYTES;
			const q8_k_block *restrict xb = &xq[bi];
			const float dx				  = xb->d;
			int8x16_t	xvec[2][4][2];
			for (int half = 0; half < 2; half++)
				for (int j = 0; j < 4; j++) {
					const int8_t *xp = xb->qs + half * 128 + j * 32;
					xvec[half][j][0] = vld1q_s8(xp);
					xvec[half][j][1] = vld1q_s8(xp + 16);
				}
			for (int r = 0; r < rmax; r++) {
				const uint8_t *restrict hm = blk + Q3_K_REPACKED_OFF_HM + (size_t)r * 32;
				const uint8_t *restrict qb = blk + Q3_K_REPACKED_OFF_QS + (size_t)r * 64;
				const uint8_t *restrict sb = blk + Q3_K_REPACKED_OFF_SCALES + (size_t)r * 12;
				int8_t scales[16];
				q3_k_repacked_unpack_scales(sb, scales);
				const uint8x16_t hm0   = vmvnq_u8(vld1q_u8(hm));
				const uint8x16_t hm1   = vmvnq_u8(vld1q_u8(hm + 16));
				int32x4_t		 tot_v = vdupq_n_s32(0);
				for (int half = 0; half < 2; half++) {
					const uint8x16_t qv0 = vld1q_u8(qb + half * 32);
					const uint8x16_t qv1 = vld1q_u8(qb + half * 32 + 16);
					for (int j = 0; j < 4; j++) {
						const uint8x16_t bitv = vdupq_n_u8((uint8_t)(1u << (j + 4 * half)));
						const int8x16_t	 w0	  = q3_k_weights(vshrq_n_u8(qv0, 2 * j), hm0, bitv);
						const int8x16_t	 w1	  = q3_k_weights(vshrq_n_u8(qv1, 2 * j), hm1, bitv);
						const int32x4_t	 d0	  = q3_k_dot(w0, xvec[half][j][0]);
						const int32x4_t	 d1	  = q3_k_dot(w1, xvec[half][j][1]);
						const int		 si	  = half * 8 + 2 * j;
						tot_v				  = vmlaq_n_s32(tot_v, d0, (int32_t)scales[si]);
						tot_v				  = vmlaq_n_s32(tot_v, d1, (int32_t)scales[si + 1]);
					}
				}
				const int32_t total = vaddvq_s32(tot_v);
				const float	  dw =
					f16_to_f32_fast(*(const uint16_t *)(blk + Q3_K_REPACKED_OFF_D + (size_t)r * 2));
				float prod = (dw * dx) * (float)total;
				__asm__ volatile("" : "+w"(prod));
				sumf[r] += prod;
			}
		}
		for (int r = 0; r < rmax; r++)
			y[i + r] = sumf[r];
	}
}
static void matmul_q3_k_repacked_neon_batch(const void *w, const q8_k_block *restrict xq,
											size_t		xq_row_stride_blocks, float *restrict y,
											int y_row_stride, int n, int k, int m) {
	const int							 blocks_per_row = k / 256;
	const uint8_t						*Wb				= w;
	static _Thread_local iq4_xs_rp_cache cache			= {0};
	if (!iq4_xs_rp_cache_reserve(&cache, blocks_per_row)) {
		for (int t = 0; t < m; t++)
			q3_k_repacked_q8_k_rows_generic(Wb, xq + (size_t)t * xq_row_stride_blocks,
											y + (size_t)t * y_row_stride, 0, n, k);
		return;
	}
	int n_full = n - (n % Q3_K_REPACKED_ROWS);
	for (int i = 0; i < n_full; i += Q3_K_REPACKED_ROWS) {
		const uint8_t *group = Wb + ((size_t)(i / Q3_K_REPACKED_ROWS)) * (size_t)blocks_per_row *
										Q3_K_REPACKED_GROUP_BYTES;
		q3k_rp_cache_fill(group, blocks_per_row, &cache);
		for (int t0 = 0; t0 < m; t0 += 4) {
			const int		  nt = MIN(4, m - t0);
			const q8_k_block *columns[4];
			for (int tt = 0; tt < 4; tt++)
				columns[tt] = xq + (size_t)(t0 + MIN(tt, nt - 1)) * xq_row_stride_blocks;
			for (int r = 0; r < Q3_K_REPACKED_ROWS; r += 4) {
				float32x4_t acc0 = vdupq_n_f32(0.0f);
				float32x4_t acc1 = vdupq_n_f32(0.0f);
				float32x4_t acc2 = vdupq_n_f32(0.0f);
				float32x4_t acc3 = vdupq_n_f32(0.0f);
				for (int bi = 0; bi < blocks_per_row; bi++) {
					if (bi + 1 < blocks_per_row) {
						prefetch_range((const char *)&cache.vals[((size_t)(bi + 1) * 8 + r) * 16],
									   1024, 3, 64);
						for (int tt = 0; tt < nt; tt++)
							prefetch_range((const char *)&columns[tt][bi + 1], sizeof(q8_k_block),
										   3, 64);
					}
					int32x4_t total0 = vdupq_n_s32(0);
					int32x4_t total1 = vdupq_n_s32(0);
					int32x4_t total2 = vdupq_n_s32(0);
					int32x4_t total3 = vdupq_n_s32(0);
					for (int j = 0; j < 16; j++) {
						int8x16_t xv[4];
						for (int tt = 0; tt < 4; tt++)
							xv[tt] = vld1q_s8(columns[tt][bi].qs + 16 * j);
						const size_t at = ((size_t)bi * 8 + r) * 16 + j;
						total0 =
							vmlaq_n_s32(total0, dot16_x4(cache.vals[at], xv), cache.scales[at]);
						total1 = vmlaq_n_s32(total1, dot16_x4(cache.vals[at + 16], xv),
											 cache.scales[at + 16]);
						total2 = vmlaq_n_s32(total2, dot16_x4(cache.vals[at + 32], xv),
											 cache.scales[at + 32]);
						total3 = vmlaq_n_s32(total3, dot16_x4(cache.vals[at + 48], xv),
											 cache.scales[at + 48]);
					}
					float xd_arr[4];
					for (int tt = 0; tt < 4; tt++)
						xd_arr[tt] = columns[tt][bi].d;
					const float32x4_t xd_vec = vld1q_f32(xd_arr);
					float32x4_t		  prod0	 = vmulq_f32(
						vcvtq_f32_s32(total0), vmulq_n_f32(xd_vec, cache.d_w[(size_t)bi * 8 + r]));
					float32x4_t prod1 =
						vmulq_f32(vcvtq_f32_s32(total1),
								  vmulq_n_f32(xd_vec, cache.d_w[(size_t)bi * 8 + r + 1]));
					float32x4_t prod2 =
						vmulq_f32(vcvtq_f32_s32(total2),
								  vmulq_n_f32(xd_vec, cache.d_w[(size_t)bi * 8 + r + 2]));
					float32x4_t prod3 =
						vmulq_f32(vcvtq_f32_s32(total3),
								  vmulq_n_f32(xd_vec, cache.d_w[(size_t)bi * 8 + r + 3]));
					__asm__ volatile("" : "+w"(prod0), "+w"(prod1), "+w"(prod2), "+w"(prod3));
					acc0 = vaddq_f32(acc0, prod0);
					acc1 = vaddq_f32(acc1, prod1);
					acc2 = vaddq_f32(acc2, prod2);
					acc3 = vaddq_f32(acc3, prod3);
				}
				float out0[4], out1[4], out2[4], out3[4];
				vst1q_f32(out0, acc0);
				vst1q_f32(out1, acc1);
				vst1q_f32(out2, acc2);
				vst1q_f32(out3, acc3);
				for (int tt = 0; tt < nt; tt++) {
					const size_t base = (size_t)(t0 + tt) * y_row_stride + i + r;
					y[base]			  = out0[tt];
					y[base + 1]		  = out1[tt];
					y[base + 2]		  = out2[tt];
					y[base + 3]		  = out3[tt];
				}
			}
		}
	}
	if (n_full < n)
		for (int t = 0; t < m; t++)
			q3_k_repacked_q8_k_rows_generic(Wb, xq + (size_t)t * xq_row_stride_blocks,
											y + (size_t)t * y_row_stride, n_full, n, k);
}
void matmul_q3_k_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
								size_t xq_row_stride_blocks, float *restrict y, int y_row_stride,
								int n, int k, int m) {
	matmul_q3_k_q8_k_qonly_f32_generic(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m);
}

void matmul_q3_k_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										 size_t		 xq_row_stride_blocks, float *restrict y,
										 int y_row_stride, int n, int k, int m) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
	if (m >= 4) {
		matmul_q3_k_repacked_i8mm(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m);
		return;
	}
#endif
#if !defined(__ARM_FEATURE_MATMUL_INT8)
	if (m >= 4) {
		matmul_q3_k_repacked_neon_batch(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m);
		return;
	}
	for (int t = 0; t < m; t++)
		matmul_q3_k_repacked_neon_stream(w, xq + (size_t)t * xq_row_stride_blocks,
										 y + (size_t)t * y_row_stride, n, k);
	return;
#endif
	matmul_q3_k_repacked_q8_k_qonly_f32_generic(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k,
												m);
}

#define NR 4

void matmul_iq4_nl_repacked_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,
										 size_t		 xq_row_stride_blocks, float *restrict y,
										 int y_row_stride, int n, int k, int m) {
	{
		int n_full = n - (n % IQ4_NL_REPACKED_ROWS);
		if (n_full < n) {
			for (int t = 0; t < m; t++)
				matmul_iq4_nl_repacked_q8_qonly_f32_rows_range(
					w, xq + ((size_t)t * xq_row_stride_blocks), y + ((size_t)t * y_row_stride),
					n_full, n, k);
		}
		n = n_full;
	}
#if defined(__ARM_FEATURE_MATMUL_INT8)
	matmul_iq4_nl_repacked_q8_qonly_f32_i8mm(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m);
	return;
#endif
	if (m < 4) {
		for (int t = 0; t < m; t++)
			matmul_iq4_nl_repacked_q8_qonly_f32_row(w, xq + ((size_t)t * xq_row_stride_blocks),
													y + ((size_t)t * y_row_stride), n, k);
		return;
	}
	rp_panel_batch(&iq4_nl_rp_desc, w, xq, xq_row_stride_blocks, sizeof(q8_0_block), y,
				   y_row_stride, n, k, m,
				   (rp_rows_fn)matmul_iq4_nl_repacked_q8_qonly_f32_rows_range);
}

#undef NR

static __attribute__((noinline, aligned(64))) void
matmul_iq3_s_repacked_q8_k_qonly_f32_row(const void *w, const q8_k_block *restrict xq,
										 float *restrict y, int n, int k) {
	const int	   blocks_per_row = k / 256;
	const size_t   row_stride	  = (size_t)blocks_per_row * IQ3_S_REPACKED_GROUP_BYTES;
	const uint8_t *Wb			  = w;
	uint8x16_t	   tbl			  = vld1q_u8((const uint8_t *)iq3_s_repacked_decode);
	int			   i			  = 0;

	const uint8x16_t mask_0F = vdupq_n_u8(0x0F);

	for (; i + 8 <= n; i += 8) {
		float32x4_t acc0 = vdupq_n_f32(0.0f);
		float32x4_t acc1 = vdupq_n_f32(0.0f);

		const uint8_t *group = Wb + (size_t)(i / 8) * row_stride;

		for (int bi = 0; bi < blocks_per_row; bi++) {
			const q8_k_block *restrict yb = &xq[bi];
			const float d_xq			  = yb->d;
			const int8_t *restrict q8	  = yb->qs;

			const uint8_t *blk = group + (size_t)bi * IQ3_S_REPACKED_GROUP_BYTES;

			__builtin_prefetch(blk + IQ3_S_REPACKED_GROUP_BYTES, 0, 1);

			const uint16_t *d_ptr	   = (const uint16_t *)(blk + IQ3_S_REPACKED_OFF_D);
			const uint8_t  *scales_all = blk + IQ3_S_REPACKED_OFF_SCALES;
			const uint8_t  *idx_all	   = blk + IQ3_S_REPACKED_OFF_IDX;

			int32_t		sumi_lane[8];
			uint16x8_t	dv_all = vld1q_u16(d_ptr);
			float32x4_t d_wv[2];

			d_wv[0] = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(dv_all)));
			d_wv[1] = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(dv_all)));

			for (int r = 0; r < 8; r++) {
				const uint8_t *scales = scales_all + (size_t)r * 4;
				const uint8_t *idx	  = idx_all + (size_t)r * 128;

				int32x4_t lane0 = vdupq_n_s32(0);
				int32x4_t lane1 = vdupq_n_s32(0);

				for (int g = 0; g < 8; g += 2) {
					uint8_t	  sb   = scales[g / 2];
					int32_t	  sc0  = 1 + 2 * (sb & 0xf);
					int32_t	  sc1  = 1 + 2 * (sb >> 4);
					int32x4_t sc0v = vdupq_n_s32(sc0);
					int32x4_t sc1v = vdupq_n_s32(sc1);

					uint8x16_t packed0 = vld1q_u8(idx + g * 16);
					uint8x16_t packed1 = vld1q_u8(idx + (g + 1) * 16);

					uint8x16_t lo0 = vandq_u8(packed0, mask_0F);
					uint8x16_t hi0 = vshrq_n_u8(packed0, 4);
					uint8x16_t lo1 = vandq_u8(packed1, mask_0F);
					uint8x16_t hi1 = vshrq_n_u8(packed1, 4);

					int8x16_t d00 = vreinterpretq_s8_u8(vqtbl1q_u8(tbl, lo0));
					int8x16_t d01 = vreinterpretq_s8_u8(vqtbl1q_u8(tbl, hi0));
					int8x16_t d10 = vreinterpretq_s8_u8(vqtbl1q_u8(tbl, lo1));
					int8x16_t d11 = vreinterpretq_s8_u8(vqtbl1q_u8(tbl, hi1));

					const int8_t *restrict qg0 = q8 + g * 32;
					const int8_t *restrict qg1 = q8 + (g + 1) * 32;

					int32x4_t a0, a1;
					iq3s_pair_dot(d00, d01, d10, d11, qg0, qg1, &a0, &a1);
					lane0 = vmlaq_s32(lane0, sc0v, a0);
					lane1 = vmlaq_s32(lane1, sc1v, a1);
				}
				sumi_lane[r] = vaddvq_s32(lane0) + vaddvq_s32(lane1);
			}

			int32x4_t	sumi0  = vld1q_s32(sumi_lane);
			int32x4_t	sumi1  = vld1q_s32(sumi_lane + 4);
			float32x4_t sumi0f = vcvtq_f32_s32(sumi0);
			float32x4_t sumi1f = vcvtq_f32_s32(sumi1);
			float32x4_t d_w0   = d_wv[0];
			float32x4_t d_w1   = d_wv[1];
			float32x4_t d_xq_v = vdupq_n_f32(d_xq);

			acc0 = vfmaq_f32(acc0, vmulq_f32(d_w0, d_xq_v), sumi0f);
			acc1 = vfmaq_f32(acc1, vmulq_f32(d_w1, d_xq_v), sumi1f);
		}

		vst1q_f32(y + i, acc0);
		vst1q_f32(y + i + 4, acc1);
	}

	for (; i < n; i++) {
		const uint8_t *group = Wb + (size_t)(i / 8) * row_stride;
		float		   sumf	 = 0.0f;

		for (int bi = 0; bi < blocks_per_row; bi++) {
			const q8_k_block *restrict yb = &xq[bi];
			const float d_xq			  = yb->d;
			const int8_t *restrict q8	  = yb->qs;

			const uint8_t  *blk		   = group + (size_t)bi * IQ3_S_REPACKED_GROUP_BYTES;
			const uint16_t *d_ptr	   = (const uint16_t *)(blk + IQ3_S_REPACKED_OFF_D);
			const uint8_t  *scales_all = blk + IQ3_S_REPACKED_OFF_SCALES;
			const uint8_t  *idx_all	   = blk + IQ3_S_REPACKED_OFF_IDX;

			float		   d_w	  = f16_to_f32_fast(d_ptr[i % 8]);
			const uint8_t *scales = scales_all + (size_t)(i % 8) * 4;
			const uint8_t *idx	  = idx_all + (size_t)(i % 8) * 128;

			int32x4_t lane0 = vdupq_n_s32(0);
			int32x4_t lane1 = vdupq_n_s32(0);

			for (int g = 0; g < 8; g += 2) {
				uint8_t	  sb   = scales[g / 2];
				int32_t	  sc0  = 1 + 2 * (sb & 0xf);
				int32_t	  sc1  = 1 + 2 * (sb >> 4);
				int32x4_t sc0v = vdupq_n_s32(sc0);
				int32x4_t sc1v = vdupq_n_s32(sc1);

				uint8x16_t packed0 = vld1q_u8(idx + g * 16);
				uint8x16_t packed1 = vld1q_u8(idx + (g + 1) * 16);

				uint8x16_t lo0 = vandq_u8(packed0, mask_0F);
				uint8x16_t hi0 = vshrq_n_u8(packed0, 4);
				uint8x16_t lo1 = vandq_u8(packed1, mask_0F);
				uint8x16_t hi1 = vshrq_n_u8(packed1, 4);

				int8x16_t d00 = vreinterpretq_s8_u8(vqtbl1q_u8(tbl, lo0));
				int8x16_t d01 = vreinterpretq_s8_u8(vqtbl1q_u8(tbl, hi0));
				int8x16_t d10 = vreinterpretq_s8_u8(vqtbl1q_u8(tbl, lo1));
				int8x16_t d11 = vreinterpretq_s8_u8(vqtbl1q_u8(tbl, hi1));

				const int8_t *restrict qg0 = q8 + g * 32;
				const int8_t *restrict qg1 = q8 + (g + 1) * 32;

				int32x4_t a0, a1;
				iq3s_pair_dot(d00, d01, d10, d11, qg0, qg1, &a0, &a1);
				lane0 = vmlaq_s32(lane0, sc0v, a0);
				lane1 = vmlaq_s32(lane1, sc1v, a1);
			}

			int32_t total = vaddvq_s32(lane0) + vaddvq_s32(lane1);
			sumf		  = fmaf(d_w * d_xq, (float)total, sumf);
		}
		y[i] = sumf;
	}
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
static void matmul_iq3_s_repacked_q8_k_qonly_f32_i8mm(const void *w, const q8_k_block *restrict xq,
													  size_t	  xq_row_stride_blocks,
													  float *restrict y, int y_row_stride, int n,
													  int k, int m) {
	const int	   blocks_per_row = k / 256;
	const size_t   row_stride	  = (size_t)blocks_per_row * IQ3_S_REPACKED_GROUP_BYTES;
	const uint8_t *Wb			  = w;
	uint8x16_t	   tbl			  = vld1q_u8((const uint8_t *)iq3_s_repacked_decode);
	int			   i			  = 0;

	static _Thread_local int8x16_t(*decoded_cache)[MR][16]	  = NULL;
	static _Thread_local int8x16_t(*pdec_cache)[MR / 2][8][4] = NULL;
	static _Thread_local int32_t (*sc0_cache)[MR][4]		  = NULL;
	static _Thread_local int32_t (*sc1_cache)[MR][4]		  = NULL;
	static _Thread_local int32x4_t(*sv_cache)[MR / 2][4][2]	  = NULL;
	static _Thread_local float (*d_w_cache)[MR]				  = NULL;
	static _Thread_local int cache_cap						  = 0;

	int cache_on = blocks_per_row > 0 && m >= I8MM_NR;
	if (cache_on &&
		!a64_cache_reserve(&cache_cap, blocks_per_row,
						   A64_CACHE_SLOTS({(void **)&decoded_cache, sizeof(*decoded_cache)},
										   {(void **)&pdec_cache, sizeof(*pdec_cache)},
										   {(void **)&sc0_cache, sizeof(*sc0_cache)},
										   {(void **)&sc1_cache, sizeof(*sc1_cache)},
										   {(void **)&sv_cache, sizeof(*sv_cache)},
										   {(void **)&d_w_cache, sizeof(*d_w_cache)})))
		cache_on = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *group = Wb + (size_t)(i / 8) * row_stride;

		const int n_bi_tiles = cache_on ? blocks_per_row : 0;

		if (cache_on) {
			for (int bi = 0; bi < n_bi_tiles; bi++) {
				const uint8_t *blk = group + (size_t)bi * IQ3_S_REPACKED_GROUP_BYTES;
				__builtin_prefetch(blk + IQ3_S_REPACKED_GROUP_BYTES, 0, 1);

				const uint16_t *d_ptr	   = (const uint16_t *)(blk + IQ3_S_REPACKED_OFF_D);
				const uint8_t  *scales_all = blk + IQ3_S_REPACKED_OFF_SCALES;
				const uint8_t  *idx_all	   = blk + IQ3_S_REPACKED_OFF_IDX;

				for (int r = 0; r < MR; r++) {
					d_w_cache[bi][r]	  = f16_to_f32_fast(d_ptr[r]);
					const uint8_t *scales = scales_all + (size_t)r * 4;
					const uint8_t *idx	  = idx_all + (size_t)r * 128;

					for (int g = 0; g < 8; g += 2) {
						uint8_t sb				= scales[g / 2];
						sc0_cache[bi][r][g / 2] = 1 + 2 * (sb & 0xf);
						sc1_cache[bi][r][g / 2] = 1 + 2 * (sb >> 4);

						const int vi = g * 2;
						iq3_s_repacked_unpack_group(idx + g * 16, tbl, &decoded_cache[bi][r][vi],
													&decoded_cache[bi][r][vi + 1]);
						iq3_s_repacked_unpack_group(idx + (g + 1) * 16, tbl,
													&decoded_cache[bi][r][vi + 2],
													&decoded_cache[bi][r][vi + 3]);
					}
				}

				for (int p = 0; p < MR / 2; p++) {
					const int8x16_t *da = decoded_cache[bi][2 * p];
					const int8x16_t *db = decoded_cache[bi][2 * p + 1];
					for (int s = 0; s < 8; s++) {
						pdec_cache[bi][p][s][0] =
							vcombine_s8(vget_low_s8(da[2 * s]), vget_low_s8(db[2 * s]));
						pdec_cache[bi][p][s][1] =
							vcombine_s8(vget_high_s8(da[2 * s]), vget_high_s8(db[2 * s]));
						pdec_cache[bi][p][s][2] =
							vcombine_s8(vget_low_s8(da[2 * s + 1]), vget_low_s8(db[2 * s + 1]));
						pdec_cache[bi][p][s][3] =
							vcombine_s8(vget_high_s8(da[2 * s + 1]), vget_high_s8(db[2 * s + 1]));
					}
					for (int gi = 0; gi < 4; gi++) {
						sv_cache[bi][p][gi][0] =
							vcombine_s32(vdup_n_s32(sc0_cache[bi][2 * p][gi]),
										 vdup_n_s32(sc0_cache[bi][2 * p + 1][gi]));
						sv_cache[bi][p][gi][1] =
							vcombine_s32(vdup_n_s32(sc1_cache[bi][2 * p][gi]),
										 vdup_n_s32(sc1_cache[bi][2 * p + 1][gi]));
					}
				}
			}
		}

		int t = 0;
		if (cache_on) {
			for (; t + I8MM_NR <= m; t += I8MM_NR) {
				float32x4_t facc[MR / 2][I8MM_NR / 2];
				for (int p = 0; p < MR / 2; p++)
					for (int c = 0; c < I8MM_NR / 2; c++)
						facc[p][c] = vdupq_n_f32(0.0f);

				const q8_k_block *xrow[I8MM_NR];
				for (int c = 0; c < I8MM_NR; c++)
					xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

				for (int bi = 0; bi < blocks_per_row; bi++) {
					const int8_t *restrict q8p[I8MM_NR];
					for (int c = 0; c < I8MM_NR; c++)
						q8p[c] = xrow[c][bi].qs;

					float32x4_t dcol[I8MM_NR / 2];
					float32x4_t drowv[MR / 2];
					for (int cp = 0; cp < I8MM_NR / 2; cp++)
						dcol[cp] = vzip1q_f32(vdupq_n_f32(xrow[2 * cp][bi].d),
											  vdupq_n_f32(xrow[2 * cp + 1][bi].d));
					for (int p = 0; p < MR / 2; p++)
						drowv[p] = vcombine_f32(vdup_n_f32(d_w_cache[bi][2 * p]),
												vdup_n_f32(d_w_cache[bi][2 * p + 1]));

					int32x4_t isum[MR / 2][I8MM_NR / 2];
					for (int p = 0; p < MR / 2; p++)
						for (int cp = 0; cp < I8MM_NR / 2; cp++)
							isum[p][cp] = vdupq_n_s32(0);

					for (int gi = 0; gi < 4; gi++) {
						for (int cp = 0; cp < I8MM_NR / 2; cp++) {
							const int8_t *ea = q8p[2 * cp] + (2 * gi) * 32;
							const int8_t *eb = q8p[2 * cp + 1] + (2 * gi) * 32;
							const int8_t *oa = ea + 32;
							const int8_t *ob = eb + 32;

							const int8x16_t eal = vld1q_s8(ea);
							const int8x16_t eah = vld1q_s8(ea + 16);
							const int8x16_t ebl = vld1q_s8(eb);
							const int8x16_t ebh = vld1q_s8(eb + 16);
							int8x16_t		BE[4];
							BE[0] = vcombine_s8(vget_low_s8(eal), vget_low_s8(ebl));
							BE[1] = vcombine_s8(vget_high_s8(eal), vget_high_s8(ebl));
							BE[2] = vcombine_s8(vget_low_s8(eah), vget_low_s8(ebh));
							BE[3] = vcombine_s8(vget_high_s8(eah), vget_high_s8(ebh));

							const int8x16_t oal = vld1q_s8(oa);
							const int8x16_t oah = vld1q_s8(oa + 16);
							const int8x16_t obl = vld1q_s8(ob);
							const int8x16_t obh = vld1q_s8(ob + 16);
							int8x16_t		BO[4];
							BO[0] = vcombine_s8(vget_low_s8(oal), vget_low_s8(obl));
							BO[1] = vcombine_s8(vget_high_s8(oal), vget_high_s8(obl));
							BO[2] = vcombine_s8(vget_low_s8(oah), vget_low_s8(obh));
							BO[3] = vcombine_s8(vget_high_s8(oah), vget_high_s8(obh));

							for (int p = 0; p < MR / 2; p++) {
								const int8x16_t *pe = pdec_cache[bi][p][2 * gi];
								const int8x16_t *po = pdec_cache[bi][p][2 * gi + 1];

								int32x4_t tE = vmmlaq_s32(
									vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), pe[0], BE[0]),
														  pe[1], BE[1]),
											   pe[2], BE[2]),
									pe[3], BE[3]);
								int32x4_t tO = vmmlaq_s32(
									vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), po[0], BO[0]),
														  po[1], BO[1]),
											   po[2], BO[2]),
									po[3], BO[3]);

								isum[p][cp] = vmlaq_s32(isum[p][cp], tE, sv_cache[bi][p][gi][0]);
								isum[p][cp] = vmlaq_s32(isum[p][cp], tO, sv_cache[bi][p][gi][1]);
							}
						}
					}
					for (int p = 0; p < MR / 2; p++)
						for (int cp = 0; cp < I8MM_NR / 2; cp++)
							facc[p][cp] = vfmaq_f32(facc[p][cp], vcvtq_f32_s32(isum[p][cp]),
													vmulq_f32(drowv[p], dcol[cp]));
				}

				for (int p = 0; p < MR / 2; p++) {
					for (int cp = 0; cp < I8MM_NR / 2; cp++) {
						float tmp[4];
						vst1q_f32(tmp, facc[p][cp]);
						y[((size_t)(t + 2 * cp + 0) * y_row_stride) + (i + 2 * p + 0)] = tmp[0];
						y[((size_t)(t + 2 * cp + 1) * y_row_stride) + (i + 2 * p + 0)] = tmp[1];
						y[((size_t)(t + 2 * cp + 0) * y_row_stride) + (i + 2 * p + 1)] = tmp[2];
						y[((size_t)(t + 2 * cp + 1) * y_row_stride) + (i + 2 * p + 1)] = tmp[3];
					}
				}
			}
		}

		for (; t < m; t++) {
			matmul_iq3_s_repacked_q8_k_qonly_f32_row(group, xq + ((size_t)t * xq_row_stride_blocks),
													 y + ((size_t)t * y_row_stride) + i, MR, k);
		}
	}

	for (; i < n; i += 8) {
		const int	   nr	  = n - i < 8 ? n - i : 8;
		const uint8_t *igroup = Wb + (size_t)(i / 8) * row_stride;
		for (int t = 0; t < m; t++) {
			matmul_iq3_s_repacked_q8_k_qonly_f32_row(igroup,
													 xq + ((size_t)t * xq_row_stride_blocks),
													 y + ((size_t)t * y_row_stride) + i, nr, k);
		}
	}
}
#endif

#define NR_IQ3S_REPACKED 4

void matmul_iq3_s_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										  size_t	  xq_row_stride_blocks, float *restrict y,
										  int y_row_stride, int n, int k, int m) {
	{
		int n_full = n - (n % IQ3_S_REPACKED_ROWS);
		if (n_full < n) {
			for (int t = 0; t < m; t++)
				matmul_iq3_s_repacked_q8_k_qonly_f32_rows_range(
					w, xq + ((size_t)t * xq_row_stride_blocks), y + ((size_t)t * y_row_stride),
					n_full, n, k);
		}
		n = n_full;
	}
#if defined(__ARM_FEATURE_MATMUL_INT8)
	matmul_iq3_s_repacked_q8_k_qonly_f32_i8mm(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k,
											  m);
	return;
#endif
	const int	   blocks_per_row = k / 256;
	const size_t   row_stride	  = (size_t)blocks_per_row * IQ3_S_REPACKED_GROUP_BYTES;
	const uint8_t *Wb			  = w;
	uint8x16_t	   tbl			  = vld1q_u8((const uint8_t *)iq3_s_repacked_decode);
	int			   i			  = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *group = Wb + (size_t)(i / 8) * row_stride;
		int			   t	 = 0;

		const int n_bi_tiles = (m / NR_IQ3S_REPACKED) > 1 ? blocks_per_row : 0;

		static _Thread_local int8x16_t(*decoded_cache)[MR][16] = NULL;
		static _Thread_local int32_t (*sc0_cache)[MR][4]	   = NULL;
		static _Thread_local int32_t (*sc1_cache)[MR][4]	   = NULL;
		static _Thread_local float (*d_w_cache)[MR]			   = NULL;
		static _Thread_local int cache_cap					   = 0;

		int tile_ok = 1;
		if (n_bi_tiles > 0) {
			tile_ok =
				a64_cache_reserve(&cache_cap, n_bi_tiles,
								  A64_CACHE_SLOTS({(void **)&decoded_cache, sizeof(*decoded_cache)},
												  {(void **)&sc0_cache, sizeof(*sc0_cache)},
												  {(void **)&sc1_cache, sizeof(*sc1_cache)},
												  {(void **)&d_w_cache, sizeof(*d_w_cache)}));

			for (int bi = 0; tile_ok && bi < n_bi_tiles; bi++) {
				const uint8_t *blk = group + (size_t)bi * IQ3_S_REPACKED_GROUP_BYTES;
				__builtin_prefetch(blk + IQ3_S_REPACKED_GROUP_BYTES, 0, 1);

				const uint16_t *d_ptr	   = (const uint16_t *)(blk + IQ3_S_REPACKED_OFF_D);
				const uint8_t  *scales_all = blk + IQ3_S_REPACKED_OFF_SCALES;
				const uint8_t  *idx_all	   = blk + IQ3_S_REPACKED_OFF_IDX;

				for (int r = 0; r < MR; r++) {
					d_w_cache[bi][r]	  = f16_to_f32_fast(d_ptr[r]);
					const uint8_t *scales = scales_all + (size_t)r * 4;
					const uint8_t *idx	  = idx_all + (size_t)r * 128;

					for (int g = 0; g < 8; g += 2) {
						uint8_t sb				= scales[g / 2];
						sc0_cache[bi][r][g / 2] = 1 + 2 * (sb & 0xf);
						sc1_cache[bi][r][g / 2] = 1 + 2 * (sb >> 4);
						const int vi			= g * 2;
						iq3_s_repacked_unpack_group(idx + g * 16, tbl, &decoded_cache[bi][r][vi],
													&decoded_cache[bi][r][vi + 1]);
						iq3_s_repacked_unpack_group(idx + (g + 1) * 16, tbl,
													&decoded_cache[bi][r][vi + 2],
													&decoded_cache[bi][r][vi + 3]);
					}
				}
			}
		}

		for (; tile_ok && n_bi_tiles > 0 && t + NR_IQ3S_REPACKED <= m; t += NR_IQ3S_REPACKED) {
			float32x4_t acc_row[MR];
			for (int r = 0; r < MR; r++)
				acc_row[r] = vdupq_n_f32(0.0f);

			const q8_k_block *xrow[NR_IQ3S_REPACKED];

			for (int c = 0; c < NR_IQ3S_REPACKED; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				if (bi + 1 < blocks_per_row) {
					prefetch_range((const char *)&decoded_cache[bi + 1][0][0],
								   sizeof(decoded_cache[bi + 1]), 3, 64);
					prefetch_range((const char *)&sc0_cache[bi + 1][0][0],
								   sizeof(sc0_cache[bi + 1]), 3, 64);
					prefetch_range((const char *)&sc1_cache[bi + 1][0][0],
								   sizeof(sc1_cache[bi + 1]), 3, 64);
					prefetch_range((const char *)&d_w_cache[bi + 1][0], sizeof(d_w_cache[bi + 1]),
								   3, 64);
					for (int c = 0; c < NR_IQ3S_REPACKED; c++)
						prefetch_range((const char *)&xrow[c][bi + 1], sizeof(q8_k_block), 3, 64);
				}
				float(*d_w)				= d_w_cache[bi];
				int8x16_t(*decoded)[16] = decoded_cache[bi];
				int32_t (*sc0)[4]		= sc0_cache[bi];
				int32_t (*sc1)[4]		= sc1_cache[bi];

				float xd[NR_IQ3S_REPACKED];
				const int8_t *restrict q8p[NR_IQ3S_REPACKED];
				for (int c = 0; c < NR_IQ3S_REPACKED; c++) {
					xd[c]  = xrow[c][bi].d;
					q8p[c] = xrow[c][bi].qs;
				}
				const float32x4_t xd_vec = vld1q_f32(xd);

				for (int r = 0; r < MR; r++) {
					int32x4_t total4 = vdupq_n_s32(0);

					for (int g = 0; g < 8; g += 2) {
						const int8x16_t *d = &decoded[r][g * 2];
						total4 = vmlaq_n_s32(total4, iq3s_dot_x4(d[0], d[1], q8p, (size_t)g * 32),
											 sc0[r][g / 2]);
						total4 =
							vmlaq_n_s32(total4, iq3s_dot_x4(d[2], d[3], q8p, (size_t)(g + 1) * 32),
										sc1[r][g / 2]);
					}

					float32x4_t total4f = vcvtq_f32_s32(total4);
					acc_row[r] = vfmaq_f32(acc_row[r], vmulq_n_f32(xd_vec, d_w[r]), total4f);
				}
			}

			for (int r = 0; r < MR; r++) {
				float tmp[4];
				vst1q_f32(tmp, acc_row[r]);
				for (int c = 0; c < NR_IQ3S_REPACKED; c++)
					y[((size_t)(t + c) * y_row_stride) + (i + r)] = tmp[c];
			}
		}

		for (; t < m; t++) {
			const q8_k_block *xrow = xq + ((size_t)t * xq_row_stride_blocks);
			float			 *yrow = y + ((size_t)t * y_row_stride) + i;
			matmul_iq3_s_repacked_q8_k_qonly_f32_row(group, xrow, yrow, MR, k);
		}
	}

	for (; i < n; i += 8) {
		const int	   nr	 = n - i < 8 ? n - i : 8;
		const uint8_t *group = Wb + (size_t)(i / 8) * row_stride;
		for (int t = 0; t < m; t++) {
			const q8_k_block *xrow = xq + ((size_t)t * xq_row_stride_blocks);
			float			 *yrow = y + ((size_t)t * y_row_stride) + i;
			matmul_iq3_s_repacked_q8_k_qonly_f32_row(group, xrow, yrow, nr, k);
		}
	}
}

#undef NR_IQ3S_REPACKED

static inline float neon_dot16_reduce(float32x4_t acc0, float32x4_t acc1, float32x4_t acc2,
									  float32x4_t acc3) {
	acc0		   = vaddq_f32(acc0, acc2);
	acc1		   = vaddq_f32(acc1, acc3);
	acc0		   = vaddq_f32(acc0, acc1);
	float32x2_t lo = vget_low_f32(acc0);
	float32x2_t hi = vget_high_f32(acc0);
	return (vget_lane_f32(lo, 0) + vget_lane_f32(lo, 1)) +
		   (vget_lane_f32(hi, 0) + vget_lane_f32(hi, 1));
}

static inline float neon_dot16_finish(float32x4_t acc0, float32x4_t acc1, float32x4_t acc2,
									  float32x4_t acc3, const float *a, const float *b, int j,
									  int k) {
	if (j < k) {
		float lane[NUM_DOT_LANES];
		vst1q_f32(lane, acc0);
		vst1q_f32(lane + 4, acc1);
		vst1q_f32(lane + 8, acc2);
		vst1q_f32(lane + 12, acc3);
		for (; j < k; j++)
			lane[j & (NUM_DOT_LANES - 1)] = fmaf(a[j], b[j], lane[j & (NUM_DOT_LANES - 1)]);
		acc0 = vld1q_f32(lane);
		acc1 = vld1q_f32(lane + 4);
		acc2 = vld1q_f32(lane + 8);
		acc3 = vld1q_f32(lane + 12);
	}
	return neon_dot16_reduce(acc0, acc1, acc2, acc3);
}

static inline float neon_dot16_finish_f16(float32x4_t acc0, float32x4_t acc1, float32x4_t acc2,
										  float32x4_t acc3, const float *a, const uint16_t *b,
										  int j, int k) {
	if (j < k) {
		float lane[NUM_DOT_LANES];
		vst1q_f32(lane, acc0);
		vst1q_f32(lane + 4, acc1);
		vst1q_f32(lane + 8, acc2);
		vst1q_f32(lane + 12, acc3);
		for (; j < k; j++)
			lane[j & (NUM_DOT_LANES - 1)] =
				fmaf(a[j], f16_to_f32_fast(b[j]), lane[j & (NUM_DOT_LANES - 1)]);
		acc0 = vld1q_f32(lane);
		acc1 = vld1q_f32(lane + 4);
		acc2 = vld1q_f32(lane + 8);
		acc3 = vld1q_f32(lane + 12);
	}
	return neon_dot16_reduce(acc0, acc1, acc2, acc3);
}

static inline float neon_dot16_finish_bf16(float32x4_t acc0, float32x4_t acc1, float32x4_t acc2,
										   float32x4_t acc3, const float *a, const uint16_t *b,
										   int j, int k) {
	if (j < k) {
		float lane[NUM_DOT_LANES];
		vst1q_f32(lane, acc0);
		vst1q_f32(lane + 4, acc1);
		vst1q_f32(lane + 8, acc2);
		vst1q_f32(lane + 12, acc3);
		for (; j < k; j++)
			lane[j & (NUM_DOT_LANES - 1)] =
				fmaf(a[j], bf16_to_f32(b[j]), lane[j & (NUM_DOT_LANES - 1)]);
		acc0 = vld1q_f32(lane);
		acc1 = vld1q_f32(lane + 4);
		acc2 = vld1q_f32(lane + 8);
		acc3 = vld1q_f32(lane + 12);
	}
	return neon_dot16_reduce(acc0, acc1, acc2, acc3);
}

static inline float32x4_t load4_f16(const uint16_t *p) {
	return vcvt_f32_f16(vld1_f16((const float16_t *)p));
}

static inline float32x4_t load4_bf16(const uint16_t *p) {
	return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p), 16));
}

static inline float dot16_f16(const float *restrict a, const uint16_t *restrict b, int n) {
	float32x4_t acc0 = vdupq_n_f32(0.0f);
	float32x4_t acc1 = vdupq_n_f32(0.0f);
	float32x4_t acc2 = vdupq_n_f32(0.0f);
	float32x4_t acc3 = vdupq_n_f32(0.0f);
	int			i	 = 0;
	for (; i + 16 <= n; i += 16) {
		acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), load4_f16(b + i));
		acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), load4_f16(b + i + 4));
		acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8), load4_f16(b + i + 8));
		acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), load4_f16(b + i + 12));
	}
	return neon_dot16_finish_f16(acc0, acc1, acc2, acc3, a, b, i, n);
}

static inline float dot16_bf16(const float *restrict a, const uint16_t *restrict b, int n) {
	float32x4_t acc0 = vdupq_n_f32(0.0f);
	float32x4_t acc1 = vdupq_n_f32(0.0f);
	float32x4_t acc2 = vdupq_n_f32(0.0f);
	float32x4_t acc3 = vdupq_n_f32(0.0f);
	int			i	 = 0;
	for (; i + 16 <= n; i += 16) {
		acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), load4_bf16(b + i));
		acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), load4_bf16(b + i + 4));
		acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8), load4_bf16(b + i + 8));
		acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), load4_bf16(b + i + 12));
	}
	return neon_dot16_finish_bf16(acc0, acc1, acc2, acc3, a, b, i, n);
}

static inline float32x4_t a64_bfdotq_f32(float32x4_t acc, uint16x8_t a, uint16x8_t b) {
	__asm__(".arch_extension bf16\n\tbfdot %0.4s, %1.8h, %2.8h" : "+w"(acc) : "w"(a), "w"(b));
	return acc;
}

static inline float32x4_t a64_fmlalq_f32(float32x4_t acc, uint16x8_t a, uint16x8_t b) {
	__asm__(".arch_extension fp16fml\n\tfmlal %0.4s, %1.4h, %2.4h" : "+w"(acc) : "w"(a), "w"(b));
	__asm__(".arch_extension fp16fml\n\tfmlal2 %0.4s, %1.4h, %2.4h" : "+w"(acc) : "w"(a), "w"(b));
	return acc;
}

static inline uint16x4_t a64_fcvtn_f32(float32x4_t v) {
	uint16x4_t r;
	__asm__(".arch_extension fp16\n\tfcvtn %0.4h, %1.4s" : "=w"(r) : "w"(v));
	return r;
}

static inline float32x4_t a64_fcvtl_f32(uint16x4_t h) {
	float32x4_t r;
	__asm__(".arch_extension fp16\n\tfcvtl %0.4s, %1.4h" : "=w"(r) : "w"(h));
	return r;
}

static _Thread_local uint16_t *g_native_x;
static _Thread_local size_t	   g_native_x_cap;
static _Thread_local int	   g_native_x_busy;

static uint16_t *native_x_acquire(size_t elems, int *owned) {
	if (!g_native_x_busy) {
		if (!g_native_x || g_native_x_cap < elems) {
			uint16_t *p = xrealloc(g_native_x, elems * sizeof(*p));
			if (p) {
				g_native_x	   = p;
				g_native_x_cap = elems;
				tlocal_register((void **)&g_native_x);
			}
		}
		if (g_native_x && g_native_x_cap >= elems) {
			g_native_x_busy = 1;
			*owned			= 0;
			return g_native_x;
		}
	}
	*owned = 1;
	return xnew(uint16_t, elems);
}

static void native_x_release(void *p, int owned) {
	if (owned)
		xfree(p);
	else
		g_native_x_busy = 0;
}

static void native_convert_f16(const float *x, uint16_t *hi, uint16_t *lo, int k) {
	int j = 0;
	for (; j + 4 <= k; j += 4) {
		float32x4_t v = vld1q_f32(x + j);
		uint16x4_t	h = a64_fcvtn_f32(v);
		float32x4_t r = vsubq_f32(v, a64_fcvtl_f32(h));
		vst1_u16(hi + j, h);
		vst1_u16(lo + j, a64_fcvtn_f32(r));
	}
	for (; j < k; j++) {
		uint16_t h = f32_to_f16(x[j]);
		hi[j]	   = h;
		lo[j]	   = f32_to_f16(x[j] - f16_to_f32(h));
	}
}

static uint16_t native_bf16_round(float v) {
	uint32_t bits;
	memcpy(&bits, &v, sizeof(bits));
	return (uint16_t)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

static void native_convert_bf16(const float *x, uint16_t *hi, uint16_t *lo, int k) {
	int j = 0;
	for (; j + 4 <= k; j += 4) {
		float32x4_t v  = vld1q_f32(x + j);
		uint16x4_t	h  = vrshrn_n_u32(vreinterpretq_u32_f32(v), 16);
		float32x4_t hf = vreinterpretq_f32_u32(vshll_n_u16(h, 16));
		float32x4_t r  = vsubq_f32(v, hf);
		vst1_u16(hi + j, h);
		vst1_u16(lo + j, vrshrn_n_u32(vreinterpretq_u32_f32(r), 16));
	}
	for (; j < k; j++) {
		float	 v = x[j];
		uint16_t h = native_bf16_round(v);
		hi[j]	   = h;
		float	 hf;
		uint32_t hbits = (uint32_t)h << 16;
		memcpy(&hf, &hbits, sizeof(hf));
		lo[j] = native_bf16_round(v - hf);
	}
}

#define DENSE_NATIVE_TILE 4
#define DENSE_NATIVE_ROWS 2

#define DEFINE_DENSE_NATIVE_BATCH(fn, single, convert_x, dot_fn, to_f32)                           \
	static void fn(const void *w, const float *restrict x, float *restrict y, int n, int k, int m, \
				   int x_row_stride, int y_row_stride) {                                           \
		const uint16_t *Wb = w;                                                                    \
		if (m == 1) {                                                                              \
			single(w, x, y, n, k);                                                                 \
			return;                                                                                \
		}                                                                                          \
		const size_t l1 = L1D_SIZE_BYTES;                                                          \
		int k_tile		= l1 ? (int)((l1 / 2) / (DENSE_NATIVE_TILE * 2 * sizeof(uint16_t))) : 512; \
		k_tile &= ~7;                                                                              \
		if (k_tile < 64)                                                                           \
			k_tile = 64;                                                                           \
		if (k_tile > k)                                                                            \
			k_tile = k;                                                                            \
		int		  owned;                                                                           \
		uint16_t *xb = native_x_acquire((size_t)DENSE_NATIVE_TILE * 2 * k_tile, &owned);           \
		if (!xb) {                                                                                 \
			for (int t = 0; t < m; t++)                                                            \
				single(w, x + (size_t)t * x_row_stride, y + (size_t)t * y_row_stride, n, k);       \
			return;                                                                                \
		}                                                                                          \
		for (int tb = 0; tb < m; tb += DENSE_NATIVE_TILE) {                                        \
			int tc = MIN(DENSE_NATIVE_TILE, m - tb);                                               \
			for (int kb = 0; kb < k; kb += k_tile) {                                               \
				int kc = MIN(k_tile, k - kb);                                                      \
				for (int t = 0; t < tc; t++)                                                       \
					convert_x(x + (size_t)(tb + t) * x_row_stride + kb,                            \
							  xb + (size_t)t * 2 * k_tile, xb + (size_t)t * 2 * k_tile + k_tile,   \
							  kc);                                                                 \
				for (int ib = 0; ib < n; ib += DENSE_NATIVE_ROWS) {                                \
					int				rr	= MIN(DENSE_NATIVE_ROWS, n - ib);                          \
					const uint16_t *p0	= Wb + (size_t)(ib + 0) * k;                               \
					const uint16_t *p1	= Wb + (size_t)(ib + (rr > 1 ? 1 : 0)) * k;                \
					float32x4_t		a00 = vdupq_n_f32(0.0f), a01 = a00;                            \
					float32x4_t		a10 = a00, a11 = a00;                                          \
					float32x4_t		a20 = a00, a21 = a00;                                          \
					float32x4_t		a30 = a00, a31 = a00;                                          \
					int				j = 0;                                                         \
					for (; j + 8 <= kc; j += 8) {                                                  \
						const uint16x8_t w0 = vld1q_u16(p0 + kb + j);                              \
						const uint16x8_t w1 = vld1q_u16(p1 + kb + j);                              \
						if (tc > 0) {                                                              \
							const uint16x8_t xh = vld1q_u16(xb + j);                               \
							const uint16x8_t xl = vld1q_u16(xb + k_tile + j);                      \
							a00					= dot_fn(a00, xh, w0);                             \
							a00					= dot_fn(a00, xl, w0);                             \
							a01					= dot_fn(a01, xh, w1);                             \
							a01					= dot_fn(a01, xl, w1);                             \
						}                                                                          \
						if (tc > 1) {                                                              \
							const uint16_t	*b	= xb + (size_t)2 * k_tile;                         \
							const uint16x8_t xh = vld1q_u16(b + j);                                \
							const uint16x8_t xl = vld1q_u16(b + k_tile + j);                       \
							a10					= dot_fn(a10, xh, w0);                             \
							a10					= dot_fn(a10, xl, w0);                             \
							a11					= dot_fn(a11, xh, w1);                             \
							a11					= dot_fn(a11, xl, w1);                             \
						}                                                                          \
						if (tc > 2) {                                                              \
							const uint16_t	*b	= xb + (size_t)4 * k_tile;                         \
							const uint16x8_t xh = vld1q_u16(b + j);                                \
							const uint16x8_t xl = vld1q_u16(b + k_tile + j);                       \
							a20					= dot_fn(a20, xh, w0);                             \
							a20					= dot_fn(a20, xl, w0);                             \
							a21					= dot_fn(a21, xh, w1);                             \
							a21					= dot_fn(a21, xl, w1);                             \
						}                                                                          \
						if (tc > 3) {                                                              \
							const uint16_t	*b	= xb + (size_t)6 * k_tile;                         \
							const uint16x8_t xh = vld1q_u16(b + j);                                \
							const uint16x8_t xl = vld1q_u16(b + k_tile + j);                       \
							a30					= dot_fn(a30, xh, w0);                             \
							a30					= dot_fn(a30, xl, w0);                             \
							a31					= dot_fn(a31, xh, w1);                             \
							a31					= dot_fn(a31, xl, w1);                             \
						}                                                                          \
					}                                                                              \
					if (tc > 0) {                                                                  \
						const uint16_t *hi = xb;                                                   \
						const uint16_t *lo = xb + k_tile;                                          \
						float			s0 = vaddvq_f32(a00), s1 = vaddvq_f32(a01);                \
						for (int jj = j; jj < kc; jj++)                                            \
							s0 += (to_f32(hi[jj]) + to_f32(lo[jj])) * to_f32(p0[kb + jj]);         \
						for (int jj = j; jj < kc; jj++)                                            \
							s1 += (to_f32(hi[jj]) + to_f32(lo[jj])) * to_f32(p1[kb + jj]);         \
						float *yp = y + (size_t)(tb + 0) * y_row_stride;                           \
						if (kb == 0) {                                                             \
							yp[ib] = s0;                                                           \
							if (rr > 1)                                                            \
								yp[ib + 1] = s1;                                                   \
						} else {                                                                   \
							yp[ib] += s0;                                                          \
							if (rr > 1)                                                            \
								yp[ib + 1] += s1;                                                  \
						}                                                                          \
					}                                                                              \
					if (tc > 1) {                                                                  \
						const uint16_t *hi = xb + (size_t)2 * k_tile;                              \
						const uint16_t *lo = hi + k_tile;                                          \
						float			s0 = vaddvq_f32(a10), s1 = vaddvq_f32(a11);                \
						for (int jj = j; jj < kc; jj++)                                            \
							s0 += (to_f32(hi[jj]) + to_f32(lo[jj])) * to_f32(p0[kb + jj]);         \
						for (int jj = j; jj < kc; jj++)                                            \
							s1 += (to_f32(hi[jj]) + to_f32(lo[jj])) * to_f32(p1[kb + jj]);         \
						float *yp = y + (size_t)(tb + 1) * y_row_stride;                           \
						if (kb == 0) {                                                             \
							yp[ib] = s0;                                                           \
							if (rr > 1)                                                            \
								yp[ib + 1] = s1;                                                   \
						} else {                                                                   \
							yp[ib] += s0;                                                          \
							if (rr > 1)                                                            \
								yp[ib + 1] += s1;                                                  \
						}                                                                          \
					}                                                                              \
					if (tc > 2) {                                                                  \
						const uint16_t *hi = xb + (size_t)4 * k_tile;                              \
						const uint16_t *lo = hi + k_tile;                                          \
						float			s0 = vaddvq_f32(a20), s1 = vaddvq_f32(a21);                \
						for (int jj = j; jj < kc; jj++)                                            \
							s0 += (to_f32(hi[jj]) + to_f32(lo[jj])) * to_f32(p0[kb + jj]);         \
						for (int jj = j; jj < kc; jj++)                                            \
							s1 += (to_f32(hi[jj]) + to_f32(lo[jj])) * to_f32(p1[kb + jj]);         \
						float *yp = y + (size_t)(tb + 2) * y_row_stride;                           \
						if (kb == 0) {                                                             \
							yp[ib] = s0;                                                           \
							if (rr > 1)                                                            \
								yp[ib + 1] = s1;                                                   \
						} else {                                                                   \
							yp[ib] += s0;                                                          \
							if (rr > 1)                                                            \
								yp[ib + 1] += s1;                                                  \
						}                                                                          \
					}                                                                              \
					if (tc > 3) {                                                                  \
						const uint16_t *hi = xb + (size_t)6 * k_tile;                              \
						const uint16_t *lo = hi + k_tile;                                          \
						float			s0 = vaddvq_f32(a30), s1 = vaddvq_f32(a31);                \
						for (int jj = j; jj < kc; jj++)                                            \
							s0 += (to_f32(hi[jj]) + to_f32(lo[jj])) * to_f32(p0[kb + jj]);         \
						for (int jj = j; jj < kc; jj++)                                            \
							s1 += (to_f32(hi[jj]) + to_f32(lo[jj])) * to_f32(p1[kb + jj]);         \
						float *yp = y + (size_t)(tb + 3) * y_row_stride;                           \
						if (kb == 0) {                                                             \
							yp[ib] = s0;                                                           \
							if (rr > 1)                                                            \
								yp[ib + 1] = s1;                                                   \
						} else {                                                                   \
							yp[ib] += s0;                                                          \
							if (rr > 1)                                                            \
								yp[ib + 1] += s1;                                                  \
						}                                                                          \
					}                                                                              \
				}                                                                                  \
			}                                                                                      \
		}                                                                                          \
		native_x_release(xb, owned);                                                               \
	}

DEFINE_DENSE_NATIVE_BATCH(dense_f16_batch_native, matmul_f16_f32, native_convert_f16,
						  a64_fmlalq_f32, f16_to_f32)
DEFINE_DENSE_NATIVE_BATCH(dense_bf16_batch_native, matmul_bf16_f32, native_convert_bf16,
						  a64_bfdotq_f32, bf16_to_f32)

MK_A64_MATMUL_F16(matmul_f16_f32_neon, neon_dot16_finish_f16, dot16_f16)

void matmul_f16_f32(const void *restrict w, const float *restrict x, float *restrict y, int n,
					int k) {
	matmul_f16_f32_neon(w, x, y, n, k);
}

void matmul_f16_f32_batch(const void *restrict w, const float *restrict x, float *restrict y, int n,
						  int k, int m, int x_row_stride, int y_row_stride) {
	const uint16_t *Wb = w;
	enum { MB = 2, NROWS = 2 };
	int mb = 0;
	for (; mb + MB <= m; mb += MB) {
		const float *xb[MB];
		for (int t = 0; t < MB; t++)
			xb[t] = x + (size_t)(mb + t) * x_row_stride;

		int i = 0;
		for (; i + NROWS <= n; i += NROWS) {
			const uint16_t *rows[NROWS];
			float32x4_t		acc[MB][NROWS][4];
			for (int r = 0; r < NROWS; r++) {
				rows[r] = Wb + (size_t)(i + r) * k;
				for (int t = 0; t < MB; t++)
					for (int q = 0; q < 4; q++)
						acc[t][r][q] = vdupq_n_f32(0.0f);
			}

			int j = 0;
			for (; j + 16 <= k; j += 16) {
				float32x4_t xv[MB][4];
				for (int t = 0; t < MB; t++) {
					PREFETCH(xb[t] + j + PF_ELEMS(128));
					for (int q = 0; q < 4; q++)
						xv[t][q] = vld1q_f32(xb[t] + j + (4 * q));
				}
				for (int r = 0; r < NROWS; r++) {
					PREFETCH(rows[r] + j + PF_ELEMS(128));
					uint16x8_t	b0 = vld1q_u16(rows[r] + j);
					uint16x8_t	b1 = vld1q_u16(rows[r] + j + 8);
					float32x4_t wv[4];
					wv[0] = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(b0)));
					wv[1] = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(b0)));
					wv[2] = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(b1)));
					wv[3] = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(b1)));
					for (int t = 0; t < MB; t++)
						for (int q = 0; q < 4; q++)
							acc[t][r][q] = vfmaq_f32(acc[t][r][q], wv[q], xv[t][q]);
				}
			}
			for (int t = 0; t < MB; t++)
				for (int r = 0; r < NROWS; r++)
					y[(size_t)(mb + t) * y_row_stride + i + r] =
						neon_dot16_finish_f16(acc[t][r][0], acc[t][r][1], acc[t][r][2],
											  acc[t][r][3], xb[t], rows[r], j, k);
		}
		for (; i < n; i++)
			for (int t = 0; t < MB; t++)
				y[(size_t)(mb + t) * y_row_stride + i] = dot16_f16(xb[t], Wb + (size_t)i * k, k);
	}
	for (; mb < m; mb++)
		matmul_f16_f32(w, x + (size_t)mb * x_row_stride, y + (size_t)mb * y_row_stride, n, k);
}
static inline float64x2_t bf16_load_f64x2(const double *p) {
	float64x2_t v;
	__asm__ volatile("ldr %q0, %1" : "=w"(v) : "m"(*(const float64x2_t *)p));
	return v;
}
void matmul_f32_f32_batch(const float *restrict w, const float *restrict x, float *restrict y,
						  int n, int k, int m, int x_row_stride, int y_row_stride) {
	if (m >= 2 && k % 4 == 0) {
		const int						  TB   = 16;
		static _Thread_local float		 *xt   = NULL;
		static _Thread_local int		  xcap = 0;
		static _Thread_local float32x4_t *part = NULL;
		static _Thread_local int		  pcap = 0;
		size_t							  l1   = L1D_SIZE_BYTES ? L1D_SIZE_BYTES : 32768;
		int								  kt   = (int)((l1 / 2) / (TB * sizeof(float)));
		if (kt < 64)
			kt = 64;
		if (kt > 1024)
			kt = 1024;
		kt &= ~3;
		if (kt > k)
			kt = k;
		size_t xneed = (size_t)TB * (size_t)kt;
		if (!xt || (size_t)xcap < xneed) {
			float *grown = xrealloc(xt, xneed * sizeof(float));
			if (!xt)
				tlocal_register((void **)&xt);
			xt	 = grown;
			xcap = (int)xneed;
		}
		int pneed = n * TB;
		if (!part || pcap < pneed) {
			float32x4_t *grown = xrealloc(part, (size_t)pneed * sizeof(float32x4_t));
			if (!part)
				tlocal_register((void **)&part);
			part = grown;
			pcap = pneed;
		}
		int tb = 0;
		for (; tb + TB <= m; tb += TB) {
			const float *xp[TB];
			for (int t = 0; t < TB; t++)
				xp[t] = x + (size_t)(tb + t) * x_row_stride;
			memset(part, 0, (size_t)pneed * sizeof(float32x4_t));
			for (int kb = 0; kb < k; kb += kt) {
				int kc = MIN(kt, k - kb);
				for (int t = 0; t < TB; t++)
					memcpy(xt + ((size_t)t * kt), xp[t] + kb, (size_t)kc * sizeof(float));
				for (int i = 0; i < n; i += 2) {
					const int	 i1	 = (i + 1 < n) ? i + 1 : i;
					const float *wi0 = w + ((size_t)i * k) + kb;
					const float *wi1 = w + ((size_t)i1 * k) + kb;
#pragma GCC unroll 4
					for (int ts = 0; ts < TB; ts += 4) {
						float32x4_t *p0	 = part + ((size_t)i * TB) + ts;
						float32x4_t *p1	 = part + ((size_t)i1 * TB) + ts;
						float32x4_t	 a00 = p0[0], a01 = p0[1], a02 = p0[2], a03 = p0[3];
						float32x4_t	 a10 = p1[0], a11 = p1[1], a12 = p1[2], a13 = p1[3];
						const float *x0 = xt + ((size_t)(ts + 0) * kt);
						const float *x1 = xt + ((size_t)(ts + 1) * kt);
						const float *x2 = xt + ((size_t)(ts + 2) * kt);
						const float *x3 = xt + ((size_t)(ts + 3) * kt);
						int			 j	= 0;
						for (; j + 16 <= kc; j += 16) {
							if (ts == 0) {
								PREFETCH(wi0 + j + 64);
								PREFETCH(wi1 + j + 64);
							}
#pragma GCC unroll 4
							for (int q = 0; q < 4; q++) {
								const int		  o	 = j + q * 4;
								const float32x4_t w0 = vld1q_f32(wi0 + o);
								const float32x4_t w1 = vld1q_f32(wi1 + o);
								const float32x4_t v0 = vld1q_f32(x0 + o);
								const float32x4_t v1 = vld1q_f32(x1 + o);
								const float32x4_t v2 = vld1q_f32(x2 + o);
								const float32x4_t v3 = vld1q_f32(x3 + o);
								a00					 = vfmaq_f32(a00, w0, v0);
								a01					 = vfmaq_f32(a01, w0, v1);
								a02					 = vfmaq_f32(a02, w0, v2);
								a03					 = vfmaq_f32(a03, w0, v3);
								a10					 = vfmaq_f32(a10, w1, v0);
								a11					 = vfmaq_f32(a11, w1, v1);
								a12					 = vfmaq_f32(a12, w1, v2);
								a13					 = vfmaq_f32(a13, w1, v3);
							}
						}
						for (; j + 4 <= kc; j += 4) {
							const float32x4_t w0 = vld1q_f32(wi0 + j);
							const float32x4_t w1 = vld1q_f32(wi1 + j);
							const float32x4_t v0 = vld1q_f32(x0 + j);
							const float32x4_t v1 = vld1q_f32(x1 + j);
							const float32x4_t v2 = vld1q_f32(x2 + j);
							const float32x4_t v3 = vld1q_f32(x3 + j);
							a00					 = vfmaq_f32(a00, w0, v0);
							a01					 = vfmaq_f32(a01, w0, v1);
							a02					 = vfmaq_f32(a02, w0, v2);
							a03					 = vfmaq_f32(a03, w0, v3);
							a10					 = vfmaq_f32(a10, w1, v0);
							a11					 = vfmaq_f32(a11, w1, v1);
							a12					 = vfmaq_f32(a12, w1, v2);
							a13					 = vfmaq_f32(a13, w1, v3);
						}
						p0[0] = a00;
						p0[1] = a01;
						p0[2] = a02;
						p0[3] = a03;
						p1[0] = a10;
						p1[1] = a11;
						p1[2] = a12;
						p1[3] = a13;
					}
				}
			}
			for (int i = 0; i < n; i++) {
				const float32x4_t *p = part + ((size_t)i * TB);
				for (int t = 0; t < TB; t++)
					y[(size_t)(tb + t) * y_row_stride + i] = vaddvq_f32(p[t]);
			}
		}
		for (; tb < m; tb++) {
			const float *xt0 = x + (size_t)tb * x_row_stride;
			for (int i = 0; i < n; i++) {
				const float *wi	 = w + ((size_t)i * k);
				float32x4_t	 acc = vdupq_n_f32(0.0f);
				for (int j = 0; j < k; j += 4)
					acc = vfmaq_f32(acc, vld1q_f32(wi + j), vld1q_f32(xt0 + j));
				y[(size_t)tb * y_row_stride + i] = vaddvq_f32(acc);
			}
		}
		return;
	}
	const int MB = 2;
	const int NR = 2;
	int		  mb = 0;
	for (; mb + MB <= m; mb += MB) {
		const float *xb[2];
		for (int t = 0; t < MB; t++)
			xb[t] = x + (size_t)(mb + t) * x_row_stride;

		int i = 0;
		for (; i + NR <= n; i += NR) {
			const float *rows[2];
			for (int r = 0; r < NR; r++)
				rows[r] = w + (size_t)(i + r) * k;

			float32x4_t acc[2][2][4];
			for (int t = 0; t < MB; t++)
				for (int r = 0; r < NR; r++)
					for (int q = 0; q < 4; q++)
						acc[t][r][q] = vdupq_n_f32(0.0f);

			int j = 0;
			for (; j + 16 <= k; j += 16) {
				if (j + 64 < k) {
					__builtin_prefetch(xb[0] + j + 64, 0, 1);
					for (int r = 0; r < NR; r++)
						__builtin_prefetch(rows[r] + j + 64, 0, 1);
				}
				float32x4_t wv[2][4];
				for (int r = 0; r < NR; r++)
					for (int q = 0; q < 4; q++)
						wv[r][q] = vld1q_f32(rows[r] + j + (4 * q));
				for (int t = 0; t < MB; t++)
					for (int q = 0; q < 4; q++) {
						float32x4_t xv = vld1q_f32(xb[t] + j + (4 * q));
						for (int r = 0; r < NR; r++)
							acc[t][r][q] = vfmaq_f32(acc[t][r][q], wv[r][q], xv);
					}
			}
			for (int t = 0; t < MB; t++)
				for (int r = 0; r < NR; r++)
					y[(size_t)(mb + t) * y_row_stride + i + r] =
						neon_dot16_finish(acc[t][r][0], acc[t][r][1], acc[t][r][2], acc[t][r][3],
										  rows[r], xb[t], j, k);
		}
		for (; i < n; i++)
			for (int t = 0; t < MB; t++)
				y[(size_t)(mb + t) * y_row_stride + i] = dot_f32(w + (size_t)i * k, xb[t], k);
	}
	for (; mb < m; mb++)
		matmul_f32_f32(w, x + (size_t)mb * x_row_stride, y + (size_t)mb * y_row_stride, n, k);
}
void matmul_bf16_f32_batch(const void *restrict w, const float *restrict x, float *restrict y,
						   int n, int k, int m, int x_row_stride, int y_row_stride) {
	const int TB = 8;
	if (m < TB) {
		for (int t = 0; t < m; t++)
			matmul_bf16_f32(w, x + (size_t)t * x_row_stride, y + (size_t)t * y_row_stride, n, k);
		return;
	}
	static _Thread_local double *xt	  = NULL;
	static _Thread_local int	 xcap = 0;
	static _Thread_local double *part = NULL;
	static _Thread_local size_t	 pcap = 0;
	size_t						 l1	  = L1D_SIZE_BYTES ? L1D_SIZE_BYTES : 32768;
	int							 kt	  = (int)((l1 / 2) / (TB * sizeof(double)));
	if (kt < 32)
		kt = 32;
	if (kt > 512)
		kt = 512;
	if (kt > k)
		kt = k;
	size_t xneed = (size_t)kt * TB;
	if (!xt || (size_t)xcap < xneed) {
		double *g = xrealloc(xt, xneed * sizeof(double));
		if (!xt)
			tlocal_register((void **)&xt);
		xt	 = g;
		xcap = (int)xneed;
	}
	size_t pneed = (size_t)n * TB;
	if (!part || pcap < pneed) {
		double *g = xrealloc(part, pneed * sizeof(double));
		if (!part)
			tlocal_register((void **)&part);
		part = g;
		pcap = pneed;
	}
	const uint16_t *wb = w;
	int				tb = 0;
	for (; tb + TB <= m; tb += TB) {
		memset(part, 0, pneed * sizeof(double));
		for (int kb = 0; kb < k; kb += kt) {
			int kc = MIN(kt, k - kb);
			for (int t = 0; t < TB; t++) {
				const float *xp = x + (size_t)(tb + t) * x_row_stride + kb;
				for (int j = 0; j < kc; j++) {
					uint16_t ah				 = num_f32_to_bf16_llama(xp[j]);
					float	 af				 = num_bits_f32((uint32_t)ah << 16);
					xt[((size_t)j * TB) + t] = (double)af;
				}
			}
			int i = 0;
			for (; i + 4 <= n; i += 4) {
				double		   *p0	= part + ((size_t)(i + 0) * TB);
				double		   *p1	= part + ((size_t)(i + 1) * TB);
				double		   *p2	= part + ((size_t)(i + 2) * TB);
				double		   *p3	= part + ((size_t)(i + 3) * TB);
				float64x2_t		a00 = vld1q_f64(p0 + 0);
				float64x2_t		a01 = vld1q_f64(p0 + 2);
				float64x2_t		a02 = vld1q_f64(p0 + 4);
				float64x2_t		a03 = vld1q_f64(p0 + 6);
				float64x2_t		a10 = vld1q_f64(p1 + 0);
				float64x2_t		a11 = vld1q_f64(p1 + 2);
				float64x2_t		a12 = vld1q_f64(p1 + 4);
				float64x2_t		a13 = vld1q_f64(p1 + 6);
				float64x2_t		a20 = vld1q_f64(p2 + 0);
				float64x2_t		a21 = vld1q_f64(p2 + 2);
				float64x2_t		a22 = vld1q_f64(p2 + 4);
				float64x2_t		a23 = vld1q_f64(p2 + 6);
				float64x2_t		a30 = vld1q_f64(p3 + 0);
				float64x2_t		a31 = vld1q_f64(p3 + 2);
				float64x2_t		a32 = vld1q_f64(p3 + 4);
				float64x2_t		a33 = vld1q_f64(p3 + 6);
				const uint16_t *r0	= wb + ((size_t)(i + 0) * k) + kb;
				const uint16_t *r1	= wb + ((size_t)(i + 1) * k) + kb;
				const uint16_t *r2	= wb + ((size_t)(i + 2) * k) + kb;
				const uint16_t *r3	= wb + ((size_t)(i + 3) * k) + kb;
				int				j	= 0;
				for (; j + 4 <= kc; j += 4) {
					const float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(r0 + j), 16));
					const float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(r1 + j), 16));
					const float32x4_t f2 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(r2 + j), 16));
					const float32x4_t f3 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(r3 + j), 16));
					const float64x2_t w00	= vcvt_f64_f32(vget_low_f32(f0));
					const float64x2_t w01	= vcvt_high_f64_f32(f0);
					const float64x2_t w10	= vcvt_f64_f32(vget_low_f32(f1));
					const float64x2_t w11	= vcvt_high_f64_f32(f1);
					const float64x2_t w20	= vcvt_f64_f32(vget_low_f32(f2));
					const float64x2_t w21	= vcvt_high_f64_f32(f2);
					const float64x2_t w30	= vcvt_f64_f32(vget_low_f32(f3));
					const float64x2_t w31	= vcvt_high_f64_f32(f3);
					const double	 *xj	= xt + ((size_t)j * TB);
					const float64x2_t xv0_0 = bf16_load_f64x2(xj + 0);
					a00						= vfmaq_laneq_f64(a00, xv0_0, w00, 0);
					a10						= vfmaq_laneq_f64(a10, xv0_0, w10, 0);
					a20						= vfmaq_laneq_f64(a20, xv0_0, w20, 0);
					a30						= vfmaq_laneq_f64(a30, xv0_0, w30, 0);
					const float64x2_t xv0_1 = bf16_load_f64x2(xj + 2);
					a01						= vfmaq_laneq_f64(a01, xv0_1, w00, 0);
					a11						= vfmaq_laneq_f64(a11, xv0_1, w10, 0);
					a21						= vfmaq_laneq_f64(a21, xv0_1, w20, 0);
					a31						= vfmaq_laneq_f64(a31, xv0_1, w30, 0);
					const float64x2_t xv0_2 = bf16_load_f64x2(xj + 4);
					a02						= vfmaq_laneq_f64(a02, xv0_2, w00, 0);
					a12						= vfmaq_laneq_f64(a12, xv0_2, w10, 0);
					a22						= vfmaq_laneq_f64(a22, xv0_2, w20, 0);
					a32						= vfmaq_laneq_f64(a32, xv0_2, w30, 0);
					const float64x2_t xv0_3 = bf16_load_f64x2(xj + 6);
					a03						= vfmaq_laneq_f64(a03, xv0_3, w00, 0);
					a13						= vfmaq_laneq_f64(a13, xv0_3, w10, 0);
					a23						= vfmaq_laneq_f64(a23, xv0_3, w20, 0);
					a33						= vfmaq_laneq_f64(a33, xv0_3, w30, 0);
					const float64x2_t xv1_0 = bf16_load_f64x2(xj + 8);
					a00						= vfmaq_laneq_f64(a00, xv1_0, w00, 1);
					a10						= vfmaq_laneq_f64(a10, xv1_0, w10, 1);
					a20						= vfmaq_laneq_f64(a20, xv1_0, w20, 1);
					a30						= vfmaq_laneq_f64(a30, xv1_0, w30, 1);
					const float64x2_t xv1_1 = bf16_load_f64x2(xj + 10);
					a01						= vfmaq_laneq_f64(a01, xv1_1, w00, 1);
					a11						= vfmaq_laneq_f64(a11, xv1_1, w10, 1);
					a21						= vfmaq_laneq_f64(a21, xv1_1, w20, 1);
					a31						= vfmaq_laneq_f64(a31, xv1_1, w30, 1);
					const float64x2_t xv1_2 = bf16_load_f64x2(xj + 12);
					a02						= vfmaq_laneq_f64(a02, xv1_2, w00, 1);
					a12						= vfmaq_laneq_f64(a12, xv1_2, w10, 1);
					a22						= vfmaq_laneq_f64(a22, xv1_2, w20, 1);
					a32						= vfmaq_laneq_f64(a32, xv1_2, w30, 1);
					const float64x2_t xv1_3 = bf16_load_f64x2(xj + 14);
					a03						= vfmaq_laneq_f64(a03, xv1_3, w00, 1);
					a13						= vfmaq_laneq_f64(a13, xv1_3, w10, 1);
					a23						= vfmaq_laneq_f64(a23, xv1_3, w20, 1);
					a33						= vfmaq_laneq_f64(a33, xv1_3, w30, 1);
					const float64x2_t xv2_0 = bf16_load_f64x2(xj + 16);
					a00						= vfmaq_laneq_f64(a00, xv2_0, w01, 0);
					a10						= vfmaq_laneq_f64(a10, xv2_0, w11, 0);
					a20						= vfmaq_laneq_f64(a20, xv2_0, w21, 0);
					a30						= vfmaq_laneq_f64(a30, xv2_0, w31, 0);
					const float64x2_t xv2_1 = bf16_load_f64x2(xj + 18);
					a01						= vfmaq_laneq_f64(a01, xv2_1, w01, 0);
					a11						= vfmaq_laneq_f64(a11, xv2_1, w11, 0);
					a21						= vfmaq_laneq_f64(a21, xv2_1, w21, 0);
					a31						= vfmaq_laneq_f64(a31, xv2_1, w31, 0);
					const float64x2_t xv2_2 = bf16_load_f64x2(xj + 20);
					a02						= vfmaq_laneq_f64(a02, xv2_2, w01, 0);
					a12						= vfmaq_laneq_f64(a12, xv2_2, w11, 0);
					a22						= vfmaq_laneq_f64(a22, xv2_2, w21, 0);
					a32						= vfmaq_laneq_f64(a32, xv2_2, w31, 0);
					const float64x2_t xv2_3 = bf16_load_f64x2(xj + 22);
					a03						= vfmaq_laneq_f64(a03, xv2_3, w01, 0);
					a13						= vfmaq_laneq_f64(a13, xv2_3, w11, 0);
					a23						= vfmaq_laneq_f64(a23, xv2_3, w21, 0);
					a33						= vfmaq_laneq_f64(a33, xv2_3, w31, 0);
					const float64x2_t xv3_0 = bf16_load_f64x2(xj + 24);
					a00						= vfmaq_laneq_f64(a00, xv3_0, w01, 1);
					a10						= vfmaq_laneq_f64(a10, xv3_0, w11, 1);
					a20						= vfmaq_laneq_f64(a20, xv3_0, w21, 1);
					a30						= vfmaq_laneq_f64(a30, xv3_0, w31, 1);
					const float64x2_t xv3_1 = bf16_load_f64x2(xj + 26);
					a01						= vfmaq_laneq_f64(a01, xv3_1, w01, 1);
					a11						= vfmaq_laneq_f64(a11, xv3_1, w11, 1);
					a21						= vfmaq_laneq_f64(a21, xv3_1, w21, 1);
					a31						= vfmaq_laneq_f64(a31, xv3_1, w31, 1);
					const float64x2_t xv3_2 = bf16_load_f64x2(xj + 28);
					a02						= vfmaq_laneq_f64(a02, xv3_2, w01, 1);
					a12						= vfmaq_laneq_f64(a12, xv3_2, w11, 1);
					a22						= vfmaq_laneq_f64(a22, xv3_2, w21, 1);
					a32						= vfmaq_laneq_f64(a32, xv3_2, w31, 1);
					const float64x2_t xv3_3 = bf16_load_f64x2(xj + 30);
					a03						= vfmaq_laneq_f64(a03, xv3_3, w01, 1);
					a13						= vfmaq_laneq_f64(a13, xv3_3, w11, 1);
					a23						= vfmaq_laneq_f64(a23, xv3_3, w21, 1);
					a33						= vfmaq_laneq_f64(a33, xv3_3, w31, 1);
				}
				for (; j < kc; j++) {
					const float64x2_t w0 = vdupq_n_f64((double)num_bits_f32((uint32_t)r0[j] << 16));
					const float64x2_t w1 = vdupq_n_f64((double)num_bits_f32((uint32_t)r1[j] << 16));
					const float64x2_t w2 = vdupq_n_f64((double)num_bits_f32((uint32_t)r2[j] << 16));
					const float64x2_t w3 = vdupq_n_f64((double)num_bits_f32((uint32_t)r3[j] << 16));
					const float64x2_t xv0 = bf16_load_f64x2(xt + ((size_t)j * TB) + 0);
					a00					  = vfmaq_f64(a00, xv0, w0);
					a10					  = vfmaq_f64(a10, xv0, w1);
					a20					  = vfmaq_f64(a20, xv0, w2);
					a30					  = vfmaq_f64(a30, xv0, w3);
					const float64x2_t xv1 = bf16_load_f64x2(xt + ((size_t)j * TB) + 2);
					a01					  = vfmaq_f64(a01, xv1, w0);
					a11					  = vfmaq_f64(a11, xv1, w1);
					a21					  = vfmaq_f64(a21, xv1, w2);
					a31					  = vfmaq_f64(a31, xv1, w3);
					const float64x2_t xv2 = bf16_load_f64x2(xt + ((size_t)j * TB) + 4);
					a02					  = vfmaq_f64(a02, xv2, w0);
					a12					  = vfmaq_f64(a12, xv2, w1);
					a22					  = vfmaq_f64(a22, xv2, w2);
					a32					  = vfmaq_f64(a32, xv2, w3);
					const float64x2_t xv3 = bf16_load_f64x2(xt + ((size_t)j * TB) + 6);
					a03					  = vfmaq_f64(a03, xv3, w0);
					a13					  = vfmaq_f64(a13, xv3, w1);
					a23					  = vfmaq_f64(a23, xv3, w2);
					a33					  = vfmaq_f64(a33, xv3, w3);
				}
				vst1q_f64(p0 + 0, a00);
				vst1q_f64(p0 + 2, a01);
				vst1q_f64(p0 + 4, a02);
				vst1q_f64(p0 + 6, a03);
				vst1q_f64(p1 + 0, a10);
				vst1q_f64(p1 + 2, a11);
				vst1q_f64(p1 + 4, a12);
				vst1q_f64(p1 + 6, a13);
				vst1q_f64(p2 + 0, a20);
				vst1q_f64(p2 + 2, a21);
				vst1q_f64(p2 + 4, a22);
				vst1q_f64(p2 + 6, a23);
				vst1q_f64(p3 + 0, a30);
				vst1q_f64(p3 + 2, a31);
				vst1q_f64(p3 + 4, a32);
				vst1q_f64(p3 + 6, a33);
			}
			for (; i < n; i++) {
				double		   *p0 = part + ((size_t)i * TB);
				float64x2_t		a0 = vld1q_f64(p0 + 0);
				float64x2_t		a1 = vld1q_f64(p0 + 2);
				float64x2_t		a2 = vld1q_f64(p0 + 4);
				float64x2_t		a3 = vld1q_f64(p0 + 6);
				const uint16_t *r  = wb + ((size_t)i * k) + kb;
				for (int j = 0; j < kc; j++) {
					const float64x2_t wv = vdupq_n_f64((double)num_bits_f32((uint32_t)r[j] << 16));
					a0 = vfmaq_f64(a0, bf16_load_f64x2(xt + ((size_t)j * TB) + 0), wv);
					a1 = vfmaq_f64(a1, bf16_load_f64x2(xt + ((size_t)j * TB) + 2), wv);
					a2 = vfmaq_f64(a2, bf16_load_f64x2(xt + ((size_t)j * TB) + 4), wv);
					a3 = vfmaq_f64(a3, bf16_load_f64x2(xt + ((size_t)j * TB) + 6), wv);
				}
				vst1q_f64(p0 + 0, a0);
				vst1q_f64(p0 + 2, a1);
				vst1q_f64(p0 + 4, a2);
				vst1q_f64(p0 + 6, a3);
			}
		}
		for (int i = 0; i < n; i++) {
			const double *p = part + ((size_t)i * TB);
			for (int t = 0; t < TB; t++)
				y[(size_t)(tb + t) * y_row_stride + i] = (float)p[t];
		}
	}
	for (; tb < m; tb++)
		matmul_bf16_f32(w, x + (size_t)tb * x_row_stride, y + (size_t)tb * y_row_stride, n, k);
}

static _Thread_local float *g_dense_xt;
static _Thread_local size_t g_dense_xt_cap;
static _Thread_local int	g_dense_xt_busy;

static float *dense_xt_acquire(size_t elems, int *owned) {
	if (!g_dense_xt_busy) {
		if (!g_dense_xt || g_dense_xt_cap < elems) {
			if (!tls_realloc((void **)&g_dense_xt, sizeof(float), (int)elems))
				return NULL;
			g_dense_xt_cap = elems;
			tlocal_register((void **)&g_dense_xt);
		}
		if (g_dense_xt && g_dense_xt_cap >= elems) {
			g_dense_xt_busy = 1;
			*owned			= 0;
			return g_dense_xt;
		}
	}
	*owned = 1;
	return xnew(float, elems);
}

static void dense_xt_release(float *p, int owned) {
	if (owned)
		xfree(p);
	else
		g_dense_xt_busy = 0;
}

static inline float f32_identity(float v) {
	return v;
}

#define DENSE_DOT_TILE 4
#define DENSE_DOT_ROWS 2

#define DENSE_LOAD4_F32(p, w0) *(w0) = vld1q_f32(p)

#define DENSE_LOAD4_F16(p, w0)                                                                     \
	do {                                                                                           \
		uint16x4_t b_ = vld1_u16(p);                                                               \
		*(w0)		  = vcvt_f32_f16(vreinterpret_f16_u16(b_));                                    \
	} while (0)

#define DENSE_LOAD4_BF16(p, w0)                                                                    \
	do {                                                                                           \
		uint16x4_t b_ = vld1_u16(p);                                                               \
		*(w0)		  = vreinterpretq_f32_u32(vshll_n_u16(b_, 16));                                \
	} while (0)

#define DEFINE_DENSE_DOT_BATCH(fn, single, warg, wtype, load4, to_f32, finish)                     \
	static void fn(warg w, const float *restrict x, float *restrict y, int n, int k, int m,        \
				   int x_row_stride, int y_row_stride) {                                           \
		const wtype *Wb = w;                                                                       \
		if (m < DENSE_DOT_TILE) {                                                                  \
			for (int t = 0; t < m; t++)                                                            \
				single(w, x + (size_t)t * x_row_stride, y + (size_t)t * y_row_stride, n, k);       \
			return;                                                                                \
		}                                                                                          \
		for (int tb = 0; tb < m; tb += DENSE_DOT_TILE) {                                           \
			int tc = MIN(DENSE_DOT_TILE, m - tb);                                                  \
			int ib = 0;                                                                            \
			for (; ib + DENSE_DOT_ROWS <= n; ib += DENSE_DOT_ROWS) {                               \
				const wtype *rows[DENSE_DOT_ROWS];                                                 \
				for (int r = 0; r < DENSE_DOT_ROWS; r++)                                           \
					rows[r] = Wb + (size_t)(ib + r) * k;                                           \
				float32x4_t acc[DENSE_DOT_ROWS][DENSE_DOT_TILE][4];                                \
				for (int r = 0; r < DENSE_DOT_ROWS; r++)                                           \
					for (int t = 0; t < DENSE_DOT_TILE; t++)                                       \
						for (int q = 0; q < 4; q++)                                                \
							acc[r][t][q] = vdupq_n_f32(0.0f);                                      \
				int j = 0;                                                                         \
				for (; j + 16 <= k; j += 16) {                                                     \
					float32x4_t xv[DENSE_DOT_TILE][4];                                             \
					for (int t = 0; t < tc; t++) {                                                 \
						const float *xp = x + (size_t)(tb + t) * x_row_stride;                     \
						for (int q = 0; q < 4; q++)                                                \
							xv[t][q] = vld1q_f32(xp + j + (4 * q));                                \
					}                                                                              \
					for (int r = 0; r < DENSE_DOT_ROWS; r++) {                                     \
						PREFETCH(rows[r] + j + PF_ELEMS(128));                                     \
						for (int q = 0; q < 4; q++) {                                              \
							float32x4_t wv;                                                        \
							load4(rows[r] + j + (4 * q), &wv);                                     \
							for (int t = 0; t < tc; t++)                                           \
								acc[r][t][q] = vfmaq_f32(acc[r][t][q], wv, xv[t][q]);              \
						}                                                                          \
					}                                                                              \
				}                                                                                  \
				for (int t = 0; t < tc; t++) {                                                     \
					const float *xp = x + (size_t)(tb + t) * x_row_stride;                         \
					for (int r = 0; r < DENSE_DOT_ROWS; r++) {                                     \
						y[(size_t)(tb + t) * y_row_stride + ib + r] =                              \
							finish(acc[r][t][0], acc[r][t][1], acc[r][t][2], acc[r][t][3], xp,     \
								   rows[r], j, k);                                                 \
					}                                                                              \
				}                                                                                  \
			}                                                                                      \
			for (; ib < n; ib++)                                                                   \
				for (int t = 0; t < tc; t++)                                                       \
					single(Wb + (size_t)ib * k, x + (size_t)(tb + t) * x_row_stride,               \
						   y + (size_t)(tb + t) * y_row_stride + ib, 1, k);                        \
		}                                                                                          \
	}

DEFINE_DENSE_DOT_BATCH(dense_f32_batch_generic, matmul_f32_f32, const float *restrict, float,
					   DENSE_LOAD4_F32, f32_identity, neon_dot16_finish)
DEFINE_DENSE_DOT_BATCH(dense_f16_batch_generic, matmul_f16_f32, const void *restrict, uint16_t,
					   DENSE_LOAD4_F16, f16_to_f32, neon_dot16_finish_f16)
DEFINE_DENSE_DOT_BATCH(dense_bf16_batch_generic, matmul_bf16_f32, const void *restrict, uint16_t,
					   DENSE_LOAD4_BF16, bf16_to_f32, neon_dot16_finish_bf16)
void matmul_bf16_f32_neon(const void *restrict w, const float *restrict x, float *restrict y, int n,
						  int k) {
	const uint16_t *Wb = w;
	if (!cpu_has_llc()) {
		for (int i = 0; i < n; i++) {
			const uint16_t *row = Wb + ((size_t)i * k);
			float32x4_t		a0	= vdupq_n_f32(0.0f);
			float32x4_t		a1	= a0;
			float32x4_t		a2	= a0;
			float32x4_t		a3	= a0;
			int				j	= 0;
			for (; j + 32 <= k; j += 32) {
				PREFETCH(row + j + 256);
				const uint16x8_t b0 = vld1q_u16(row + j);
				const uint16x8_t b1 = vld1q_u16(row + j + 8);
				const uint16x8_t b2 = vld1q_u16(row + j + 16);
				const uint16x8_t b3 = vld1q_u16(row + j + 24);
				a0 = vfmaq_f32(a0, vld1q_f32(x + j),
							   vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b0), 16)));
				a1 = vfmaq_f32(a1, vld1q_f32(x + j + 4),
							   vreinterpretq_f32_u32(vshll_high_n_u16(b0, 16)));
				a2 = vfmaq_f32(a2, vld1q_f32(x + j + 8),
							   vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b1), 16)));
				a3 = vfmaq_f32(a3, vld1q_f32(x + j + 12),
							   vreinterpretq_f32_u32(vshll_high_n_u16(b1, 16)));
				a0 = vfmaq_f32(a0, vld1q_f32(x + j + 16),
							   vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b2), 16)));
				a1 = vfmaq_f32(a1, vld1q_f32(x + j + 20),
							   vreinterpretq_f32_u32(vshll_high_n_u16(b2, 16)));
				a2 = vfmaq_f32(a2, vld1q_f32(x + j + 24),
							   vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b3), 16)));
				a3 = vfmaq_f32(a3, vld1q_f32(x + j + 28),
							   vreinterpretq_f32_u32(vshll_high_n_u16(b3, 16)));
			}
			for (; j + 16 <= k; j += 16) {
				PREFETCH(row + j + 256);
				const uint16x8_t b0 = vld1q_u16(row + j);
				const uint16x8_t b1 = vld1q_u16(row + j + 8);
				a0 = vfmaq_f32(a0, vld1q_f32(x + j),
							   vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b0), 16)));
				a1 = vfmaq_f32(a1, vld1q_f32(x + j + 4),
							   vreinterpretq_f32_u32(vshll_high_n_u16(b0, 16)));
				a2 = vfmaq_f32(a2, vld1q_f32(x + j + 8),
							   vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b1), 16)));
				a3 = vfmaq_f32(a3, vld1q_f32(x + j + 12),
							   vreinterpretq_f32_u32(vshll_high_n_u16(b1, 16)));
			}
			y[i] = neon_dot16_finish_bf16(a0, a1, a2, a3, x, row, j, k);
		}
		return;
	}
	const int mr = 4;
	int		  i	 = 0;
	for (; i + mr <= n; i += mr) {
		const uint16_t *rows[4];
		float32x4_t		acc[4][4];
		for (int r = 0; r < mr; r++) {
			rows[r] = Wb + ((size_t)(i + r) * k);
			for (int q = 0; q < 4; q++)
				acc[r][q] = vdupq_n_f32(0.0f);
		}
		int j = 0;
		for (; j + 16 <= k; j += 16) {
			PREFETCH(x + j + PF_ELEMS(128));
			float32x4_t xv[4];
			for (int q = 0; q < 4; q++)
				xv[q] = vld1q_f32(x + j + (4 * q));
			for (int r = 0; r < mr; r++) {
				PREFETCH(rows[r] + j + PF_ELEMS(128));
				uint16x8_t b0 = vld1q_u16(rows[r] + j);
				uint16x8_t b1 = vld1q_u16(rows[r] + j + 8);
				acc[r][0]	  = vfmaq_f32(acc[r][0], xv[0],
										  vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b0), 16)));
				acc[r][1] =
					vfmaq_f32(acc[r][1], xv[1], vreinterpretq_f32_u32(vshll_high_n_u16(b0, 16)));
				acc[r][2] = vfmaq_f32(acc[r][2], xv[2],
									  vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b1), 16)));
				acc[r][3] =
					vfmaq_f32(acc[r][3], xv[3], vreinterpretq_f32_u32(vshll_high_n_u16(b1, 16)));
			}
		}
		for (int r = 0; r < mr; r++)
			y[i + r] = neon_dot16_finish_bf16(acc[r][0], acc[r][1], acc[r][2], acc[r][3], x,
											  rows[r], j, k);
	}
	for (; i < n; i++)
		y[i] = dot16_bf16(x, Wb + ((size_t)i * k), k);
}
static inline __attribute__((always_inline)) void
bf16_dot4x8_step(const uint16_t *r0, const uint16_t *r1, const uint16_t *r2, const uint16_t *r3,
				 const double *xp, float64x2_t *acc01, float64x2_t *acc23) {
	const uint16x8_t w0 = vld1q_u16(r0);
	const uint16x8_t w1 = vld1q_u16(r1);
	const uint16x8_t w2 = vld1q_u16(r2);
	const uint16x8_t w3 = vld1q_u16(r3);
	const uint16x8_t a0 = vtrn1q_u16(w0, w1);
	const uint16x8_t a1 = vtrn2q_u16(w0, w1);
	const uint16x8_t b0 = vtrn1q_u16(w2, w3);
	const uint16x8_t b1 = vtrn2q_u16(w2, w3);
	const uint16x8_t t0 =
		vreinterpretq_u16_u32(vtrn1q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(b0)));
	const uint16x8_t t1 =
		vreinterpretq_u16_u32(vtrn1q_u32(vreinterpretq_u32_u16(a1), vreinterpretq_u32_u16(b1)));
	const uint16x8_t t2 =
		vreinterpretq_u16_u32(vtrn2q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(b0)));
	const uint16x8_t t3 =
		vreinterpretq_u16_u32(vtrn2q_u32(vreinterpretq_u32_u16(a1), vreinterpretq_u32_u16(b1)));
	const uint16x8_t tv[4] = {t0, t1, t2, t3};
	float64x2_t		 a = *acc01, b = *acc23;
	for (int q = 0; q < 4; q++) {
		const float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(tv[q]), 16));
		const float32x4_t f1 = vreinterpretq_f32_u32(vshll_high_n_u16(tv[q], 16));
		a					 = vfmaq_n_f64(a, vcvt_f64_f32(vget_low_f32(f0)), xp[q]);
		b					 = vfmaq_n_f64(b, vcvt_high_f64_f32(f0), xp[q]);
		a					 = vfmaq_n_f64(a, vcvt_f64_f32(vget_low_f32(f1)), xp[q + 4]);
		b					 = vfmaq_n_f64(b, vcvt_high_f64_f32(f1), xp[q + 4]);
	}
	*acc01 = a;
	*acc23 = b;
}

void matmul_bf16_f32(const void *restrict w, const float *restrict x, float *restrict y, int n,
					 int k) {
	static _Thread_local double *xbf  = NULL;
	static _Thread_local int	 xcap = 0;
	if (!xbf || xcap < k) {
		double *grown = xrealloc(xbf, (size_t)k * sizeof(double));
		if (!xbf)
			tlocal_register((void **)&xbf);
		xbf	 = grown;
		xcap = k;
	}
	for (int j = 0; j < k; j++) {
		uint16_t ah = num_f32_to_bf16_llama(x[j]);
		xbf[j]		= (double)num_bits_f32((uint32_t)ah << 16);
	}
	const uint16_t *wb = w;
	int				i  = 0;
	for (; i + 4 <= n; i += 4) {
		const uint16_t *p0	  = wb + ((size_t)(i + 0) * k);
		const uint16_t *p1	  = wb + ((size_t)(i + 1) * k);
		const uint16_t *p2	  = wb + ((size_t)(i + 2) * k);
		const uint16_t *p3	  = wb + ((size_t)(i + 3) * k);
		const double   *xp	  = xbf;
		float64x2_t		acc01 = vdupq_n_f64(0.0);
		float64x2_t		acc23 = vdupq_n_f64(0.0);
		int				j	  = 0;
		for (; j + 64 <= k; j += 64) {
			PREFETCH(p0 + PF_ELEMS(128));
			PREFETCH(p1 + PF_ELEMS(128));
			PREFETCH(p2 + PF_ELEMS(128));
			PREFETCH(p3 + PF_ELEMS(128));
			for (int jj = 0; jj < 64; jj += 8) {
				bf16_dot4x8_step(p0, p1, p2, p3, xp, &acc01, &acc23);
				p0 += 8;
				p1 += 8;
				p2 += 8;
				p3 += 8;
				xp += 8;
			}
		}
		for (; j + 8 <= k; j += 8) {
			bf16_dot4x8_step(p0, p1, p2, p3, xp, &acc01, &acc23);
			p0 += 8;
			p1 += 8;
			p2 += 8;
			p3 += 8;
			xp += 8;
		}
		double d[4];
		vst1q_f64(d, acc01);
		vst1q_f64(d + 2, acc23);
		for (; j < k; j++) {
			const float xv = (float)*xp++;
			const float p  = xv * num_bits_f32((uint32_t)*p0++ << 16);
			const float q  = xv * num_bits_f32((uint32_t)*p1++ << 16);
			const float r  = xv * num_bits_f32((uint32_t)*p2++ << 16);
			const float s  = xv * num_bits_f32((uint32_t)*p3++ << 16);
			d[0] += (double)p;
			d[1] += (double)q;
			d[2] += (double)r;
			d[3] += (double)s;
		}
		for (int r = 0; r < 4; r++)
			y[i + r] = (float)d[r];
	}
	for (; i < n; i++) {
		const uint16_t *r = wb + ((size_t)i * k);
		double			s = 0.0;
		for (int j = 0; j < k; j++) {
			const float p = (float)xbf[j] * num_bits_f32((uint32_t)r[j] << 16);
			s += (double)p;
		}
		y[i] = (float)s;
	}
}
#define F32_ROW_PREFETCH_FLOATS 128

void matmul_f32_f32(const float *restrict w, const float *restrict x, float *restrict y, int n,
					int k) {
	if (!cpu_has_llc()) {
		for (int i = 0; i < n; i++) {
			const float *row = w + ((size_t)i * k);
			float32x4_t	 a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
			int			 j = 0;
			for (; j + 32 <= k; j += 32) {
				__builtin_prefetch(row + j + F32_ROW_PREFETCH_FLOATS, 0, 3);
				__builtin_prefetch(row + j + F32_ROW_PREFETCH_FLOATS + 8, 0, 3);
				__builtin_prefetch(row + j + F32_ROW_PREFETCH_FLOATS + 16, 0, 3);
				__builtin_prefetch(row + j + F32_ROW_PREFETCH_FLOATS + 24, 0, 3);
				const float32x4_t w0 = vld1q_f32(row + j);
				const float32x4_t w1 = vld1q_f32(row + j + 4);
				const float32x4_t w2 = vld1q_f32(row + j + 8);
				const float32x4_t w3 = vld1q_f32(row + j + 12);
				const float32x4_t w4 = vld1q_f32(row + j + 16);
				const float32x4_t w5 = vld1q_f32(row + j + 20);
				const float32x4_t w6 = vld1q_f32(row + j + 24);
				const float32x4_t w7 = vld1q_f32(row + j + 28);
				a0					 = vfmaq_f32(a0, w0, vld1q_f32(x + j));
				a1					 = vfmaq_f32(a1, w1, vld1q_f32(x + j + 4));
				a2					 = vfmaq_f32(a2, w2, vld1q_f32(x + j + 8));
				a3					 = vfmaq_f32(a3, w3, vld1q_f32(x + j + 12));
				a0					 = vfmaq_f32(a0, w4, vld1q_f32(x + j + 16));
				a1					 = vfmaq_f32(a1, w5, vld1q_f32(x + j + 20));
				a2					 = vfmaq_f32(a2, w6, vld1q_f32(x + j + 24));
				a3					 = vfmaq_f32(a3, w7, vld1q_f32(x + j + 28));
			}
			for (; j + 16 <= k; j += 16) {
				PREFETCH(row + j + PF_ELEMS(128));
				a0 = vfmaq_f32(a0, vld1q_f32(row + j), vld1q_f32(x + j));
				a1 = vfmaq_f32(a1, vld1q_f32(row + j + 4), vld1q_f32(x + j + 4));
				a2 = vfmaq_f32(a2, vld1q_f32(row + j + 8), vld1q_f32(x + j + 8));
				a3 = vfmaq_f32(a3, vld1q_f32(row + j + 12), vld1q_f32(x + j + 12));
			}
			y[i] = neon_dot16_finish(a0, a1, a2, a3, row, x, j, k);
		}
		return;
	}

	const int mr = 4;
	int		  i	 = 0;
	for (; i + mr <= n; i += mr) {
		const float *rows[4];
		float32x4_t	 acc[4][4];
		for (int r = 0; r < mr; r++) {
			rows[r] = w + ((size_t)(i + r) * k);
			for (int q = 0; q < 4; q++)
				acc[r][q] = vdupq_n_f32(0.0f);
		}
		int j = 0;
		for (; j + 16 <= k; j += 16) {
			PREFETCH(x + j + PF_ELEMS(128));
			float32x4_t xv[4];
			for (int q = 0; q < 4; q++)
				xv[q] = vld1q_f32(x + j + (4 * q));
			for (int r = 0; r < mr; r++) {
				PREFETCH(rows[r] + j + PF_ELEMS(128));
				for (int q = 0; q < 4; q++)
					acc[r][q] = vfmaq_f32(acc[r][q], vld1q_f32(rows[r] + j + (4 * q)), xv[q]);
			}
		}
		for (int r = 0; r < mr; r++)
			y[i + r] =
				neon_dot16_finish(acc[r][0], acc[r][1], acc[r][2], acc[r][3], rows[r], x, j, k);
	}
	for (; i < n; i++)
		y[i] = dot_f32(w + ((size_t)i * k), x, k);
}

void matmul_f32_f32_repacked_batch(const float *restrict w, const float *restrict x,
								   float *restrict y, int n, int k, int m, int x_row_stride,
								   int y_row_stride) {
	matmul_f32_f32_batch(w, x, y, n, k, m, x_row_stride, y_row_stride);
}

void matmul_f16_f32_repacked_batch(const void *restrict w, const float *restrict x,
								   float *restrict y, int n, int k, int m, int x_row_stride,
								   int y_row_stride) {
	const int TB = 4;
	if (m < TB) {
		for (int t = 0; t < m; t++)
			matmul_f16_f32(w, x + (size_t)t * x_row_stride, y + (size_t)t * y_row_stride, n, k);
		return;
	}
	static _Thread_local float		 *xt   = NULL;
	static _Thread_local int		  xcap = 0;
	static _Thread_local float32x4_t *part = NULL;
	static _Thread_local size_t		  pcap = 0;
	size_t							  l1   = L1D_SIZE_BYTES ? L1D_SIZE_BYTES : 32768;
	int								  kt   = (int)((l1 / 2) / (TB * sizeof(float)));
	if (kt < 64)
		kt = 64;
	if (kt > 1024)
		kt = 1024;
	kt &= ~15;
	if (kt > k)
		kt = k & ~15;
	if (kt < 16)
		kt = 16;
	size_t xneed = (size_t)TB * (size_t)kt;
	if (!xt || (size_t)xcap < xneed) {
		float *grown = xrealloc(xt, xneed * sizeof(float));
		if (!xt)
			tlocal_register((void **)&xt);
		xt	 = grown;
		xcap = (int)xneed;
	}
	size_t pneed = (size_t)n * TB * 4;
	if (!part || pcap < pneed) {
		float32x4_t *grown = xrealloc(part, pneed * sizeof(float32x4_t));
		if (!part)
			tlocal_register((void **)&part);
		part = grown;
		pcap = pneed;
	}
	const uint16_t *Wb	  = w;
	const int		kfull = k & ~15;
	int				tb	  = 0;
	for (; tb + TB <= m; tb += TB) {
		const float *xp[TB];
		for (int t = 0; t < TB; t++)
			xp[t] = x + (size_t)(tb + t) * x_row_stride;
		memset(part, 0, pneed * sizeof(float32x4_t));
		for (int kb = 0; kb < kfull; kb += kt) {
			int kc = MIN(kt, kfull - kb);
			for (int j = 0; j < kc; j += 16)
				for (int t = 0; t < TB; t++)
					for (int q = 0; q < 4; q++)
						vst1q_f32(xt + ((((size_t)(j / 16) * TB) + t) * 16) + q * 4,
								  vld1q_f32(xp[t] + kb + j + q * 4));
			for (int i = 0; i < n; i++) {
				float32x4_t	   *p	= part + (((size_t)i * TB) * 4);
				float32x4_t		a00 = p[0], a01 = p[1], a02 = p[2], a03 = p[3];
				float32x4_t		a10 = p[4], a11 = p[5], a12 = p[6], a13 = p[7];
				float32x4_t		a20 = p[8], a21 = p[9], a22 = p[10], a23 = p[11];
				float32x4_t		a30 = p[12], a31 = p[13], a32 = p[14], a33 = p[15];
				const uint16_t *row = Wb + ((size_t)i * k) + kb;
				int				j	= 0;
				for (; j + 16 <= kc; j += 16) {
					if ((j & 31) == 0)
						PREFETCH(row + j + 128);
					const uint16x8_t  hb0 = vld1q_u16(row + j);
					const uint16x8_t  hb1 = vld1q_u16(row + j + 8);
					const float32x4_t w0  = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hb0)));
					const float32x4_t w1  = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hb0)));
					const float32x4_t w2  = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(hb1)));
					const float32x4_t w3  = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(hb1)));
					const float		 *xbase = xt + (size_t)(j / 16) * TB * 16;
					const float32x4_t x00	= vld1q_f32(xbase + 0);
					const float32x4_t x01	= vld1q_f32(xbase + 4);
					const float32x4_t x02	= vld1q_f32(xbase + 8);
					const float32x4_t x03	= vld1q_f32(xbase + 12);
					const float32x4_t x10	= vld1q_f32(xbase + 16);
					const float32x4_t x11	= vld1q_f32(xbase + 20);
					const float32x4_t x12	= vld1q_f32(xbase + 24);
					const float32x4_t x13	= vld1q_f32(xbase + 28);
					const float32x4_t x20	= vld1q_f32(xbase + 32);
					const float32x4_t x21	= vld1q_f32(xbase + 36);
					const float32x4_t x22	= vld1q_f32(xbase + 40);
					const float32x4_t x23	= vld1q_f32(xbase + 44);
					const float32x4_t x30	= vld1q_f32(xbase + 48);
					const float32x4_t x31	= vld1q_f32(xbase + 52);
					const float32x4_t x32	= vld1q_f32(xbase + 56);
					const float32x4_t x33	= vld1q_f32(xbase + 60);
					a00						= vfmaq_f32(a00, w0, x00);
					a01						= vfmaq_f32(a01, w1, x01);
					a02						= vfmaq_f32(a02, w2, x02);
					a03						= vfmaq_f32(a03, w3, x03);
					a10						= vfmaq_f32(a10, w0, x10);
					a11						= vfmaq_f32(a11, w1, x11);
					a12						= vfmaq_f32(a12, w2, x12);
					a13						= vfmaq_f32(a13, w3, x13);
					a20						= vfmaq_f32(a20, w0, x20);
					a21						= vfmaq_f32(a21, w1, x21);
					a22						= vfmaq_f32(a22, w2, x22);
					a23						= vfmaq_f32(a23, w3, x23);
					a30						= vfmaq_f32(a30, w0, x30);
					a31						= vfmaq_f32(a31, w1, x31);
					a32						= vfmaq_f32(a32, w2, x32);
					a33						= vfmaq_f32(a33, w3, x33);
				}
				p[0]  = a00;
				p[1]  = a01;
				p[2]  = a02;
				p[3]  = a03;
				p[4]  = a10;
				p[5]  = a11;
				p[6]  = a12;
				p[7]  = a13;
				p[8]  = a20;
				p[9]  = a21;
				p[10] = a22;
				p[11] = a23;
				p[12] = a30;
				p[13] = a31;
				p[14] = a32;
				p[15] = a33;
			}
		}
		for (int i = 0; i < n; i++) {
			const float32x4_t *p   = part + (((size_t)i * TB) * 4);
			const uint16_t	  *row = Wb + ((size_t)i * k);
			for (int t = 0; t < TB; t++) {
				const int q0						   = t * 4;
				y[(size_t)(tb + t) * y_row_stride + i] = neon_dot16_finish_f16(
					p[q0 + 0], p[q0 + 1], p[q0 + 2], p[q0 + 3], xp[t], row, kfull, k);
			}
		}
	}
	for (; tb < m; tb++)
		matmul_f16_f32(w, x + (size_t)tb * x_row_stride, y + (size_t)tb * y_row_stride, n, k);
}

void matmul_bf16_f32_repacked_batch(const void *restrict w, const float *restrict x,
									float *restrict y, int n, int k, int m, int x_row_stride,
									int y_row_stride) {
	matmul_bf16_f32_batch(w, x, y, n, k, m, x_row_stride, y_row_stride);
}

static inline __attribute__((always_inline)) float
dot_f32_impl(const float *restrict a, const float *restrict b, int n, int prefetch) {
	float32x4_t acc0 = vdupq_n_f32(0.0f);
	float32x4_t acc1 = vdupq_n_f32(0.0f);
	float32x4_t acc2 = vdupq_n_f32(0.0f);
	float32x4_t acc3 = vdupq_n_f32(0.0f);
	int			i	 = 0;
	for (; i + 16 <= n; i += 16) {
		if (prefetch) {
			PREFETCH(a + i + 64);
			PREFETCH(b + i + 64);
		}
		acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
		acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
		acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
		acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
	}
	return neon_dot16_finish(acc0, acc1, acc2, acc3, a, b, i, n);
}

float dot_f32(const float *restrict a, const float *restrict b, int n) {
	return dot_f32_impl(a, b, n, 1);
}

void rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
	double		ss		= rmsnorm_sum_sq_neon(x, n);
	float		scale	= num_rms_scale(ss, n, eps);
	float32x4_t scale_v = vdupq_n_f32(scale);
	int			i		= 0;
	for (; i + 16 <= n; i += 16) {
		float32x4_t x0 = vld1q_f32(x + i);
		float32x4_t x1 = vld1q_f32(x + i + 4);
		float32x4_t x2 = vld1q_f32(x + i + 8);
		float32x4_t x3 = vld1q_f32(x + i + 12);
		vst1q_f32(y + i, vmulq_f32(vmulq_f32(x0, scale_v), vld1q_f32(w + i)));
		vst1q_f32(y + i + 4, vmulq_f32(vmulq_f32(x1, scale_v), vld1q_f32(w + i + 4)));
		vst1q_f32(y + i + 8, vmulq_f32(vmulq_f32(x2, scale_v), vld1q_f32(w + i + 8)));
		vst1q_f32(y + i + 12, vmulq_f32(vmulq_f32(x3, scale_v), vld1q_f32(w + i + 12)));
	}
	for (; i + 4 <= n; i += 4) {
		float32x4_t x0 = vld1q_f32(x + i);
		vst1q_f32(y + i, vmulq_f32(vmulq_f32(x0, scale_v), vld1q_f32(w + i)));
	}
	for (; i < n; i++)
		y[i] = x[i] * scale * w[i];
}

void rmsnorm_noweight(const float *x, float *y, int n, float eps) {
	double		ss		= rmsnorm_sum_sq_neon(x, n);
	float		scale	= num_rms_scale(ss, n, eps);
	float32x4_t scale_v = vdupq_n_f32(scale);
	int			i		= 0;
	for (; i + 16 <= n; i += 16) {
		vst1q_f32(y + i, vmulq_f32(vld1q_f32(x + i), scale_v));
		vst1q_f32(y + i + 4, vmulq_f32(vld1q_f32(x + i + 4), scale_v));
		vst1q_f32(y + i + 8, vmulq_f32(vld1q_f32(x + i + 8), scale_v));
		vst1q_f32(y + i + 12, vmulq_f32(vld1q_f32(x + i + 12), scale_v));
	}
	for (; i + 4 <= n; i += 4)
		vst1q_f32(y + i, vmulq_f32(vld1q_f32(x + i), scale_v));
	for (; i < n; i++)
		y[i] = x[i] * scale;
}

void rmsnorm_per_head(const float *x, const float *w, float *y, int n_heads, int head_dim,
					  float eps) {
	for (int h = 0; h < n_heads; h++) {
		const float *xh		 = x + ((size_t)h * head_dim);
		float		*yh		 = y + ((size_t)h * head_dim);
		double		 ss		 = rmsnorm_sum_sq_neon(xh, head_dim);
		float		 scale	 = num_rms_scale(ss, head_dim, eps);
		float32x4_t	 scale_v = vdupq_n_f32(scale);
		int			 j		 = 0;
		for (; j + 16 <= head_dim; j += 16) {
			float32x4_t x0 = vld1q_f32(xh + j);
			float32x4_t x1 = vld1q_f32(xh + j + 4);
			float32x4_t x2 = vld1q_f32(xh + j + 8);
			float32x4_t x3 = vld1q_f32(xh + j + 12);
			vst1q_f32(yh + j, vmulq_f32(vmulq_f32(x0, scale_v), vld1q_f32(w + j)));
			vst1q_f32(yh + j + 4, vmulq_f32(vmulq_f32(x1, scale_v), vld1q_f32(w + j + 4)));
			vst1q_f32(yh + j + 8, vmulq_f32(vmulq_f32(x2, scale_v), vld1q_f32(w + j + 8)));
			vst1q_f32(yh + j + 12, vmulq_f32(vmulq_f32(x3, scale_v), vld1q_f32(w + j + 12)));
		}
		for (; j + 4 <= head_dim; j += 4) {
			float32x4_t x0 = vld1q_f32(xh + j);
			vst1q_f32(yh + j, vmulq_f32(vmulq_f32(x0, scale_v), vld1q_f32(w + j)));
		}
		for (; j < head_dim; j++)
			yh[j] = xh[j] * scale * w[j];
	}
}

float softmax_masked(float *restrict scores, int n_valid) {
	if (n_valid <= 0)
		return 0.0f;
	float32x4_t mx_v = vdupq_n_f32(-INFINITY);
	int			i	 = 0;
	for (; i + 16 <= n_valid; i += 16) {
		mx_v = vmaxq_f32(mx_v, vld1q_f32(scores + i));
		mx_v = vmaxq_f32(mx_v, vld1q_f32(scores + i + 4));
		mx_v = vmaxq_f32(mx_v, vld1q_f32(scores + i + 8));
		mx_v = vmaxq_f32(mx_v, vld1q_f32(scores + i + 12));
	}
	for (; i + 4 <= n_valid; i += 4)
		mx_v = vmaxq_f32(mx_v, vld1q_f32(scores + i));
	float mx = vmaxvq_f32(mx_v);
	for (; i < n_valid; i++)
		if (scores[i] > mx)
			mx = scores[i];

	float32x4_t mx_vec = vdupq_n_f32(mx);
	float64x2_t acc0   = vdupq_n_f64(0.0);
	float64x2_t acc1   = vdupq_n_f64(0.0);
	i				   = 0;
	for (; i + 16 <= n_valid; i += 16) {
		float32x4_t e0 = vexpq_f32(vsubq_f32(vld1q_f32(scores + i), mx_vec));
		float32x4_t e1 = vexpq_f32(vsubq_f32(vld1q_f32(scores + i + 4), mx_vec));
		float32x4_t e2 = vexpq_f32(vsubq_f32(vld1q_f32(scores + i + 8), mx_vec));
		float32x4_t e3 = vexpq_f32(vsubq_f32(vld1q_f32(scores + i + 12), mx_vec));
		vst1q_f32(scores + i, e0);
		vst1q_f32(scores + i + 4, e1);
		vst1q_f32(scores + i + 8, e2);
		vst1q_f32(scores + i + 12, e3);
		acc0 = vaddq_f64(acc0, vcvt_f64_f32(vget_low_f32(e0)));
		acc1 = vaddq_f64(acc1, vcvt_high_f64_f32(e0));
		acc0 = vaddq_f64(acc0, vcvt_f64_f32(vget_low_f32(e1)));
		acc1 = vaddq_f64(acc1, vcvt_high_f64_f32(e1));
		acc0 = vaddq_f64(acc0, vcvt_f64_f32(vget_low_f32(e2)));
		acc1 = vaddq_f64(acc1, vcvt_high_f64_f32(e2));
		acc0 = vaddq_f64(acc0, vcvt_f64_f32(vget_low_f32(e3)));
		acc1 = vaddq_f64(acc1, vcvt_high_f64_f32(e3));
	}
	for (; i + 4 <= n_valid; i += 4) {
		float32x4_t e0 = vexpq_f32(vsubq_f32(vld1q_f32(scores + i), mx_vec));
		vst1q_f32(scores + i, e0);
		acc0 = vaddq_f64(acc0, vcvt_f64_f32(vget_low_f32(e0)));
		acc1 = vaddq_f64(acc1, vcvt_high_f64_f32(e0));
	}
	double sum = vaddvq_f64(vaddq_f64(acc0, acc1));
	for (; i < n_valid; i++) {
		scores[i] = num_expf(scores[i] - mx);
		sum += (double)scores[i];
	}
	return sum == 0.0 ? 0.0f : (float)(1.0 / sum);
}

void moe_activate_silu(float *restrict act, const float *restrict gate, const float *restrict up,
					   int n, float gs, float us) {
	float32x4_t gs_v = vdupq_n_f32(gs);
	float32x4_t us_v = vdupq_n_f32(us);
	int			i	 = 0;
	for (; i + 16 <= n; i += 16) {
		float32x4_t g0 = vmulq_f32(vld1q_f32(gate + i), gs_v);
		float32x4_t g1 = vmulq_f32(vld1q_f32(gate + i + 4), gs_v);
		float32x4_t g2 = vmulq_f32(vld1q_f32(gate + i + 8), gs_v);
		float32x4_t g3 = vmulq_f32(vld1q_f32(gate + i + 12), gs_v);
		float32x4_t u0 = vmulq_f32(vld1q_f32(up + i), us_v);
		float32x4_t u1 = vmulq_f32(vld1q_f32(up + i + 4), us_v);
		float32x4_t u2 = vmulq_f32(vld1q_f32(up + i + 8), us_v);
		float32x4_t u3 = vmulq_f32(vld1q_f32(up + i + 12), us_v);
		vst1q_f32(act + i, silu_mul_vec4(g0, u0));
		vst1q_f32(act + i + 4, silu_mul_vec4(g1, u1));
		vst1q_f32(act + i + 8, silu_mul_vec4(g2, u2));
		vst1q_f32(act + i + 12, silu_mul_vec4(g3, u3));
	}
	for (; i + 4 <= n; i += 4) {
		float32x4_t g = vmulq_f32(vld1q_f32(gate + i), gs_v);
		float32x4_t u = vmulq_f32(vld1q_f32(up + i), us_v);
		vst1q_f32(act + i, silu_mul_vec4(g, u));
	}
	for (; i < n; i++)
		act[i] = num_silu(gate[i] * gs) * (up[i] * us);
}

void moe_activate_gelu(float *restrict act, const float *restrict gate, const float *restrict up,
					   int n, float gs, float us) {
	float32x4_t gs_v = vdupq_n_f32(gs);
	float32x4_t us_v = vdupq_n_f32(us);
	int			i	 = 0;
	for (; i + 16 <= n; i += 16) {
		float32x4_t g0 = vmulq_f32(vld1q_f32(gate + i), gs_v);
		float32x4_t g1 = vmulq_f32(vld1q_f32(gate + i + 4), gs_v);
		float32x4_t g2 = vmulq_f32(vld1q_f32(gate + i + 8), gs_v);
		float32x4_t g3 = vmulq_f32(vld1q_f32(gate + i + 12), gs_v);
		float32x4_t u0 = vmulq_f32(vld1q_f32(up + i), us_v);
		float32x4_t u1 = vmulq_f32(vld1q_f32(up + i + 4), us_v);
		float32x4_t u2 = vmulq_f32(vld1q_f32(up + i + 8), us_v);
		float32x4_t u3 = vmulq_f32(vld1q_f32(up + i + 12), us_v);
		vst1q_f32(act + i, gelu_mul_vec4(g0, u0));
		vst1q_f32(act + i + 4, gelu_mul_vec4(g1, u1));
		vst1q_f32(act + i + 8, gelu_mul_vec4(g2, u2));
		vst1q_f32(act + i + 12, gelu_mul_vec4(g3, u3));
	}
	for (; i + 4 <= n; i += 4) {
		float32x4_t g = vmulq_f32(vld1q_f32(gate + i), gs_v);
		float32x4_t u = vmulq_f32(vld1q_f32(up + i), us_v);
		vst1q_f32(act + i, gelu_mul_vec4(g, u));
	}
	for (; i < n; i++)
		act[i] = num_gelu_tanh(gate[i] * gs) * (up[i] * us);
}

static inline int32x4_t qk_reduce4_rows(int32x4_t a, int32x4_t b, int32x4_t c, int32x4_t d) {
	return vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
}

#if defined(__ARM_FEATURE_DOTPROD)
typedef int32x4_t qk_acc;

static inline qk_acc qk_acc_zero(void) {
	return vdupq_n_s32(0);
}

static inline qk_acc qk_acc_dot(qk_acc acc, int8x16_t w, int8x16_t x) {
	return vdotq_s32(acc, w, x);
}

static inline int32x4_t qk_acc_sum(qk_acc acc) {
	return acc;
}

static inline int32x4_t qk_acc_columns(const qk_acc acc[4]) {
	return vpaddq_s32(vpaddq_s32(acc[0], acc[1]), vpaddq_s32(acc[2], acc[3]));
}
#else
typedef int16x8_t qk_acc;

static inline qk_acc qk_acc_zero(void) {
	return vdupq_n_s16(0);
}

static inline qk_acc qk_acc_dot(qk_acc acc, int8x16_t w, int8x16_t x) {
	acc = vmlal_s8(acc, vget_low_s8(w), vget_low_s8(x));
	return vmlal_s8(acc, vget_high_s8(w), vget_high_s8(x));
}

static inline int32x4_t qk_acc_sum(qk_acc acc) {
	return vpaddlq_s16(acc);
}

static inline int32x4_t qk_acc_columns(const qk_acc acc[4]) {
	return vpaddq_s32(vpaddlq_s16(vpaddq_s16(acc[0], acc[1])),
					  vpaddlq_s16(vpaddq_s16(acc[2], acc[3])));
}
#endif

static void matmul_q4_k_repacked_q8_k_qonly_f32_vec_single(const void *w,
														   const q8_k_block *restrict xq,
														   float *restrict y, int n, int k) {
	int				 blocks_per_row = k / 256;
	const uint8_t	*Wb				= w;
	const uint8x16_t lo_mask		= vdupq_n_u8(0x0F);
	int				 i				= 0;

	for (; i + MR <= n;) {
		int			   ng	  = (i + 2 * MR <= n) ? 2 : 1;
		const uint8_t *group0 = (const uint8_t *)Wb + ((size_t)(i / Q4_K_REPACKED_ROWS)) *
														  blocks_per_row *
														  Q4_K_REPACKED_GROUP_BYTES;
		float32x4_t	   acc[2][2];
		acc[0][0] = vdupq_n_f32(0.0f);
		acc[0][1] = vdupq_n_f32(0.0f);
		acc[1][0] = vdupq_n_f32(0.0f);
		acc[1][1] = vdupq_n_f32(0.0f);

		for (int bi = 0; bi < blocks_per_row; bi++) {
			if (bi + 1 < blocks_per_row) {
				prefetch_range(
					(const char *)(group0 + ((size_t)(bi + 1) * Q4_K_REPACKED_GROUP_BYTES)),
					Q4_K_REPACKED_GROUP_BYTES, 3, 64);
				if (ng > 1)
					prefetch_range(
						(const char *)(group0 + (size_t)blocks_per_row * Q4_K_REPACKED_GROUP_BYTES +
									   ((size_t)(bi + 1) * Q4_K_REPACKED_GROUP_BYTES)),
						Q4_K_REPACKED_GROUP_BYTES, 3, 64);
				prefetch_range((const char *)&xq[bi + 1], sizeof(q8_k_block), 3, 64);
			}
			const q8_k_block *restrict xb = &xq[bi];
			const float xd				  = xb->d;
			float32x4_t xd_v			  = vdupq_n_f32(xd);
			const int8_t *restrict xq8	  = xb->qs;
			const int16_t *restrict bs	  = xb->bsums;

			int16_t bsum_pre[8];
			vst1q_s16(bsum_pre, vpaddq_s16(vld1q_s16(bs), vld1q_s16(bs + 8)));

			int8x16_t xq_cache[4][2][2];
			for (int g = 0; g < 4; g++) {
				const int8_t *xq0 = xq8 + (g * 64);
				const int8_t *xq1 = xq8 + (g * 64) + 32;
				for (int half = 0; half < 2; half++) {
					xq_cache[g][half][0] = vld1q_s8(xq0 + half * 16);
					xq_cache[g][half][1] = vld1q_s8(xq1 + half * 16);
				}
			}

			for (int gg = 0; gg < ng; gg++) {
				const uint8_t *restrict dblk =
					group0 + ((size_t)gg * blocks_per_row * Q4_K_REPACKED_GROUP_BYTES) +
					((size_t)bi * Q4_K_REPACKED_GROUP_BYTES);
				if (gg + 1 < ng)
					PREFETCH(group0 +
							 ((size_t)(gg + 1) * blocks_per_row * Q4_K_REPACKED_GROUP_BYTES) +
							 ((size_t)bi * Q4_K_REPACKED_GROUP_BYTES));
				const uint16_t *restrict ds = (const uint16_t *)(dblk + Q4_K_REPACKED_OFF_D);
				const uint16_t *restrict ms = (const uint16_t *)(dblk + Q4_K_REPACKED_OFF_DMIN);

				int32_t		summ_lane[MR] = {0};
				uint16x8_t	dv_all		  = vld1q_u16(ds);
				uint16x8_t	dm_all		  = vld1q_u16(ms);
				float32x4_t d_wv[2], dm_wv[2];

				d_wv[0]	 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(dv_all)));
				d_wv[1]	 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(dv_all)));
				dm_wv[0] = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(dm_all)));
				dm_wv[1] = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(dm_all)));

				const float32x4_t d0v = vmulq_f32(xd_v, d_wv[0]);
				const float32x4_t d1v = vmulq_f32(xd_v, d_wv[1]);
				uint8_t			  row_s[MR][8], row_m[MR][8];
				for (int r = 0; r < MR; r++)
					q4_k_decode_scales(dblk + Q4_K_REPACKED_OFF_SE + (size_t)r * 12, row_s[r],
									   row_m[r]);
				for (int g = 0; g < 4; g++) {
					const int8x16_t xg0_0 = xq_cache[g][0][0];
					const int8x16_t xg1_0 = xq_cache[g][0][1];
					const int8x16_t xg0_1 = xq_cache[g][1][0];
					const int8x16_t xg1_1 = xq_cache[g][1][1];
					for (int r0 = 0; r0 < MR; r0 += 4) {
						int32x4_t dc[4];
						for (int rr = 0; rr < 4; rr++) {
							const int r = r0 + rr;
							const uint8_t *restrict qbytes =
								dblk + Q4_K_REPACKED_OFF_QS + ((size_t)r * 128);
							const uint8_t s0b		   = row_s[r][2 * g];
							const uint8_t m0b		   = row_m[r][2 * g];
							const uint8_t s1b		   = row_s[r][2 * g + 1];
							const uint8_t m1b		   = row_m[r][2 * g + 1];
							const uint8_t *restrict qg = qbytes + (g * 32);
							int32x4_t d0			   = vdupq_n_s32(0);
							int32x4_t d1			   = vdupq_n_s32(0);
							for (int half = 0; half < 2; half++) {
								uint8x16_t qg_v	 = vld1q_u8(qg + half * 16);
								uint8x16_t lo_u	 = vandq_u8(qg_v, lo_mask);
								uint8x16_t hi_u	 = vshrq_n_u8(qg_v, 4);
								int8x16_t  xq0_v = half ? xg0_1 : xg0_0;
								int8x16_t  xq1_v = half ? xg1_1 : xg1_0;
#if defined(__ARM_FEATURE_DOTPROD)
								int8x16_t lo = vreinterpretq_s8_u8(lo_u);
								int8x16_t hi = vreinterpretq_s8_u8(hi_u);
								d0			 = vdotq_s32(d0, lo, xq0_v);
								d1			 = vdotq_s32(d1, hi, xq1_v);
#else
								int8x16_t lo	= vreinterpretq_s8_u8(lo_u);
								int8x16_t hi	= vreinterpretq_s8_u8(hi_u);
								int16x8_t p0_lo = vmull_s8(vget_low_s8(lo), vget_low_s8(xq0_v));
								int16x8_t p0_hi = vmull_s8(vget_high_s8(lo), vget_high_s8(xq0_v));
								int16x8_t p1_lo = vmull_s8(vget_low_s8(hi), vget_low_s8(xq1_v));
								int16x8_t p1_hi = vmull_s8(vget_high_s8(hi), vget_high_s8(xq1_v));
								d0				= vpadalq_s16(d0, p0_lo);
								d0				= vpadalq_s16(d0, p0_hi);
								d1				= vpadalq_s16(d1, p1_lo);
								d1				= vpadalq_s16(d1, p1_hi);
#endif
							}
							dc[rr] = vmlaq_n_s32(vmulq_n_s32(d0, (int32_t)s0b), d1, (int32_t)s1b);
							summ_lane[r] += (int32_t)m0b * bsum_pre[g * 2] +
											(int32_t)m1b * bsum_pre[(g * 2) + 1];
						}
						int32x4_t sumi = qk_reduce4_rows(dc[0], dc[1], dc[2], dc[3]);
						if (r0 == 0)
							acc[gg][0] = vfmaq_f32(acc[gg][0], d0v, vcvtq_f32_s32(sumi));
						else
							acc[gg][1] = vfmaq_f32(acc[gg][1], d1v, vcvtq_f32_s32(sumi));
					}
				}
				int32x4_t	summ0 = vld1q_s32(summ_lane);
				int32x4_t	summ1 = vld1q_s32(summ_lane + 4);
				float32x4_t dm0v  = vmulq_f32(xd_v, dm_wv[0]);
				float32x4_t dm1v  = vmulq_f32(xd_v, dm_wv[1]);
				acc[gg][0]		  = vsubq_f32(acc[gg][0], vmulq_f32(vcvtq_f32_s32(summ0), dm0v));
				acc[gg][1]		  = vsubq_f32(acc[gg][1], vmulq_f32(vcvtq_f32_s32(summ1), dm1v));
			}
		}

		for (int gg = 0; gg < ng; gg++) {
			vst1q_f32(y + i + gg * MR, acc[gg][0]);
			vst1q_f32(y + i + gg * MR + 4, acc[gg][1]);
		}
		i += ng * MR;
	}

	for (; i < n; i++) {
		const uint8_t *group = (const uint8_t *)Wb + ((size_t)(i / Q4_K_REPACKED_ROWS)) *
														 blocks_per_row * Q4_K_REPACKED_GROUP_BYTES;
		const int	   slot	 = i % Q4_K_REPACKED_ROWS;
		float		   sumf	 = 0.0f;

		for (int bi = 0; bi < blocks_per_row; bi++) {
			const uint8_t *dblk = group + ((size_t)bi * Q4_K_REPACKED_GROUP_BYTES);
			const float	   d =
				f16_to_f32_fast(*(const uint16_t *)(dblk + Q4_K_REPACKED_OFF_D + (size_t)slot * 2));
			const float dmin = f16_to_f32_fast(
				*(const uint16_t *)(dblk + Q4_K_REPACKED_OFF_DMIN + (size_t)slot * 2));
			const uint8_t *restrict qbytes = dblk + Q4_K_REPACKED_OFF_QS + ((size_t)slot * 128);
			const uint8_t *restrict sc	   = dblk + Q4_K_REPACKED_OFF_SE + ((size_t)slot * 12);

			const q8_k_block *restrict xb = &xq[bi];
			const int8_t *restrict xq8	  = xb->qs;
			const int16_t *restrict bs	  = xb->bsums;

			int32_t summ = 0;
			int		ib	 = 0;
			float	df	 = xb->d * d;
			for (int g = 0; g < 4; g++) {
				uint8_t s0, m0, s1, m1;
				get_scale_min_k4(2 * g, sc, &s0, &m0);
				get_scale_min_k4((2 * g) + 1, sc, &s1, &m1);
				const uint8_t *restrict qg = qbytes + (g * 32);
				int32_t dot0 = 0, dot1 = 0;
				for (int l = 0; l < 32; l++) {
					dot0 += (int32_t)(qg[l] & 0xF) * (int32_t)xq8[g * 64 + l];
					dot1 += (int32_t)(qg[l] >> 4) * (int32_t)xq8[g * 64 + 32 + l];
				}
				sumf = fmaf(df, (float)((s0 * dot0) + (s1 * dot1)), sumf);
				summ += m0 * (int)(bs[ib] + bs[ib + 1]);
				ib += 2;
				summ += m1 * (int)(bs[ib] + bs[ib + 1]);
				ib += 2;
			}
			float dmin_x = xb->d * dmin;
			float prod	 = (float)summ * dmin_x;
			__asm__ volatile("" : "+w"(prod));
			sumf = sumf - prod;
		}
		y[i] = sumf;
	}
}

static inline int32x4_t reduce_lanes2(int32x4_t a, int32x4_t b) {
	int32x4_t t = vpaddq_s32(a, b);
	return vpaddq_s32(t, t);
}

#define NR 4
static void matmul_q4_k_repacked_q8_k_qonly_f32_vec(const void *w, const q8_k_block *restrict xq,
													size_t xq_row_stride_blocks, float *restrict y,
													int y_row_stride, int n, int k, int m) {
	int			   blocks_per_row = k / 256;
	const uint8_t *Wb			  = w;
	int			   i			  = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *group = (const uint8_t *)Wb + ((size_t)(i / Q4_K_REPACKED_ROWS)) *
														 blocks_per_row * Q4_K_REPACKED_GROUP_BYTES;

		static _Thread_local int32_t (*m_lo_cache)[MR][4] = NULL;
		static _Thread_local int32_t (*m_hi_cache)[MR][4] = NULL;
		static _Thread_local int32_t (*s_lo_cache)[MR][4] = NULL;
		static _Thread_local int32_t (*s_hi_cache)[MR][4] = NULL;
		static _Thread_local float (*d_w_cache)[MR]		  = NULL;
		static _Thread_local float (*dmin_w_cache)[MR]	  = NULL;
		static _Thread_local int cache_cap				  = 0;

		if (!a64_cache_reserve(&cache_cap, blocks_per_row,
							   A64_CACHE_SLOTS({(void **)&s_lo_cache, sizeof(*s_lo_cache)},
											   {(void **)&s_hi_cache, sizeof(*s_hi_cache)},
											   {(void **)&m_lo_cache, sizeof(*m_lo_cache)},
											   {(void **)&m_hi_cache, sizeof(*m_hi_cache)},
											   {(void **)&d_w_cache, sizeof(*d_w_cache)},
											   {(void **)&dmin_w_cache, sizeof(*dmin_w_cache)}))) {
			for (int t = 0; t < m; t++)
				matmul_q4_k_repacked_q8_k_qonly_f32_vec_single(
					group, xq + ((size_t)t * xq_row_stride_blocks),
					y + ((size_t)t * y_row_stride) + i, Q4_K_REPACKED_ROWS, k);
			continue;
		}

		for (int bi = 0; bi < blocks_per_row; bi++) {
			__builtin_prefetch(group + ((size_t)(bi + 1)) * Q4_K_REPACKED_GROUP_BYTES, 0, 1);

			const uint8_t *restrict dblk = group + ((size_t)bi * Q4_K_REPACKED_GROUP_BYTES);
			const uint16_t *restrict ds	 = (const uint16_t *)(dblk + Q4_K_REPACKED_OFF_D);
			const uint16_t *restrict ms	 = (const uint16_t *)(dblk + Q4_K_REPACKED_OFF_DMIN);

			uint16x8_t	dv_all = vld1q_u16(ds);
			uint16x8_t	dm_all = vld1q_u16(ms);
			float32x4_t dv_lo  = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(dv_all)));
			float32x4_t dv_hi  = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(dv_all)));
			float32x4_t dm_lo  = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(dm_all)));
			float32x4_t dm_hi  = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(dm_all)));
			vst1q_f32(&d_w_cache[bi][0], dv_lo);
			vst1q_f32(&d_w_cache[bi][4], dv_hi);
			vst1q_f32(&dmin_w_cache[bi][0], dm_lo);
			vst1q_f32(&dmin_w_cache[bi][4], dm_hi);
			for (int r = 0; r < MR; r++) {
				const uint8_t *restrict se = dblk + Q4_K_REPACKED_OFF_SE + ((size_t)r * 12);
				int is					   = 0;
				for (int g = 0; g < 4; g++) {
					uint8_t s0b, m0b, s1b, m1b;
					get_scale_min_k4(is, se, &s0b, &m0b);
					get_scale_min_k4(is + 1, se, &s1b, &m1b);
					s_lo_cache[bi][r][g] = (int32_t)s0b;
					m_lo_cache[bi][r][g] = (int32_t)m0b;
					s_hi_cache[bi][r][g] = (int32_t)s1b;
					m_hi_cache[bi][r][g] = (int32_t)m1b;
					is += 2;
				}
			}
		}

		int t = 0;
		for (; t + NR <= m; t += NR) {
			const q8_k_block *xrow[NR];
			for (int c = 0; c < NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int rp = 0; rp < MR; rp += 2) {
				float32x4_t acc0 = vdupq_n_f32(0.0f);
				float32x4_t acc1 = vdupq_n_f32(0.0f);

				for (int bi = 0; bi < blocks_per_row; bi++) {
					if (bi + 1 < blocks_per_row) {
						prefetch_range(
							(const char *)(group + ((size_t)(bi + 1) * Q4_K_REPACKED_GROUP_BYTES) +
										   Q4_K_REPACKED_OFF_QS + (size_t)rp * 128),
							256, 3, 64);
						for (int c = 0; c < NR; c++)
							prefetch_range((const char *)&xrow[c][bi + 1], sizeof(q8_k_block), 3,
										   64);
					}
					const uint8_t *restrict qbase =
						group + ((size_t)bi * Q4_K_REPACKED_GROUP_BYTES) + Q4_K_REPACKED_OFF_QS;
					int32_t (*m_lo)[4] = m_lo_cache[bi];
					int32_t (*m_hi)[4] = m_hi_cache[bi];
					float *d_w		   = d_w_cache[bi];
					float *dmin_w	   = dmin_w_cache[bi];

					float	xd_arr[NR];
					int32_t bsum_lo[4][NR];
					int32_t bsum_hi[4][NR];
					for (int c = 0; c < NR; c++) {
						const q8_k_block *restrict xb = &xrow[c][bi];
						xd_arr[c]					  = xb->d;
						const int16_t *restrict bs	  = xb->bsums;
						for (int g = 0; g < 4; g++) {
							int ib		  = g * 4;
							bsum_lo[g][c] = (int32_t)bs[ib] + (int32_t)bs[ib + 1];
							bsum_hi[g][c] = (int32_t)bs[ib + 2] + (int32_t)bs[ib + 3];
						}
					}
					const float32x4_t xd_vec	= vld1q_f32(xd_arr);
					const float32x4_t d_vec0	= vmulq_f32(xd_vec, vdupq_n_f32(d_w[rp]));
					const float32x4_t d_vec1	= vmulq_f32(xd_vec, vdupq_n_f32(d_w[rp + 1]));
					int32x4_t		  summ_vec0 = vdupq_n_s32(0);
					int32x4_t		  summ_vec1 = vdupq_n_s32(0);

					for (int g = 0; g < 4; g++) {
						qk_acc a0_0[NR], a0_1[NR], a1_0[NR], a1_1[NR];
						for (int c = 0; c < NR; c++) {
							a0_0[c] = qk_acc_zero();
							a0_1[c] = qk_acc_zero();
							a1_0[c] = qk_acc_zero();
							a1_1[c] = qk_acc_zero();
						}
						const uint8_t *restrict qg0 = qbase + ((size_t)rp * 128) + (g * 32);
						const uint8_t *restrict qg1 = qg0 + 128;
						for (int half = 0; half < 2; half++) {
							uint8x16_t qv0 = vld1q_u8(qg0 + half * 16);
							uint8x16_t qv1 = vld1q_u8(qg1 + half * 16);
							int8x16_t  w00 = vreinterpretq_s8_u8(vandq_u8(qv0, vdupq_n_u8(0x0F)));
							int8x16_t  w01 = vreinterpretq_s8_u8(vshrq_n_u8(qv0, 4));
							int8x16_t  w10 = vreinterpretq_s8_u8(vandq_u8(qv1, vdupq_n_u8(0x0F)));
							int8x16_t  w11 = vreinterpretq_s8_u8(vshrq_n_u8(qv1, 4));
							for (int c = 0; c < NR; c++) {
								const int8_t *xq8	= xrow[c][bi].qs + g * 64 + half * 16;
								int8x16_t	  xq0_v = load_s8x16_ldr(xq8);
								int8x16_t	  xq1_v = load_s8x16_ldr(xq8 + 32);
								a0_0[c]				= qk_acc_dot(a0_0[c], w00, xq0_v);
								a0_1[c]				= qk_acc_dot(a0_1[c], w01, xq1_v);
								a1_0[c]				= qk_acc_dot(a1_0[c], w10, xq0_v);
								a1_1[c]				= qk_acc_dot(a1_1[c], w11, xq1_v);
							}
						}
						int32x4_t bsum_lo_vec = vld1q_s32(&bsum_lo[g][0]);
						int32x4_t bsum_hi_vec = vld1q_s32(&bsum_hi[g][0]);
						for (int rr = 0; rr < 2; rr++) {
							qk_acc	 *p0   = rr ? a1_0 : a0_0;
							qk_acc	 *p1   = rr ? a1_1 : a0_1;
							int32x4_t d0p  = qk_acc_columns(p0);
							int32x4_t d1p  = qk_acc_columns(p1);
							int32_t	  s_lo = s_lo_cache[bi][rp + rr][g];
							int32_t	  s_hi = s_hi_cache[bi][rp + rr][g];
							int32x4_t sumi = vmlaq_n_s32(vmulq_n_s32(d0p, s_lo), d1p, s_hi);
							if (rr == 0)
								acc0 = vfmaq_f32(acc0, d_vec0, vcvtq_f32_s32(sumi));
							else
								acc1 = vfmaq_f32(acc1, d_vec1, vcvtq_f32_s32(sumi));
							if (rr == 0) {
								summ_vec0 = vmlaq_n_s32(summ_vec0, bsum_lo_vec, m_lo[rp][g]);
								summ_vec0 = vmlaq_n_s32(summ_vec0, bsum_hi_vec, m_hi[rp][g]);
							} else {
								summ_vec1 = vmlaq_n_s32(summ_vec1, bsum_lo_vec, m_lo[rp + 1][g]);
								summ_vec1 = vmlaq_n_s32(summ_vec1, bsum_hi_vec, m_hi[rp + 1][g]);
							}
						}
					}
					acc0 = vsubq_f32(acc0, vmulq_f32(vcvtq_f32_s32(summ_vec0),
													 vmulq_f32(xd_vec, vdupq_n_f32(dmin_w[rp]))));
					acc1 =
						vsubq_f32(acc1, vmulq_f32(vcvtq_f32_s32(summ_vec1),
												  vmulq_f32(xd_vec, vdupq_n_f32(dmin_w[rp + 1]))));
				}
				float o0[NR], o1[NR];
				vst1q_f32(o0, acc0);
				vst1q_f32(o1, acc1);
				for (int c = 0; c < NR; c++) {
					y[(size_t)(t + c) * y_row_stride + i + rp]	   = o0[c];
					y[(size_t)(t + c) * y_row_stride + i + rp + 1] = o1[c];
				}
			}
		}
		for (; t < m; t++)
			matmul_q4_k_repacked_q8_k_qonly_f32_vec_single(
				group, xq + ((size_t)t * xq_row_stride_blocks), y + ((size_t)t * y_row_stride) + i,
				Q4_K_REPACKED_ROWS, k);
	}

	if (i < n)
		matmul_q4_k_repacked_q8_k_qonly_f32_vec_single(
			(const uint8_t *)Wb +
				((size_t)(i / Q4_K_REPACKED_ROWS)) * blocks_per_row * Q4_K_REPACKED_GROUP_BYTES,
			xq, y + (size_t)i, n - i, k);
}
#undef NR

typedef struct {
	size_t group_bytes;
	size_t off_d;
	size_t off_dmin;
	size_t off_se;
	size_t scale_stride;
	size_t off_qs;
	size_t off_qh;
	bool   has_high;
	bool   expanded_scales;
} qk_repacked_layout;

#if defined(__ARM_FEATURE_MATMUL_INT8)
static void matmul_q5_k_repacked_q8_k_qonly_f32_vec_single(const void *w,
														   const q8_k_block *restrict xq,
														   float *restrict y, int n, int k);

typedef void (*qk_unpack_pairs_fn)(const qk_repacked_layout *, const uint8_t *,
								   int8x16_t dst[MR / 2][16][2]);

static inline void qk_store_row_pair(int8x16_t a, int8x16_t b, int8x16_t out[2]) {
	out[0] = vcombine_s8(vget_low_s8(a), vget_low_s8(b));
	out[1] = vcombine_s8(vget_high_s8(a), vget_high_s8(b));
}

static inline void qk_unpack_scale_pair(const int8_t src[8], int32x4_t *lo, int32x4_t *hi) {
	const int16x8_t w = vmovl_s8(vld1_s8(src));
	*lo				  = vmovl_s16(vget_low_s16(w));
	*hi				  = vmovl_high_s16(w);
}

static void qk_repacked_unpack_pairs_plain(const qk_repacked_layout *l, const uint8_t *dblk,
										   int8x16_t dst[MR / 2][16][2]) {
	const uint8x16_t mask	 = vdupq_n_u8(0x0F);
	const uint8_t	*qs_base = dblk + l->off_qs;
	for (int p = 0; p < MR / 2; p++) {
		const uint8_t *q0 = qs_base + (size_t)(2 * p) * 128;
		const uint8_t *q1 = q0 + 128;
		for (int g = 0; g < 4; g++) {
			const uint8x16_t a0 = vld1q_u8(q0 + (size_t)g * 32);
			const uint8x16_t a1 = vld1q_u8(q0 + (size_t)g * 32 + 16);
			const uint8x16_t b0 = vld1q_u8(q1 + (size_t)g * 32);
			const uint8x16_t b1 = vld1q_u8(q1 + (size_t)g * 32 + 16);
			qk_store_row_pair(vreinterpretq_s8_u8(vandq_u8(a0, mask)),
							  vreinterpretq_s8_u8(vandq_u8(b0, mask)), dst[p][g * 4 + 0]);
			qk_store_row_pair(vreinterpretq_s8_u8(vandq_u8(a1, mask)),
							  vreinterpretq_s8_u8(vandq_u8(b1, mask)), dst[p][g * 4 + 1]);
			qk_store_row_pair(vreinterpretq_s8_u8(vshrq_n_u8(a0, 4)),
							  vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), dst[p][g * 4 + 2]);
			qk_store_row_pair(vreinterpretq_s8_u8(vshrq_n_u8(a1, 4)),
							  vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), dst[p][g * 4 + 3]);
		}
	}
}

static void qk_repacked_unpack_pairs_high(const qk_repacked_layout *l, const uint8_t *dblk,
										  int8x16_t dst[MR / 2][16][2]) {
	const uint8x16_t mask	 = vdupq_n_u8(0x0F);
	const uint8_t	*qs_base = dblk + l->off_qs;
	const uint8_t	*qh_base = dblk + l->off_qh;
	for (int p = 0; p < MR / 2; p++) {
		const uint8_t	*q0	  = qs_base + (size_t)(2 * p) * 128;
		const uint8_t	*q1	  = q0 + 128;
		const uint8_t	*qh0  = qh_base + (size_t)(2 * p) * 32;
		const uint8_t	*qh1  = qh0 + 32;
		const uint8x16_t qh00 = vld1q_u8(qh0);
		const uint8x16_t qh01 = vld1q_u8(qh0 + 16);
		const uint8x16_t qh10 = vld1q_u8(qh1);
		const uint8x16_t qh11 = vld1q_u8(qh1 + 16);
		for (int g = 0; g < 4; g++) {
			const uint8_t	 u1 = (uint8_t)(1u << (2 * g));
			const uint8_t	 u2 = (uint8_t)(2u << (2 * g));
			const uint8x16_t a0 = vld1q_u8(q0 + (size_t)g * 32);
			const uint8x16_t a1 = vld1q_u8(q0 + (size_t)g * 32 + 16);
			const uint8x16_t b0 = vld1q_u8(q1 + (size_t)g * 32);
			const uint8x16_t b1 = vld1q_u8(q1 + (size_t)g * 32 + 16);
			const int8x16_t	 r0 = q5_k_with_high_bit(vandq_u8(a0, mask), qh00, u1);
			const int8x16_t	 r1 = q5_k_with_high_bit(vandq_u8(b0, mask), qh10, u1);
			const int8x16_t	 r2 = q5_k_with_high_bit(vandq_u8(a1, mask), qh01, u1);
			const int8x16_t	 r3 = q5_k_with_high_bit(vandq_u8(b1, mask), qh11, u1);
			qk_store_row_pair(r0, r1, dst[p][g * 4 + 0]);
			qk_store_row_pair(r2, r3, dst[p][g * 4 + 1]);
			const int8x16_t h0 = q5_k_with_high_bit(vshrq_n_u8(a0, 4), qh00, u2);
			const int8x16_t h1 = q5_k_with_high_bit(vshrq_n_u8(b0, 4), qh10, u2);
			const int8x16_t h2 = q5_k_with_high_bit(vshrq_n_u8(a1, 4), qh01, u2);
			const int8x16_t h3 = q5_k_with_high_bit(vshrq_n_u8(b1, 4), qh11, u2);
			qk_store_row_pair(h0, h1, dst[p][g * 4 + 2]);
			qk_store_row_pair(h2, h3, dst[p][g * 4 + 3]);
		}
	}
}

typedef void (*qk_scale_fn)(const uint8_t *, uint8_t *);

static void qk_scale_expanded(const uint8_t *se, uint8_t *dst) {
	memcpy(dst, se, 16);
}

static void qk_scale_k4(const uint8_t *se, uint8_t *dst) {
	for (int is = 0; is < 8; is++)
		get_scale_min_k4(is, se, &dst[2 * is], &dst[2 * is + 1]);
}

static void matmul_qk_repacked_i8mm(const qk_repacked_layout *l, const void *w,
									const q8_k_block *restrict xq, size_t	 xq_row_stride_blocks,
									float *restrict y, int y_row_stride, int n, int k, int m,
									void (*fallback)(const void *, const q8_k_block *, float *, int,
													 int)) {
	const int	   blocks_per_row = k / 256;
	const uint8_t *Wb			  = w;

	static _Thread_local int8x16_t(*avec_cache)[MR / 2][16][2] = NULL;
	static _Thread_local int8_t (*scale_cache)[MR / 2][4][8]   = NULL;
	static _Thread_local int8_t (*min_cache)[MR / 2][4][8]	   = NULL;
	static _Thread_local float (*d_w_cache)[MR]				   = NULL;
	static _Thread_local float (*dmin_w_cache)[MR]			   = NULL;
	static _Thread_local int cache_cap						   = 0;

	if (!a64_cache_reserve(&cache_cap, blocks_per_row,
						   A64_CACHE_SLOTS({(void **)&avec_cache, sizeof(*avec_cache)},
										   {(void **)&scale_cache, sizeof(*scale_cache)},
										   {(void **)&min_cache, sizeof(*min_cache)},
										   {(void **)&d_w_cache, sizeof(*d_w_cache)},
										   {(void **)&dmin_w_cache, sizeof(*dmin_w_cache)}))) {
		for (int i = 0; i < n; i += MR) {
			const uint8_t *group = Wb + ((size_t)(i / MR)) * blocks_per_row * l->group_bytes;
			for (int t = 0; t < m; t++)
				fallback(group, xq + ((size_t)t * xq_row_stride_blocks),
						 y + ((size_t)t * y_row_stride) + i, MIN(MR, n - i), k);
		}
		return;
	}

	qk_unpack_pairs_fn unpack =
		l->has_high ? qk_repacked_unpack_pairs_high : qk_repacked_unpack_pairs_plain;
	qk_scale_fn scale_fill = l->expanded_scales ? qk_scale_expanded : qk_scale_k4;

	for (int i = 0; i + MR <= n; i += MR) {
		const uint8_t *group = Wb + ((size_t)(i / MR)) * blocks_per_row * l->group_bytes;

		for (int bi = 0; bi < blocks_per_row; bi++) {
			const uint8_t *dblk = group + (size_t)bi * l->group_bytes;
			int8_t		   se[MR][16];
			for (int r = 0; r < MR; r++) {
				d_w_cache[bi][r] =
					f16_to_f32_fast(*(const uint16_t *)(dblk + l->off_d + (size_t)r * 2));
				dmin_w_cache[bi][r] =
					f16_to_f32_fast(*(const uint16_t *)(dblk + l->off_dmin + (size_t)r * 2));
				scale_fill(dblk + l->off_se + (size_t)r * l->scale_stride, (uint8_t *)se[r]);
			}
			unpack(l, dblk, avec_cache[bi]);
			for (int p = 0; p < MR / 2; p++) {
				const int r0 = 2 * p;
				const int r1 = r0 + 1;
				for (int g = 0; g < 4; g++) {
					int8_t	 *sc  = scale_cache[bi][p][g];
					const int s00 = se[r0][4 * g + 0];
					const int s10 = se[r1][4 * g + 0];
					const int s01 = se[r0][4 * g + 2];
					const int s11 = se[r1][4 * g + 2];
					sc[0] = sc[1] = (int8_t)s00;
					sc[2] = sc[3] = (int8_t)s10;
					sc[4] = sc[5] = (int8_t)s01;
					sc[6] = sc[7] = (int8_t)s11;
					int8_t	 *mc  = min_cache[bi][p][g];
					const int m00 = se[r0][4 * g + 1];
					const int m10 = se[r1][4 * g + 1];
					const int m01 = se[r0][4 * g + 3];
					const int m11 = se[r1][4 * g + 3];
					mc[0] = mc[1] = (int8_t)m00;
					mc[2] = mc[3] = (int8_t)m10;
					mc[4] = mc[5] = (int8_t)m01;
					mc[6] = mc[7] = (int8_t)m11;
				}
			}
		}

		int t = 0;
		for (; t + I8MM_NR <= m; t += I8MM_NR) {
			for (int half = 0; half < 2; half++) {
				float32x4_t facc[2][2];
				for (int p = 0; p < 2; p++)
					for (int cp = 0; cp < 2; cp++)
						facc[p][cp] = vdupq_n_f32(0.0f);

				for (int bi = 0; bi < blocks_per_row; bi++) {
					const q8_k_block *xrow[I8MM_NR];
					const int8_t	 *q8p[I8MM_NR];
					const int16_t	 *bsump[I8MM_NR];
					float			  xd[I8MM_NR];
					for (int c = 0; c < I8MM_NR; c++) {
						xrow[c]	 = xq + ((size_t)(t + c) * xq_row_stride_blocks);
						q8p[c]	 = xrow[c][bi].qs;
						bsump[c] = xrow[c][bi].bsums;
						xd[c]	 = xrow[c][bi].d;
					}

					int32_t bsum_sums[I8MM_NR][8];
					for (int c = 0; c < I8MM_NR; c++) {
						const int16x8_t lo	 = vld1q_s16(bsump[c]);
						const int16x8_t hi	 = vld1q_s16(bsump[c] + 8);
						const int16x8_t sumv = vpaddq_s16(lo, hi);
						vst1q_s32(&bsum_sums[c][0], vmovl_s16(vget_low_s16(sumv)));
						vst1q_s32(&bsum_sums[c][4], vmovl_high_s16(sumv));
					}

					float32x4_t dvec[2][2], dmvec[2][2];
					for (int p = 0; p < 2; p++) {
						const int		  gp = half * 2 + p;
						const float32x4_t drow =
							vcombine_f32(vdup_n_f32(d_w_cache[bi][2 * gp]),
										 vdup_n_f32(d_w_cache[bi][2 * gp + 1]));
						const float32x4_t mrow =
							vcombine_f32(vdup_n_f32(dmin_w_cache[bi][2 * gp]),
										 vdup_n_f32(dmin_w_cache[bi][2 * gp + 1]));
						for (int cp = 0; cp < 2; cp++) {
							const float32x4_t dcol =
								vzip1q_f32(vdupq_n_f32(xd[2 * cp]), vdupq_n_f32(xd[2 * cp + 1]));
							dvec[p][cp]	 = vmulq_f32(drow, dcol);
							dmvec[p][cp] = vmulq_f32(mrow, dcol);
						}
					}

					for (int g = 0; g < 4; g++) {
						int32x4_t sv[2][2];
						for (int p = 0; p < 2; p++)
							qk_unpack_scale_pair(scale_cache[bi][half * 2 + p][g], &sv[p][0],
												 &sv[p][1]);
						int32x4_t iacc[2][2];
						for (int p = 0; p < 2; p++)
							for (int cp = 0; cp < 2; cp++)
								iacc[p][cp] = vdupq_n_s32(0);

						for (int sb = 0; sb < 2; sb++) {
							const int j0 = g * 4 + sb * 2;
							const int j1 = j0 + 1;
							int8x16_t b0[2][2], b1[2][2];
							for (int cp = 0; cp < 2; cp++) {
								const int8x16_t xl0 = vld1q_s8(q8p[2 * cp] + 16 * j0);
								const int8x16_t xh0 = vld1q_s8(q8p[2 * cp + 1] + 16 * j0);
								b0[cp][0] = vcombine_s8(vget_low_s8(xl0), vget_low_s8(xh0));
								b0[cp][1] = vcombine_s8(vget_high_s8(xl0), vget_high_s8(xh0));
								const int8x16_t xl1 = vld1q_s8(q8p[2 * cp] + 16 * j1);
								const int8x16_t xh1 = vld1q_s8(q8p[2 * cp + 1] + 16 * j1);
								b1[cp][0] = vcombine_s8(vget_low_s8(xl1), vget_low_s8(xh1));
								b1[cp][1] = vcombine_s8(vget_high_s8(xl1), vget_high_s8(xh1));
							}
#pragma GCC unroll 2
							for (int p = 0; p < 2; p++) {
								const int		 gp	 = half * 2 + p;
								const int8x16_t *a	 = &avec_cache[bi][gp][j0][0];
								const int8x16_t	 a00 = a[0];
								const int8x16_t	 a01 = a[1];
								const int8x16_t	 a10 = a[2];
								const int8x16_t	 a11 = a[3];
								for (int cp = 0; cp < 2; cp++) {
									int32x4_t tt = vmmlaq_s32(vdupq_n_s32(0), a00, b0[cp][0]);
									tt			 = vmmlaq_s32(tt, a01, b0[cp][1]);
									tt			 = vmmlaq_s32(tt, a10, b1[cp][0]);
									tt			 = vmmlaq_s32(tt, a11, b1[cp][1]);
									iacc[p][cp]	 = vmlaq_s32(iacc[p][cp], tt, sv[p][sb]);
								}
							}
						}

						for (int p = 0; p < 2; p++)
							for (int cp = 0; cp < 2; cp++)
								facc[p][cp] =
									vfmaq_f32(facc[p][cp], dvec[p][cp], vcvtq_f32_s32(iacc[p][cp]));
					}

					int32x4_t macc[2][2] = {{vdupq_n_s32(0), vdupq_n_s32(0)},
											{vdupq_n_s32(0), vdupq_n_s32(0)}};
					for (int g = 0; g < 4; g++) {
						int32x4_t bs_lo[2], bs_hi[2];
						for (int cp = 0; cp < 2; cp++) {
							const int c0 = 2 * cp;
							const int c1 = c0 + 1;
							bs_lo[cp]	 = vzip1q_s32(vdupq_n_s32(bsum_sums[c0][2 * g]),
													  vdupq_n_s32(bsum_sums[c1][2 * g]));
							bs_hi[cp]	 = vzip1q_s32(vdupq_n_s32(bsum_sums[c0][2 * g + 1]),
													  vdupq_n_s32(bsum_sums[c1][2 * g + 1]));
						}
						for (int p = 0; p < 2; p++) {
							int32x4_t mv_lo, mv_hi;
							qk_unpack_scale_pair(min_cache[bi][half * 2 + p][g], &mv_lo, &mv_hi);
							macc[p][0] = vmlaq_s32(macc[p][0], bs_lo[0], mv_lo);
							macc[p][0] = vmlaq_s32(macc[p][0], bs_hi[0], mv_hi);
							macc[p][1] = vmlaq_s32(macc[p][1], bs_lo[1], mv_lo);
							macc[p][1] = vmlaq_s32(macc[p][1], bs_hi[1], mv_hi);
						}
					}
					for (int p = 0; p < 2; p++) {
						facc[p][0] = vsubq_f32(facc[p][0],
											   vmulq_f32(vcvtq_f32_s32(macc[p][0]), dmvec[p][0]));
						facc[p][1] = vsubq_f32(facc[p][1],
											   vmulq_f32(vcvtq_f32_s32(macc[p][1]), dmvec[p][1]));
					}
				}

				for (int p = 0; p < 2; p++) {
					const int gp = half * 2 + p;
					for (int cp = 0; cp < 2; cp++) {
						float tmp[4];
						vst1q_f32(tmp, facc[p][cp]);
						y[((size_t)(t + 2 * cp + 0) * y_row_stride) + (i + 2 * gp + 0)] = tmp[0];
						y[((size_t)(t + 2 * cp + 1) * y_row_stride) + (i + 2 * gp + 0)] = tmp[1];
						y[((size_t)(t + 2 * cp + 0) * y_row_stride) + (i + 2 * gp + 1)] = tmp[2];
						y[((size_t)(t + 2 * cp + 1) * y_row_stride) + (i + 2 * gp + 1)] = tmp[3];
					}
				}
			}
		}

		for (; t < m; t++)
			fallback(group, xq + ((size_t)t * xq_row_stride_blocks),
					 y + ((size_t)t * y_row_stride) + i, MR, k);
	}
}
#endif

typedef void (*qk_rows_fn)(const void *, const q8_k_block *restrict, float *restrict, int, int,
						   int);
typedef void (*qk_vec_single_fn)(const void *, const q8_k_block *restrict, float *restrict, int,
								 int);
typedef void (*qk_vec_fn)(const void *, const q8_k_block *restrict, size_t, float *restrict, int,
						  int, int, int);
typedef void (*qk_i8mm_fn)(const void *, const q8_k_block *restrict, size_t, float *restrict, int,
						   int, int, int);

static void qk_repacked_run(const void *w, const q8_k_block *restrict xq,
							size_t xq_row_stride_blocks, float *restrict y, int y_row_stride, int n,
							int k, int m, int rows, qk_rows_fn rows_fn, qk_vec_single_fn vec_single,
							qk_vec_fn vec, const qk_repacked_layout *layout,
							qk_i8mm_fn i8mm_direct) {
	int n_full = n - (n % rows);
	if (n_full < n) {
		for (int t = 0; t < m; t++)
			rows_fn(w, xq + ((size_t)t * xq_row_stride_blocks), y + ((size_t)t * y_row_stride),
					n_full, n, k);
	}
	n = n_full;
#if defined(__ARM_FEATURE_MATMUL_INT8)
	if (m >= I8MM_NR) {
		if (i8mm_direct)
			i8mm_direct(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m);
		else
			matmul_qk_repacked_i8mm(layout, w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m,
									vec_single);
		return;
	}
#else
	UNUSED(layout);
	UNUSED(i8mm_direct);
#endif
	if (m < 4) {
		for (int t = 0; t < m; t++)
			vec_single(w, xq + ((size_t)t * xq_row_stride_blocks), y + ((size_t)t * y_row_stride),
					   n, k);
		return;
	}
	vec(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m);
}

void matmul_q4_k_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										 size_t		 xq_row_stride_blocks, float *restrict y,
										 int y_row_stride, int n, int k, int m) {
	static const qk_repacked_layout l = {
		.group_bytes	 = Q4_K_REPACKED_GROUP_BYTES,
		.off_d			 = Q4_K_REPACKED_OFF_D,
		.off_dmin		 = Q4_K_REPACKED_OFF_DMIN,
		.off_se			 = Q4_K_REPACKED_OFF_SE,
		.scale_stride	 = 12,
		.off_qs			 = Q4_K_REPACKED_OFF_QS,
		.has_high		 = false,
		.expanded_scales = false,
	};
	qk_repacked_run(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, Q4_K_REPACKED_ROWS,
					matmul_q4_k_repacked_q8_k_qonly_f32_rows_range,
					matmul_q4_k_repacked_q8_k_qonly_f32_vec_single,
					matmul_q4_k_repacked_q8_k_qonly_f32_vec, &l, NULL);
}

static void matmul_q5_k_repacked_q8_k_qonly_f32_vec_single(const void *w,
														   const q8_k_block *restrict xq,
														   float *restrict y, int n, int k) {
	int				 blocks_per_row = k / 256;
	const uint8_t	*Wb				= w;
	const uint8x16_t mask_0F		= vdupq_n_u8(0x0F);
	const uint8x16_t mask_16		= vdupq_n_u8(16);
	int				 i				= 0;

	for (; i + MR <= n;) {
		const int	   ng	  = (i + 2 * MR <= n) ? 2 : 1;
		const uint8_t *group0 = (const uint8_t *)Wb + ((size_t)(i / Q5_K_REPACKED_ROWS)) *
														  blocks_per_row *
														  Q5_K_REPACKED_GROUP_BYTES;
		float32x4_t	   acc[2][2];
		acc[0][0] = vdupq_n_f32(0.0f);
		acc[0][1] = vdupq_n_f32(0.0f);
		acc[1][0] = vdupq_n_f32(0.0f);
		acc[1][1] = vdupq_n_f32(0.0f);

		for (int bi = 0; bi < blocks_per_row; bi++) {
			if (bi + 1 < blocks_per_row) {
				prefetch_range(
					(const char *)(group0 + ((size_t)(bi + 1) * Q5_K_REPACKED_GROUP_BYTES)),
					Q5_K_REPACKED_GROUP_BYTES, 3, 64);
				if (ng > 1)
					prefetch_range(
						(const char *)(group0 + (size_t)blocks_per_row * Q5_K_REPACKED_GROUP_BYTES +
									   ((size_t)(bi + 1) * Q5_K_REPACKED_GROUP_BYTES)),
						Q5_K_REPACKED_GROUP_BYTES, 3, 64);
				prefetch_range((const char *)&xq[bi + 1], sizeof(q8_k_block), 3, 64);
			}
			const q8_k_block *restrict xb = &xq[bi];
			const float xd				  = xb->d;
			float32x4_t xd_v			  = vdupq_n_f32(xd);
			const int8_t *restrict xq8	  = xb->qs;
			const int16_t *restrict bs	  = xb->bsums;

			int32_t bsum_pre[8];
			for (int g = 0; g < 4; g++) {
				int ib				  = g * 4;
				bsum_pre[g * 2]		  = (int32_t)bs[ib] + (int32_t)bs[ib + 1];
				bsum_pre[(g * 2) + 1] = (int32_t)bs[ib + 2] + (int32_t)bs[ib + 3];
			}

			float32x4_t d0v[2], d1v[2];
			for (int gg = 0; gg < ng; gg++) {
				const uint8_t *restrict dblk =
					group0 + (size_t)gg * blocks_per_row * Q5_K_REPACKED_GROUP_BYTES +
					(size_t)bi * Q5_K_REPACKED_GROUP_BYTES;
				const uint16_t *restrict ds = (const uint16_t *)(dblk + Q5_K_REPACKED_OFF_D);
				uint16x8_t dv_all			= vld1q_u16(ds);
				d0v[gg] = vmulq_f32(xd_v, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(dv_all))));
				d1v[gg] =
					vmulq_f32(xd_v, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(dv_all))));
			}

			int32_t summ_lane[2][MR] = {{0}, {0}};
			for (int g = 0; g < 4; g++) {
				const int8x16_t shift0 = vdupq_n_s8((int8_t)(4 - 2 * g));
				const int8x16_t shift1 = vdupq_n_s8((int8_t)(3 - 2 * g));
				const int8_t   *xq0	   = xq8 + (g * 64);
				const int8_t   *xq1	   = xq0 + 32;
				const int8x16_t xg0_0  = vld1q_s8(xq0);
				const int8x16_t xg1_0  = vld1q_s8(xq1);
				const int8x16_t xg0_1  = vld1q_s8(xq0 + 16);
				const int8x16_t xg1_1  = vld1q_s8(xq1 + 16);
				for (int gg = 0; gg < ng; gg++) {
					const uint8_t *restrict dblk =
						group0 + (size_t)gg * blocks_per_row * Q5_K_REPACKED_GROUP_BYTES +
						(size_t)bi * Q5_K_REPACKED_GROUP_BYTES;
					for (int r0 = 0; r0 < MR; r0 += 4) {
						int32x4_t dc[4];
						for (int rr = 0; rr < 4; rr++) {
							const int r = r0 + rr;
							const uint8_t *restrict qbytes =
								dblk + Q5_K_REPACKED_OFF_QS + ((size_t)r * 128);
							const uint8_t *restrict sc =
								dblk + Q5_K_REPACKED_OFF_SE + ((size_t)r * 16);
							const int s0				= (int)sc[4 * g + 0];
							const int m0				= (int)sc[4 * g + 1];
							const int s1				= (int)sc[4 * g + 2];
							const int m1				= (int)sc[4 * g + 3];
							const uint8_t *restrict qsg = qbytes + (g * 32);
							const uint8_t *restrict qhrow =
								dblk + Q5_K_REPACKED_OFF_QH + (size_t)r * 32;
							qk_acc d0 = qk_acc_zero();
							qk_acc d1 = qk_acc_zero();
							for (int half = 0; half < 2; half++) {
								uint8x16_t qg_v		 = vld1q_u8(qsg + half * 16);
								uint8x16_t qh_v		 = vld1q_u8(qhrow + half * 16);
								uint8x16_t lo_nibble = vandq_u8(qg_v, mask_0F);
								uint8x16_t hi_nibble = vshrq_n_u8(qg_v, 4);
								int8x16_t  lo_v		 = vreinterpretq_s8_u8(
									vbslq_u8(mask_16, vshlq_u8(qh_v, shift0), lo_nibble));
								int8x16_t hi_v = vreinterpretq_s8_u8(
									vbslq_u8(mask_16, vshlq_u8(qh_v, shift1), hi_nibble));
								int8x16_t xq0_v = half ? xg0_1 : xg0_0;
								int8x16_t xq1_v = half ? xg1_1 : xg1_0;
								d0				= qk_acc_dot(d0, lo_v, xq0_v);
								d1				= qk_acc_dot(d1, hi_v, xq1_v);
							}
							dc[rr] =
								vmlaq_n_s32(vmulq_n_s32(qk_acc_sum(d0), s0), qk_acc_sum(d1), s1);
							summ_lane[gg][r] += m0 * bsum_pre[g * 2] + m1 * bsum_pre[(g * 2) + 1];
						}
						int32x4_t sumi = qk_reduce4_rows(dc[0], dc[1], dc[2], dc[3]);
						if (r0 == 0)
							acc[gg][0] = vfmaq_f32(acc[gg][0], d0v[gg], vcvtq_f32_s32(sumi));
						else
							acc[gg][1] = vfmaq_f32(acc[gg][1], d1v[gg], vcvtq_f32_s32(sumi));
					}
				}
			}
			for (int gg = 0; gg < ng; gg++) {
				const uint8_t *restrict dblk =
					group0 + (size_t)gg * blocks_per_row * Q5_K_REPACKED_GROUP_BYTES +
					(size_t)bi * Q5_K_REPACKED_GROUP_BYTES;
				const uint16_t *restrict ms = (const uint16_t *)(dblk + Q5_K_REPACKED_OFF_DMIN);
				uint16x8_t	dm_all			= vld1q_u16(ms);
				float32x4_t dm0v =
					vmulq_f32(xd_v, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(dm_all))));
				float32x4_t dm1v =
					vmulq_f32(xd_v, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(dm_all))));
				int32x4_t summ0 = vld1q_s32(summ_lane[gg]);
				int32x4_t summ1 = vld1q_s32(summ_lane[gg] + 4);
				acc[gg][0]		= vsubq_f32(acc[gg][0], vmulq_f32(vcvtq_f32_s32(summ0), dm0v));
				acc[gg][1]		= vsubq_f32(acc[gg][1], vmulq_f32(vcvtq_f32_s32(summ1), dm1v));
			}
		}
		for (int gg = 0; gg < ng; gg++) {
			vst1q_f32(y + i + gg * MR, acc[gg][0]);
			vst1q_f32(y + i + gg * MR + 4, acc[gg][1]);
		}
		i += ng * MR;
	}

	for (; i < n; i++) {
		const uint8_t *group = (const uint8_t *)Wb + ((size_t)(i / Q5_K_REPACKED_ROWS)) *
														 blocks_per_row * Q5_K_REPACKED_GROUP_BYTES;
		const int	   slot	 = i % Q5_K_REPACKED_ROWS;
		float		   sumf	 = 0.0f;

		for (int bi = 0; bi < blocks_per_row; bi++) {
			const uint8_t *dblk = group + ((size_t)bi * Q5_K_REPACKED_GROUP_BYTES);
			const float	   d =
				f16_to_f32_fast(*(const uint16_t *)(dblk + Q5_K_REPACKED_OFF_D + (size_t)slot * 2));
			const float dmin = f16_to_f32_fast(
				*(const uint16_t *)(dblk + Q5_K_REPACKED_OFF_DMIN + (size_t)slot * 2));
			const uint8_t *restrict sc = dblk + Q5_K_REPACKED_OFF_SE + ((size_t)slot * 16);
			const uint8_t *restrict qh = dblk + Q5_K_REPACKED_OFF_QH + ((size_t)slot * 32);
			const uint8_t *restrict qb = dblk + Q5_K_REPACKED_OFF_QS + ((size_t)slot * 128);

			const q8_k_block *xb   = &xq[bi];
			int32_t			  summ = 0;
			int				  ib   = 0;
			uint8_t			  u1 = 1, u2 = 2;
			float			  df = xb->d * d;
			for (int g = 0; g < 4; g++) {
				int		s0 = sc[4 * g + 0], m0 = sc[4 * g + 1];
				int		s1 = sc[4 * g + 2], m1 = sc[4 * g + 3];
				int32_t dot0 = 0, dot1 = 0;
				for (int l = 0; l < 32; l++) {
					int hi0 = (qh[l] & u1) ? 16 : 0;
					int hi1 = (qh[l] & u2) ? 16 : 0;
					dot0 += (int32_t)((qb[l] & 0xF) + hi0) * (int32_t)xb->qs[g * 64 + l];
					dot1 += (int32_t)((qb[l] >> 4) + hi1) * (int32_t)xb->qs[g * 64 + 32 + l];
				}
				sumf = fmaf(df, (float)((s0 * dot0) + (s1 * dot1)), sumf);
				summ += m0 * (int)(xb->bsums[ib] + xb->bsums[ib + 1]);
				ib += 2;
				summ += m1 * (int)(xb->bsums[ib] + xb->bsums[ib + 1]);
				ib += 2;
				u1 <<= 2;
				u2 <<= 2;
			}
			float dmin_x = xb->d * dmin;
			float prod	 = (float)summ * dmin_x;
			__asm__ volatile("" : "+w"(prod));
			sumf = sumf - prod;
		}
		y[i] = sumf;
	}
}

#define NR 4
static void matmul_q5_k_repacked_q8_k_qonly_f32_vec(const void *w, const q8_k_block *restrict xq,
													size_t xq_row_stride_blocks, float *restrict y,
													int y_row_stride, int n, int k, int m) {
	int			   blocks_per_row = k / 256;
	const uint8_t *Wb			  = w;
	int			   i			  = 0;

	const uint8x16_t mask_0F = vdupq_n_u8(0x0F);
	const uint8x16_t mask_16 = vdupq_n_u8(16);

	for (; i + MR <= n; i += MR) {
		const uint8_t *group = (const uint8_t *)Wb + ((size_t)(i / Q5_K_REPACKED_ROWS)) *
														 blocks_per_row * Q5_K_REPACKED_GROUP_BYTES;

		int t = 0;
		for (; t + NR <= m; t += NR) {
			const q8_k_block *xrow[NR];
			for (int c = 0; c < NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int rp = 0; rp < MR; rp += 2) {
				float32x4_t acc0 = vdupq_n_f32(0.0f);
				float32x4_t acc1 = vdupq_n_f32(0.0f);

				for (int bi = 0; bi < blocks_per_row; bi++) {
					if (bi + 1 < blocks_per_row) {
						const uint8_t *wnext =
							group + ((size_t)(bi + 1) * Q5_K_REPACKED_GROUP_BYTES);
						prefetch_range(
							(const char *)(wnext + Q5_K_REPACKED_OFF_QS + (size_t)rp * 128), 256, 3,
							64);
						prefetch_range(
							(const char *)(wnext + Q5_K_REPACKED_OFF_QH + (size_t)rp * 32), 64, 3,
							64);
						prefetch_range((const char *)(wnext + Q5_K_REPACKED_OFF_D), 16, 3, 64);
						prefetch_range((const char *)(wnext + Q5_K_REPACKED_OFF_DMIN), 16, 3, 64);
						prefetch_range(
							(const char *)(wnext + Q5_K_REPACKED_OFF_SE + (size_t)rp * 16), 32, 3,
							64);
						for (int c = 0; c < NR; c++)
							prefetch_range((const char *)&xrow[c][bi + 1], sizeof(q8_k_block), 3,
										   64);
					}
					const uint8_t *restrict wblk = group + ((size_t)bi * Q5_K_REPACKED_GROUP_BYTES);
					const uint16_t *restrict dps = (const uint16_t *)(wblk + Q5_K_REPACKED_OFF_D);
					const uint16_t *restrict mps =
						(const uint16_t *)(wblk + Q5_K_REPACKED_OFF_DMIN);
					const uint8_t *restrict se0 = wblk + Q5_K_REPACKED_OFF_SE + (size_t)rp * 16;
					const uint8_t *restrict se1 = se0 + 16;
					const float wd0				= f16_to_f32_fast(dps[rp]);
					const float wd1				= f16_to_f32_fast(dps[rp + 1]);
					const float wdm0			= f16_to_f32_fast(mps[rp]);
					const float wdm1			= f16_to_f32_fast(mps[rp + 1]);

					float	xd_arr[NR];
					int32_t bsum_lo[4][NR];
					int32_t bsum_hi[4][NR];
					for (int c = 0; c < NR; c++) {
						const q8_k_block *restrict xb = &xrow[c][bi];
						xd_arr[c]					  = xb->d;
						const int16_t *restrict bs	  = xb->bsums;
						for (int g = 0; g < 4; g++) {
							int ib		  = g * 4;
							bsum_lo[g][c] = (int32_t)bs[ib] + (int32_t)bs[ib + 1];
							bsum_hi[g][c] = (int32_t)bs[ib + 2] + (int32_t)bs[ib + 3];
						}
					}
					const float32x4_t xd_vec	= vld1q_f32(xd_arr);
					const float32x4_t d_vec0	= vmulq_f32(xd_vec, vdupq_n_f32(wd0));
					const float32x4_t d_vec1	= vmulq_f32(xd_vec, vdupq_n_f32(wd1));
					int32x4_t		  summ_vec0 = vdupq_n_s32(0);
					int32x4_t		  summ_vec1 = vdupq_n_s32(0);

					for (int g = 0; g < 4; g++) {
						qk_acc a0_0[NR], a0_1[NR], a1_0[NR], a1_1[NR];
						for (int c = 0; c < NR; c++) {
							a0_0[c] = qk_acc_zero();
							a0_1[c] = qk_acc_zero();
							a1_0[c] = qk_acc_zero();
							a1_1[c] = qk_acc_zero();
						}
						const uint8x16_t u1_mask = vdupq_n_u8((uint8_t)(1u << (2 * g)));
						const uint8x16_t u2_mask = vdupq_n_u8((uint8_t)(2u << (2 * g)));
						const uint8_t *restrict qs0 =
							wblk + Q5_K_REPACKED_OFF_QS + (size_t)rp * 128 + (g * 32);
						const uint8_t *restrict qs1 = qs0 + 128;
						const uint8_t *restrict qh0 = wblk + Q5_K_REPACKED_OFF_QH + (size_t)rp * 32;
						const uint8_t *restrict qh1 = qh0 + 32;
						for (int half = 0; half < 2; half++) {
							const uint8x16_t qg0_v = vld1q_u8(qs0 + half * 16);
							const uint8x16_t qg1_v = vld1q_u8(qs1 + half * 16);
							const uint8x16_t qh0_v = vld1q_u8(qh0 + half * 16);
							const uint8x16_t qh1_v = vld1q_u8(qh1 + half * 16);
							const int8x16_t	 lo0   = vreinterpretq_s8_u8(
								vaddq_u8(vandq_u8(qg0_v, mask_0F),
										 vandq_u8(vtstq_u8(qh0_v, u1_mask), mask_16)));
							const int8x16_t hi0 = vreinterpretq_s8_u8(vaddq_u8(
								vshrq_n_u8(qg0_v, 4), vandq_u8(vtstq_u8(qh0_v, u2_mask), mask_16)));
							const int8x16_t lo1 = vreinterpretq_s8_u8(
								vaddq_u8(vandq_u8(qg1_v, mask_0F),
										 vandq_u8(vtstq_u8(qh1_v, u1_mask), mask_16)));
							const int8x16_t hi1 = vreinterpretq_s8_u8(vaddq_u8(
								vshrq_n_u8(qg1_v, 4), vandq_u8(vtstq_u8(qh1_v, u2_mask), mask_16)));
							for (int c = 0; c < NR; c++) {
								const int8_t *xq8	= xrow[c][bi].qs + g * 64 + half * 16;
								int8x16_t	  xq0_v = load_s8x16_ldr(xq8);
								int8x16_t	  xq1_v = load_s8x16_ldr(xq8 + 32);
								a0_0[c]				= qk_acc_dot(a0_0[c], lo0, xq0_v);
								a0_1[c]				= qk_acc_dot(a0_1[c], hi0, xq1_v);
								a1_0[c]				= qk_acc_dot(a1_0[c], lo1, xq0_v);
								a1_1[c]				= qk_acc_dot(a1_1[c], hi1, xq1_v);
							}
						}
						int32x4_t bsum_lo_vec = vld1q_s32(&bsum_lo[g][0]);
						int32x4_t bsum_hi_vec = vld1q_s32(&bsum_hi[g][0]);
						for (int rr = 0; rr < 2; rr++) {
							qk_acc				*p0	 = rr ? a1_0 : a0_0;
							qk_acc				*p1	 = rr ? a1_1 : a0_1;
							int32x4_t			 d0p = qk_acc_columns(p0);
							int32x4_t			 d1p = qk_acc_columns(p1);
							const uint8_t *const ser = rr ? se1 : se0;
							const int32_t		 s0v = (int32_t)ser[g * 4 + 0];
							const int32_t		 m0v = (int32_t)ser[g * 4 + 1];
							const int32_t		 s1v = (int32_t)ser[g * 4 + 2];
							const int32_t		 m1v = (int32_t)ser[g * 4 + 3];
							int32x4_t sumi			 = vmlaq_n_s32(vmulq_n_s32(d0p, s0v), d1p, s1v);
							if (rr == 0)
								acc0 = vfmaq_f32(acc0, d_vec0, vcvtq_f32_s32(sumi));
							else
								acc1 = vfmaq_f32(acc1, d_vec1, vcvtq_f32_s32(sumi));
							if (rr == 0) {
								summ_vec0 = vmlaq_n_s32(summ_vec0, bsum_lo_vec, m0v);
								summ_vec0 = vmlaq_n_s32(summ_vec0, bsum_hi_vec, m1v);
							} else {
								summ_vec1 = vmlaq_n_s32(summ_vec1, bsum_lo_vec, m0v);
								summ_vec1 = vmlaq_n_s32(summ_vec1, bsum_hi_vec, m1v);
							}
						}
					}
					acc0 = vsubq_f32(acc0, vmulq_f32(vcvtq_f32_s32(summ_vec0),
													 vmulq_f32(xd_vec, vdupq_n_f32(wdm0))));
					acc1 = vsubq_f32(acc1, vmulq_f32(vcvtq_f32_s32(summ_vec1),
													 vmulq_f32(xd_vec, vdupq_n_f32(wdm1))));
				}
				float o0[NR], o1[NR];
				vst1q_f32(o0, acc0);
				vst1q_f32(o1, acc1);
				for (int c = 0; c < NR; c++) {
					y[(size_t)(t + c) * y_row_stride + i + rp]	   = o0[c];
					y[(size_t)(t + c) * y_row_stride + i + rp + 1] = o1[c];
				}
			}
		}
		for (; t < m; t++)
			matmul_q5_k_repacked_q8_k_qonly_f32_vec_single(
				group, xq + ((size_t)t * xq_row_stride_blocks), y + ((size_t)t * y_row_stride) + i,
				Q5_K_REPACKED_ROWS, k);
	}

	if (i < n)
		matmul_q5_k_repacked_q8_k_qonly_f32_vec_single(
			(const uint8_t *)Wb +
				((size_t)(i / Q5_K_REPACKED_ROWS)) * blocks_per_row * Q5_K_REPACKED_GROUP_BYTES,
			xq, y + (size_t)i, n - i, k);
}
#undef NR

void matmul_q5_k_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										 size_t		 xq_row_stride_blocks, float *restrict y,
										 int y_row_stride, int n, int k, int m) {
	static const qk_repacked_layout l = {
		.group_bytes	 = Q5_K_REPACKED_GROUP_BYTES,
		.off_d			 = Q5_K_REPACKED_OFF_D,
		.off_dmin		 = Q5_K_REPACKED_OFF_DMIN,
		.off_se			 = Q5_K_REPACKED_OFF_SE,
		.scale_stride	 = 16,
		.off_qs			 = Q5_K_REPACKED_OFF_QS,
		.off_qh			 = Q5_K_REPACKED_OFF_QH,
		.has_high		 = true,
		.expanded_scales = true,
	};
	qk_repacked_run(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, Q5_K_REPACKED_ROWS,
					matmul_q5_k_repacked_q8_k_qonly_f32_rows_range,
					matmul_q5_k_repacked_q8_k_qonly_f32_vec_single,
					matmul_q5_k_repacked_q8_k_qonly_f32_vec, &l, NULL);
}

static inline int32x4_t q6_k_dot16(int8x16_t w, int8x16_t x) {
	const int16x8_t pairs =
		vmlal_s8(vmull_s8(vget_low_s8(w), vget_low_s8(x)), vget_high_s8(w), vget_high_s8(x));
	return vpaddlq_s16(pairs);
}

static inline int32x4_t q6_k_rows4_sum(const uint8_t *dblk, int first_row, const int8x16_t x[16]) {
	int32x4_t acc = vdupq_n_s32(0);
	for (int half = 0; half < 2; half++) {
		for (int p = 0; p < 4; p++) {
			const int8x16_t shift_low  = vdupq_n_s8(p < 2 ? 4 : 2);
			const int8x16_t shift_high = vdupq_n_s8(p < 2 ? 0 : -2);
			int8x16_t		low[4], high[4];
			for (int r = 0; r < 4; r++) {
				const size_t	 row = (size_t)(first_row + r);
				const uint8x16_t ql =
					vld1q_u8(dblk + Q6_K_REPACKED_OFF_QL + row * 128 + half * 64 + p * 16);
				const uint8x16_t qh =
					vld1q_u8(dblk + Q6_K_REPACKED_OFF_QH + row * 64 + half * 32 + (p & 1) * 16);
				const uint8x16_t mask_high = vdupq_n_u8(0x30);
				low[r]	= vsubq_s8(vreinterpretq_s8_u8(vbslq_u8(mask_high, vshlq_u8(qh, shift_low),
																vandq_u8(ql, vdupq_n_u8(0x0F)))),
								   vdupq_n_s8(32));
				high[r] = vsubq_s8(vreinterpretq_s8_u8(vbslq_u8(mask_high, vshlq_u8(qh, shift_high),
																vshrq_n_u8(ql, 4))),
								   vdupq_n_s8(32));
			}
			const int	  j = half * 8 + p;
			const int8_t *sc =
				(const int8_t *)(dblk + Q6_K_REPACKED_OFF_SCALES + (size_t)first_row * 16);
			const int32x4_t s_lo = {sc[j], sc[16 + j], sc[32 + j], sc[48 + j]};
			const int32x4_t s_hi = {sc[j + 4], sc[20 + j], sc[36 + j], sc[52 + j]};
			acc					 = vmlaq_s32(acc, s_lo, dot16_x4(x[j], low));
			acc					 = vmlaq_s32(acc, s_hi, dot16_x4(x[j + 4], high));
		}
	}
	return acc;
}

static void matmul_q6_k_repacked_q8_k_qonly_f32_vec_single(const void *w,
														   const q8_k_block *restrict xq,
														   float *restrict y, int n, int k) {
	int			   blocks_per_row = k / 256;
	const uint8_t *Wb			  = w;
	int			   i			  = 0;

	for (; i + MR <= n;) {
		int			   ng	  = (i + 2 * MR <= n) ? 2 : 1;
		const uint8_t *group0 = (const uint8_t *)Wb + ((size_t)(i / Q6_K_REPACKED_ROWS)) *
														  blocks_per_row *
														  Q6_K_REPACKED_GROUP_BYTES;
		float32x4_t	   acc[2][2];
		for (int gg = 0; gg < 2; gg++) {
			acc[gg][0] = vdupq_n_f32(0.0f);
			acc[gg][1] = vdupq_n_f32(0.0f);
		}

		for (int bi = 0; bi < blocks_per_row; bi++) {
			if (bi + 1 < blocks_per_row) {
				prefetch_range(
					(const char *)(group0 + ((size_t)(bi + 1) * Q6_K_REPACKED_GROUP_BYTES)),
					Q6_K_REPACKED_GROUP_BYTES, 3, 64);
				if (ng > 1)
					prefetch_range(
						(const char *)(group0 + (size_t)blocks_per_row * Q6_K_REPACKED_GROUP_BYTES +
									   ((size_t)(bi + 1) * Q6_K_REPACKED_GROUP_BYTES)),
						Q6_K_REPACKED_GROUP_BYTES, 3, 64);
				prefetch_range((const char *)&xq[bi + 1], sizeof(q8_k_block), 3, 64);
			}

			const q8_k_block *restrict yb = &xq[bi];
			const float d_xq			  = yb->d;
			int8x16_t	xq_cache[16];
			for (int j = 0; j < 16; j++)
				xq_cache[j] = vld1q_s8(yb->qs + (size_t)j * 16);

			for (int gg = 0; gg < ng; gg++) {
				const uint8_t *restrict dblk =
					group0 + ((size_t)gg * blocks_per_row * Q6_K_REPACKED_GROUP_BYTES) +
					((size_t)bi * Q6_K_REPACKED_GROUP_BYTES);
				const uint16_t *restrict ds = (const uint16_t *)(dblk + Q6_K_REPACKED_OFF_D);
				const float32x4_t sumi0f	= vcvtq_f32_s32(q6_k_rows4_sum(dblk, 0, xq_cache));
				const float32x4_t sumi1f	= vcvtq_f32_s32(q6_k_rows4_sum(dblk, 4, xq_cache));
				const uint16x8_t d_w_raw = {ds[0], ds[1], ds[2], ds[3], ds[4], ds[5], ds[6], ds[7]};
				float32x4_t		 d_w0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(d_w_raw)));
				float32x4_t		 d_w1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(d_w_raw)));
				float32x4_t		 d_xq_v = vdupq_n_f32(d_xq);

				acc[gg][0] = vfmaq_f32(acc[gg][0], vmulq_f32(d_w0, d_xq_v), sumi0f);
				acc[gg][1] = vfmaq_f32(acc[gg][1], vmulq_f32(d_w1, d_xq_v), sumi1f);
			}
		}

		for (int gg = 0; gg < ng; gg++) {
			vst1q_f32(y + i + gg * MR, acc[gg][0]);
			vst1q_f32(y + i + gg * MR + 4, acc[gg][1]);
		}
		i += ng * MR;
	}

	for (; i < n; i++) {
		const uint8_t *group = (const uint8_t *)Wb + ((size_t)(i / Q6_K_REPACKED_ROWS)) *
														 blocks_per_row * Q6_K_REPACKED_GROUP_BYTES;
		const int	   slot	 = i % Q6_K_REPACKED_ROWS;
		float		   sumf	 = 0.0f;
		q6_k_block	   tmp;

		for (int bi = 0; bi < blocks_per_row; bi++) {
			const uint8_t *dblk = group + ((size_t)bi * Q6_K_REPACKED_GROUP_BYTES);
			memcpy(tmp.ql, dblk + Q6_K_REPACKED_OFF_QL + (size_t)slot * 128, 128);
			memcpy(tmp.qh, dblk + Q6_K_REPACKED_OFF_QH + (size_t)slot * 64, 64);
			memcpy(tmp.scales, dblk + Q6_K_REPACKED_OFF_SCALES + (size_t)slot * 16, 16);
			tmp.d = *(const uint16_t *)(dblk + Q6_K_REPACKED_OFF_D + (size_t)slot * 2);

			const q8_k_block *yb = &xq[bi];
			const float		  d	 = f16_to_f32_fast(tmp.d) * yb->d;

			const uint8_t *restrict ql = tmp.ql;
			const uint8_t *restrict qh = tmp.qh;
			int8_t a[256];
			int8_t *restrict ap = a;
			q6_k_unpack_2blk(ql, qh, ap);

			const int8_t *restrict q8 = yb->qs;
			const int8_t *restrict sc = tmp.scales;
			int32_t acc0s			  = 0;
			int32_t acc1s			  = 0;
			for (int j = 0; j < 16; j++) {
				int		s  = sc[j];
				int32_t l0 = 0;
				int32_t l1 = 0;
				for (int l = 0; l < 8; l++) {
					l0 += (int)q8[l] * (int)ap[l];
					l1 += (int)q8[l + 8] * (int)ap[l + 8];
				}
				acc0s += s * l0;
				acc1s += s * l1;
				q8 += 16;
				ap += 16;
			}
			sumf = fmaf(d, (float)(acc0s + acc1s), sumf);
		}
		y[i] = sumf;
	}
}

static _Thread_local int8_t (*g_q6k_unpack_cache)[MR][256] = NULL;
static _Thread_local float (*g_q6k_d_cache)[MR]			   = NULL;
static _Thread_local int g_q6k_cache_cap				   = 0;

static int q6k_cache_fill(const uint8_t *group, int block_begin, int block_count) {
	if (!a64_cache_reserve(
			&g_q6k_cache_cap, block_count,
			A64_CACHE_SLOTS({(void **)&g_q6k_unpack_cache, sizeof(*g_q6k_unpack_cache)},
							{(void **)&g_q6k_d_cache, sizeof(*g_q6k_d_cache)})))
		return 0;

	for (int bi = 0; bi < block_count; bi++) {
		prefetch_ahead(group + (size_t)(block_begin + bi) * Q6_K_REPACKED_GROUP_BYTES,
					   Q6_K_REPACKED_GROUP_BYTES);

		const uint8_t *restrict dblk =
			group + ((size_t)(block_begin + bi) * Q6_K_REPACKED_GROUP_BYTES);
		const uint16_t *restrict ds = (const uint16_t *)(dblk + Q6_K_REPACKED_OFF_D);

		for (int r = 0; r < MR; r++) {
			g_q6k_d_cache[bi][r]	   = f16_to_f32_fast(ds[r]);
			const uint8_t *restrict ql = dblk + Q6_K_REPACKED_OFF_QL + ((size_t)r * 128);
			const uint8_t *restrict qh = dblk + Q6_K_REPACKED_OFF_QH + ((size_t)r * 64);
			int8_t *restrict a		   = g_q6k_unpack_cache[bi][r];
			q6_k_unpack_2blk(ql, qh, a);
		}
	}
	return 1;
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
static void matmul_q6_k_repacked_q8_k_qonly_f32_vec_i8mm(const void *w,
														 const q8_k_block *restrict xq,
														 size_t xq_row_stride_blocks,
														 float *restrict y, int y_row_stride, int n,
														 int k, int m) {
	int			   blocks_per_row = k / 256;
	const uint8_t *Wb			  = w;
	int			   i			  = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *group = (const uint8_t *)Wb + ((size_t)(i / Q6_K_REPACKED_ROWS)) *
														 blocks_per_row * Q6_K_REPACKED_GROUP_BYTES;

		if (!q6k_cache_fill(group, 0, blocks_per_row)) {
			for (int t = 0; t < m; t++)
				matmul_q6_k_repacked_q8_k_qonly_f32_vec_single(
					group, xq + ((size_t)t * xq_row_stride_blocks),
					y + ((size_t)t * y_row_stride) + i, Q6_K_REPACKED_ROWS, k);
			continue;
		}
		int8_t (*q_unpack_cache)[MR][256] = g_q6k_unpack_cache;
		float (*d_w_cache)[MR]			  = g_q6k_d_cache;

		int t = 0;
		for (; t + I8MM_NR <= m; t += I8MM_NR) {
			float32x4_t facc[MR / 2][I8MM_NR / 2];
			for (int p = 0; p < MR / 2; p++)
				for (int c = 0; c < I8MM_NR / 2; c++)
					facc[p][c] = vdupq_n_f32(0.0f);

			const q8_k_block *xrow[I8MM_NR];
			for (int c = 0; c < I8MM_NR; c++)
				xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks);

			for (int bi = 0; bi < blocks_per_row; bi++) {
				const uint8_t *restrict dblk = group + ((size_t)bi * Q6_K_REPACKED_GROUP_BYTES);
				const int8_t *restrict scs	 = (const int8_t *)(dblk + Q6_K_REPACKED_OFF_SCALES);

				float d_xq_arr[I8MM_NR];
				const int8_t *restrict q8p[I8MM_NR];
				for (int c = 0; c < I8MM_NR; c++) {
					d_xq_arr[c] = xrow[c][bi].d;
					q8p[c]		= xrow[c][bi].qs;
				}

				int32x4_t iacc[MR / 2][I8MM_NR / 2];
				for (int p = 0; p < MR / 2; p++)
					for (int c = 0; c < I8MM_NR / 2; c++)
						iacc[p][c] = vdupq_n_s32(0);

				for (int j = 0; j < 16; j++) {
					int8x16_t bvec[I8MM_NR / 2][2];
					for (int cp = 0; cp < I8MM_NR / 2; cp++) {
						const int8_t   *xca = q8p[2 * cp] + 16 * j;
						const int8_t   *xcb = q8p[2 * cp + 1] + 16 * j;
						const int8x16_t xl	= vld1q_s8(xca);
						const int8x16_t xh	= vld1q_s8(xcb);
						bvec[cp][0]			= vcombine_s8(vget_low_s8(xl), vget_low_s8(xh));
						bvec[cp][1]			= vcombine_s8(vget_high_s8(xl), vget_high_s8(xh));
					}

					for (int p = 0; p < MR / 2; p++) {
						const int8_t   *wa = q_unpack_cache[bi][2 * p] + 16 * j;
						const int8_t   *wb = q_unpack_cache[bi][2 * p + 1] + 16 * j;
						const int8x16_t wl = vld1q_s8(wa);
						const int8x16_t wh = vld1q_s8(wb);
						const int8x16_t a0 = vcombine_s8(vget_low_s8(wl), vget_low_s8(wh));
						const int8x16_t a1 = vcombine_s8(vget_high_s8(wl), vget_high_s8(wh));

						const int8_t   *sc0 = scs + ((size_t)(2 * p) * 16);
						const int8_t   *sc1 = scs + ((size_t)(2 * p + 1) * 16);
						const int32x4_t sv	= vcombine_s32(vdup_n_s32(sc0[j]), vdup_n_s32(sc1[j]));

						for (int cp = 0; cp < I8MM_NR / 2; cp++) {
							int32x4_t tt = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a0, bvec[cp][0]),
													  a1, bvec[cp][1]);
							iacc[p][cp]	 = vmlaq_s32(iacc[p][cp], tt, sv);
						}
					}
				}

				for (int p = 0; p < MR / 2; p++) {
					const float32x4_t srow = vcombine_f32(vdup_n_f32(d_w_cache[bi][2 * p]),
														  vdup_n_f32(d_w_cache[bi][2 * p + 1]));
					for (int cp = 0; cp < I8MM_NR / 2; cp++) {
						const float32x4_t dcol = vzip1q_f32(vdupq_n_f32(d_xq_arr[2 * cp]),
															vdupq_n_f32(d_xq_arr[2 * cp + 1]));
						facc[p][cp]			   = vfmaq_f32(facc[p][cp], vcvtq_f32_s32(iacc[p][cp]),
														   vmulq_f32(srow, dcol));
					}
				}
			}

			store_i8mm_acc_2x2(facc, y, y_row_stride, i, t);
		}

		for (; t < m; t++)
			matmul_q6_k_repacked_q8_k_qonly_f32_vec_single(
				group, xq + ((size_t)t * xq_row_stride_blocks), y + ((size_t)t * y_row_stride) + i,
				Q6_K_REPACKED_ROWS, k);
	}

	if (i < n)
		matmul_q6_k_repacked_q8_k_qonly_f32_vec_single(
			(const uint8_t *)Wb +
				((size_t)(i / Q6_K_REPACKED_ROWS)) * blocks_per_row * Q6_K_REPACKED_GROUP_BYTES,
			xq, y + (size_t)i, n - i, k);
}
#endif

#define NR 4
static void matmul_q6_k_repacked_q8_k_qonly_f32_vec(const void *w, const q8_k_block *restrict xq,
													size_t xq_row_stride_blocks, float *restrict y,
													int y_row_stride, int n, int k, int m) {
	int			   blocks_per_row = k / 256;
	const uint8_t *Wb			  = w;
	int			   i			  = 0;

	for (; i + MR <= n; i += MR) {
		const uint8_t *group = (const uint8_t *)Wb + ((size_t)(i / Q6_K_REPACKED_ROWS)) *
														 blocks_per_row * Q6_K_REPACKED_GROUP_BYTES;
		const size_t   cache_block = (size_t)MR * 256 + (size_t)MR * sizeof(float);
		int			   chunk	   = blocks_per_row;
		if ((size_t)blocks_per_row * cache_block > (size_t)L1D_SIZE_BYTES * 3 / 4) {
			chunk = (int)(((size_t)L1D_SIZE_BYTES / 2) / cache_block);
			if (chunk < 2)
				chunk = MIN(2, blocks_per_row);
		}

		if (!q6k_cache_fill(group, 0, MIN(chunk, blocks_per_row))) {
			for (int t = 0; t < m; t++)
				matmul_q6_k_repacked_q8_k_qonly_f32_vec_single(
					group, xq + ((size_t)t * xq_row_stride_blocks),
					y + ((size_t)t * y_row_stride) + i, Q6_K_REPACKED_ROWS, k);
			continue;
		}
		int8_t (*q_unpack_cache)[MR][256] = g_q6k_unpack_cache;
		float (*d_w_cache)[MR]			  = g_q6k_d_cache;

		for (int b0 = 0, first = 1; b0 < blocks_per_row; b0 += chunk, first = 0) {
			int nb = MIN(chunk, blocks_per_row - b0);
			if (!first)
				q6k_cache_fill(group, b0, nb);
			int t = 0;
			for (; t + NR <= m; t += NR) {
				float32x4_t acc_row[MR];
				for (int r = 0; r < MR; r++)
					acc_row[r] = vdupq_n_f32(0.0f);

				const q8_k_block *xrow[NR];
				for (int c = 0; c < NR; c++)
					xrow[c] = xq + ((size_t)(t + c) * xq_row_stride_blocks + b0);

				for (int bi = 0; bi < nb; bi++) {
					if (bi + 1 < nb) {
						for (int c = 0; c < NR; c++)
							prefetch_range((const char *)&xrow[c][bi + 1], sizeof(q8_k_block), 3,
										   64);
					}
					const uint8_t *restrict dblk =
						group + ((size_t)(b0 + bi) * Q6_K_REPACKED_GROUP_BYTES);
					float *d_w = d_w_cache[bi];

					float xd_arr[NR];
					for (int c = 0; c < NR; c++) {
						const q8_k_block *restrict yb = &xrow[c][bi];
						xd_arr[c]					  = yb->d;
					}
					const float32x4_t xd_vec = vld1q_f32(xd_arr);

					for (int r = 0; r < MR; r += 2) {
						const int8_t *restrict sc0 =
							(const int8_t *)(dblk + Q6_K_REPACKED_OFF_SCALES + ((size_t)r * 16));
						const int8_t *restrict sc1 =
							(const int8_t *)(dblk + Q6_K_REPACKED_OFF_SCALES +
											 ((size_t)(r + 1) * 16));
						const int8_t *restrict a0 = q_unpack_cache[bi][r];
						const int8_t *restrict a1 = q_unpack_cache[bi][r + 1];

						int32x4_t total0_vec = vdupq_n_s32(0);
						int32x4_t total1_vec = vdupq_n_s32(0);
						for (int j = 0; j < 16; j++) {
							int8x16_t xv[NR];
							for (int c = 0; c < NR; c++)
								xv[c] = vld1q_s8(xrow[c][bi].qs + 16 * j);
							total0_vec = vmlaq_n_s32(total0_vec,
													 dot16_x4(vld1q_s8(a0 + 16 * j), xv), sc0[j]);
							total1_vec = vmlaq_n_s32(total1_vec,
													 dot16_x4(vld1q_s8(a1 + 16 * j), xv), sc1[j]);
						}

						float32x4_t total0_f = vcvtq_f32_s32(total0_vec);
						float32x4_t d_xd0	 = vmulq_f32(vdupq_n_f32(d_w[r]), xd_vec);
						acc_row[r]			 = vfmaq_f32(acc_row[r], total0_f, d_xd0);
						float32x4_t total1_f = vcvtq_f32_s32(total1_vec);
						float32x4_t d_xd1	 = vmulq_f32(vdupq_n_f32(d_w[r + 1]), xd_vec);
						acc_row[r + 1]		 = vfmaq_f32(acc_row[r + 1], total1_f, d_xd1);
					}
				}

				store_acc_row_mr_nr(acc_row, y, y_row_stride, i, t, NR, !first);
			}
		}

		for (int t = m & ~(NR - 1); t < m; t++)
			matmul_q6_k_repacked_q8_k_qonly_f32_vec_single(
				group, xq + ((size_t)t * xq_row_stride_blocks), y + ((size_t)t * y_row_stride) + i,
				Q6_K_REPACKED_ROWS, k);
	}

	if (i < n)
		matmul_q6_k_repacked_q8_k_qonly_f32_vec_single(
			(const uint8_t *)Wb +
				((size_t)(i / Q6_K_REPACKED_ROWS)) * blocks_per_row * Q6_K_REPACKED_GROUP_BYTES,
			xq, y + (size_t)i, n - i, k);
}
#undef NR

void matmul_q6_k_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,
										 size_t		 xq_row_stride_blocks, float *restrict y,
										 int y_row_stride, int n, int k, int m) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
	qk_i8mm_fn i8mm = matmul_q6_k_repacked_q8_k_qonly_f32_vec_i8mm;
#else
	qk_i8mm_fn i8mm = NULL;
#endif
	qk_repacked_run(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, Q6_K_REPACKED_ROWS,
					matmul_q6_k_repacked_q8_k_qonly_f32_rows_range,
					matmul_q6_k_repacked_q8_k_qonly_f32_vec_single,
					matmul_q6_k_repacked_q8_k_qonly_f32_vec, NULL, i8mm);
}

static inline __attribute__((always_inline)) void
iq_q8k_matmul_qonly_row(const void *w, const q8_k_block *restrict xq, float *restrict y, int n,
						int k, size_t block_size, bool sixteen, float factor,
						void (*unpack_fn)(const void *, int8_t *, float *)) {
	int			   bpr = k / 256;
	size_t		   rs  = (size_t)bpr * block_size;
	const uint8_t *wb  = w;
	int8_t		   vals[256];
	float		   sc[16];
	for (int i = 0; i < n; i++) {
		const uint8_t *row	= wb + (size_t)i * rs;
		float		   sumf = 0.0f;
		for (int bi = 0; bi < bpr; bi++) {
			const uint8_t *bp = row + (size_t)bi * block_size;
			unpack_fn(bp, vals, sc);
			const int8_t *q8	= xq[bi].qs;
			float		  dw	= f16_to_f32_fast(*(const uint16_t *)bp);
			float		  coeff = (factor * dw) * xq[bi].d;
			int32_t		  tot	= 0;
			if (sixteen) {
				for (int gg = 0; gg < 8; gg++) {
					int32_t s0 = neon_dot16(vals + gg * 32, q8 + gg * 32);
					int32_t s1 = neon_dot16(vals + gg * 32 + 16, q8 + gg * 32 + 16);
					tot += (int32_t)sc[2 * gg] * s0 + (int32_t)sc[2 * gg + 1] * s1;
				}
			} else {
				for (int gg = 0; gg < 8; gg++)
					tot += (int32_t)sc[gg] * neon_dot32(vals + gg * 32, q8 + gg * 32);
			}
			sumf = fmaf(coeff, (float)tot, sumf);
		}
		y[i] = sumf;
	}
}
static void iq2_s_unpack_ad(const void *b, int8_t *vals, float *sc) {
	iq2_s_unpack((const iq2_s_block *)b, vals, sc);
}

static void iq2_xxs_unpack_ad(const void *b, int8_t *vals, float *sc) {
	iq2_xxs_unpack((const iq2_xxs_block *)b, vals, sc);
}

static void iq3_xxs_unpack_ad(const void *b, int8_t *vals, float *sc) {
	iq3_xxs_unpack((const iq3_xxs_block *)b, vals, sc);
}

static void iq4_xs_unpack_ad(const void *b, int8_t *vals, float *sc) {
	iq4_xs_unpack((const iq4_xs_block *)b, vals, sc);
}

#define MATMUL_IQ_F32_A64(name, block_t, unpack_fn, nsc, factor)                                   \
	void matmul_##name##_q8_k_f32(const void *w, const float *restrict x, float *restrict y,       \
								  int n, int k, quant_scratch *qs) {                               \
		int bpr = k / 256;                                                                         \
		quant_scratch_ensure(qs, (size_t)bpr * sizeof(q8_k_block));                                \
		quantize_q8_k(x, (q8_k_block *)qs->q8_buf.p, k);                                           \
		iq_q8k_matmul_qonly_row(w, (const q8_k_block *)qs->q8_buf.p, y, n, k, sizeof(block_t),     \
								nsc == 16, factor, unpack_fn);                                     \
	}
MATMUL_IQ_F32_A64(iq2_s, iq2_s_block, iq2_s_unpack_ad, 16, 0.125f)
MATMUL_IQ_F32_A64(iq2_xxs, iq2_xxs_block, iq2_xxs_unpack_ad, 8, 0.125f)
MATMUL_IQ_F32_A64(iq3_xxs, iq3_xxs_block, iq3_xxs_unpack_ad, 8, 0.25f)
MATMUL_IQ_F32_A64(iq4_xs, iq4_xs_block, iq4_xs_unpack_ad, 8, 1.0f)
#undef MATMUL_IQ_F32_A64

enum { IQ_KIND_2S, IQ_KIND_2XXS, IQ_KIND_3XXS, IQ_KIND_4XS };

static void iq2_s_row_fused(const uint8_t *w, size_t wb_row, int bpr, const q8_k_block *xq,
							float *y, int n);
static void iq2_xxs_row_fused(const uint8_t *w, size_t wb_row, int bpr, const q8_k_block *xq,
							  float *y, int n);
static void iq3_xxs_row_fused(const uint8_t *w, size_t wb_row, int bpr, const q8_k_block *xq,
							  float *y, int n);
static void iq4_xs_row_fused(const uint8_t *w, size_t wb_row, int bpr, const q8_k_block *xq,
							 float *y, int n);

static void iq_qonly_rows(const void *w, size_t wb_row, int bpr, iq_unpack_fn unpack, int nsc,
						  size_t wsz, float		 factor, const q8_k_block *restrict xq,
						  float *restrict y, int n) {
	int8_t vals[256];
	float  sc[16];
	for (int i = 0; i < n; i++) {
		const uint8_t *row	= (const uint8_t *)w + (size_t)i * wb_row;
		float		   sumf = 0.0f;
		for (int bi = 0; bi < bpr; bi++) {
			const uint8_t *bp = row + (size_t)bi * wsz;
			unpack(bp, vals, sc);
			float		  dw	= f16_to_f32_fast(*(const uint16_t *)bp);
			float		  coeff = (factor * dw) * xq[bi].d;
			const int8_t *q8	= xq[bi].qs;
			int32_t		  tot	= 0;
			if (nsc == 16) {
				for (int g = 0; g < 8; g++)
					tot +=
						(int32_t)sc[2 * g] * neon_dot16(vals + g * 32, q8 + g * 32) +
						(int32_t)sc[2 * g + 1] * neon_dot16(vals + g * 32 + 16, q8 + g * 32 + 16);
			} else {
				for (int g = 0; g < 8; g++)
					tot += (int32_t)sc[g] * neon_dot32(vals + g * 32, q8 + g * 32);
			}
			sumf = fmaf(coeff, (float)tot, sumf);
		}
		y[i] = sumf;
	}
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
static void iq_qonly_batch_i8mm(const int8_t *vc, const float *sc, const float *dwv, float factor,
								int bpr, const q8_k_block *restrict xq, size_t xs,
								float *restrict y, int ys, int i0, int m, int nsc) {
	for (int t = 0; t + 4 <= m; t += 4) {
		float32x4_t facc[IQ_MR / 2][2];
		for (int q = 0; q < IQ_MR / 2; q++)
			for (int c = 0; c < 2; c++)
				facc[q][c] = vdupq_n_f32(0.0f);
		const q8_k_block *xr[4];
		for (int c = 0; c < 4; c++)
			xr[c] = xq + (size_t)(t + c) * xs;
		for (int bi = 0; bi < bpr; bi++) {
			float xd[4];
			for (int c = 0; c < 4; c++)
				xd[c] = xr[c][bi].d;
			for (int q = 0; q < IQ_MR / 2; q++) {
				const int8_t *r0 = vc + ((size_t)(bi * IQ_MR + 2 * q)) * 256;
				const int8_t *r1 = vc + ((size_t)(bi * IQ_MR + 2 * q + 1)) * 256;
				const float	 *s0 = sc + ((size_t)(bi * IQ_MR + 2 * q)) * 16;
				const float	 *s1 = sc + ((size_t)(bi * IQ_MR + 2 * q + 1)) * 16;

				int32x4_t it[2] = {vdupq_n_s32(0), vdupq_n_s32(0)};
				if (nsc == 16) {
					for (int g = 0; g < 8; g += 2) {
						int8x16_t av0[4];
						av0[0] = vcombine_s8(vld1_s8(r0 + g * 32), vld1_s8(r1 + g * 32));
						av0[1] = vcombine_s8(vld1_s8(r0 + g * 32 + 8), vld1_s8(r1 + g * 32 + 8));
						av0[2] = vcombine_s8(vld1_s8(r0 + g * 32 + 16), vld1_s8(r1 + g * 32 + 16));
						av0[3] = vcombine_s8(vld1_s8(r0 + g * 32 + 24), vld1_s8(r1 + g * 32 + 24));
						int8x16_t av1[4];
						av1[0] = vcombine_s8(vld1_s8(r0 + g * 32 + 32), vld1_s8(r1 + g * 32 + 32));
						av1[1] = vcombine_s8(vld1_s8(r0 + g * 32 + 40), vld1_s8(r1 + g * 32 + 40));
						av1[2] = vcombine_s8(vld1_s8(r0 + g * 32 + 48), vld1_s8(r1 + g * 32 + 48));
						av1[3] = vcombine_s8(vld1_s8(r0 + g * 32 + 56), vld1_s8(r1 + g * 32 + 56));
						for (int c = 0; c < 2; c++) {
							const int8_t *b0 = xr[2 * c][bi].qs + g * 32;
							const int8_t *b1 = xr[2 * c + 1][bi].qs + g * 32;
							int8x16_t	  bH0[2], bT0[2], bH1[2], bT1[2];
							bH0[0] = vcombine_s8(vld1_s8(b0), vld1_s8(b1));
							bH0[1] = vcombine_s8(vld1_s8(b0 + 8), vld1_s8(b1 + 8));
							bT0[0] = vcombine_s8(vld1_s8(b0 + 16), vld1_s8(b1 + 16));
							bT0[1] = vcombine_s8(vld1_s8(b0 + 24), vld1_s8(b1 + 24));
							bH1[0] = vcombine_s8(vld1_s8(b0 + 32), vld1_s8(b1 + 32));
							bH1[1] = vcombine_s8(vld1_s8(b0 + 40), vld1_s8(b1 + 40));
							bT1[0] = vcombine_s8(vld1_s8(b0 + 48), vld1_s8(b1 + 48));
							bT1[1] = vcombine_s8(vld1_s8(b0 + 56), vld1_s8(b1 + 56));

							int32x4_t sA = vmmlaq_s32(vdupq_n_s32(0), av0[0], bH0[0]);
							sA			 = vmmlaq_s32(sA, av0[1], bH0[1]);
							int32x4_t sB = vmmlaq_s32(vdupq_n_s32(0), av0[2], bT0[0]);
							sB			 = vmmlaq_s32(sB, av0[3], bT0[1]);
							int32x4_t sC = vmmlaq_s32(vdupq_n_s32(0), av1[0], bH1[0]);
							sC			 = vmmlaq_s32(sC, av1[1], bH1[1]);
							int32x4_t sD = vmmlaq_s32(vdupq_n_s32(0), av1[2], bT1[0]);
							sD			 = vmmlaq_s32(sD, av1[3], bT1[1]);
							int32x4_t q0 = {(int32_t)s0[2 * g + 0], (int32_t)s0[2 * g + 0],
											(int32_t)s1[2 * g + 0], (int32_t)s1[2 * g + 0]};
							int32x4_t q1 = {(int32_t)s0[2 * g + 1], (int32_t)s0[2 * g + 1],
											(int32_t)s1[2 * g + 1], (int32_t)s1[2 * g + 1]};
							int32x4_t q2 = {(int32_t)s0[2 * g + 2], (int32_t)s0[2 * g + 2],
											(int32_t)s1[2 * g + 2], (int32_t)s1[2 * g + 2]};
							int32x4_t q3 = {(int32_t)s0[2 * g + 3], (int32_t)s0[2 * g + 3],
											(int32_t)s1[2 * g + 3], (int32_t)s1[2 * g + 3]};
							it[c]		 = vmlaq_s32(it[c], sA, q0);
							it[c]		 = vmlaq_s32(it[c], sB, q1);
							it[c]		 = vmlaq_s32(it[c], sC, q2);
							it[c]		 = vmlaq_s32(it[c], sD, q3);
						}
					}
				} else {
					for (int g = 0; g < 8; g++) {
						int8x16_t av[4];
						av[0] = vcombine_s8(vld1_s8(r0 + g * 32), vld1_s8(r1 + g * 32));
						av[1] = vcombine_s8(vld1_s8(r0 + g * 32 + 8), vld1_s8(r1 + g * 32 + 8));
						av[2] = vcombine_s8(vld1_s8(r0 + g * 32 + 16), vld1_s8(r1 + g * 32 + 16));
						av[3] = vcombine_s8(vld1_s8(r0 + g * 32 + 24), vld1_s8(r1 + g * 32 + 24));
						for (int c = 0; c < 2; c++) {
							const int8_t *b0 = xr[2 * c][bi].qs + g * 32;
							const int8_t *b1 = xr[2 * c + 1][bi].qs + g * 32;
							int8x16_t	  bv[4];
							bv[0]		  = vcombine_s8(vld1_s8(b0), vld1_s8(b1));
							bv[1]		  = vcombine_s8(vld1_s8(b0 + 8), vld1_s8(b1 + 8));
							bv[2]		  = vcombine_s8(vld1_s8(b0 + 16), vld1_s8(b1 + 16));
							bv[3]		  = vcombine_s8(vld1_s8(b0 + 24), vld1_s8(b1 + 24));
							int32x4_t s	  = vdupq_n_s32(0);
							s			  = vmmlaq_s32(s, av[0], bv[0]);
							s			  = vmmlaq_s32(s, av[1], bv[1]);
							s			  = vmmlaq_s32(s, av[2], bv[2]);
							s			  = vmmlaq_s32(s, av[3], bv[3]);
							int32x4_t scv = {(int32_t)s0[g], (int32_t)s0[g], (int32_t)s1[g],
											 (int32_t)s1[g]};
							it[c]		  = vmlaq_s32(it[c], s, scv);
						}
					}
				}
				{
					float32x4_t dw0 = {dwv[bi * IQ_MR + 2 * q], dwv[bi * IQ_MR + 2 * q],
									   dwv[bi * IQ_MR + 2 * q + 1], dwv[bi * IQ_MR + 2 * q + 1]};
					float32x4_t xv0 = {xd[0], xd[1], xd[0], xd[1]};
					float32x4_t xv1 = {xd[2], xd[3], xd[2], xd[3]};
					float32x4_t c0	= vmulq_f32(vmulq_n_f32(dw0, factor), xv0);
					float32x4_t c1	= vmulq_f32(vmulq_n_f32(dw0, factor), xv1);
					facc[q][0]		= vfmaq_f32(facc[q][0], c0, vcvtq_f32_s32(it[0]));
					facc[q][1]		= vfmaq_f32(facc[q][1], c1, vcvtq_f32_s32(it[1]));
				}
			}
		}
		for (int q = 0; q < IQ_MR / 2; q++) {
			for (int cp = 0; cp < 2; cp++) {
				float tmp[4];
				vst1q_f32(tmp, facc[q][cp]);
				y[(size_t)(t + 2 * cp) * ys + i0 + 2 * q]		  = tmp[0];
				y[(size_t)(t + 2 * cp + 1) * ys + i0 + 2 * q]	  = tmp[1];
				y[(size_t)(t + 2 * cp) * ys + i0 + 2 * q + 1]	  = tmp[2];
				y[(size_t)(t + 2 * cp + 1) * ys + i0 + 2 * q + 1] = tmp[3];
			}
		}
	}
}
#endif

static void iq_qonly_batch(const void *w, size_t wb_row, int bpr, iq_unpack_fn unpack, int nsc,
						   size_t wsz, const q8_k_block *restrict xq, size_t xs, float *restrict y,
						   int ys, int n, int k, int m, int kind) {
	UNUSED(k);
	float factor = kind == IQ_KIND_3XXS ? 0.25f : (kind == IQ_KIND_4XS ? 1.0f : 0.125f);
	if (m == 1) {
		const uint8_t *wu	= w;
		int			   bpri = (int)(wb_row / wsz);
		if (kind == IQ_KIND_2S)
			iq2_s_row_fused(wu, wb_row, bpri, xq, y, n);
		else if (kind == IQ_KIND_2XXS)
			iq2_xxs_row_fused(wu, wb_row, bpri, xq, y, n);
		else if (kind == IQ_KIND_3XXS)
			iq3_xxs_row_fused(wu, wb_row, bpri, xq, y, n);
		else
			iq4_xs_row_fused(wu, wb_row, bpri, xq, y, n);
		return;
	}
	if (xs == 0)
		xs = (size_t)bpr;
	static _Thread_local int8_t *vc	 = NULL;
	static _Thread_local float	*sc	 = NULL;
	static _Thread_local float	*dwv = NULL;
	static _Thread_local int	 cap = 0;
	int							 i	 = 0;
	for (; i + IQ_MR <= n; i += IQ_MR) {
		int need = bpr * IQ_MR;
		if (need > cap || !vc || !sc || !dwv) {
			if (!vc || !sc || !dwv)
				cap = 0;
			int8_t *nv = xrealloc(vc, (size_t)need * 256);
			float  *ns = xrealloc(sc, (size_t)need * 16 * sizeof(float));
			float  *nd = xrealloc(dwv, (size_t)need * sizeof(float));
			if (!nv || !ns || !nd) {
				for (int t = 0; t < m; t++)
					iq_qonly_rows((const uint8_t *)w + (size_t)i * wb_row, wb_row, bpr, unpack, nsc,
								  wsz, factor, xq + (size_t)t * xs, y + (size_t)t * ys + i, IQ_MR);
				continue;
			}
			vc	= nv;
			sc	= ns;
			dwv = nd;
			cap = need;
			tlocal_register((void **)&vc);
			tlocal_register((void **)&sc);
			tlocal_register((void **)&dwv);
		}
		for (int bi = 0; bi < bpr; bi++)
			for (int r = 0; r < IQ_MR; r++) {
				const uint8_t *bp =
					(const uint8_t *)w + (size_t)(i + r) * wb_row + (size_t)bi * wsz;
				unpack(bp, vc + ((size_t)(bi * IQ_MR + r)) * 256,
					   sc + ((size_t)(bi * IQ_MR + r)) * 16);
				dwv[bi * IQ_MR + r] = f16_to_f32_fast(*(const uint16_t *)bp);
			}
		int t = 0;
#if defined(__ARM_FEATURE_MATMUL_INT8)
		if (m >= 4) {
			int t4 = m & ~3;
			iq_qonly_batch_i8mm(vc, sc, dwv, factor, bpr, xq, xs, y, ys, i, t4, nsc);
			t = t4;
		}
#endif
		for (; t + IQ_NR <= m; t += IQ_NR) {
			float			  acc[IQ_MR][IQ_NR] = {{0}};
			const q8_k_block *xr[IQ_NR];
			for (int c = 0; c < IQ_NR; c++)
				xr[c] = xq + (size_t)(t + c) * xs;
			for (int bi = 0; bi < bpr; bi++) {
				float xd[IQ_NR];
				for (int c = 0; c < IQ_NR; c++)
					xd[c] = xr[c][bi].d;
				for (int r = 0; r < IQ_MR; r++) {
					int8_t *vv = vc + ((size_t)(bi * IQ_MR + r)) * 256;
					float  *ss = sc + ((size_t)(bi * IQ_MR + r)) * 16;
					float	dw = dwv[bi * IQ_MR + r];
					for (int c = 0; c < IQ_NR; c++) {
						const int8_t *qq  = xr[c][bi].qs;
						int32_t		  tot = 0;
						if (nsc == 16) {
							for (int g = 0; g < 8; g++)
								tot += (int32_t)ss[2 * g] * neon_dot16(vv + g * 32, qq + g * 32) +
									   (int32_t)ss[2 * g + 1] *
										   neon_dot16(vv + g * 32 + 16, qq + g * 32 + 16);
						} else {
							for (int g = 0; g < 8; g++)
								tot += (int32_t)ss[g] * neon_dot32(vv + g * 32, qq + g * 32);
						}
						acc[r][c] = fmaf((factor * dw) * xd[c], (float)tot, acc[r][c]);
					}
				}
			}
			for (int r = 0; r < IQ_MR; r++)
				for (int c = 0; c < IQ_NR; c++)
					y[(size_t)(t + c) * ys + i + r] = acc[r][c];
		}
		for (; t < m; t++) {
			const q8_k_block *xb = xq + (size_t)t * xs;
			for (int r = 0; r < IQ_MR; r++) {
				float sacc = 0.0f;
				for (int bi = 0; bi < bpr; bi++) {
					int8_t *vv	= vc + ((size_t)(bi * IQ_MR + r)) * 256;
					float  *ss	= sc + ((size_t)(bi * IQ_MR + r)) * 16;
					int32_t tot = 0;
					if (nsc == 16) {
						for (int g = 0; g < 8; g++)
							tot +=
								(int32_t)ss[2 * g] * neon_dot16(vv + g * 32, xb[bi].qs + g * 32) +
								(int32_t)ss[2 * g + 1] *
									neon_dot16(vv + g * 32 + 16, xb[bi].qs + g * 32 + 16);
					} else {
						for (int g = 0; g < 8; g++)
							tot += (int32_t)ss[g] * neon_dot32(vv + g * 32, xb[bi].qs + g * 32);
					}
					sacc = fmaf((factor * dwv[bi * IQ_MR + r]) * xb[bi].d, (float)tot, sacc);
				}
				y[(size_t)t * ys + i + r] = sacc;
			}
		}
	}
	for (; i < n; i++) {
		for (int t = 0; t < m; t++)
			iq_qonly_rows((const uint8_t *)w + (size_t)i * wb_row, wb_row, bpr, unpack, nsc, wsz,
						  factor, xq + (size_t)t * xs, y + (size_t)t * ys + i, 1);
	}
}
static void iq2_s_row_fused(const uint8_t *w, size_t wb_row, int bpr, const q8_k_block *xq,
							float *y, int n) {
	for (int i = 0; i < n; i++) {
		const uint8_t *row	= w + (size_t)i * wb_row;
		float		   sumf = 0.0f;
		for (int bi = 0; bi < bpr; bi++) {
			const iq2_s_block *b = (const iq2_s_block *)(row + (size_t)bi * sizeof(iq2_s_block));
			if (bi + 2 < bpr)
				PREFETCH(row + (size_t)(bi + 2) * sizeof(iq2_s_block));
			float	d	= f16_to_f32_fast(b->d);
			int32_t tot = 0;
			for (int ib = 0; ib < 8; ib++) {
				uint8_t		   sb = b->scales[ib];
				int			   m0 = 1 + 2 * (sb & 0xf);
				int			   m1 = 1 + 2 * (sb >> 4);
				const uint8_t *qs = b->qs + ib * 4;
				const uint8_t *sg = b->qs + 32 + ib * 4;
				uint8_t		   qh = b->qh[ib];
				for (int l = 0; l < 4; l += 2) {
					int8x16_t wv = vcombine_s8(
						iq_apply_signs8(
							vld1_u8((const uint8_t
										 *)&ggml_iq2s_grid[qs[l] | ((qh << (8 - 2 * l)) & 0x300)]),
							sg[l]),
						iq_apply_signs8(
							vld1_u8(
								(const uint8_t *)&ggml_iq2s_grid[qs[l + 1] |
																 ((qh << (6 - 2 * l)) & 0x300)]),
							sg[l + 1]));
					tot += ((l < 2) ? m0 : m1) *
						   neon_dot16((const int8_t *)&wv, xq[bi].qs + ib * 32 + l * 8);
				}
			}
			sumf = fmaf((0.125f * d) * xq[bi].d, (float)tot, sumf);
		}
		y[i] = sumf;
	}
}

static void iq2_xxs_row_fused(const uint8_t *w, size_t wb_row, int bpr, const q8_k_block *xq,
							  float *y, int n) {
	int i = 0;
	for (; i + MR <= n; i += MR) {
		float		   acc[MR] = {0};
		const uint8_t *base[MR];
		for (int r = 0; r < MR; r++)
			base[r] = w + (size_t)(i + r) * wb_row;
		for (int bi = 0; bi < bpr; bi++) {
			if (bi + 2 < bpr)
				for (int r = 0; r < MR; r++)
					PREFETCH(base[r] + (size_t)(bi + 2) * sizeof(iq2_xxs_block));
			const int8_t *q8 = xq[bi].qs;
			float		  dw[MR];
			for (int r = 0; r < MR; r++)
				dw[r] = f16_to_f32_fast(
					((const iq2_xxs_block *)(base[r] + (size_t)bi * sizeof(iq2_xxs_block)))->d);
			int32_t tot[MR] = {0};
			for (int ib = 0; ib < 8; ib++) {
				for (int r = 0; r < MR; r++) {
					const iq2_xxs_block *b =
						(const iq2_xxs_block *)(base[r] + (size_t)bi * sizeof(iq2_xxs_block));
					uint32_t aux[2];
					memcpy(aux, b->qs + 4 * ib, 8);
					const uint8_t *a   = (const uint8_t *)aux;
					uint32_t	   s   = aux[1];
					int8x16_t	   w01 = vcombine_s8(
						iq_apply_signs8(vld1_u8((const uint8_t *)&ggml_iq2xxs_grid[a[0]]),
										ggml_ksigns_iq2xs[s & 127]),
						iq_apply_signs8(vld1_u8((const uint8_t *)&ggml_iq2xxs_grid[a[1]]),
										ggml_ksigns_iq2xs[(s >> 7) & 127]));
					int8x16_t w23 = vcombine_s8(
						iq_apply_signs8(vld1_u8((const uint8_t *)&ggml_iq2xxs_grid[a[2]]),
										ggml_ksigns_iq2xs[(s >> 14) & 127]),
						iq_apply_signs8(vld1_u8((const uint8_t *)&ggml_iq2xxs_grid[a[3]]),
										ggml_ksigns_iq2xs[(s >> 21) & 127]));
					tot[r] += (1 + 2 * (int)(s >> 28)) *
							  (neon_dot16((const int8_t *)&w01, q8 + ib * 32) +
							   neon_dot16((const int8_t *)&w23, q8 + ib * 32 + 16));
				}
			}
			for (int r = 0; r < MR; r++)
				acc[r] = fmaf((0.125f * dw[r]) * xq[bi].d, (float)tot[r], acc[r]);
		}
		for (int r = 0; r < MR; r++)
			y[i + r] = acc[r];
	}
	for (; i < n; i++) {
		const iq2_xxs_block *row  = (const iq2_xxs_block *)(w + (size_t)i * wb_row);
		float				 sumf = 0.0f;
		for (int bi = 0; bi < bpr; bi++) {
			const iq2_xxs_block *b	 = &row[bi];
			float				 d	 = f16_to_f32_fast(b->d);
			int32_t				 tot = 0;
			for (int ib = 0; ib < 8; ib++) {
				uint32_t aux[2];
				memcpy(aux, b->qs + 4 * ib, 8);
				const uint8_t *a = (const uint8_t *)aux;
				uint32_t	   s = aux[1];
				int8x16_t	   w01 =
					vcombine_s8(iq_apply_signs8(vld1_u8((const uint8_t *)&ggml_iq2xxs_grid[a[0]]),
												ggml_ksigns_iq2xs[s & 127]),
								iq_apply_signs8(vld1_u8((const uint8_t *)&ggml_iq2xxs_grid[a[1]]),
												ggml_ksigns_iq2xs[(s >> 7) & 127]));
				int8x16_t w23 =
					vcombine_s8(iq_apply_signs8(vld1_u8((const uint8_t *)&ggml_iq2xxs_grid[a[2]]),
												ggml_ksigns_iq2xs[(s >> 14) & 127]),
								iq_apply_signs8(vld1_u8((const uint8_t *)&ggml_iq2xxs_grid[a[3]]),
												ggml_ksigns_iq2xs[(s >> 21) & 127]));
				tot += (1 + 2 * (int)(s >> 28)) *
					   (neon_dot16((const int8_t *)&w01, xq[bi].qs + ib * 32) +
						neon_dot16((const int8_t *)&w23, xq[bi].qs + ib * 32 + 16));
			}
			sumf = fmaf((0.125f * d) * xq[bi].d, (float)tot, sumf);
		}
		y[i] = sumf;
	}
}

static void iq3_xxs_row_fused(const uint8_t *w, size_t wb_row, int bpr, const q8_k_block *xq,
							  float *y, int n) {
	int i = 0;
	for (; i + MR <= n; i += MR) {
		float		   acc[MR] = {0};
		const uint8_t *base[MR];
		for (int r = 0; r < MR; r++)
			base[r] = w + (size_t)(i + r) * wb_row;
		for (int bi = 0; bi < bpr; bi++) {
			if (bi + 2 < bpr)
				for (int r = 0; r < MR; r++)
					PREFETCH(base[r] + (size_t)(bi + 2) * sizeof(iq3_xxs_block));
			const int8_t *q8 = xq[bi].qs;
			float		  dw[MR];
			for (int r = 0; r < MR; r++)
				dw[r] = f16_to_f32_fast(
					((const iq3_xxs_block *)(base[r] + (size_t)bi * sizeof(iq3_xxs_block)))->d);
			int32_t tot[MR] = {0};
			for (int ib = 0; ib < 8; ib++) {
				for (int r = 0; r < MR; r++) {
					const iq3_xxs_block *b =
						(const iq3_xxs_block *)(base[r] + (size_t)bi * sizeof(iq3_xxs_block));
					const uint8_t *qs = b->qs + ib * 8;
					uint32_t	   saux;
					memcpy(&saux, b->qs + 64 + 4 * ib, 4);
					uint8x8_t t0 = vreinterpret_u8_u32(
						(uint32x2_t){ggml_iq3xxs_grid[qs[0]], ggml_iq3xxs_grid[qs[1]]});
					uint8x8_t t1 = vreinterpret_u8_u32(
						(uint32x2_t){ggml_iq3xxs_grid[qs[2]], ggml_iq3xxs_grid[qs[3]]});
					uint8x8_t t2 = vreinterpret_u8_u32(
						(uint32x2_t){ggml_iq3xxs_grid[qs[4]], ggml_iq3xxs_grid[qs[5]]});
					uint8x8_t t3 = vreinterpret_u8_u32(
						(uint32x2_t){ggml_iq3xxs_grid[qs[6]], ggml_iq3xxs_grid[qs[7]]});
					int8x16_t w01 =
						vcombine_s8(iq_apply_signs8(t0, ggml_ksigns_iq2xs[saux & 127]),
									iq_apply_signs8(t1, ggml_ksigns_iq2xs[(saux >> 7) & 127]));
					int8x16_t w23 =
						vcombine_s8(iq_apply_signs8(t2, ggml_ksigns_iq2xs[(saux >> 14) & 127]),
									iq_apply_signs8(t3, ggml_ksigns_iq2xs[(saux >> 21) & 127]));
					tot[r] += (1 + 2 * (int)(saux >> 28)) *
							  (neon_dot16((const int8_t *)&w01, q8 + ib * 32) +
							   neon_dot16((const int8_t *)&w23, q8 + ib * 32 + 16));
				}
			}
			float cf = 0.25f * xq[bi].d;
			for (int r = 0; r < MR; r++)
				acc[r] = fmaf(cf * dw[r], (float)tot[r], acc[r]);
		}
		for (int r = 0; r < MR; r++)
			y[i + r] = acc[r];
	}
	for (; i < n; i++) {
		const iq3_xxs_block *row  = (const iq3_xxs_block *)(w + (size_t)i * wb_row);
		float				 sumf = 0.0f;
		for (int bi = 0; bi < bpr; bi++) {
			const iq3_xxs_block *b	 = &row[bi];
			float				 d	 = f16_to_f32_fast(b->d);
			const uint8_t		*qs	 = b->qs;
			int32_t				 tot = 0;
			for (int ib = 0; ib < 8; ib++) {
				uint32_t saux;
				memcpy(&saux, b->qs + 64 + 4 * ib, 4);
				uint8x8_t t0 = vreinterpret_u8_u32(
					(uint32x2_t){ggml_iq3xxs_grid[qs[0]], ggml_iq3xxs_grid[qs[1]]});
				uint8x8_t t1 = vreinterpret_u8_u32(
					(uint32x2_t){ggml_iq3xxs_grid[qs[2]], ggml_iq3xxs_grid[qs[3]]});
				uint8x8_t t2 = vreinterpret_u8_u32(
					(uint32x2_t){ggml_iq3xxs_grid[qs[4]], ggml_iq3xxs_grid[qs[5]]});
				uint8x8_t t3 = vreinterpret_u8_u32(
					(uint32x2_t){ggml_iq3xxs_grid[qs[6]], ggml_iq3xxs_grid[qs[7]]});
				int8x16_t w01 =
					vcombine_s8(iq_apply_signs8(t0, ggml_ksigns_iq2xs[saux & 127]),
								iq_apply_signs8(t1, ggml_ksigns_iq2xs[(saux >> 7) & 127]));
				int8x16_t w23 =
					vcombine_s8(iq_apply_signs8(t2, ggml_ksigns_iq2xs[(saux >> 14) & 127]),
								iq_apply_signs8(t3, ggml_ksigns_iq2xs[(saux >> 21) & 127]));
				tot += (1 + 2 * (int)(saux >> 28)) *
					   (neon_dot16((const int8_t *)&w01, xq[bi].qs + ib * 32) +
						neon_dot16((const int8_t *)&w23, xq[bi].qs + ib * 32 + 16));
				qs += 8;
			}
			sumf = fmaf((0.25f * d) * xq[bi].d, (float)tot, sumf);
		}
		y[i] = sumf;
	}
}

static void iq4_xs_row_fused(const uint8_t *w, size_t wb_row, int bpr, const q8_k_block *xq,
							 float *y, int n) {
	int8x16_t lut = vld1q_s8(kvalues_iq4nl);
	int		  i	  = 0;
	for (; i + MR <= n; i += MR) {
		float		   acc[MR] = {0};
		const uint8_t *base[MR];
		for (int r = 0; r < MR; r++)
			base[r] = w + (size_t)(i + r) * wb_row;
		for (int bi = 0; bi < bpr; bi++) {
			if (bi + 2 < bpr)
				for (int r = 0; r < MR; r++)
					PREFETCH(base[r] + (size_t)(bi + 2) * sizeof(iq4_xs_block));
			const int8_t *q8 = xq[bi].qs;
			float		  dw[MR];
			for (int r = 0; r < MR; r++)
				dw[r] = f16_to_f32_fast(
					((const iq4_xs_block *)(base[r] + (size_t)bi * sizeof(iq4_xs_block)))->d);
			int32_t tot[MR] = {0};
			for (int ib = 0; ib < 8; ib++) {
				for (int r = 0; r < MR; r++) {
					const iq4_xs_block *b =
						(const iq4_xs_block *)(base[r] + (size_t)bi * sizeof(iq4_xs_block));
					int		   sl = (b->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf;
					int		   sh = (b->scales_h >> (2 * ib)) & 3;
					int		   dl = (sl | (sh << 4)) - 32;
					uint8x16_t q  = vld1q_u8(b->qs + ib * 16);
					int8x16_t  w0 = vqtbl1q_s8(lut, vandq_u8(q, vdupq_n_u8(15)));
					int8x16_t  w1 = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
					tot[r] += dl * (neon_dot16((const int8_t *)&w0, q8 + ib * 32) +
									neon_dot16((const int8_t *)&w1, q8 + ib * 32 + 16));
				}
			}
			float cf = xq[bi].d;
			for (int r = 0; r < MR; r++)
				acc[r] = fmaf(cf * dw[r], (float)tot[r], acc[r]);
		}
		for (int r = 0; r < MR; r++)
			y[i + r] = acc[r];
	}
	for (; i < n; i++) {
		const iq4_xs_block *row	 = (const iq4_xs_block *)(w + (size_t)i * wb_row);
		float				sumf = 0.0f;
		for (int bi = 0; bi < bpr; bi++) {
			const iq4_xs_block *b	= &row[bi];
			float				d	= f16_to_f32_fast(b->d);
			int32_t				tot = 0;
			for (int ib = 0; ib < 8; ib++) {
				int		   sl = (b->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf;
				int		   sh = (b->scales_h >> (2 * ib)) & 3;
				int		   dl = (sl | (sh << 4)) - 32;
				uint8x16_t q  = vld1q_u8(b->qs + ib * 16);
				int8x16_t  w0 = vqtbl1q_s8(lut, vandq_u8(q, vdupq_n_u8(15)));
				int8x16_t  w1 = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
				tot += dl * (neon_dot16((const int8_t *)&w0, xq[bi].qs + ib * 32) +
							 neon_dot16((const int8_t *)&w1, xq[bi].qs + ib * 32 + 16));
			}
			sumf = fmaf(d * xq[bi].d, (float)tot, sumf);
		}
		y[i] = sumf;
	}
}

#define MATMUL_IQ_QONLY_A64(name, block_t, unpack_fn, nsc, kind)                                   \
	void matmul_##name##_q8_k_qonly_f32(const void *w, const q8_k_block *x, size_t xs, float *y,   \
										int ys, int n, int k, int m) {                             \
		int bpr = k / 256;                                                                         \
		iq_qonly_batch(w, (size_t)bpr * sizeof(block_t), bpr, unpack_fn, nsc, sizeof(block_t), x,  \
					   xs, y, ys, n, k, m, kind);                                                  \
	}
MATMUL_IQ_QONLY_A64(iq2_s, iq2_s_block, iq2_s_unpack_ad, 16, IQ_KIND_2S)
MATMUL_IQ_QONLY_A64(iq2_xxs, iq2_xxs_block, iq2_xxs_unpack_ad, 8, IQ_KIND_2XXS)
MATMUL_IQ_QONLY_A64(iq3_xxs, iq3_xxs_block, iq3_xxs_unpack_ad, 8, IQ_KIND_3XXS)
MATMUL_IQ_QONLY_A64(iq4_xs, iq4_xs_block, iq4_xs_unpack_ad, 8, IQ_KIND_4XS)
#undef MATMUL_IQ_QONLY_A64

static inline void bf16x8_to_f32x2(const uint16_t *p, float32x4_t *o0, float32x4_t *o1) {
	uint16x8_t bw = vld1q_u16(p);
	*o0			  = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bw), 16));
	*o1			  = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bw), 16));
}

static inline uint16x4_t f32x4_to_f16x4_canonical(float32x4_t v) {
	uint16x4_t h	  = vreinterpret_u16_f16(vcvt_f16_f32(v));
	uint16x4_t is_nan = vmovn_u32(vmvnq_u32(vceqq_f32(v, v)));
	uint16x4_t quiet_nan =
		vorr_u16(vand_u16(vshrn_n_u32(vreinterpretq_u32_f32(v), 16), vdup_n_u16(0x8000)),
				 vdup_n_u16(0x7E00));
	return vbsl_u16(is_nan, quiet_nan, h);
}

float f16_to_f32(uint16_t h) {
	return f16_to_f32_fast(h);
}

float bf16_to_f32(uint16_t h) {
	uint32_t u = (uint32_t)h << 16;
	float	 f;
	memcpy(&f, &u, sizeof(f));
	return f;
}

void f32_to_f16_row(const float *src, uint16_t *dst, int n) {
	int i = 0;
	for (; i + 8 <= n; i += 8) {
		uint16x4_t lo = f32x4_to_f16x4_canonical(vld1q_f32(src + i));
		uint16x4_t hi = f32x4_to_f16x4_canonical(vld1q_f32(src + i + 4));
		vst1q_u16(dst + i, vcombine_u16(lo, hi));
	}
	for (; i + 4 <= n; i += 4)
		vst1_u16(dst + i, f32x4_to_f16x4_canonical(vld1q_f32(src + i)));
	for (; i < n; i++)
		dst[i] = f32_to_f16(src[i]);
}

void scale_f32(float *x, float s, int n) {
	int i = 0;
	for (; i + 8 <= n; i += 8) {
		vst1q_f32(x + i, vmulq_n_f32(vld1q_f32(x + i), s));
		vst1q_f32(x + i + 4, vmulq_n_f32(vld1q_f32(x + i + 4), s));
	}
	for (; i + 4 <= n; i += 4)
		vst1q_f32(x + i, vmulq_n_f32(vld1q_f32(x + i), s));
	for (; i < n; i++)
		x[i] *= s;
}

void add_scale_f32(float *x, const float *y, float s, int n) {
	int i = 0;
	for (; i + 8 <= n; i += 8) {
		vst1q_f32(x + i, vmulq_n_f32(vaddq_f32(vld1q_f32(x + i), vld1q_f32(y + i)), s));
		vst1q_f32(x + i + 4, vmulq_n_f32(vaddq_f32(vld1q_f32(x + i + 4), vld1q_f32(y + i + 4)), s));
	}
	for (; i + 4 <= n; i += 4)
		vst1q_f32(x + i, vmulq_n_f32(vaddq_f32(vld1q_f32(x + i), vld1q_f32(y + i)), s));
	for (; i < n; i++)
		x[i] = (x[i] + y[i]) * s;
}

void gdn_decay_accum_f32(float *restrict row, float *restrict mem, float decay, float ks, int n) {
	int i = 0;
	for (; i + 8 <= n; i += 8) {
		float32x4_t r0 = vmulq_n_f32(vld1q_f32(row + i), decay);
		float32x4_t r1 = vmulq_n_f32(vld1q_f32(row + i + 4), decay);
		vst1q_f32(row + i, r0);
		vst1q_f32(row + i + 4, r1);
		vst1q_f32(mem + i, vfmaq_n_f32(vld1q_f32(mem + i), r0, ks));
		vst1q_f32(mem + i + 4, vfmaq_n_f32(vld1q_f32(mem + i + 4), r1, ks));
	}
	for (; i + 4 <= n; i += 4) {
		float32x4_t r = vmulq_n_f32(vld1q_f32(row + i), decay);
		vst1q_f32(row + i, r);
		vst1q_f32(mem + i, vfmaq_n_f32(vld1q_f32(mem + i), r, ks));
	}
	for (; i < n; i++) {
		row[i] *= decay;
		mem[i] += row[i] * ks;
	}
}

void gdn_update_accum_f32(float *restrict row, float *restrict y, const float *restrict delta,
						  float ks, float qs, int n) {
	int i = 0;
	for (; i + 8 <= n; i += 8) {
		float32x4_t r0 = vfmaq_n_f32(vld1q_f32(row + i), vld1q_f32(delta + i), ks);
		float32x4_t r1 = vfmaq_n_f32(vld1q_f32(row + i + 4), vld1q_f32(delta + i + 4), ks);
		vst1q_f32(row + i, r0);
		vst1q_f32(row + i + 4, r1);
		vst1q_f32(y + i, vfmaq_n_f32(vld1q_f32(y + i), r0, qs));
		vst1q_f32(y + i + 4, vfmaq_n_f32(vld1q_f32(y + i + 4), r1, qs));
	}
	for (; i + 4 <= n; i += 4) {
		float32x4_t r = vfmaq_n_f32(vld1q_f32(row + i), vld1q_f32(delta + i), ks);
		vst1q_f32(row + i, r);
		vst1q_f32(y + i, vfmaq_n_f32(vld1q_f32(y + i), r, qs));
	}
	for (; i < n; i++) {
		row[i] = fmaf(ks, delta[i], row[i]);
		y[i]   = fmaf(row[i], qs, y[i]);
	}
}

void gdn_out_norm_f32(float *restrict y, const float *restrict norm_w, const float *restrict z,
					  float inv_rms, int n) {
	int i = 0;
	for (; i + 4 <= n; i += 4) {
		float32x4_t scaled =
			vmulq_f32(vmulq_n_f32(vld1q_f32(y + i), inv_rms), vld1q_f32(norm_w + i));
		vst1q_f32(y + i, silu_mul_vec4(vld1q_f32(z + i), scaled));
	}
	for (; i < n; i++)
		y[i] = y[i] * inv_rms * norm_w[i] * num_silu(z[i]);
}

void dequant_q8_0_row(const void *blocks, size_t n_blocks, float *dst) {
	const q8_0_block *b = blocks;

	for (size_t bi = 0; bi < n_blocks; bi++) {
		const float32x4_t d = vdupq_n_f32(f16_to_f32_fast(b[bi].d));
		float			 *o = dst + (bi * 32);
		store_i8x16_scaled(vld1q_s8(b[bi].qs), o, d);
		store_i8x16_scaled(vld1q_s8(b[bi].qs + 16), o + 16, d);
	}
}

void dequant_iq2_xxs_row(const void *blocks, size_t n_blocks, float *dst) {
	const iq2_xxs_block *b = blocks;
	uint32_t			 aux[2];
	const uint8_t		*a8 = (const uint8_t *)aux;
	const uint8x8_t		 km = vld1_u8(kmask_iq2xs);
	for (size_t bi = 0; bi < n_blocks; bi++) {
		float  d = f16_to_f32_fast(b[bi].d);
		float *y = dst + bi * 256;
		for (int ib = 0; ib < 8; ib++) {
			memcpy(aux, b[bi].qs + 4 * ib, 8);
			float db = d * (0.5f + (float)(aux[1] >> 28)) * 0.25f;
			for (int l = 0; l < 4; l++) {
				const uint8_t *grid	 = (const uint8_t *)&ggml_iq2xxs_grid[a8[l]];
				uint8_t		   signs = ggml_ksigns_iq2xs[(aux[1] >> (7 * l)) & 127];
				neon_store_scaled8_s8(iq_apply_signs8_mask(vld1_u8(grid), signs, km), y, db);
				y += 8;
			}
		}
	}
}

void dequant_iq2_s_row(const void *blocks, size_t n_blocks, float *dst) {
	const iq2_s_block *b  = blocks;
	const uint8x8_t	   km = vld1_u8(kmask_iq2xs);
	for (size_t bi = 0; bi < n_blocks; bi++) {
		const float	   d	 = f16_to_f32_fast(b[bi].d);
		const uint8_t *qs	 = b[bi].qs;
		const uint8_t *qh	 = b[bi].qh;
		const uint8_t *signs = qs + 32;
		float		  *y	 = dst + bi * 256;
		for (int ib = 0; ib < 8; ib++) {
			float s0 = d * (0.5f + (float)(b[bi].scales[ib] & 0xf)) * 0.25f;
			float s1 = d * (0.5f + (float)(b[bi].scales[ib] >> 4)) * 0.25f;
			for (int l = 0; l < 2; l++) {
				const uint8_t *grid =
					(const uint8_t *)&ggml_iq2s_grid[qs[l] | ((qh[ib] << (8 - 2 * l)) & 0x300)];
				neon_store_scaled8_s8(iq_apply_signs8_mask(vld1_u8(grid), signs[l], km), y, s0);
				y += 8;
			}
			for (int l = 2; l < 4; l++) {
				const uint8_t *grid =
					(const uint8_t *)&ggml_iq2s_grid[qs[l] | ((qh[ib] << (8 - 2 * l)) & 0x300)];
				neon_store_scaled8_s8(iq_apply_signs8_mask(vld1_u8(grid), signs[l], km), y, s1);
				y += 8;
			}
			qs += 4;
			signs += 4;
		}
	}
}

void dequant_iq3_xxs_row(const void *blocks, size_t n_blocks, float *dst) {
	const iq3_xxs_block *b = blocks;
	uint32_t			 aux;
	const uint8x8_t		 km = vld1_u8(kmask_iq2xs);
	for (size_t bi = 0; bi < n_blocks; bi++) {
		float		   d  = f16_to_f32_fast(b[bi].d);
		const uint8_t *qs = b[bi].qs;
		const uint8_t *ss = qs + 64;
		float		  *y  = dst + bi * 256;
		for (int ib = 0; ib < 8; ib++) {
			memcpy(&aux, ss + 4 * ib, 4);
			float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
			for (int l = 0; l < 4; l++) {
				uint8_t	   signs = ggml_ksigns_iq2xs[(aux >> (7 * l)) & 127];
				uint32x2_t grid	 = {ggml_iq3xxs_grid[qs[2 * l]], ggml_iq3xxs_grid[qs[2 * l + 1]]};
				neon_store_scaled8_s8(iq_apply_signs8_mask(vreinterpret_u8_u32(grid), signs, km), y,
									  db);
				y += 8;
			}
			qs += 8;
		}
	}
}

void dequant_iq4_xs_row(const void *blocks, size_t n_blocks, float *dst) {
	const iq4_xs_block *b		  = blocks;
	const uint8x16_t	kvalues_u = vreinterpretq_u8_s8(vld1q_s8(kvalues_iq4nl));
	const uint8x16_t	lo_mask	  = vdupq_n_u8(0x0F);
	for (size_t bi = 0; bi < n_blocks; bi++) {
		float		   d  = f16_to_f32_fast(b[bi].d);
		const uint8_t *qs = b[bi].qs;
		float		  *y  = dst + bi * 256;
		for (int ib = 0; ib < 8; ib++) {
			int			sl	 = (b[bi].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf;
			int			sh	 = (b[bi].scales_h >> (2 * ib)) & 3;
			float		dl	 = d * (float)((sl | (sh << 4)) - 32);
			uint8x16_t	q	 = vld1q_u8(qs);
			int8x16_t	lo	 = vreinterpretq_s8_u8(vqtbl1q_u8(kvalues_u, vandq_u8(q, lo_mask)));
			int8x16_t	hi	 = vreinterpretq_s8_u8(vqtbl1q_u8(kvalues_u, vshrq_n_u8(q, 4)));
			float32x4_t dl_v = vdupq_n_f32(dl);
			store_i8x16_scaled(lo, y, dl_v);
			store_i8x16_scaled(hi, y + 16, dl_v);
			y += 32;
			qs += 16;
		}
	}
}

#define PLANE_ROWS 8
#define PLANE_LANES 4
#define PLANE_MAX_ELEMS 256
#define PLANE_MAX_GROUPS 32

#define PLANE_BATCH 4

typedef struct {
	int8_t q[PLANE_LANES][PLANE_MAX_ELEMS] __attribute__((aligned(16)));
	int8_t packed[PLANE_LANES * PLANE_MAX_ELEMS] __attribute__((aligned(16)));
	float  scale[PLANE_MAX_GROUPS][PLANE_LANES];
	float  offset[PLANE_MAX_GROUPS][PLANE_LANES];
} plane_block;

typedef void (*plane_decode_fn)(const uint8_t *group, int r, int lane, plane_block *out);

#define PLANE_FIELD(group, preceding, r, bytes)                                                    \
	((group) + (PLANE_ROWS * (preceding)) + ((size_t)(r) * (bytes)))

static inline float plane_f16(const uint8_t *src) {
	uint16_t h;
	memcpy(&h, src, sizeof(h));
	return f16_to_f32(h);
}

static inline void plane_fill_scales(plane_block *out, int lane, int n_groups, float scale) {
	for (int i = 0; i < n_groups; i++)
		out->scale[i][lane] = scale;
}

static inline void plane_decode_q1_0(const uint8_t *group, int r, int lane, plane_block *out) {
	static const uint8_t bits[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
	const uint8_t		*qs		  = PLANE_FIELD(group, 2, r, 16);
	const uint8x16_t	 mask	  = vld1q_u8(bits);
	for (int j = 0; j < 16; j += 2) {
		uint8x16_t set = vtstq_u8(vcombine_u8(vdup_n_u8(qs[j]), vdup_n_u8(qs[j + 1])), mask);
		vst1q_s8(out->q[lane] + (8 * j), vbslq_s8(set, vdupq_n_s8(1), vdupq_n_s8(-1)));
	}
	plane_fill_scales(out, lane, 4, plane_f16(PLANE_FIELD(group, 0, r, 2)));
}

static inline int8x16_t plane_2bit_minus_one(uint8x16_t v, int shift) {
	uint8x16_t field = vandq_u8(vshlq_u8(v, vdupq_n_s8((int8_t)-shift)), vdupq_n_u8(3));
	return vsubq_s8(vreinterpretq_s8_u8(field), vdupq_n_s8(1));
}

static inline void plane_decode_q2_0(const uint8_t *group, int r, int lane, plane_block *out) {
	uint8x16_t	v = vld1q_u8(PLANE_FIELD(group, 2, r, 16));
	int8x16x4_t q = {{plane_2bit_minus_one(v, 0), plane_2bit_minus_one(v, 2),
					  plane_2bit_minus_one(v, 4), plane_2bit_minus_one(v, 6)}};
	vst4q_s8(out->q[lane], q);
	plane_fill_scales(out, lane, 2, plane_f16(PLANE_FIELD(group, 0, r, 2)));
}

static inline void plane_decode_q2_k(const uint8_t *group, int r, int lane, plane_block *out) {
	float		   d	  = plane_f16(PLANE_FIELD(group, 0, r, 2));
	float		   dmin	  = plane_f16(PLANE_FIELD(group, 2, r, 2));
	const uint8_t *scales = PLANE_FIELD(group, 4, r, 16);
	const uint8_t *qs	  = PLANE_FIELD(group, 20, r, 64);
	for (int g = 0; g < 16; g++) {
		uint8x16_t v	 = vld1q_u8(qs + (32 * (g / 8)) + (16 * (g % 2)));
		int8x16_t  shift = vdupq_n_s8((int8_t)(-2 * ((g % 8) / 2)));
		v				 = vandq_u8(vshlq_u8(v, shift), vdupq_n_u8(3));
		vst1q_s8(out->q[lane] + (16 * g), vreinterpretq_s8_u8(v));
		out->scale[g][lane]	 = d * (float)(scales[g] & 0xF);
		out->offset[g][lane] = dmin * (float)(scales[g] >> 4);
	}
}

static inline void plane_decode_tq2_0(const uint8_t *group, int r, int lane, plane_block *out) {
	const uint8_t *qs  = PLANE_FIELD(group, 2, r, 64);
	int8_t		  *dst = out->q[lane];
	for (int chunk = 0; chunk < 64; chunk += 32)
		for (int shift = 0; shift < 8; shift += 2, dst += 32) {
			vst1q_s8(dst, plane_2bit_minus_one(vld1q_u8(qs + chunk), shift));
			vst1q_s8(dst + 16, plane_2bit_minus_one(vld1q_u8(qs + chunk + 16), shift));
		}
	plane_fill_scales(out, lane, 8, plane_f16(PLANE_FIELD(group, 0, r, 2)));
}

static inline void plane_store_trits(uint8x16_t packed, uint8_t power, int8_t *dst) {
	uint8x16_t v  = vmulq_u8(packed, vdupq_n_u8(power));
	uint8x16_t lo = vcgtq_u8(v, vdupq_n_u8(85));
	uint8x16_t hi = vcgtq_u8(v, vdupq_n_u8(170));
	int8x16_t  q  = vsubq_s8(vdupq_n_s8(-1), vreinterpretq_s8_u8(lo));
	vst1q_s8(dst, vsubq_s8(q, vreinterpretq_s8_u8(hi)));
}

static inline void plane_decode_tq1_0(const uint8_t *group, int r, int lane, plane_block *out) {
	static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
	const uint8_t		*qs		 = PLANE_FIELD(group, 6, r, 48);
	int8_t				*dst	 = out->q[lane];
	for (int n = 0; n < 5; n++, dst += 32) {
		plane_store_trits(vld1q_u8(qs), pow3[n], dst);
		plane_store_trits(vld1q_u8(qs + 16), pow3[n], dst + 16);
	}
	for (int n = 0; n < 5; n++, dst += 16)
		plane_store_trits(vld1q_u8(qs + 32), pow3[n], dst);
	uint8_t qh[16];
	for (int n = 0; n < 4; n++)
		for (int h = 0; h < 4; h++)
			qh[(4 * n) + h] = (uint8_t)(PLANE_FIELD(group, 2, r, 4)[h] * pow3[n]);
	plane_store_trits(vld1q_u8(qh), 1, dst);
	plane_fill_scales(out, lane, 8, plane_f16(PLANE_FIELD(group, 0, r, 2)));
}

static inline void plane_decode_iq2_xs(const uint8_t *group, int r, int lane, plane_block *out) {
	static const uint8_t bits[8] = {1, 2, 4, 8, 16, 32, 64, 128};
	float				 d		 = plane_f16(PLANE_FIELD(group, 0, r, 2));
	const uint8_t		*low	 = PLANE_FIELD(group, 2, r, 32);
	const uint8_t		*high	 = PLANE_FIELD(group, 34, r, 32);
	const uint8_t		*scales	 = PLANE_FIELD(group, 66, r, 8);
	const uint8x8_t		 mask	 = vld1_u8(bits);
	for (int g = 0; g < 32; g++) {
		int8x8_t  grid	 = vcreate_s8(ggml_iq2xs_grid[low[g] | ((high[g] & 1) << 8)]);
		uint8x8_t negate = vtst_u8(vdup_n_u8(ggml_ksigns_iq2xs[high[g] >> 1]), mask);
		vst1_s8(out->q[lane] + (8 * g), vbsl_s8(negate, vneg_s8(grid), grid));
		int nibble			= (scales[g / 4] >> (4 * ((g / 2) % 2))) & 0xF;
		out->scale[g][lane] = d * (0.5f + (float)nibble) * 0.25f;
	}
}

static inline void plane_store_iq1(int index, int negative_delta, int8_t *dst) {
	int8x8_t grid = vcreate_s8((uint64_t)ggml_iq1s_grid[index]);
	vst1_s8(dst, vadd_s8(vshl_n_s8(grid, 3), vdup_n_s8(negative_delta ? -1 : 1)));
}

static inline void plane_decode_iq1_s(const uint8_t *group, int r, int lane, plane_block *out) {
	float		   d  = plane_f16(PLANE_FIELD(group, 0, r, 2));
	const uint8_t *qh = PLANE_FIELD(group, 2, r, 16);
	const uint8_t *qs = PLANE_FIELD(group, 18, r, 32);
	for (int g = 0; g < 32; g++) {
		uint16_t high;
		memcpy(&high, qh + (2 * (g / 4)), sizeof(high));
		plane_store_iq1(qs[g] | (((high >> (3 * (g % 4))) & 7) << 8), high & 0x8000,
						out->q[lane] + (8 * g));
		out->scale[g][lane] = d * 0.125f * (float)((2 * ((high >> 12) & 7)) + 1);
	}
}

static inline void plane_decode_iq1_m(const uint8_t *group, int r, int lane, plane_block *out) {
	float		   d		  = plane_f16(PLANE_FIELD(group, 0, r, 2));
	const uint8_t *qh		  = PLANE_FIELD(group, 8, r, 16);
	const uint8_t *qs		  = PLANE_FIELD(group, 24, r, 32);
	uint64_t	   sub_scales = 0;
	memcpy(&sub_scales, PLANE_FIELD(group, 2, r, 6), 6);
	for (int g = 0; g < 32; g++) {
		int n	 = (2 * (g / 4)) + ((g % 4) / 2);
		int high = qh[n] >> (4 * (g % 2));
		plane_store_iq1(qs[g] | ((high & 7) << 8), high & 8, out->q[lane] + (8 * g));
		out->scale[g][lane] = d * 0.125f * (float)((2 * ((sub_scales >> (3 * n)) & 7)) + 1);
	}
}

#if defined(__ARM_FEATURE_DOTPROD)
#define plane_dot_lane(sum, w, x, lane) vdotq_laneq_s32((sum), (w), (x), (lane))
#else
#define plane_dot_lane(sum, w, x, lane)                                                            \
	plane_dot_pairs((sum), (w), vreinterpretq_s8_s32(vdupq_laneq_s32(vreinterpretq_s32_s8(x), (lane))))

static inline int32x4_t plane_dot_pairs(int32x4_t sum, int8x16_t a, int8x16_t b) {
	int32x4_t low  = vpaddlq_s16(vmull_s8(vget_low_s8(a), vget_low_s8(b)));
	int32x4_t high = vpaddlq_s16(vmull_high_s8(a, b));
	return vaddq_s32(sum, vpaddq_s32(low, high));
}
#endif

static inline __attribute__((always_inline)) void
plane_dot_sub(const int8_t *packed, const int8_t *const *x, int first, int sub, int batch,
			  float32x4_t *dots) {
	int32x4_t sum[PLANE_BATCH];
	for (int t = 0; t < batch; t++)
		sum[t] = vdupq_n_s32(0);
	const int8_t *w = packed + (PLANE_LANES * first);
	if (sub == 8) {
		int8x16_t w0 = vld1q_s8(w);
		int8x16_t w1 = vld1q_s8(w + 16);
		for (int t = 0; t < batch; t++) {
			int8x8_t  half = vld1_s8(x[t]);
			int8x16_t xv   = vcombine_s8(half, half);
			sum[t]		   = plane_dot_lane(sum[t], w0, xv, 0);
			sum[t]		   = plane_dot_lane(sum[t], w1, xv, 1);
		}
	} else {
		for (int offset = 0; offset < sub; offset += 16, w += 16 * PLANE_LANES) {
			int8x16_t w0 = vld1q_s8(w);
			int8x16_t w1 = vld1q_s8(w + 16);
			int8x16_t w2 = vld1q_s8(w + 32);
			int8x16_t w3 = vld1q_s8(w + 48);
			for (int t = 0; t < batch; t++) {
				int8x16_t xv = vld1q_s8(x[t] + offset);
				sum[t]		 = plane_dot_lane(sum[t], w0, xv, 0);
				sum[t]		 = plane_dot_lane(sum[t], w1, xv, 1);
				sum[t]		 = plane_dot_lane(sum[t], w2, xv, 2);
				sum[t]		 = plane_dot_lane(sum[t], w3, xv, 3);
			}
		}
	}
	for (int t = 0; t < batch; t++)
		dots[t] = vcvtq_f32_s32(sum[t]);
}

static inline __attribute__((always_inline)) void
plane_block_q8_k(const plane_block *block, const q8_k_block *x, size_t stride, int sub,
				 int has_offset, int batch, float32x4_t *sums) {
	float32x4_t total[PLANE_BATCH];
	for (int t = 0; t < batch; t++)
		total[t] = vdupq_n_f32(0.0f);
	for (int i = 0; i < 256 / sub; i++) {
		const int8_t *qs[PLANE_BATCH];
		float32x4_t	  dots[PLANE_BATCH];
		float32x4_t	  scale = vld1q_f32(block->scale[i]);
		for (int t = 0; t < batch; t++)
			qs[t] = x[(size_t)t * stride].qs + (i * sub);
		plane_dot_sub(block->packed, qs, i * sub, sub, batch, dots);
		for (int t = 0; t < batch; t++) {
			total[t] = vfmaq_f32(total[t], dots[t], scale);
			if (has_offset)
				total[t] = vfmsq_n_f32(total[t], vld1q_f32(block->offset[i]),
									   (float)x[(size_t)t * stride].bsums[i]);
		}
	}
	for (int t = 0; t < batch; t++)
		sums[t] = vfmaq_n_f32(sums[t], total[t], x[(size_t)t * stride].d);
}

static inline __attribute__((always_inline)) void
plane_block_q8_0(const plane_block *block, const q8_0_block *x, size_t stride, int elems,
				 int batch, float32x4_t *sums) {
	for (int i = 0; i < elems / 32; i++) {
		const int8_t *qs[PLANE_BATCH];
		float32x4_t	  dots[PLANE_BATCH];
		float32x4_t	  scale = vld1q_f32(block->scale[i]);
		for (int t = 0; t < batch; t++)
			qs[t] = x[((size_t)t * stride) + i].qs;
		plane_dot_sub(block->packed, qs, i * 32, 32, batch, dots);
		for (int t = 0; t < batch; t++)
			sums[t] = vfmaq_f32(sums[t], dots[t],
								vmulq_n_f32(scale, f16_to_f32(x[((size_t)t * stride) + i].d)));
	}
}

static inline void plane_pack_rows(plane_block *block, int elems) {
	for (int i = 0; i < elems; i += 16) {
		uint32x4x4_t rows;
		for (int lane = 0; lane < PLANE_LANES; lane++)
			rows.val[lane] = vreinterpretq_u32_s8(vld1q_s8(block->q[lane] + i));
		vst4q_u32((uint32_t *)(block->packed + (PLANE_LANES * i)), rows);
	}
}

static inline __attribute__((always_inline)) void
plane_decode_rows(const uint8_t *group, int row, int n, int elems, plane_block *block,
				  plane_decode_fn decode) {
	for (int lane = 0; lane < PLANE_LANES; lane++) {
		if (row + lane < n) {
			decode(group, (row + lane) % PLANE_ROWS, lane, block);
			continue;
		}
		memset(block->q[lane], 0, sizeof(block->q[lane]));
		for (int g = 0; g < PLANE_MAX_GROUPS; g++)
			block->scale[g][lane] = block->offset[g][lane] = 0.0f;
	}
	plane_pack_rows(block, elems);
}

static inline void plane_store_rows(const float32x4_t *sums, float *y, int y_row_stride, int row,
									int n, int m) {
	int count = n - row < PLANE_LANES ? n - row : PLANE_LANES;
	for (int t = 0; t < m; t++) {
		float lanes[PLANE_LANES];
		vst1q_f32(lanes, sums[t]);
		memcpy(y + ((size_t)t * y_row_stride) + row, lanes, (size_t)count * sizeof(float));
	}
}

static inline __attribute__((always_inline)) void
plane_matmul_q8_k(const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,
				  float *restrict y, int y_row_stride, int n, int k, int m, int sub,
				  size_t block_bytes, int has_offset, plane_decode_fn decode) {
	int			blocks = k / 256;
	plane_block block;
	float32x4_t sums[m];
	for (int row = 0; row < n; row += PLANE_LANES) {
		const uint8_t *groups =
			(const uint8_t *)w + ((size_t)(row / PLANE_ROWS) * blocks * PLANE_ROWS * block_bytes);
		for (int t = 0; t < m; t++)
			sums[t] = vdupq_n_f32(0.0f);
		for (int bi = 0; bi < blocks; bi++) {
			plane_decode_rows(groups + ((size_t)bi * PLANE_ROWS * block_bytes), row, n, 256, &block,
							  decode);
			const q8_k_block *x = xq + bi;
			int				  t = 0;
			for (; t + PLANE_BATCH <= m; t += PLANE_BATCH)
				plane_block_q8_k(&block, x + ((size_t)t * xq_row_stride_blocks),
								 xq_row_stride_blocks, sub, has_offset, PLANE_BATCH, sums + t);
			for (; t < m; t++)
				plane_block_q8_k(&block, x + ((size_t)t * xq_row_stride_blocks),
								 xq_row_stride_blocks, sub, has_offset, 1, sums + t);
		}
		plane_store_rows(sums, y, y_row_stride, row, n, m);
	}
}

static inline __attribute__((always_inline)) void
plane_matmul_q8_0(const void *w, const q8_0_block *restrict xq, size_t xq_row_stride_blocks,
				  float *restrict y, int y_row_stride, int n, int k, int m, int elems,
				  size_t block_bytes, plane_decode_fn decode) {
	int			blocks = k / elems;
	plane_block block;
	float32x4_t sums[m];
	for (int row = 0; row < n; row += PLANE_LANES) {
		const uint8_t *groups =
			(const uint8_t *)w + ((size_t)(row / PLANE_ROWS) * blocks * PLANE_ROWS * block_bytes);
		for (int t = 0; t < m; t++)
			sums[t] = vdupq_n_f32(0.0f);
		for (int bi = 0; bi < blocks; bi++) {
			plane_decode_rows(groups + ((size_t)bi * PLANE_ROWS * block_bytes), row, n, elems,
							  &block, decode);
			const q8_0_block *x = xq + ((size_t)bi * (elems / 32));
			int				  t = 0;
			for (; t + PLANE_BATCH <= m; t += PLANE_BATCH)
				plane_block_q8_0(&block, x + ((size_t)t * xq_row_stride_blocks),
								 xq_row_stride_blocks, elems, PLANE_BATCH, sums + t);
			for (; t < m; t++)
				plane_block_q8_0(&block, x + ((size_t)t * xq_row_stride_blocks),
								 xq_row_stride_blocks, elems, 1, sums + t);
		}
		plane_store_rows(sums, y, y_row_stride, row, n, m);
	}
}

#define PLANE_KERNEL_Q8_K(type, sub, has_offset)                                                   \
	void matmul_##type##_repacked_q8_k_qonly_f32(const void *w, const q8_k_block *restrict xq,     \
												 size_t xq_row_stride_blocks, float *restrict y,   \
												 int y_row_stride, int n, int k, int m) {          \
		plane_matmul_q8_k(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, sub,              \
						  sizeof(type##_block), has_offset, plane_decode_##type);                  \
	}

#define PLANE_KERNEL_Q8_0(type, elems)                                                              \
	void matmul_##type##_repacked_q8_qonly_f32(const void *w, const q8_0_block *restrict xq,        \
											   size_t	   xq_row_stride_blocks, float *restrict y, \
											   int y_row_stride, int n, int k, int m) {             \
		plane_matmul_q8_0(w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m, elems,             \
						  sizeof(type##_block), plane_decode_##type);                               \
	}

PLANE_KERNEL_Q8_K(q2_k, 16, 1)
PLANE_KERNEL_Q8_K(iq2_xs, 8, 0)
PLANE_KERNEL_Q8_K(iq1_s, 8, 0)
PLANE_KERNEL_Q8_K(iq1_m, 8, 0)
PLANE_KERNEL_Q8_K(tq1_0, 32, 0)
PLANE_KERNEL_Q8_K(tq2_0, 32, 0)
PLANE_KERNEL_Q8_0(q1_0, 128)
PLANE_KERNEL_Q8_0(q2_0, 64)

#else
#include "backend/cpu/aarch64/quants.h"
#include "backend/cpu/common.h"

#include <stdlib.h>
#include <string.h>

#define CPU_Q8_F32(X, name)                                                                        \
	X(name, (const void *w, const float *x, float *y, int n, int k, quant_scratch *qs),            \
	  (w, x, y, n, k, qs))
#define CPU_QONLY(X, name, blk)                                                                    \
	X(name,                                                                                        \
	  (const void *w, const blk *xq, size_t xq_row_stride_blocks, float *y, int y_row_stride,      \
	   int n, int k, int m),                                                                       \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))

#define CPU_QUANT_VOID_FUNCS(X)                                                                    \
	X(add_scale_f32, (float *x, const float *y, float s, int n), (x, y, s, n))                     \
	X(dequant_f16_row, (const void *src, int n, float *dst), (src, n, dst))                        \
	X(dequant_bf16_row, (const void *src, int n, float *dst), (src, n, dst))                       \
	X(dequant_q4_0_row, (const void *blocks, size_t n_blocks, float *dst),                         \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_q4_1_row, (const void *blocks, size_t n_blocks, float *dst),                         \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_q5_0_row, (const void *blocks, size_t n_blocks, float *dst),                         \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_q5_1_row, (const void *blocks, size_t n_blocks, float *dst),                         \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_q8_0_row, (const void *blocks, size_t n_blocks, float *dst),                         \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_iq2_xxs_row, (const void *blocks, size_t n_blocks, float *dst),                      \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_iq2_s_row, (const void *blocks, size_t n_blocks, float *dst),                        \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_iq3_xxs_row, (const void *blocks, size_t n_blocks, float *dst),                      \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_iq3_s_row, (const void *blocks, size_t n_blocks, float *dst),                        \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_iq4_nl_row, (const void *blocks, size_t n_blocks, float *dst),                       \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_iq4_xs_row, (const void *blocks, size_t n_blocks, float *dst),                       \
	  (blocks, n_blocks, dst))                                                                     \
	X(f32_to_f16_row, (const float *src, uint16_t *dst, int n), (src, dst, n))                     \
	X(gdn_decay_accum_f32, (float *row, float *mem, float decay, float ks, int n),                 \
	  (row, mem, decay, ks, n))                                                                    \
	X(gdn_out_norm_f32, (float *y, const float *norm_w, const float *z, float inv_rms, int n),     \
	  (y, norm_w, z, inv_rms, n))                                                                  \
	X(gdn_update_accum_f32, (float *row, float *y, const float *delta, float ks, float qs, int n), \
	  (row, y, delta, ks, qs, n))                                                                  \
	X(matmul_f32_f32, (const float *w, const float *x, float *y, int n, int k), (w, x, y, n, k))   \
	X(matmul_f32_f32_batch,                                                                        \
	  (const float *w, const float *x, float *y, int n, int k, int m, int x_row_stride,            \
	   int y_row_stride),                                                                          \
	  (w, x, y, n, k, m, x_row_stride, y_row_stride))                                              \
	X(matmul_f32_f32_repacked_batch,                                                               \
	  (const float *w, const float *x, float *y, int n, int k, int m, int x_row_stride,            \
	   int y_row_stride),                                                                          \
	  (w, x, y, n, k, m, x_row_stride, y_row_stride))                                              \
	X(matmul_f16_f32, (const void *w, const float *x, float *y, int n, int k), (w, x, y, n, k))    \
	X(matmul_f16_f32_batch,                                                                        \
	  (const void *w, const float *x, float *y, int n, int k, int m, int x_row_stride,             \
	   int y_row_stride),                                                                          \
	  (w, x, y, n, k, m, x_row_stride, y_row_stride))                                              \
	X(matmul_f16_f32_repacked_batch,                                                               \
	  (const void *w, const float *x, float *y, int n, int k, int m, int x_row_stride,             \
	   int y_row_stride),                                                                          \
	  (w, x, y, n, k, m, x_row_stride, y_row_stride))                                              \
	X(matmul_bf16_f32, (const void *w, const float *x, float *y, int n, int k), (w, x, y, n, k))   \
	X(matmul_bf16_f32_batch,                                                                       \
	  (const void *w, const float *x, float *y, int n, int k, int m, int x_row_stride,             \
	   int y_row_stride),                                                                          \
	  (w, x, y, n, k, m, x_row_stride, y_row_stride))                                              \
	X(matmul_bf16_f32_repacked_batch,                                                              \
	  (const void *w, const float *x, float *y, int n, int k, int m, int x_row_stride,             \
	   int y_row_stride),                                                                          \
	  (w, x, y, n, k, m, x_row_stride, y_row_stride))                                              \
	X(matmul_generic_f32,                                                                          \
	  (const void *w, uint32_t w_type, const float *x, float *y, int n, int k),                    \
	  (w, w_type, x, y, n, k))                                                                     \
	CPU_Q8_F32(X, matmul_iq2_s_q8_k_f32)                                                           \
	CPU_QONLY(X, matmul_iq2_s_q8_k_qonly_f32, q8_k_block)                                          \
	CPU_QONLY(X, matmul_iq2_s_repacked_q8_k_qonly_f32, q8_k_block)                                 \
	CPU_Q8_F32(X, matmul_iq2_xxs_q8_k_f32)                                                         \
	CPU_QONLY(X, matmul_iq2_xxs_q8_k_qonly_f32, q8_k_block)                                        \
	CPU_QONLY(X, matmul_iq2_xxs_repacked_q8_k_qonly_f32, q8_k_block)                               \
	CPU_QONLY(X, matmul_iq3_s_q8_k_qonly_f32, q8_k_block)                                          \
	CPU_QONLY(X, matmul_iq3_s_repacked_q8_k_qonly_f32, q8_k_block)                                 \
	CPU_Q8_F32(X, matmul_iq3_xxs_q8_k_f32)                                                         \
	CPU_QONLY(X, matmul_iq3_xxs_q8_k_qonly_f32, q8_k_block)                                        \
	CPU_QONLY(X, matmul_iq3_xxs_repacked_q8_k_qonly_f32, q8_k_block)                               \
	CPU_QONLY(X, matmul_iq4_nl_q8_qonly_f32, q8_0_block)                                           \
	CPU_QONLY(X, matmul_iq4_nl_repacked_q8_qonly_f32, q8_0_block)                                  \
	CPU_Q8_F32(X, matmul_iq4_xs_q8_k_f32)                                                          \
	CPU_QONLY(X, matmul_q4_0_repacked_q8_qonly_f32, q8_0_block)                                    \
	CPU_QONLY(X, matmul_q4_1_q8_qonly_f32, q8_1_block)                                             \
	CPU_QONLY(X, matmul_q3_k_q8_k_qonly_f32, q8_k_block)                                           \
	CPU_QONLY(X, matmul_q3_k_repacked_q8_k_qonly_f32, q8_k_block)                                  \
	CPU_QONLY(X, matmul_iq4_xs_q8_k_qonly_f32, q8_k_block)                                         \
	CPU_QONLY(X, matmul_iq4_xs_repacked_q8_k_qonly_f32, q8_k_block)                                \
	CPU_Q8_F32(X, matmul_q4_1_repacked_q8_f32)                                                     \
	CPU_QONLY(X, matmul_q4_1_repacked_q8_qonly_f32, q8_1_block)                                    \
	CPU_QONLY(X, matmul_q4_k_q8_k_qonly_f32, q8_k_block)                                           \
	CPU_QONLY(X, matmul_q4_k_repacked_q8_k_qonly_f32, q8_k_block)                                  \
	CPU_QONLY(X, matmul_q4_q8_qonly_f32, q8_0_block)                                               \
	CPU_Q8_F32(X, matmul_q5_0_q8_f32)                                                              \
	CPU_QONLY(X, matmul_q5_0_q8_qonly_f32, q8_0_block)                                             \
	CPU_Q8_F32(X, matmul_q5_0_repacked_q8_f32)                                                     \
	CPU_QONLY(X, matmul_q5_0_repacked_q8_qonly_f32, q8_0_block)                                    \
	CPU_Q8_F32(X, matmul_q5_1_q8_f32)                                                              \
	CPU_QONLY(X, matmul_q5_1_q8_qonly_f32, q8_1_block)                                             \
	CPU_Q8_F32(X, matmul_q5_1_repacked_q8_f32)                                                     \
	CPU_QONLY(X, matmul_q5_1_repacked_q8_qonly_f32, q8_1_block)                                    \
	CPU_QONLY(X, matmul_q8_0_q8_qonly_f32, q8_0_block)                                             \
	CPU_QONLY(X, matmul_q8_0_repacked_q8_qonly_f32, q8_0_block)                                    \
	CPU_QONLY(X, matmul_q5_k_q8_k_qonly_f32, q8_k_block)                                           \
	CPU_QONLY(X, matmul_q5_k_repacked_q8_k_qonly_f32, q8_k_block)                                  \
	CPU_QONLY(X, matmul_q6_k_q8_qonly_f32, q8_k_block)                                             \
	CPU_QONLY(X, matmul_q6_k_repacked_q8_k_qonly_f32, q8_k_block)                                  \
	X(matmul_q1_0_repacked_q8_qonly_f32,                                                           \
	  (const void *w, const q8_0_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q2_0_repacked_q8_qonly_f32,                                                           \
	  (const void *w, const q8_0_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_q2_k_repacked_q8_k_qonly_f32,                                                         \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_tq1_0_repacked_q8_k_qonly_f32,                                                        \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_tq2_0_repacked_q8_k_qonly_f32,                                                        \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_iq1_s_repacked_q8_k_qonly_f32,                                                        \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_iq1_m_repacked_q8_k_qonly_f32,                                                        \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(matmul_iq2_xs_repacked_q8_k_qonly_f32,                                                       \
	  (const void *w, const q8_k_block *restrict xq, size_t xq_row_stride_blocks,                  \
	   float *restrict y, int y_row_stride, int n, int k, int m),                                  \
	  (w, xq, xq_row_stride_blocks, y, y_row_stride, n, k, m))                                     \
	X(moe_activate_gelu,                                                                           \
	  (float *act, const float *gate, const float *up, int n, float gs, float us),                 \
	  (act, gate, up, n, gs, us))                                                                  \
	X(moe_activate_silu,                                                                           \
	  (float *act, const float *gate, const float *up, int n, float gs, float us),                 \
	  (act, gate, up, n, gs, us))                                                                  \
	X(quantize_q8_0, (const float *x, q8_0_block *dst, int n), (x, dst, n))                        \
	X(quantize_q8_1, (const float *x, void *dst, int n), (x, dst, n))                              \
	X(quantize_q8_k, (const float *x, q8_k_block *y, int n), (x, y, n))                            \
	X(rmsnorm, (const float *x, const float *w, float *y, int n, float eps), (x, w, y, n, eps))    \
	X(rmsnorm_noweight, (const float *x, float *y, int n, float eps), (x, y, n, eps))              \
	X(rmsnorm_per_head,                                                                            \
	  (const float *x, const float *w, float *y, int n_heads, int head_dim, float eps),            \
	  (x, w, y, n_heads, head_dim, eps))                                                           \
	X(scale_f32, (float *x, float s, int n), (x, s, n))

#define CPU_QUANT_FLOAT_FUNCS(X)                                                                   \
	X(softmax_masked, (float *scores, int n_valid), (scores, n_valid))                             \
	X(dot_f32, (const float *a, const float *b, int n), (a, b, n))                                 \
	X(f16_to_f32, (uint16_t h), (h))                                                               \
	X(bf16_to_f32, (uint16_t h), (h))

typedef struct {
#define CPU_DECL_VOID(name, params, args) void(*name) params;
#define CPU_DECL_FLOAT(name, params, args) float(*name) params;
	CPU_QUANT_VOID_FUNCS(CPU_DECL_VOID)
	CPU_QUANT_FLOAT_FUNCS(CPU_DECL_FLOAT)
#undef CPU_DECL_VOID
#undef CPU_DECL_FLOAT
} cpu_quants_impl;

#define CPU_DISPATCH_JOIN2(a, b) a##b
#define CPU_DISPATCH_JOIN(a, b) CPU_DISPATCH_JOIN2(a, b)
#define CPU_DISPATCH_SYMBOL(name) CPU_DISPATCH_JOIN(name, CPU_VARIANT_SUFFIX)

#define CPU_EXTERN_VOID(name, params, args) extern void CPU_DISPATCH_SYMBOL(name) params;
#define CPU_EXTERN_FLOAT(name, params, args) extern float CPU_DISPATCH_SYMBOL(name) params;
#define CPU_IMPL_ENTRY(name, params, args) .name = CPU_DISPATCH_SYMBOL(name),
#define CPU_DECLARE_VARIANT()                                                                      \
	CPU_QUANT_VOID_FUNCS(CPU_EXTERN_VOID)                                                          \
	CPU_QUANT_FLOAT_FUNCS(CPU_EXTERN_FLOAT)
#define CPU_DEFINE_VARIANT(name)                                                                   \
	static const cpu_quants_impl name = {CPU_QUANT_VOID_FUNCS(CPU_IMPL_ENTRY)                      \
											 CPU_QUANT_FLOAT_FUNCS(CPU_IMPL_ENTRY)};

#define CPU_WRAP_VOID(name, params, args)                                                          \
	void name params {                                                                             \
		g_impl->name args;                                                                         \
	}
#define CPU_WRAP_FLOAT(name, params, args)                                                         \
	float name params {                                                                            \
		return g_impl->name args;                                                                  \
	}

#define CPU_VARIANT_SUFFIX __base
CPU_DECLARE_VARIANT()
CPU_DEFINE_VARIANT(impl_base)
#undef CPU_VARIANT_SUFFIX

#define CPU_VARIANT_SUFFIX __dotprod
CPU_DECLARE_VARIANT()
CPU_DEFINE_VARIANT(impl_dotprod)
#undef CPU_VARIANT_SUFFIX

#define CPU_VARIANT_SUFFIX __sve
CPU_DECLARE_VARIANT()
CPU_DEFINE_VARIANT(impl_sve)
#undef CPU_VARIANT_SUFFIX

#define CPU_VARIANT_SUFFIX __i8mm
CPU_DECLARE_VARIANT()
CPU_DEFINE_VARIANT(impl_i8mm)
#undef CPU_VARIANT_SUFFIX

extern const cpu_matmul_packing cpu_q8_x4_packing__dotprod;

static const cpu_quants_impl *g_impl;
static cpu_variant			  g_variant;

static const cpu_quants_impl *impl_for(cpu_variant variant) {
	switch (variant) {
	case CPU_VARIANT_DOTPROD:
		return &impl_dotprod;
	case CPU_VARIANT_SVE:
		return &impl_sve;
	case CPU_VARIANT_I8MM:
		return &impl_i8mm;
	default:
		return &impl_base;
	}
}

static bool variant_parse(const char *text, cpu_variant *out) {
	for (int v = 0; v < CPU_VARIANT_COUNT; v++) {
		if (strcmp(text, cpu_variant_name((cpu_variant)v)) == 0) {
			*out = (cpu_variant)v;
			return true;
		}
	}
	return false;
}

static cpu_variant select_variant(void) {
	const char *requested = getenv("KAPPAI_CPU_VARIANT");
	if (requested && *requested && strcmp(requested, "auto") != 0) {
		cpu_variant variant;
		if (!variant_parse(requested, &variant)) {
			WARN("cpu: unknown KAPPAI_CPU_VARIANT '%s'; using automatic selection", requested);
		} else if (!cpu_variant_available(variant)) {
			WARN("cpu: KAPPAI_CPU_VARIANT '%s' is not supported by this CPU; using automatic "
				 "selection",
				 requested);
		} else {
			INFO("cpu: using forced quant variant '%s'", requested);
			return variant;
		}
	}
	return cpu_variant_select();
}

static void __attribute__((constructor)) cpu_quants_dispatch_init(void) {
	g_variant = select_variant();
	g_impl	  = impl_for(g_variant);
}

const cpu_matmul_packing *cpu_q8_x4_packing_get(void) {
	return g_variant == CPU_VARIANT_DOTPROD ? &cpu_q8_x4_packing__dotprod : NULL;
}

CPU_QUANT_VOID_FUNCS(CPU_WRAP_VOID)
CPU_QUANT_FLOAT_FUNCS(CPU_WRAP_FLOAT)

#endif
