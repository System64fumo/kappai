#include "backend/cpu/aarch64/common.h"
#include "backend/cpu/quants.h"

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
	X(dequant_bf16_row, (const void *src, int n, float *dst), (src, n, dst))                       \
	X(dequant_f16_row, (const void *src, int n, float *dst), (src, n, dst))                        \
	X(dequant_iq2_s_row, (const void *blocks, size_t n_blocks, float *dst),                        \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_iq2_xxs_row, (const void *blocks, size_t n_blocks, float *dst),                      \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_iq3_s_row, (const void *blocks, size_t n_blocks, float *dst),                        \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_iq3_xxs_row, (const void *blocks, size_t n_blocks, float *dst),                      \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_iq4_nl_row, (const void *blocks, size_t n_blocks, float *dst),                       \
	  (blocks, n_blocks, dst))                                                                     \
	X(dequant_iq4_xs_row, (const void *blocks, size_t n_blocks, float *dst),                       \
	  (blocks, n_blocks, dst))                                                                     \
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
	X(f32_to_f16_row, (const float *src, uint16_t *dst, int n), (src, dst, n))                     \
	X(gdn_decay_accum_f32, (float *row, float *mem, float decay, float ks, int n),                 \
	  (row, mem, decay, ks, n))                                                                    \
	X(gdn_out_norm_f32, (float *y, const float *norm_w, const float *z, float inv_rms, int n),     \
	  (y, norm_w, z, inv_rms, n))                                                                  \
	X(gdn_update_accum_f32, (float *row, float *y, const float *delta, float ks, float qs, int n), \
	  (row, y, delta, ks, qs, n))                                                                  \
	X(matmul_bf16_f32, (const void *w, const float *x, float *y, int n, int k), (w, x, y, n, k))   \
	X(matmul_bf16_f32_batch,                                                                       \
	  (const void *w, const float *x, float *y, int n, int k, int m, int x_row_stride,             \
	   int y_row_stride),                                                                          \
	  (w, x, y, n, k, m, x_row_stride, y_row_stride))                                              \
	X(matmul_bf16_f32_repacked_batch,                                                              \
	  (const void *w, const float *x, float *y, int n, int k, int m, int x_row_stride,             \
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
	X(matmul_f32_f32, (const float *w, const float *x, float *y, int n, int k), (w, x, y, n, k))   \
	X(matmul_f32_f32_batch,                                                                        \
	  (const float *w, const float *x, float *y, int n, int k, int m, int x_row_stride,            \
	   int y_row_stride),                                                                          \
	  (w, x, y, n, k, m, x_row_stride, y_row_stride))                                              \
	X(matmul_f32_f32_repacked_batch,                                                               \
	  (const float *w, const float *x, float *y, int n, int k, int m, int x_row_stride,            \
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
	CPU_QONLY(X, matmul_iq4_xs_q8_k_qonly_f32, q8_k_block)                                         \
	CPU_QONLY(X, matmul_iq4_xs_repacked_q8_k_qonly_f32, q8_k_block)                                \
	CPU_QONLY(X, matmul_q3_k_q8_k_qonly_f32, q8_k_block)                                           \
	CPU_QONLY(X, matmul_q3_k_repacked_q8_k_qonly_f32, q8_k_block)                                  \
	CPU_QONLY(X, matmul_q4_0_repacked_q8_qonly_f32, q8_0_block)                                    \
	CPU_QONLY(X, matmul_q4_1_q8_qonly_f32, q8_1_block)                                             \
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
	CPU_QONLY(X, matmul_q5_k_q8_k_qonly_f32, q8_k_block)                                           \
	CPU_QONLY(X, matmul_q5_k_repacked_q8_k_qonly_f32, q8_k_block)                                  \
	CPU_QONLY(X, matmul_q6_k_q8_qonly_f32, q8_k_block)                                             \
	CPU_QONLY(X, matmul_q6_k_repacked_q8_k_qonly_f32, q8_k_block)                                  \
	CPU_QONLY(X, matmul_q8_0_q8_qonly_f32, q8_0_block)                                             \
	CPU_QONLY(X, matmul_q8_0_repacked_q8_qonly_f32, q8_0_block)                                    \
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

#undef CPU_EXTERN_VOID
#undef CPU_EXTERN_FLOAT
#undef CPU_IMPL_ENTRY
#undef CPU_DECLARE_VARIANT
#undef CPU_DEFINE_VARIANT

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

#define CPU_WRAP_VOID(name, params, args)                                                          \
	void name params {                                                                             \
		g_impl->name args;                                                                         \
	}
#define CPU_WRAP_FLOAT(name, params, args)                                                         \
	float name params {                                                                            \
		return g_impl->name args;                                                                  \
	}
CPU_QUANT_VOID_FUNCS(CPU_WRAP_VOID)
CPU_QUANT_FLOAT_FUNCS(CPU_WRAP_FLOAT)
#undef CPU_WRAP_VOID
#undef CPU_WRAP_FLOAT
