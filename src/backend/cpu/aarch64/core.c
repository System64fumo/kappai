#define _GNU_SOURCE
#include "backend/backend.h"
#include "backend/cpu/common.h"
#include "backend/cpu/aarch64/core.h"
#include "backend/cpu/aarch64/kernels.h"
#include "backend/cpu/aarch64/quants.h"
#include "common.h"
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif

enum {
	CPU_FEATURE_NEON	= 1u << 0,
	CPU_FEATURE_FMA		= 1u << 1,
	CPU_FEATURE_FP16	= 1u << 2,
	CPU_FEATURE_DOTPROD = 1u << 3,
	CPU_FEATURE_SVE		= 1u << 4,
	CPU_FEATURE_I8MM	= 1u << 5,
};

typedef struct {
	const char *name;
	unsigned	need;
	cpu_variant variant;
} cpu_feature_desc;

static const cpu_feature_desc k_aarch64_features[] = {
	{"i8mm", CPU_FEATURE_I8MM | CPU_FEATURE_DOTPROD, CPU_VARIANT_I8MM},
	{"sve", CPU_FEATURE_SVE | CPU_FEATURE_DOTPROD, CPU_VARIANT_SVE},
	{"dotprod", CPU_FEATURE_DOTPROD, CPU_VARIANT_DOTPROD},
	{"neon", CPU_FEATURE_NEON, CPU_VARIANT_BASE},
	{"fp16", CPU_FEATURE_FP16, CPU_VARIANT_COUNT},
	{"fma", CPU_FEATURE_FMA, CPU_VARIANT_COUNT},
};

static cpu_features	  g_features;
static pthread_once_t g_features_once = PTHREAD_ONCE_INIT;

tpool *cpu_pool_of(backend *self) {
	cpu_priv *p = self->priv;
	return p ? p->pool : NULL;
}


status_code matmul_multi_vec(backend *self, const backend_weight *const *w, const float *x,
									float *const *y, const int *n, int k, int count) {
	if (!self->matmul_multi || count > MATMUL_MULTI_VEC_MAX) {
		for (int i = 0; i < count; i++) {
			status_code st = cpu_matmul_vec(self, w[i], x, y[i], n[i], k);
			if (st != OK)
				return st;
		}
		return OK;
	}

	buffer		  xb = buffer_host_view(self, (void *)x, (size_t)k * sizeof(float));
	buffer		  yb[MATMUL_MULTI_VEC_MAX];
	const buffer *wb[MATMUL_MULTI_VEC_MAX];
	buffer		 *yp[MATMUL_MULTI_VEC_MAX];
	uint32_t	  wt[MATMUL_MULTI_VEC_MAX];
	for (int i = 0; i < count; i++) {
		wb[i] = w[i]->buf;
		wt[i] = w[i]->type;
		yb[i] = buffer_host_view(self, y[i], (size_t)n[i] * sizeof(float));
		yp[i] = &yb[i];
	}
	status_code st = self->matmul_multi(self, wb, wt, &xb, yp, n, k, count);
	ensure_sync(self);
	if (st == OK)
		return OK;
	for (int i = 0; i < count; i++) {
		st = cpu_matmul_vec(self, w[i], x, y[i], n[i], k);
		if (st != OK)
			return st;
	}
	return OK;
}


void rmsnorm_inplace_neon(float *x, const float *w, int n, float eps) {
	float inv = num_rms_scale(rmsnorm_sum_sq_neon(x, n), n, eps);
	if (!w) {
		scale_f32_vec(x, n, inv);
		return;
	}
	float32x4_t inv_v = vdupq_n_f32(inv);
	int			i	  = 0;
	for (; i + 4 <= n; i += 4)
		vst1q_f32(x + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), inv_v), vld1q_f32(w + i)));
	for (; i < n; i++)
		x[i] = x[i] * inv * w[i];
}


static void detect_features_once(void) {
#if defined(__linux__)
	unsigned long hwcap	 = getauxval(AT_HWCAP);
	unsigned long hwcap2 = getauxval(AT_HWCAP2);
	g_features.neon		 = (hwcap & HWCAP_ASIMD) != 0;
	g_features.fma		 = (hwcap & HWCAP_ASIMD) != 0;
	g_features.fp16		 = (hwcap & HWCAP_ASIMDHP) != 0;
	g_features.fp16fml	 = (hwcap & HWCAP_ASIMDFHM) != 0;
	g_features.dotprod	 = (hwcap & HWCAP_ASIMDDP) != 0;
	g_features.sve		 = (hwcap & HWCAP_SVE) != 0;
	g_features.i8mm		 = (hwcap2 & HWCAP2_I8MM) != 0;
	g_features.bf16		 = (hwcap2 & HWCAP2_BF16) != 0;
#elif defined(__APPLE__)
	int	   value = 0;
	size_t len	 = sizeof(value);
	if (sysctlbyname("hw.optional.arm.FEAT_DotProd", &value, &len, NULL, 0) == 0)
		g_features.dotprod = value != 0;
	value = 0;
	len	  = sizeof(value);
	if (sysctlbyname("hw.optional.arm.FEAT_I8MM", &value, &len, NULL, 0) == 0)
		g_features.i8mm = value != 0;
	value = 0;
	len	  = sizeof(value);
	if (sysctlbyname("hw.optional.arm.FEAT_SVE", &value, &len, NULL, 0) == 0)
		g_features.sve = value != 0;
	value = 0;
	len	  = sizeof(value);
	if (sysctlbyname("hw.optional.arm.FEAT_FP16", &value, &len, NULL, 0) == 0)
		g_features.fp16 = value != 0;
	value = 0;
	len	  = sizeof(value);
	if (sysctlbyname("hw.optional.arm.FEAT_FHM", &value, &len, NULL, 0) == 0)
		g_features.fp16fml = value != 0;
	value = 0;
	len	  = sizeof(value);
	if (sysctlbyname("hw.optional.arm.FEAT_BF16", &value, &len, NULL, 0) == 0)
		g_features.bf16 = value != 0;
	g_features.neon = true;
	g_features.fma	= true;
#else
	g_features.neon = true;
	g_features.fma	= true;
#endif
}

const cpu_features *cpu_features_get(void) {
	pthread_once(&g_features_once, detect_features_once);
	return &g_features;
}

const char *cpu_arch_name(void) {
	return "aarch64";
}

static unsigned cpu_feature_mask(const cpu_features *f) {
	unsigned mask = 0;
	if (f->neon)
		mask |= CPU_FEATURE_NEON;
	if (f->fma)
		mask |= CPU_FEATURE_FMA;
	if (f->fp16)
		mask |= CPU_FEATURE_FP16;
	if (f->dotprod)
		mask |= CPU_FEATURE_DOTPROD;
	if (f->sve)
		mask |= CPU_FEATURE_SVE;
	if (f->i8mm)
		mask |= CPU_FEATURE_I8MM;
	return mask;
}

const char *cpu_variant_name(cpu_variant variant) {
	switch (variant) {
	case CPU_VARIANT_DOTPROD:
		return "dotprod";
	case CPU_VARIANT_SVE:
		return "sve";
	case CPU_VARIANT_I8MM:
		return "i8mm";
	default:
		return "base";
	}
}

bool cpu_variant_available(cpu_variant variant) {
	unsigned mask = cpu_feature_mask(cpu_features_get());
	for (size_t i = 0; i < ARRAY_LEN(k_aarch64_features); i++) {
		if (k_aarch64_features[i].variant == variant)
			return (mask & k_aarch64_features[i].need) == k_aarch64_features[i].need;
	}
	return variant == CPU_VARIANT_BASE;
}

cpu_variant cpu_variant_select(void) {
	unsigned mask = cpu_feature_mask(cpu_features_get());
	for (size_t i = 0; i < ARRAY_LEN(k_aarch64_features); i++) {
		const cpu_feature_desc *d = &k_aarch64_features[i];
		if (d->variant < CPU_VARIANT_COUNT && (mask & d->need) == d->need)
			return d->variant;
	}
	return CPU_VARIANT_BASE;
}

void detect_features(char *buf, size_t cap) {
	buf[0]					 = '\0';
	const cpu_features *f	 = cpu_features_get();
	unsigned			mask = cpu_feature_mask(f);
	for (size_t i = 0; i < ARRAY_LEN(k_aarch64_features); i++) {
		const cpu_feature_desc *d = &k_aarch64_features[i];
		if ((mask & d->need) == d->need)
			feat_add(buf, cap, d->name);
	}
	if (f->fp16fml)
		feat_add(buf, cap, "fp16fml");
	if (f->bf16)
		feat_add(buf, cap, "bf16");
}

static status_code cpu_arch_init(backend *self, int device_index) {
	status_code st = cpu_init(self, device_index);
	if (st != OK)
		return st;
	cpu_priv *p					= self->priv;
	p->shortconv_centered_chunk = shortconv_centered_neon;
	p->matmul_packing			= cpu_q8_x4_packing_get();
	return OK;
}


CPU_BACKEND_REGISTER("cpu", cpu_arch_ctor, 10, NULL, cpu_arch_init)

