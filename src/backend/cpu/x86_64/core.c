#include "backend/backend.h"
#include "backend/cpu/common.h"
#include "backend/cpu/x86_64/core.h"
#include "common.h"
#include <cpuid.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

static cpu_features	  g_features;
static pthread_once_t g_features_once = PTHREAD_ONCE_INIT;

static uint64_t xgetbv0(void) {
	uint32_t eax, edx;
	__asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
	return (uint64_t)edx << 32 | eax;
}

static void detect_features_once(void) {
	unsigned int eax, ebx, ecx, edx;
	uint64_t	 xcr0		  = 0;
	bool		 osxsave	  = false;
	bool		 avx_state	  = false;
	bool		 avx512_state = false;
	if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
		osxsave			= (ecx & (1U << 27)) != 0;
		g_features.avx2 = (ecx & (1U << 28)) != 0;
		g_features.fma	= (ecx & (1U << 12)) != 0;
		g_features.f16c = (ecx & (1U << 29)) != 0;
		if (osxsave) {
			xcr0		 = xgetbv0();
			avx_state	 = (xcr0 & 0x06) == 0x06;
			avx512_state = (xcr0 & 0xE6) == 0xE6;
		}
	}
	if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
		g_features.avx2		  = g_features.avx2 && avx_state && (ebx & (1U << 5)) != 0;
		g_features.avx512f	  = avx512_state && (ebx & (1U << 16)) != 0;
		g_features.avx512dq	  = avx512_state && (ebx & (1U << 17)) != 0;
		g_features.avx512bw	  = avx512_state && (ebx & (1U << 30)) != 0;
		g_features.avx512vl	  = avx512_state && (ebx & (1U << 31)) != 0;
		g_features.avx512vnni = g_features.avx512f && (ecx & (1U << 11)) != 0;
		if (__get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx))
			g_features.avx512bf16 = g_features.avx512f && (eax & (1U << 5)) != 0;
		if (__get_cpuid_count(7, 3, &eax, &ebx, &ecx, &edx))
			g_features.avx512fp16 = g_features.avx512bw && g_features.avx512dq &&
									g_features.avx512vl && (edx & (1U << 23)) != 0;
	}
}

const cpu_features *cpu_features_get(void) {
	pthread_once(&g_features_once, detect_features_once);
	return &g_features;
}

const char *cpu_arch_name(void) {
	return "x86_64";
}

void detect_features(char *buf, size_t cap) {
	const cpu_features *f = cpu_features_get();
	buf[0]				  = '\0';
	if (f->avx512fp16)
		feat_add(buf, cap, "avx512fp16");
	if (f->avx512bf16)
		feat_add(buf, cap, "avx512bf16");
	if (f->avx512vnni)
		feat_add(buf, cap, "avx512vnni");
	if (f->avx512f && f->avx512bw && f->avx512dq && f->avx512vl)
		feat_add(buf, cap, "avx512");
	if (f->avx2)
		feat_add(buf, cap, "avx2");
	if (f->fma)
		feat_add(buf, cap, "fma");
	if (f->f16c)
		feat_add(buf, cap, "f16c");
}
static status_code cpu_arch_init(backend *self, int device_index) {
	const cpu_features *f = cpu_features_get();
	if (!f->avx2 || !f->fma || !f->f16c)
		return ERR_UNSUPPORTED;
	return cpu_init(self, device_index);
}

CPU_BACKEND_REGISTER("cpu", cpu_arch_ctor, 10, "host x86_64 SIMD optimized", cpu_arch_init)

