#include "backend/backend.h"
#include "backend/cpu/scalar/core.h"
#include <stdio.h>

static const cpu_features g_features;

const cpu_features *cpu_features_get(void) {
	return &g_features;
}

const char *cpu_arch_name(void) {
	return "generic";
}

void detect_features(char *buf, size_t cap) {
	snprintf(buf, cap, "scalar");
}

CPU_BACKEND_REGISTER("cpu_scalar", cpu_scalar_ctor, 0, NULL, cpu_init)

