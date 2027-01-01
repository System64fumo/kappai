#ifndef MATMUL_BUFFERS_GLSL
#define MATMUL_BUFFERS_GLSL

#ifndef MATMUL_W_TYPE
#define MATMUL_W_TYPE uint
#endif
#ifndef MATMUL_XQ_TYPE
#define MATMUL_XQ_TYPE uvec4
#endif
#ifndef MATMUL_XQ_NAME
#define MATMUL_XQ_NAME xq4
#endif

layout(std430, binding = 0) readonly buffer WBuf {
	MATMUL_W_TYPE w[];
};
layout(std430, binding = 1) readonly buffer XQBuf {
	MATMUL_XQ_TYPE MATMUL_XQ_NAME[];
};
layout(std430, binding = 2) buffer YBuf {
	float y[];
};
layout(std430, binding = 3) readonly buffer ResBuf {
	float res[];
};
#ifdef MATMUL_GRID
layout(std430, binding = 4) readonly buffer GridBuf {
	uint grid[];
};
#endif
layout(location = 0) uniform int u_n;
layout(location = 1) uniform int u_k_blocks;
layout(location = 2) uniform int u_add_residual;
layout(location = 9) uniform int u_m;
layout(location = 10) uniform int u_x_stride;
layout(location = 11) uniform int u_wg_base;

uint g_mi;

void store_row(uint idx, float acc) {
	if (u_add_residual == 1)
		y[g_mi * uint(u_n) + idx] = acc + res[idx];
	else if (u_add_residual == 2)
		y[g_mi * uint(u_n) + idx] += acc;
	else
		y[g_mi * uint(u_n) + idx] = acc;
}

#endif
