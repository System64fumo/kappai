#ifndef PLANE_TILE_GLSL
#define PLANE_TILE_GLSL

uint word_at(uint byte_off) {
	return w[byte_off >> 2u];
}

uvec4 load4(uint vector_index) {
	return w4[vector_index];
}

#if defined(IQ2_XS) || defined(IQ1_S) || defined(IQ1_M)
layout(set = 0, binding = 4) readonly buffer GridBuf {
	uint grid_words[];
};

const uint IQ2_XS_GRID_WORD = 0u;
const uint IQ1_S_GRID_WORD	= 1024u;
const uint KSIGNS_WORD		= 5120u;

uint grids(uint index) {
	return grid_words[index];
}
#endif

void add_block(uvec4 low, uvec4 high, uint sub, float d, uint ncols, inout float acc[MAX_COLS]) {
	for (uint c = 0u; c < ncols; c++) {
		uint  x	  = c * XQ_UVEC4 + sub * 3u;
		int	  sum = dot16(low, s_xq[x]) + dot16(high, s_xq[x + 1u]);
		float dx  = uintBitsToFloat(s_xq[x + 2u].x);
		acc[c]	  = fma(d * dx, float(sum), acc[c]);
	}
}

void add_dots(uvec4 q, uint v, int scale, uint ncols, inout int total[MAX_COLS]) {
	for (uint c = 0u; c < ncols; c++)
		total[c] += scale * dot16(q, s_xq[c * XQ_UVEC4 + v]);
}

void finish(float scale, int total[MAX_COLS], uint ncols, inout float acc[MAX_COLS]) {
	for (uint c = 0u; c < ncols; c++) {
		float dx = uintBitsToFloat(s_xq[c * XQ_UVEC4 + XQ_D_UVEC4].x);
		acc[c]	 = fma(scale * dx, float(total[c]), acc[c]);
	}
}

#include "plane_decode.glsl"

#endif
