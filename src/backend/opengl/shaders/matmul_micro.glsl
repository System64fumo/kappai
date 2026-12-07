#ifndef MATMUL_MICRO_GLSL
#define MATMUL_MICRO_GLSL

float h2f(uint h) {
	return unpackHalf2x16(h & 0xFFFFu).x;
}

uint sh2(uint a, uint b, uint odd) {
	return odd != 0u ? b : ((a >> 16u) | (b << 16u));
}

int pair_field_sum(uint acc) {
	uint low = uint(bitfieldExtract(int(acc), 0, 16));
	return int(acc - low) >> 16;
}

uint dot_pairs(uint qw, uvec4 xv) {
	return (qw & 0x000F000Fu) * xv.x + ((qw >> 8u) & 0x000F000Fu) * xv.y +
		   ((qw >> 4u) & 0x000F000Fu) * xv.z + ((qw >> 12u) & 0x000F000Fu) * xv.w;
}

uint hbit_dot(uint qh, uvec4 yv, uint j0) {
	return ((qh >> j0) & 0x00010001u) * yv.x + ((qh >> (j0 + 1u)) & 0x00010001u) * yv.y +
		   ((qh >> (j0 + 2u)) & 0x00010001u) * yv.z + ((qh >> (j0 + 3u)) & 0x00010001u) * yv.w;
}

uvec4 unpack_w(uint qw) {
	return uvec4(qw & 0x000F000Fu, (qw >> 8u) & 0x000F000Fu, (qw >> 4u) & 0x000F000Fu,
				 (qw >> 12u) & 0x000F000Fu);
}

uint dot_w(uvec4 wv, uvec4 xv) {
	return wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
}

float round_f16(float f) {
	float base = abs(f) * 4.0;
	uint  w	   = floatBitsToUint(f);
	uint  shl1 = w + w;
	uint  sign = w & 0x80000000u;
	uint  bias = shl1 & 0xFF000000u;
	if (bias < 0x71000000u)
		bias = 0x71000000u;
	base		   = uintBitsToFloat((bias >> 1u) + 0x07800000u) + base;
	uint bits	   = floatBitsToUint(base);
	uint exp_bits  = (bits >> 13u) & 0x7C00u;
	uint mant_bits = bits & 0x0FFFu;
	uint hbits	   = (sign >> 16u) | (shl1 > 0xFF000000u ? 0x7E00u : exp_bits + mant_bits);
	return h2f(hbits);
}

#endif
