#ifndef MATMUL_REPACK_GLSL
#define MATMUL_REPACK_GLSL

#ifndef REPACKED
void load_block(uint rowg, int bi, out float wd, out uint q0, out uint q1, out uint q2,
				out uint q3) {
	uint bo	 = rowg * uint(u_k_blocks) * 18u + uint(bi) * 18u;
	uint wi	 = bo >> 2u;
	uint odd = (bo >> 1u) & 1u;
	uint w0	 = w[wi];
	uint w1	 = w[wi + 1u];
	uint w2	 = w[wi + 2u];
	uint w3	 = w[wi + 3u];
	uint w4	 = w[wi + 4u];
	wd		 = h2f(odd != 0u ? w0 >> 16u : w0);
	q0		 = sh2(w0, w1, odd);
	q1		 = sh2(w1, w2, odd);
	q2		 = sh2(w2, w3, odd);
	q3		 = sh2(w3, w4, odd);
}
#endif

#ifdef REPACKED
layout(local_size_x = RP_WG) in;
#else
layout(local_size_x = WG) in;
#endif

#ifdef REPACKED
layout(std430, binding = 0) readonly buffer WBuf {
	uvec4 w[];
};
#else
layout(std430, binding = 0) readonly buffer WBuf {
	uint w[];
};
#endif
layout(std430, binding = 1) readonly buffer XQBuf {
	uvec4 xq4[];
};
layout(std430, binding = 2) buffer YBuf {
	float y[];
};
layout(std430, binding = 3) readonly buffer ResBuf {
	float res[];
};
layout(location = 0) uniform int u_n;
layout(location = 1) uniform int u_k_blocks;
layout(location = 2) uniform int u_add_residual;
layout(location = 9) uniform int u_m;
layout(location = 10) uniform int u_x_stride;
layout(location = 11) uniform int u_wg_base;

uint g_mi;

#ifndef REPACKED
shared float s_acc[ROWS * MT][WG + 1];

float reduce_row(uint i) {
	float v = 0.0;
	for (int j = 0; j < WG; j++)
		v += s_acc[i][j];
	return v;
}

#endif
float h2f(uint h) {
	return unpackHalf2x16(h & 0xFFFFu).x;
}

uint sh2(uint a, uint b, uint odd) {
	return odd != 0u ? b : ((a >> 16u) | (b << 16u));
}

uint dot_pairs(uint qw, uvec4 xv) {
	return (qw & 0x000F000Fu) * xv.x + ((qw >> 8u) & 0x000F000Fu) * xv.y +
		   ((qw >> 4u) & 0x000F000Fu) * xv.z + ((qw >> 12u) & 0x000F000Fu) * xv.w;
}

uint hbit_dot(uint qh, uvec4 yv, uint j0) {
	return ((qh >> j0) & 0x00010001u) * yv.x + ((qh >> (j0 + 1u)) & 0x00010001u) * yv.y +
		   ((qh >> (j0 + 2u)) & 0x00010001u) * yv.z + ((qh >> (j0 + 3u)) & 0x00010001u) * yv.w;
}

int pair_field_sum(uint acc) {
	uint low = uint(bitfieldExtract(int(acc), 0, 16));
	return int(acc - low) >> 16;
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

#ifdef REPACKED

#if RP_SPLITS > 1
shared float s_red[8 * MT][RP_SPLITS];

struct rp_split_ctx {
	uint mb;
	uint col0;
	uint ncols;
	uint grp;
	uint lrow;
	uint split;
	uint row;
	uint gbase;
};

rp_split_ctx rp_split_begin(uint stride) {
	rp_split_ctx c;
	uint		 wgid = gl_WorkGroupID.x + uint(u_wg_base);
	c.mb			  = uint(max(u_m, 1));
	uint mt			  = (c.mb + uint(MT) - 1u) / uint(MT);
	c.col0			  = (wgid % mt) * uint(MT);
	c.ncols			  = min(uint(MT), c.mb - c.col0);
	c.grp			  = wgid / mt;
	uint lane		  = gl_LocalInvocationID.x;
	c.lrow			  = lane & 7u;
	c.split			  = lane / 8u;
	c.row			  = c.grp * 8u + c.lrow;
	c.gbase			  = c.grp * uint(u_k_blocks) * stride;
	return c;
}

void rp_split_end(rp_split_ctx c, const float acc[MT]) {
	for (int i = 0; i < MT; i++)
		s_red[int(c.lrow) * MT + i][c.split] = acc[i];
	barrier();
	if (c.split != 0u || int(c.row) >= u_n)
		return;
	for (int i = 0; i < MT; i++) {
		if (uint(i) >= c.ncols)
			break;
		float v = 0.0;
		for (int s = 0; s < RP_SPLITS; s++)
			v += s_red[int(c.lrow) * MT + i][s];
		uint yi = (c.col0 + uint(i)) * uint(u_n) + c.row;
		if (u_add_residual == 1)
			y[yi] = v + res[c.row];
		else if (u_add_residual == 2)
			y[yi] += v;
		else
			y[yi] = v;
	}
}
#endif

#endif
#endif
