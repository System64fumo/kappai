#ifndef MATMUL_REPACK_GLSL
#define MATMUL_REPACK_GLSL

#ifdef REPACKED
layout(local_size_x = RP_WG) in;
#define MATMUL_W_TYPE uvec4
#else
layout(local_size_x = WG) in;
#define MATMUL_W_TYPE uint
#endif

#include "matmul_buffers.glsl"
#include "matmul_micro.glsl"

#ifndef REPACKED
#include "matmul_reduce.glsl"
#include "matmul_store.glsl"
#endif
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
