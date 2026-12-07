#ifndef MATMUL_STORE_GLSL
#define MATMUL_STORE_GLSL

void matmul_store(const float acc[ROWS * MT], uint row0, uint col0, uint ncols) {
	uint tid = gl_LocalInvocationID.x;
	for (int i = 0; i < ROWS * MT; i++)
		s_acc[i][tid] = acc[i];
	barrier();
	for (uint i = tid; i < uint(ROWS * MT); i += uint(WG)) {
		uint r	 = i / uint(MT);
		uint c	 = i % uint(MT);
		uint row = row0 + r;
		if (int(row) >= u_n || c >= ncols)
			continue;
		float v	 = reduce_row(i);
		uint  yi = (col0 + c) * uint(u_n) + row;
		if (u_add_residual == 1)
			y[yi] = v + res[row];
		else if (u_add_residual == 2)
			y[yi] += v;
		else
			y[yi] = v;
	}
}

#endif
