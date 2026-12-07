#ifndef MATMUL_REDUCE_GLSL
#define MATMUL_REDUCE_GLSL

shared float s_acc[ROWS * MT][WG + 1];

float reduce_row(uint i) {
	float v = 0.0;
	for (int j = 0; j < WG; j++)
		v += s_acc[i][j];
	return v;
}

#endif
