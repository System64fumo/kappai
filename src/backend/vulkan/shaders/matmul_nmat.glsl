#ifndef MATMUL_NMAT_GLSL
#define MATMUL_NMAT_GLSL

#if defined(NMAT_TRIPLE)
#define NMAT 3
#elif defined(NMAT_DUAL)
#define NMAT 2
#else
#define NMAT 1
#endif

#if NMAT >= 3
layout(set = 0, binding = 0) readonly buffer W0Buf {
	uint w0[];
};
layout(set = 0, binding = 1) readonly buffer W1Buf {
	uint w1[];
};
layout(set = 0, binding = 2) readonly buffer W2Buf {
	uint w2[];
};
layout(set = 0, binding = 3) readonly buffer XBuf {
	float x[];
};
layout(set = 0, binding = 4) writeonly buffer Y0Buf {
	float y0[];
};
layout(set = 0, binding = 5) writeonly buffer Y1Buf {
	float y1[];
};
layout(set = 0, binding = 6) writeonly buffer Y2Buf {
	float y2[];
};
#elif NMAT == 2
layout(set = 0, binding = 0) readonly buffer W0Buf {
	uint w0[];
};
layout(set = 0, binding = 1) readonly buffer W1Buf {
	uint w1[];
};
layout(set = 0, binding = 2) readonly buffer XBuf {
	float x[];
};
layout(set = 0, binding = 3) writeonly buffer Y0Buf {
	float y0[];
};
layout(set = 0, binding = 4) writeonly buffer Y1Buf {
	float y1[];
};
#else
layout(set = 0, binding = 0) readonly buffer W0Buf {
	uint w0[];
};
layout(set = 0, binding = 1) readonly buffer XBuf {
	float x[];
};
layout(set = 0, binding = 2) writeonly buffer Y0Buf {
	float y0[];
};
layout(set = 0, binding = 3) readonly buffer RBuf {
	float residual[];
};
#endif

#define W_NAME w0
#define W_PFX w0_
#include "weight_io.glsl"
#undef W_NAME
#undef W_PFX

#if NMAT >= 2
#define W_NAME w1
#define W_PFX w1_
#include "weight_io.glsl"
#undef W_NAME
#undef W_PFX
#endif

#if NMAT >= 3
#define W_NAME w2
#define W_PFX w2_
#include "weight_io.glsl"
#undef W_NAME
#undef W_PFX
#endif

#endif
