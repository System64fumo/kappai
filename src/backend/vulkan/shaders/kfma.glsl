#ifndef KFMA_GLSL
#define KFMA_GLSL

#ifndef kfma
#define kfma(a, b, c) fma(a, b, c)
#endif

float rope_lo(float v0, float v1, float c, float s) {
	precise float t = v0 * c;
	return kfma(-v1, s, t);
}

float rope_hi(float v0, float v1, float c, float s) {
	precise float t = v1 * c;
	return kfma(v0, s, t);
}

#endif
