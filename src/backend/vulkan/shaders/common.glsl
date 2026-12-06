#ifndef COMMON_GLSL
#define COMMON_GLSL

#include "numeric.glsl"

#define Q4_0_BLOCK_BYTES 18u
#define Q4_1_BLOCK_BYTES 20u
#define Q5_0_BLOCK_BYTES 22u
#define Q5_1_BLOCK_BYTES 24u
#define Q8_0_BLOCK_BYTES 34u
#define IQ4_NL_BLOCK_BYTES 18u
#define Q4_K_BLOCK_BYTES 144u
#define Q5_K_BLOCK_BYTES 176u
#define Q6_K_BLOCK_BYTES 210u

#define BLOCK_ELEMS_32 32
#define BLOCK_ELEMS_256 256

float bf16_to_float(uint b) {
	return uintBitsToFloat(b << 16u);
}

float neg_max_float() {
	return uintBitsToFloat(0xFF7FFFFFu);
}

int nearest_int(float f) {
	return round_away(f);
}

#endif
