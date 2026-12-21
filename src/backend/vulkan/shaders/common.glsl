#ifndef COMMON_GLSL
#define COMMON_GLSL

#include "kfma.glsl"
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

float bf16_to_float(uint b) {
	return uintBitsToFloat(b << 16u);
}

float neg_max_float() {
	return uintBitsToFloat(0xFF7FFFFFu);
}

int round_even(float f) {
	return int(roundEven(f));
}

int round_q8k(float iscale, float x) {
	precise float val = kfma(iscale, x, 12582912.0);
	return int(floatBitsToUint(val) & 0x7FFFFFu) - 0x400000;
}

int nearest_int(float f) {
	return round_away(f);
}

void dd_add_f(inout float hi, inout float lo, float p) {
	precise float s		  = hi + p;
	precise float bb	  = s - hi;
	precise float e		  = (hi - (s - bb)) + (p - bb);
	precise float l		  = lo + e;
	precise float h2	  = s + l;
	precise float carried = h2 - s;
	precise float rest	  = l - carried;
	lo					  = rest;
	hi					  = h2;
}

void dd_add_dd(inout float hi, inout float lo, float h2, float l2) {
	precise float s		  = hi + h2;
	precise float bb	  = s - hi;
	precise float e		  = (hi - (s - bb)) + (h2 - bb);
	precise float l		  = (lo + l2) + e;
	precise float h3	  = s + l;
	precise float carried = h3 - s;
	precise float rest	  = l - carried;
	lo					  = rest;
	hi					  = h3;
}

#endif
