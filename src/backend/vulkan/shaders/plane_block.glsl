#ifndef PLANE_BLOCK_GLSL
#define PLANE_BLOCK_GLSL

#if defined(IQ2_XS) || defined(IQ1_S) || defined(IQ1_M)
layout(set = 0, binding = 4) readonly buffer GridBuf {
	uint grids[];
};

const uint IQ2_XS_GRID_WORD = 0u;
const uint IQ1_S_GRID_WORD	= 1024u;
const uint KSIGNS_WORD		= 5120u;

float grid_value(uint grid_word, uint index, uint l) {
	uint word = grids[grid_word + index * 2u + (l >> 2u)];
	return float(bitfieldExtract(int(word), int((l & 3u) * 8u), 8));
}
#endif

float read_half(uint byte_offset) {
	return half_to_float(w0_read_u16(byte_offset));
}

#if defined(Q1_0)
const uint BLOCK_ELEMS = 128u;
const uint BLOCK_BYTES = 18u;

void decode_group(uint base, uint g, out float weights[8]) {
	float d	   = read_half(base);
	uint  bits = w0_read_u8(base + 2u + g);
	for (uint l = 0u; l < 8u; l++)
		weights[l] = ((bits >> l) & 1u) != 0u ? d : -d;
}
#elif defined(Q2_0)
const uint BLOCK_ELEMS = 64u;
const uint BLOCK_BYTES = 18u;

void decode_group(uint base, uint g, out float weights[8]) {
	float d	   = read_half(base);
	uint  bits = w0_read_u16(base + 2u + g * 2u);
	for (uint l = 0u; l < 8u; l++)
		weights[l] = float(int((bits >> (2u * l)) & 3u) - 1) * d;
}
#elif defined(Q2_K)
const uint BLOCK_ELEMS = 256u;
const uint BLOCK_BYTES = 84u;

void decode_group(uint base, uint g, out float weights[8]) {
	uint  group = g / 2u;
	uint  sc	= w0_read_u8(base + group);
	float scale = read_half(base + 80u) * float(sc & 0xFu);
	float low	= read_half(base + 82u) * float(sc >> 4u);
	uint  qs	= base + 16u + 32u * (group / 8u) + 16u * (group % 2u) + 8u * (g % 2u);
	uint  shift = 2u * ((group % 8u) / 2u);
	for (uint l = 0u; l < 8u; l++)
		weights[l] = scale * float((w0_read_u8(qs + l) >> shift) & 3u) - low;
}
#elif defined(IQ2_XS)
const uint BLOCK_ELEMS = 256u;
const uint BLOCK_BYTES = 74u;

void decode_group(uint base, uint g, out float weights[8]) {
	uint  nibble = (w0_read_u8(base + 66u + g / 4u) >> (4u * ((g / 2u) % 2u))) & 0xFu;
	float scale	 = read_half(base) * (0.5 + float(nibble)) * 0.25;
	uint  q		 = w0_read_u16(base + 2u + g * 2u);
	uint  sign_index = q >> 9u;
	uint  signs = (grids[KSIGNS_WORD + (sign_index >> 2u)] >> (8u * (sign_index & 3u))) & 0xFFu;
	for (uint l = 0u; l < 8u; l++) {
		float value = scale * grid_value(IQ2_XS_GRID_WORD, q & 511u, l);
		weights[l]	= ((signs >> l) & 1u) != 0u ? -value : value;
	}
}
#elif defined(IQ1_S) || defined(IQ1_M)
const uint BLOCK_ELEMS = 256u;

void decode_iq1(uint index, bool negative_delta, float scale, out float weights[8]) {
	float delta = negative_delta ? -0.125 : 0.125;
	for (uint l = 0u; l < 8u; l++)
		weights[l] = scale * (grid_value(IQ1_S_GRID_WORD, index, l) + delta);
}

#if defined(IQ1_S)
const uint BLOCK_BYTES = 50u;

void decode_group(uint base, uint g, out float weights[8]) {
	uint  qh	= w0_read_u16(base + 34u + 2u * (g / 4u));
	uint  index = w0_read_u8(base + 2u + g) | (((qh >> (3u * (g % 4u))) & 7u) << 8u);
	float scale = read_half(base) * float(2u * ((qh >> 12u) & 7u) + 1u);
	decode_iq1(index, (qh & 0x8000u) != 0u, scale, weights);
}
#else
const uint BLOCK_BYTES = 56u;

void decode_group(uint base, uint g, out float weights[8]) {
	uint ib = g / 4u;
	uint packed_d = 0u;
	for (uint n = 0u; n < 4u; n++)
		packed_d |= (w0_read_u16(base + 48u + 2u * n) >> 12u) << (4u * n);
	uint  qh	= w0_read_u8(base + 32u + 2u * ib + (g % 4u) / 2u) >> (4u * (g % 2u));
	uint  index = w0_read_u8(base + g) | ((qh & 7u) << 8u);
	uint  shift = 6u * (ib % 2u) + 3u * ((g % 4u) / 2u);
	uint  sc	= w0_read_u16(base + 48u + 2u * (ib / 2u));
	float scale = half_to_float(packed_d) * float(2u * ((sc >> shift) & 7u) + 1u);
	decode_iq1(index, (qh & 8u) != 0u, scale, weights);
}
#endif
#elif defined(TQ1_0) || defined(TQ2_0)
const uint BLOCK_ELEMS = 256u;

#if defined(TQ1_0)
const uint BLOCK_BYTES = 54u;

void decode_group(uint base, uint g, out float weights[8]) {
	const uint POW3[5] = uint[5](1u, 3u, 9u, 27u, 81u);
	float	   d	   = read_half(base + 52u);
	for (uint l = 0u; l < 8u; l++) {
		uint j = g * 8u + l;
		uint offset;
		uint position;
		if (j < 160u) {
			offset	 = j % 32u;
			position = j / 32u;
		} else if (j < 240u) {
			offset	 = 32u + (j - 160u) % 16u;
			position = (j - 160u) / 16u;
		} else {
			offset	 = 48u + (j - 240u) % 4u;
			position = (j - 240u) / 4u;
		}
		uint shifted = (w0_read_u8(base + offset) * POW3[position]) & 0xFFu;
		weights[l]	 = float(int((shifted * 3u) >> 8u) - 1) * d;
	}
}
#else
const uint BLOCK_BYTES = 66u;

void decode_group(uint base, uint g, out float weights[8]) {
	float d		= read_half(base + 64u);
	uint  chunk = (g / 16u) * 32u;
	uint  shift = 2u * ((g % 16u) / 4u);
	uint  first = base + chunk + (g % 4u) * 8u;
	for (uint l = 0u; l < 8u; l++)
		weights[l] = float(int((w0_read_u8(first + l) >> shift) & 3u) - 1) * d;
}
#endif
#endif

#endif
