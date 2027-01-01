#ifndef PLANE_TILE_GLSL
#define PLANE_TILE_GLSL

#define ROW_FIELD(base, preceding, r, bytes) ((base) + 8u * (preceding) + (r) * (bytes))

uint word_at(uint byte_off) {
	return w[byte_off >> 2u];
}

uint byte_at(uint byte_off) {
	return (word_at(byte_off) >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

uvec4 sub_ones(uvec4 v) {
	return ((v | 0x80808080u) - 0x01010101u) ^ 0x80808080u;
}

#if defined(IQ2_XS) || defined(IQ1_S) || defined(IQ1_M)
layout(set = 0, binding = 4) readonly buffer GridBuf {
	uint grids[];
};

const uint IQ2_XS_GRID_WORD = 0u;
const uint IQ1_S_GRID_WORD	= 1024u;
const uint KSIGNS_WORD		= 5120u;

uvec2 grid_at(uint first_word, uint index) {
	return uvec2(grids[first_word + index * 2u], grids[first_word + index * 2u + 1u]);
}
#endif

#if defined(Q1_0) || defined(Q2_0)
#ifdef Q1_0
const uint BLOCK_ELEMS = 128u;
#else
const uint BLOCK_ELEMS = 64u;
#endif
const uint GROUP_BYTES = 144u;

uvec4 decode_plane(uint qs, uint v) {
#ifdef Q1_0
	uint  bits = word_at(qs + v * 2u) >> ((v & 1u) * 16u);
	uvec4 nibbles = (uvec4(bits) >> uvec4(0u, 4u, 8u, 12u)) & 15u;
	uvec4 set = (nibbles * 0x00204081u) & 0x01010101u;
	return ((set ^ 0x01010101u) * 0xFEu) | 0x01010101u;
#else
	uvec4 b = (uvec4(word_at(qs + v * 4u)) >> uvec4(0u, 8u, 16u, 24u)) & 0xFFu;
	return sub_ones((b | (b << 6u) | (b << 12u) | (b << 18u)) & 0x03030303u);
#endif
}

void accumulate(uint base, uint r, uint ncols, inout float acc[MAX_COLS]) {
	for (uint sub = 0u; sub < 8u; sub++) {
		uint  block = sub / (BLOCK_ELEMS / 32u);
		uint  at	= base + block * GROUP_BYTES;
		uint  qs	= ROW_FIELD(at, 2u, r, 16u);
		uint  first = (sub % (BLOCK_ELEMS / 32u)) * 2u;
		uvec4 low	= decode_plane(qs, first);
		uvec4 high	= decode_plane(qs, first + 1u);
		float d		= half_at(ROW_FIELD(at, 0u, r, 2u));
		for (uint c = 0u; c < ncols; c++) {
			uint  x	  = c * XQ_UVEC4 + sub * 3u;
			int	  sum = dot16(low, s_xq[x]) + dot16(high, s_xq[x + 1u]);
			float dx  = uintBitsToFloat(s_xq[x + 2u].x);
			acc[c]	  = fma(d * dx, float(sum), acc[c]);
		}
	}
}
#else

void add_dots(uvec4 q, uint v, int scale, uint ncols, inout int total[MAX_COLS]) {
	for (uint c = 0u; c < ncols; c++)
		total[c] += scale * dot16(q, s_xq[c * XQ_UVEC4 + v]);
}

void add_pair_dots(uvec4 q, uint v, int low_scale, int high_scale, uint ncols,
				   inout int total[MAX_COLS]) {
	for (uint c = 0u; c < ncols; c++) {
		uvec4 x = s_xq[c * XQ_UVEC4 + v];
		total[c] += low_scale * (dotPacked4x8EXT(int(q.x), int(x.x)) +
								 dotPacked4x8EXT(int(q.y), int(x.y))) +
					high_scale * (dotPacked4x8EXT(int(q.z), int(x.z)) +
								  dotPacked4x8EXT(int(q.w), int(x.w)));
	}
}

void finish(float scale, int total[MAX_COLS], uint ncols, inout float acc[MAX_COLS]) {
	for (uint c = 0u; c < ncols; c++) {
		float dx = uintBitsToFloat(s_xq[c * XQ_UVEC4 + XQ_D_UVEC4].x);
		acc[c]	 = fma(scale * dx, float(total[c]), acc[c]);
	}
}

#if defined(Q2_K)
void accumulate(uint base, uint r, uint ncols, inout float acc[MAX_COLS]) {
	int total[MAX_COLS];
	int mins[MAX_COLS];
	for (uint c = 0u; c < ncols; c++) {
		total[c] = 0;
		mins[c]	 = 0;
	}
	uint qs = ROW_FIELD(base, 20u, r, 64u);
	for (uint v = 0u; v < 16u; v++) {
		uint  sc	= byte_at(ROW_FIELD(base, 4u, r, 16u) + v);
		uint  at	= (qs + 32u * (v / 8u) + 16u * (v % 2u)) >> 4u;
		uvec4 q		= (w4[at] >> (2u * ((v % 8u) / 2u))) & 0x03030303u;
		add_dots(q, v, int(sc & 15u), ncols, total);
		add_dots(uvec4(0x01010101u), v, int(sc >> 4u), ncols, mins);
	}
	finish(half_at(ROW_FIELD(base, 0u, r, 2u)), total, ncols, acc);
	finish(-half_at(ROW_FIELD(base, 2u, r, 2u)), mins, ncols, acc);
}
#elif defined(IQ2_XS)
uvec2 signed_grid(uint index, uint sign_index) {
	uint  signs	 = (grids[KSIGNS_WORD + (sign_index >> 2u)] >> (8u * (sign_index & 3u))) & 0xFFu;
	uvec2 negate = (((uvec2(signs, signs >> 4u) & 15u) * 0x00204081u) & 0x01010101u);
	return (grid_at(IQ2_XS_GRID_WORD, index) ^ (negate * 0xFFu)) + negate;
}

void accumulate(uint base, uint r, uint ncols, inout float acc[MAX_COLS]) {
	int total[MAX_COLS];
	for (uint c = 0u; c < ncols; c++)
		total[c] = 0;
	for (uint v = 0u; v < 16u; v++) {
		uint g		= 2u * v;
		uint low0	= byte_at(ROW_FIELD(base, 2u, r, 32u) + g);
		uint low1	= byte_at(ROW_FIELD(base, 2u, r, 32u) + g + 1u);
		uint high0	= byte_at(ROW_FIELD(base, 34u, r, 32u) + g);
		uint high1	= byte_at(ROW_FIELD(base, 34u, r, 32u) + g + 1u);
		uint nibble = (byte_at(ROW_FIELD(base, 66u, r, 8u) + v / 2u) >> (4u * (v % 2u))) & 15u;
		int	 scale	= int(2u * nibble + 1u);
		uvec4 q		= uvec4(signed_grid(low0 | ((high0 & 1u) << 8u), high0 >> 1u),
							signed_grid(low1 | ((high1 & 1u) << 8u), high1 >> 1u));
		add_dots(q, v, scale, ncols, total);
	}
	finish(half_at(ROW_FIELD(base, 0u, r, 2u)) * 0.125, total, ncols, acc);
}
#elif defined(IQ1_S) || defined(IQ1_M)
uvec2 iq1_weights(uint index, bool negative_delta) {
	uvec2 grid	 = grid_at(IQ1_S_GRID_WORD, index);
	uvec2 times8 = (grid << 3u) & 0xF8F8F8F8u;
	if (!negative_delta)
		return times8 | 0x01010101u;
	return (((times8 | 0x80808080u) - 0x01010101u) ^ (~times8 & 0x80808080u));
}

void accumulate(uint base, uint r, uint ncols, inout float acc[MAX_COLS]) {
	int total[MAX_COLS];
	for (uint c = 0u; c < ncols; c++)
		total[c] = 0;
	for (uint v = 0u; v < 16u; v++) {
		uint g = 2u * v;
#ifdef IQ1_S
		uint qh	 = word_at(ROW_FIELD(base, 2u, r, 16u) + (g / 4u) * 2u & ~3u);
		qh		 = (qh >> (((g / 4u) % 2u) * 16u)) & 0xFFFFu;
		uint qs	 = ROW_FIELD(base, 18u, r, 32u) + g;
		uvec2 a	 = iq1_weights(byte_at(qs) | (((qh >> (3u * (g % 4u))) & 7u) << 8u),
								(qh & 0x8000u) != 0u);
		uvec2 b	 = iq1_weights(byte_at(qs + 1u) | (((qh >> (3u * ((g + 1u) % 4u))) & 7u) << 8u),
								(qh & 0x8000u) != 0u);
		int scale = int(2u * ((qh >> 12u) & 7u) + 1u);
#else
		uint qh	   = byte_at(ROW_FIELD(base, 8u, r, 16u) + v);
		uint qs	   = ROW_FIELD(base, 24u, r, 32u) + g;
		uvec2 a	   = iq1_weights(byte_at(qs) | ((qh & 7u) << 8u), (qh & 8u) != 0u);
		uvec2 b	   = iq1_weights(byte_at(qs + 1u) | (((qh >> 4u) & 7u) << 8u), (qh & 0x80u) != 0u);
		uint  bit  = 3u * v;
		uint  sub  = ROW_FIELD(base, 2u, r, 6u) + bit / 8u;
		uint  pair = byte_at(sub) | (bit < 40u ? byte_at(sub + 1u) << 8u : 0u);
		int	  scale = int(2u * ((pair >> (bit % 8u)) & 7u) + 1u);
#endif
		add_dots(uvec4(a, b), v, scale, ncols, total);
	}
	finish(half_at(ROW_FIELD(base, 0u, r, 2u)) * 0.125, total, ncols, acc);
}
#else
#ifdef TQ1_0
uvec4 trits(uvec4 packed, uint power) {
	uvec4 even = ((packed & 0x00FF00FFu) * power) & 0x00FF00FFu;
	uvec4 odd  = (((packed >> 8u) & 0x00FF00FFu) * power) & 0x00FF00FFu;
	even	   = ((even * 3u) >> 8u) & 0x00030003u;
	odd		   = ((odd * 3u) >> 8u) & 0x00030003u;
	return sub_ones(even | (odd << 8u));
}
#endif

void accumulate(uint base, uint r, uint ncols, inout float acc[MAX_COLS]) {
	int total[MAX_COLS];
	for (uint c = 0u; c < ncols; c++)
		total[c] = 0;
#ifdef TQ1_0
	const uint POW3[5] = uint[5](1u, 3u, 9u, 27u, 81u);
	uint	   qs	   = ROW_FIELD(base, 6u, r, 48u) >> 4u;
	for (uint v = 0u; v < 10u; v++)
		add_dots(trits(w4[qs + v % 2u], POW3[v / 2u]), v, 1, ncols, total);
	for (uint v = 0u; v < 5u; v++)
		add_dots(trits(w4[qs + 2u], POW3[v]), 10u + v, 1, ncols, total);
	uint  qh   = word_at(ROW_FIELD(base, 2u, r, 4u));
	uvec4 last = uvec4(trits(uvec4(qh), 1u).x, trits(uvec4(qh), 3u).x, trits(uvec4(qh), 9u).x,
					   trits(uvec4(qh), 27u).x);
	add_dots(last, 15u, 1, ncols, total);
	finish(half_at(ROW_FIELD(base, 0u, r, 2u)), total, ncols, acc);
#else
	uint qs = ROW_FIELD(base, 2u, r, 64u) >> 4u;
	for (uint v = 0u; v < 16u; v++) {
		uvec4 packed = w4[qs + (v / 8u) * 2u + v % 2u];
		uvec4 q		 = sub_ones((packed >> (2u * ((v % 8u) / 2u))) & 0x03030303u);
		add_dots(q, v, 1, ncols, total);
	}
	finish(half_at(ROW_FIELD(base, 0u, r, 2u)), total, ncols, acc);
#endif
}
#endif
#endif

#endif
