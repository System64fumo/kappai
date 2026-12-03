#ifndef QBLOCK_GLSL
#define QBLOCK_GLSL

#if defined(Q4_0) || defined(IQ4_NL)
#define BLOCK_U16 9u
#define QS_U16 1u
#define RP_BLOCK_BYTES 18u
#define RP_GROUP_BYTES 144u
#elif defined(Q4_1)
#define BLOCK_U16 10u
#define QS_U16 2u
#define RP_BLOCK_BYTES 20u
#define RP_GROUP_BYTES 160u
#elif defined(Q5_0)
#define BLOCK_U16 11u
#define QS_U16 3u
#define RP_BLOCK_BYTES 22u
#define RP_GROUP_BYTES 176u
#elif defined(Q5_1)
#define BLOCK_U16 12u
#define QS_U16 4u
#define RP_BLOCK_BYTES 24u
#define RP_GROUP_BYTES 192u
#elif defined(Q8_0)
#define BLOCK_U16 17u
#define QS_U16 1u
#define RP_BLOCK_BYTES 34u
#define RP_GROUP_BYTES 272u
#endif

#if defined(Q4_1) || defined(Q5_1)
#define HAS_MIN
#endif

#ifdef Q8_0
#define XW_A(p) (2u * (p))
#define XW_B(p) (2u * (p) + 1u)
#else
#define XW_A(p) (p)
#define XW_B(p) (4u + (p))
#endif

#define XQ_BLOCK_WORDS 12u
#define XQ_D_WORD 8u
#define XQ_S_WORD 9u

#ifdef IQ4_NL
shared uint s_kv[4][16];
const uint	KV_BYTES[16] = uint[16](0x81u, 0x98u, 0xADu, 0xBFu, 0xCFu, 0xDDu, 0xEAu, 0xF6u, 0x01u,
									0x0Du, 0x19u, 0x26u, 0x35u, 0x45u, 0x59u, 0x71u);

void qblock_init() {
	for (uint i = gl_LocalInvocationIndex; i < 64u; i += gl_WorkGroupSize.x)
		s_kv[i >> 4u][i & 15u] = KV_BYTES[i & 15u] << ((i >> 4u) * 8u);
}

uint kv4(uint q, uint shift) {
	return s_kv[0][bitfieldExtract(q, int(shift), 4)] |
		   s_kv[1][bitfieldExtract(q, int(shift + 8u), 4)] |
		   s_kv[2][bitfieldExtract(q, int(shift + 16u), 4)] |
		   s_kv[3][bitfieldExtract(q, int(shift + 24u), 4)];
}
#else
void qblock_init() {}
#endif

uint sub_bytes(uint v, uint k) {
	return ((v | 0x80808080u) - k) ^ 0x80808080u;
}

uint spread4(uint h) {
	return ((h & 1u) << 4u) | ((h & 2u) << 11u) | ((h & 4u) << 18u) | ((h & 8u) << 25u);
}

#ifndef REPACKED
uint wq16(uint i) {
	return uint(W16[i]);
}

uint wq32(uint i) {
	return wq16(i) | (wq16(i + 1u) << 16u);
}
#endif

#ifdef REPACKED
uint rp_w16(uint byte_off) {
	return uint(W16[byte_off >> 1u]);
}

uint rp_w32(uint byte_off) {
	uint i = byte_off >> 1u;
	return uint(W16[i]) | (uint(W16[i + 1u]) << 16u);
}

void load_wpart_row(uint row, uint bi, uint p, out uint wa, out uint wb, out float d,
					out float mn) {
	uint g = (row >> 3u) * uint(pc.kb) * RP_GROUP_BYTES + bi * RP_GROUP_BYTES;
	uint r = row & 7u;
	d	   = unpackHalf2x16(rp_w16(g + r * 2u)).x;
#if defined(HAS_MIN)
	mn = unpackHalf2x16(rp_w16(g + 16u + r * 2u)).x;
#else
	mn = 0.0;
#endif
#if defined(Q8_0)
	wa = rp_w32(g + 16u + r * 32u + p * 8u);
	wb = rp_w32(g + 16u + r * 32u + p * 8u + 4u);
#elif defined(Q4_1)
	uint q = rp_w32(g + 32u + r * 16u + p * 4u);
	wa	   = q & 0x0F0F0F0Fu;
	wb	   = (q >> 4u) & 0x0F0F0F0Fu;
#elif defined(Q5_0) || defined(Q5_1)
#if defined(Q5_0)
	uint qh = rp_w32(g + 16u + r * 4u);
	uint q	= rp_w32(g + 48u + r * 16u + p * 4u);
#else
	uint qh = rp_w32(g + 32u + r * 4u);
	uint q	= rp_w32(g + 64u + r * 16u + p * 4u);
#endif
	uint lo = q & 0x0F0F0F0Fu;
	uint hi = (q >> 4u) & 0x0F0F0F0Fu;
	lo |= spread4((qh >> (4u * p)) & 0xFu);
	hi |= spread4((qh >> (16u + 4u * p)) & 0xFu);
#if defined(Q5_0)
	wa = sub_bytes(lo, 0x10101010u);
	wb = sub_bytes(hi, 0x10101010u);
#else
	wa = lo;
	wb = hi;
#endif
#elif defined(IQ4_NL)
	uint q = rp_w32(g + 16u + r * 16u + p * 4u);
	wa	   = kv4(q, 0u);
	wb	   = kv4(q, 4u);
#else
	uint q = rp_w32(g + 16u + r * 16u + p * 4u);
	wa	   = sub_bytes(q & 0x0F0F0F0Fu, 0x08080808u);
	wb	   = sub_bytes((q >> 4u) & 0x0F0F0F0Fu, 0x08080808u);
#endif
}
#endif

#ifndef REPACKED
void load_wpart(uint b, uint p, out uint wa, out uint wb, out float d, out float mn) {
	d = unpackHalf2x16(wq16(b)).x;
#ifdef HAS_MIN
	mn = unpackHalf2x16(wq16(b + 1u)).x;
#else
	mn = 0.0;
#endif
#ifdef Q8_0
	wa = wq32(b + QS_U16 + 4u * p);
	wb = wq32(b + QS_U16 + 4u * p + 2u);
#else
	uint q	= wq32(b + QS_U16 + 2u * p);
	uint lo = q & 0x0F0F0F0Fu;
	uint hi = (q >> 4u) & 0x0F0F0F0Fu;
#if defined(Q5_0) || defined(Q5_1)
	uint qh = wq32(b + QS_U16 - 2u);
	lo |= spread4((qh >> (4u * p)) & 0xFu);
	hi |= spread4((qh >> (16u + 4u * p)) & 0xFu);
#endif
#if defined(IQ4_NL)
	wa = kv4(q, 0u);
	wb = kv4(q, 4u);
#elif defined(Q4_0)
	wa = sub_bytes(lo, 0x08080808u);
	wb = sub_bytes(hi, 0x08080808u);
#elif defined(Q5_0)
	wa = sub_bytes(lo, 0x10101010u);
	wb = sub_bytes(hi, 0x10101010u);
#else
	wa = lo;
	wb = hi;
#endif
#endif
}

void load_wpart_row(uint row, uint bi, uint p, out uint wa, out uint wb, out float d,
					out float mn) {
	load_wpart((row * uint(pc.kb) + bi) * BLOCK_U16, p, wa, wb, d, mn);
}
#endif

#endif
