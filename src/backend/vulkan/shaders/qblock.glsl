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

#ifdef REPACKED
uint rp_byte(uint bo) {
	uint bpr		= uint(pc.kb);
	uint row_stride = bpr * RP_BLOCK_BYTES;
	uint row		= bo / row_stride;
	uint rem		= bo - row * row_stride;
	uint bi			= rem / RP_BLOCK_BYTES;
	uint f			= rem - bi * RP_BLOCK_BYTES;
	uint r			= row & 7u;
	uint g			= (row >> 3u) * bpr * RP_GROUP_BYTES + bi * RP_GROUP_BYTES;
	uint off;
#if defined(Q8_0)
	off = f < 2u ? r * 2u + f : 16u + r * 32u + f - 2u;
#elif defined(Q4_0) || defined(IQ4_NL)
	off = f < 2u ? r * 2u + f : 16u + r * 16u + f - 2u;
#elif defined(Q4_1)
	if (f < 2u)
		off = r * 2u + f;
	else if (f < 4u)
		off = 16u + r * 2u + f - 2u;
	else
		off = 32u + r * 16u + f - 4u;
#elif defined(Q5_0)
	if (f < 2u)
		off = r * 2u + f;
	else if (f < 6u)
		off = 16u + r * 4u + f - 2u;
	else
		off = 48u + r * 16u + f - 6u;
#elif defined(Q5_1)
	if (f < 2u)
		off = r * 2u + f;
	else if (f < 4u)
		off = 16u + r * 2u + f - 2u;
	else if (f < 8u)
		off = 32u + r * 4u + f - 4u;
	else
		off = 64u + r * 16u + f - 8u;
#endif
	uint a = g + off;
	return (uint(W16[a >> 1u]) >> ((a & 1u) * 8u)) & 0xFFu;
}

uint rp_u16(uint bo) {
	return rp_byte(bo) | (rp_byte(bo + 1u) << 8u);
}

uint rp_u32(uint bo) {
	return rp_byte(bo) | (rp_byte(bo + 1u) << 8u) | (rp_byte(bo + 2u) << 16u) |
		   (rp_byte(bo + 3u) << 24u);
}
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

uint wq16(uint i) {
#ifdef REPACKED
	return rp_u16(i * 2u);
#else
	return uint(W16[i]);
#endif
}

uint wq32(uint i) {
#ifdef REPACKED
	return rp_u32(i * 2u);
#else
	return wq16(i) | (wq16(i + 1u) << 16u);
#endif
}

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

#endif
