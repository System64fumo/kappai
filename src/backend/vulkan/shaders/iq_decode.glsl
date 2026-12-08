#ifndef IQ_DECODE_GLSL
#define IQ_DECODE_GLSL

const int IQ2_DEC[16] = int[16](8, 25, 43, 0, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0);
const int IQ3_XXS_DEC[16] =
	int[16](4, 12, 20, 28, 36, 44, 52, 62, -4, -12, -20, -28, -36, -44, -52, -62);
const int IQ3_S_DEC[16] = int[16](1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15);
const int IQ4_XS_DEC[16] =
	int[16](-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);

uint rd8(uint off) {
	return (w[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}

uint rd16(uint off) {
	return rd8(off) | (rd8(off + 1u) << 8u);
}

uint rd32(uint off) {
	return rd8(off) | (rd8(off + 1u) << 8u) | (rd8(off + 2u) << 16u) | (rd8(off + 3u) << 24u);
}

uint pack_code(int c0, int c1, int c2, int c3) {
	return uint(pack32(i8vec4(int8_t(c0), int8_t(c1), int8_t(c2), int8_t(c3))));
}

int dec_code(uint c) {
#if defined(IQ2_XXS) || defined(IQ2_S)
	if ((c & 8u) != 0u)
		return 0;
	uint a = c & 3u;
	int	 v = a == 0u ? 8 : (a == 1u ? 25 : (a == 2u ? 43 : 0));
	return (c & 4u) != 0u ? -v : v;
#elif defined(IQ3_XXS)
	uint m = c & 7u;
	int	 v = m == 7u ? 62 : int(4u + 8u * m);
	return (c & 8u) != 0u ? -v : v;
#elif defined(IQ3_S)
	int v = int(1u + 2u * (c & 7u));
	return (c & 8u) != 0u ? -v : v;
#elif defined(IQ4_XS)
	return s_iq4[c];
#else
	return IQ4_XS_DEC[c];
#endif
}

#endif
