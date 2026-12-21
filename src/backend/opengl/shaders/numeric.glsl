#ifndef NUMERIC_GLSL
#define NUMERIC_GLSL

#if defined(GL_EXT_gpu_shader5) || defined(VULKAN)
#ifdef kfma
#define num_fma(a, b, c) kfma(a, b, c)
#else
#define num_fma(a, b, c) fma(a, b, c)
#endif
#else
#define num_fma(a, b, c) ((a) * (b) + (c))
#endif

float rot_lo(float a, float b, float c, float s) {
	precise float ac = a * c;
	return num_fma(-b, s, ac);
}

float rot_hi(float a, float b, float c, float s) {
	precise float bc = b * c;
	return num_fma(a, s, bc);
}

float half_to_float(uint h) {
	return unpackHalf2x16(h & 0xFFFFu).x;
}

float div_exact(float a, float b) {
	uint nb	  = floatBitsToUint(a);
	uint db	  = floatBitsToUint(b);
	uint sign = (nb ^ db) & 0x80000000u;
	if ((nb & 0x7FFFFFFFu) == 0u || (db & 0x7FFFFFFFu) == 0u)
		return uintBitsToFloat(sign);
	uint Nn	 = (nb & 0x7FFFFFu) | 0x800000u;
	uint Dd	 = (db & 0x7FFFFFu) | 0x800000u;
	int	 eq	 = int((nb >> 23u) & 0xFFu) - int((db >> 23u) & 0xFFu);
	uint M24 = 0u;
	uint rem;
	int	 me;
	if (Nn >= Dd) {
		me	= eq;
		rem = Nn - Dd;
	} else {
		me	= eq - 1;
		rem = (Nn << 1u) - Dd;
	}
	for (int i = 0; i < 23; i++) {
		rem <<= 1u;
		M24 <<= 1u;
		if (rem >= Dd) {
			rem -= Dd;
			M24 |= 1u;
		}
	}
	uint r2 = rem << 1u;
	if (r2 > Dd || (r2 == Dd && (M24 & 1u) == 1u))
		M24++;
	if (M24 >= (1u << 23)) {
		M24 = 0u;
		me++;
	}
	int fe = me + 127;
	if (fe >= 255)
		return uintBitsToFloat(sign | 0x7F800000u);
	if (fe <= 0)
		return uintBitsToFloat(sign);
	return uintBitsToFloat(sign | (uint(fe) << 23u) | M24);
}

float num_exp_poly(float r) {
	precise float u	  = r * r;
	precise float p	  = num_fma(uintBitsToFloat(0x3E2AAF33u), r, uintBitsToFloat(0x3EFFFEDBu));
	precise float q	  = num_fma(uintBitsToFloat(0x3C072010u), r, uintBitsToFloat(0x3D2B9F17u));
	p				  = num_fma(q, u, p);
	precise float c0r = uintBitsToFloat(0x3F7FFFF6u) * r;
	return num_fma(p, u, c0r);
}

float num_exp(float x) {
	const float	  rr = 12582912.0;
	precise float z	 = num_fma(x, uintBitsToFloat(0x3FB8AA3Bu), rr);
	precise float n	 = z - rr;
	precise float b	 = num_fma(-n, uintBitsToFloat(0x3F317200u), x);
	b				 = num_fma(-n, uintBitsToFloat(0x35BFBE8Eu), b);
	uint  e			 = floatBitsToUint(z) << 23u;
	float k			 = uintBitsToFloat(e + 0x3F800000u);
	if (abs(n) <= 126.0)
		return num_fma(k, num_exp_poly(b), k);
	uint  d	 = n <= 0.0 ? 0x82000000u : 0u;
	float s1 = uintBitsToFloat(d + 0x7F000000u);
	float s2 = uintBitsToFloat(e - d);
	float j	 = num_exp_poly(b);
	if (abs(n) > 192.0)
		return s1 * s1;
	precise float t = num_fma(s2, j, s2);
	return t * s1;
}

vec2 num_exp(vec2 x) {
	return vec2(num_exp(x.x), num_exp(x.y));
}

vec4 num_exp(vec4 x) {
	return vec4(num_exp(x.x), num_exp(x.y), num_exp(x.z), num_exp(x.w));
}

float num_expm1_libm(float x) {
	const float ln2_hi = uintBitsToFloat(0x3F317180u);
	const float ln2_lo = uintBitsToFloat(0x3717F7D1u);
	const float invln2 = 1.4426950216;
	const float Q1	   = uintBitsToFloat(0xBD088889u);
	const float Q2	   = uintBitsToFloat(0x3ACF3010u);
	const float Q3	   = uintBitsToFloat(0xB8A670CDu);
	const float Q4	   = uintBitsToFloat(0x3686F4D0u);
	const float Q5	   = uintBitsToFloat(0xB457C6EFu);
	uint		hx	   = floatBitsToUint(x);
	uint		xsb	   = hx & 0x80000000u;
	hx &= 0x7FFFFFFFu;
	float hi, lo, t, e, c = 0.0, y;
	int	  k = 0;
	if (hx >= 0x4195B844u) {
		if (hx >= 0x42B17218u) {
			if (hx > 0x7F800000u)
				return x + x;
			if (hx == 0x7F800000u)
				return xsb == 0u ? x : -1.0;
			if (xsb == 0u && hx > 0x42B17217u)
				return uintBitsToFloat(0x7F800000u);
		}
		if (xsb != 0u)
			return -1.0;
	}
	if (hx > 0x3EB17218u) {
		if (hx < 0x3F851592u) {
			if (xsb == 0u) {
				precise float h1 = x - ln2_hi;
				hi				 = h1;
				lo				 = ln2_lo;
				k				 = 1;
			} else {
				precise float h1 = x + ln2_hi;
				hi				 = h1;
				lo				 = -ln2_lo;
				k				 = -1;
			}
		} else {
			precise float kx = invln2 * x;
			precise float kk = kx + (xsb == 0u ? 0.5 : -0.5);
			k				 = int(kk);
			t				 = float(k);
			precise float p1 = t * ln2_hi;
			precise float h1 = x - p1;
			hi				 = h1;
			precise float l1 = t * ln2_lo;
			lo				 = l1;
		}
		precise float x1 = hi - lo;
		x				 = x1;
		precise float c1 = hi - x;
		precise float c2 = c1 - lo;
		c				 = c2;
	} else if (hx < 0x33000000u) {
		precise float t1 = 1.0e30 + x;
		precise float t2 = 1.0e30 + x;
		precise float t3 = t1 - t2;
		return x - t3;
	}
	precise float hfx = 0.5 * x;
	precise float hxs = x * hfx;
	precise float q5  = hxs * Q5;
	precise float q4  = Q4 + q5;
	precise float q4m = hxs * q4;
	precise float q3  = Q3 + q4m;
	precise float q3m = hxs * q3;
	precise float q2  = Q2 + q3m;
	precise float q2m = hxs * q2;
	precise float q1  = Q1 + q2m;
	precise float q1m = hxs * q1;
	precise float r1  = 1.0 + q1m;
	precise float r1h = r1 * hfx;
	precise float tt  = 3.0 - r1h;
	precise float xt  = x * tt;
	precise float den = 6.0 - xt;
	precise float num = r1 - tt;
	precise float qd  = div_exact(num, den);
	e				  = hxs * qd;
	if (k == 0) {
		precise float xe = x * e;
		precise float d1 = xe - hxs;
		return x - d1;
	}
	float twopk = uintBitsToFloat(uint(0x3F800000 + (k << 23)));
	{
		precise float e1 = e - c;
		precise float e2 = x * e1;
		precise float e3 = e2 - c;
		precise float e4 = e3 - hxs;
		e				 = e4;
	}
	if (k == -1) {
		precise float a1 = x - e;
		precise float a2 = 0.5 * a1;
		return a2 - 0.5;
	}
	if (k == 1) {
		if (x < -0.25) {
			precise float a1 = x + 0.5;
			precise float a2 = e - a1;
			return -2.0 * a2;
		}
		precise float a1 = x - e;
		precise float a2 = 2.0 * a1;
		return 1.0 + a2;
	}
	if (k <= -2 || k > 56) {
		precise float a1 = e - x;
		precise float a2 = 1.0 - a1;
		if (k == 128) {
			precise float a3 = a2 * 2.0;
			y				 = a3 * uintBitsToFloat(0x7F000000u);
		} else {
			y = a2 * twopk;
		}
		return y - 1.0;
	}
	if (k < 23) {
		float		  tk = uintBitsToFloat(uint(0x3F800000 - (0x1000000 >> k)));
		precise float a1 = e - x;
		precise float a2 = tk - a1;
		return a2 * twopk;
	}
	float		  tk = uintBitsToFloat(uint((0x7F - k) << 23));
	precise float a1 = e + tk;
	precise float a2 = x - a1;
	precise float a3 = a2 + 1.0;
	return a3 * twopk;
}

float num_silu(float x) {
	precise float e = num_exp(-x);
	precise float r = div_exact(x, 1.0 + e);
	return r;
}

uint num_f32_to_f16_bits(float f) {
	uint bits = floatBitsToUint(f);
	uint sign = (bits >> 16u) & 0x8000u;
	uint a	  = bits & 0x7FFFFFFFu;
	if (a >= 0x7F800000u)
		return sign | (a > 0x7F800000u ? 0x7E00u : 0x7C00u);
	if (a >= 0x477FF000u)
		return sign | 0x7C00u;
	if (a <= 0x33000000u)
		return sign;
	if (a < 0x38800000u) {
		uint shift = 126u - (a >> 23u);
		uint m	   = (a & 0x7FFFFFu) | 0x800000u;
		uint h	   = m >> shift;
		uint rem   = m & ((1u << shift) - 1u);
		uint hf	   = 1u << (shift - 1u);
		if (rem > hf || (rem == hf && (h & 1u) != 0u))
			h++;
		return sign | h;
	}
	uint r = a + 0xFFFu + ((a >> 13u) & 1u);
	return sign | ((r - 0x38000000u) >> 13u);
}

#ifdef GELU_TABLE
layout(std430, binding = 8) readonly buffer GeluBuf {
	float gelu_table[];
};
#endif

float num_tanh(float x);

float num_gelu_tanh(float x) {
	if (x <= -10.0)
		return 0.0;
	if (x >= 10.0)
		return x;
#ifdef VULKAN
	precise float xh	= unpackHalf2x16(num_f32_to_f16_bits(x)).x;
	precise float inner = num_fma(0.044715 * xh, xh, 1.0);
	precise float arg	= uintBitsToFloat(0x3F4C422Au) * xh * inner;
	precise float th	= 1.0 + num_tanh(arg);
	precise float y		= (0.5 * xh) * th;
	return unpackHalf2x16(num_f32_to_f16_bits(y)).x;
#elif defined(GELU_TABLE)
	return gelu_table[num_f32_to_f16_bits(x)];
#else
	precise float x2 = x * x;
	precise float inner =
		(x * num_fma(x2, uintBitsToFloat(0x3D372713u), 1.0)) * uintBitsToFloat(0x3F4C422Au);
	precise float t = 1.0 + num_tanh(inner);
	precise float r = (x * 0.5) * t;
	return unpackHalf2x16(num_f32_to_f16_bits(r)).x;
#endif
}

float silu(float x) {
	return num_silu(x);
}

float gelu_tanh(float x) {
	return num_gelu_tanh(x);
}

float num_sqrt(float x) {
	uint b	= floatBitsToUint(x);
	uint ef = (b >> 23u) & 0xFFu;
	if (ef == 0u || b >= 0x7F800000u)
		return x;
	uint m	= (b & 0x7FFFFFu) | 0x800000u;
	int	 ee = int(ef) - 127;
	if ((ee & 1) != 0) {
		m <<= 1u;
		ee -= 1;
	}
	uint root = 0u;
	uint rem  = 0u;
	for (int i = 24; i >= 0; i--) {
		int	 j1	   = 2 * i + 1;
		int	 j0	   = 2 * i;
		uint b1	   = j1 >= 25 ? (m >> uint(j1 - 25)) & 1u : 0u;
		uint b0	   = j0 >= 25 ? (m >> uint(j0 - 25)) & 1u : 0u;
		rem		   = (rem << 2u) | (b1 << 1u) | b0;
		uint trial = (root << 2u) | 1u;
		root <<= 1u;
		if (rem >= trial) {
			rem -= trial;
			root |= 1u;
		}
	}
	uint mant  = root >> 1u;
	uint guard = root & 1u;
	if (guard == 1u && (rem != 0u || (mant & 1u) == 1u))
		mant++;
	int e2 = ee / 2;
	if (mant == 0x1000000u) {
		mant = 0x800000u;
		e2++;
	}
	return uintBitsToFloat((uint(e2 + 127) << 23u) | (mant & 0x7FFFFFu));
}

float num_rms_scale(float sum_sq, int n, float eps) {
	float v = div_exact(sum_sq, float(n)) + eps;
	return v > 0.0 ? div_exact(1.0, num_sqrt(v)) : 0.0;
}

void dd_add(inout float hi, inout float lo, float bh, float bl) {
	precise float s	 = hi + bh;
	precise float bb = s - hi;
	precise float t1 = s - bb;
	precise float t2 = hi - t1;
	precise float t3 = bh - bb;
	precise float e	 = t2 + t3;
	precise float lb = lo + bl;
	precise float e2 = e + lb;
	precise float h2 = s + e2;
	precise float t4 = h2 - s;
	precise float l2 = e2 - t4;
	hi				 = h2;
	lo				 = l2;
}

void dd_add_square(inout float hi, inout float lo, float v) {
	precise float p = v * v;
	dd_add(hi, lo, p, 0.0);
}

void dd_two_sum(float a, float b, out float s, out float e) {
	precise float ss = a + b;
	precise float bb = ss - a;
	precise float t1 = ss - bb;
	precise float t2 = a - t1;
	precise float t3 = b - bb;
	precise float ee = t2 + t3;
	s				 = ss;
	e				 = ee;
}

void dd_mul(float ah, float al, float bh, float bl, out float ph, out float pl) {
	precise float p	 = ah * bh;
	precise float np = -p;
	precise float e	 = num_fma(ah, bh, np);
	precise float x	 = al * bh;
	precise float cr = num_fma(ah, bl, x);
	precise float e2 = e + cr;
	precise float h	 = p + e2;
	precise float t	 = h - p;
	precise float l	 = e2 - t;
	ph				 = h;
	pl				 = l;
}

const float GLIBC_TAB_H[32] = float[32](
	uintBitsToFloat(0x3F800000u), uintBitsToFloat(0x3F82CD87u), uintBitsToFloat(0x3F85AAC3u),
	uintBitsToFloat(0x3F88980Fu), uintBitsToFloat(0x3F8B95C2u), uintBitsToFloat(0x3F8EA43Au),
	uintBitsToFloat(0x3F91C3D3u), uintBitsToFloat(0x3F94F4F0u), uintBitsToFloat(0x3F9837F0u),
	uintBitsToFloat(0x3F9B8D3Au), uintBitsToFloat(0x3F9EF532u), uintBitsToFloat(0x3FA27043u),
	uintBitsToFloat(0x3FA5FED7u), uintBitsToFloat(0x3FA9A15Bu), uintBitsToFloat(0x3FAD583Fu),
	uintBitsToFloat(0x3FB123F6u), uintBitsToFloat(0x3FB504F3u), uintBitsToFloat(0x3FB8FBAFu),
	uintBitsToFloat(0x3FBD08A4u), uintBitsToFloat(0x3FC12C4Du), uintBitsToFloat(0x3FC5672Au),
	uintBitsToFloat(0x3FC9B9BEu), uintBitsToFloat(0x3FCE248Cu), uintBitsToFloat(0x3FD2A81Eu),
	uintBitsToFloat(0x3FD744FDu), uintBitsToFloat(0x3FDBFBB8u), uintBitsToFloat(0x3FE0CCDFu),
	uintBitsToFloat(0x3FE5B907u), uintBitsToFloat(0x3FEAC0C7u), uintBitsToFloat(0x3FEFE4BAu),
	uintBitsToFloat(0x3FF5257Du), uintBitsToFloat(0x3FFA83B3u));
const float GLIBC_TAB_L[32] = float[32](
	uintBitsToFloat(0x00000000u), uintBitsToFloat(0xB34EA7A9u), uintBitsToFloat(0x334F9891u),
	uintBitsToFloat(0xB37EDA4Bu), uintBitsToFloat(0xB260ABA1u), uintBitsToFloat(0xB3697465u),
	uintBitsToFloat(0x33675624u), uintBitsToFloat(0xB32E0212u), uintBitsToFloat(0x33231B71u),
	uintBitsToFloat(0xB30C5563u), uintBitsToFloat(0x33412342u), uintBitsToFloat(0x30C3125Au),
	uintBitsToFloat(0xB32C9D5Eu), uintBitsToFloat(0xB3162B08u), uintBitsToFloat(0xB22DEAF6u),
	uintBitsToFloat(0xB37C5AA8u), uintBitsToFloat(0x32CFE77Au), uintBitsToFloat(0x330EC5F7u),
	uintBitsToFloat(0xB3414FE8u), uintBitsToFloat(0xB2D6663Eu), uintBitsToFloat(0x320AA837u),
	uintBitsToFloat(0xB37323A2u), uintBitsToFloat(0x3228FC24u), uintBitsToFloat(0xB35C1DAAu),
	uintBitsToFloat(0xB2D4A58Au), uintBitsToFloat(0xB3504A1Cu), uintBitsToFloat(0xB21EAB59u),
	uintBitsToFloat(0xB2441BE6u), uintBitsToFloat(0xB24116DEu), uintBitsToFloat(0xB348464Au),
	uintBitsToFloat(0x32292436u), uintBitsToFloat(0xB2923758u));

float num_expf_libm(float x) {
	if (x != x)
		return x;
	if (x > 88.7228394)
		return uintBitsToFloat(0x7F800000u);
	if (x < -103.972084)
		return 0.0;
	float zh, zl;
	dd_mul(x, 0.0, uintBitsToFloat(0x4238AA3Bu), uintBitsToFloat(0x35257060u), zh, zl);
	precise float x3 = x * uintBitsToFloat(0xA8800000u);
	dd_add(zh, zl, x3, 0.0);
	precise float k = roundEven(zh);
	float		  rh, rl;
	dd_two_sum(zh - k, zl, rh, rl);
	precise float adj = roundEven(rh);
	k				  = k + adj;
	dd_two_sum(rh - adj, rl, rh, rl);
	float c0h = uintBitsToFloat(0x35E357C2u), c0l = uintBitsToFloat(0x29391239u);
	float c1h = uintBitsToFloat(0x3975FE73u), c1l = uintBitsToFloat(0xACF053E1u);
	float c2h = uintBitsToFloat(0x3CB17218u), c2l = uintBitsToFloat(0xAE73AD2Au);
	float ah, al, bh, bl, r2h, r2l, yh, yl;
	dd_mul(c0h, c0l, rh, rl, ah, al);
	dd_add(ah, al, c1h, c1l);
	dd_mul(rh, rl, rh, rl, r2h, r2l);
	dd_mul(c2h, c2l, rh, rl, bh, bl);
	dd_add(bh, bl, 1.0, 0.0);
	dd_mul(ah, al, r2h, r2l, yh, yl);
	dd_add(yh, yl, bh, bl);
	int ki = int(k);
	int qi = ki >> 5;
	int ii = ki - (qi << 5);
	dd_mul(yh, yl, GLIBC_TAB_H[ii], GLIBC_TAB_L[ii], yh, yl);
	float res;
	if (qi >= 127) {
		precise float a = yh * 2.0;
		res				= a * uintBitsToFloat(uint(qi + 126) << 23u);
	} else if (qi >= -125) {
		res = yh * uintBitsToFloat(uint(qi + 127) << 23u);
	} else {
		precise float a = yh * uintBitsToFloat(uint(qi + 127 + 24) << 23u);
		res				= a * uintBitsToFloat(uint(127 - 24) << 23u);
	}
	return res;
}

#ifdef LIBM_FP64
const uvec2 EXPF_T64[32] =
	uvec2[32](uvec2(0x00000000u, 0x3FF00000u), uvec2(0xD3158574u, 0x3FEFD9B0u),
			  uvec2(0x6CF9890Fu, 0x3FEFB558u), uvec2(0xD0125B51u, 0x3FEF9301u),
			  uvec2(0x3C7D517Bu, 0x3FEF72B8u), uvec2(0x3168B9AAu, 0x3FEF5487u),
			  uvec2(0x6E756238u, 0x3FEF387Au), uvec2(0xF51FDEE1u, 0x3FEF1E9Du),
			  uvec2(0x0A31B715u, 0x3FEF06FEu), uvec2(0x373AA9CBu, 0x3FEEF1A7u),
			  uvec2(0x4C123422u, 0x3FEEDEA6u), uvec2(0x6061892Du, 0x3FEECE08u),
			  uvec2(0xD5362A27u, 0x3FEEBFDAu), uvec2(0x569D4F82u, 0x3FEEB42Bu),
			  uvec2(0xDD485429u, 0x3FEEAB07u), uvec2(0xB03A5585u, 0x3FEEA47Eu),
			  uvec2(0x667F3BCDu, 0x3FEEA09Eu), uvec2(0xE8EC5F74u, 0x3FEE9F75u),
			  uvec2(0x73EB0187u, 0x3FEEA114u), uvec2(0x994CCE13u, 0x3FEEA589u),
			  uvec2(0x422AA0DBu, 0x3FEEACE5u), uvec2(0xB0CDC5E5u, 0x3FEEB737u),
			  uvec2(0x82A3F090u, 0x3FEEC491u), uvec2(0xB23E255Du, 0x3FEED503u),
			  uvec2(0x995AD3ADu, 0x3FEEE89Fu), uvec2(0xF2FB5E47u, 0x3FEEFF76u),
			  uvec2(0xDD85529Cu, 0x3FEF199Bu), uvec2(0xDCEF9069u, 0x3FEF3720u),
			  uvec2(0xDCFBA487u, 0x3FEF5818u), uvec2(0x337B9B5Fu, 0x3FEF7C97u),
			  uvec2(0xA2A490DAu, 0x3FEFA4AFu), uvec2(0x5B6E4540u, 0x3FEFD076u));

double dexp_d(double x) {
	double z  = x * 46.16624130844683;
	double kd = z >= 0.0 ? floor(z + 0.5) : ceil(z - 0.5);
	double r  = z - kd;
	int	   k  = int(kd);
	uvec2  tt = EXPF_T64[k & 31];
	double s  = packDouble2x32(uvec2(tt.x, tt.y + (uint(k) << 15u)));
	double r2 = r * r;
	double p  = fma(1.6938359250920212e-06, r, 0.00023459809789509004);
	double y  = fma(0.021660849396613134, r, 1.0);
	y		  = fma(p, r2, y);
	return y * s;
}

float libm_expf(float x) {
	if (x != x)
		return x;
	if (x > 88.72283935546875)
		return uintBitsToFloat(0x7F800000u);
	if (x < -88.0)
		return 0.0;
	return float(dexp_d(double(x)));
}

#else
float libm_expf(float x) {
	return num_expf_libm(x);
}
#endif

float num_log1p(float x) {
	const float ln2_hi = uintBitsToFloat(0x3F317180u);
	const float ln2_lo = uintBitsToFloat(0x3717F7D1u);
	const float Lp1	   = uintBitsToFloat(0x3F2AAAABu);
	const float Lp2	   = uintBitsToFloat(0x3ECCCCCDu);
	const float Lp3	   = uintBitsToFloat(0x3E924925u);
	const float Lp4	   = uintBitsToFloat(0x3E638E29u);
	const float Lp5	   = uintBitsToFloat(0x3E3A3325u);
	const float Lp6	   = uintBitsToFloat(0x3E1CD04Fu);
	const float Lp7	   = uintBitsToFloat(0x3E178897u);
	int			hx	   = floatBitsToInt(x);
	int			ax	   = hx & 0x7FFFFFFF;
	int			k	   = 1;
	int			hu	   = 0;
	float		f	   = 0.0;
	float		c	   = 0.0;
	float		u;
	if (hx < 0x3ED413D7) {
		if (ax >= 0x3F800000)
			return x == -1.0 ? uintBitsToFloat(0xFF800000u) : uintBitsToFloat(0x7FC00000u);
		if (ax < 0x38000000) {
			precise float t = 33554432.0 + x;
			if (t > 0.0 && ax < 0x33800000)
				return x;
			precise float x2 = x * x;
			precise float h	 = x2 * 0.5;
			return x - h;
		}
		if (hx > 0 || hx <= int(0xBE95F61Fu)) {
			k  = 0;
			f  = x;
			hu = 1;
		}
	}
	if (hx >= 0x7F800000)
		return x + x;
	if (k != 0) {
		if (hx < 0x5A000000) {
			precise float u1 = 1.0 + x;
			u				 = u1;
			hu				 = floatBitsToInt(u);
			k				 = (hu >> 23) - 127;
			precise float cc;
			if (k > 0) {
				precise float t1 = u - x;
				cc				 = 1.0 - t1;
			} else {
				precise float t1 = u - 1.0;
				cc				 = x - t1;
			}
			c = div_exact(cc, u);
		} else {
			u  = x;
			hu = floatBitsToInt(u);
			k  = (hu >> 23) - 127;
			c  = 0.0;
		}
		hu &= 0x007FFFFF;
		if (hu < 0x3504F7) {
			u = intBitsToFloat(hu | 0x3F800000);
		} else {
			k += 1;
			u  = intBitsToFloat(hu | 0x3F000000);
			hu = (0x00800000 - hu) >> 2;
		}
		precise float fm = u - 1.0;
		f				 = fm;
	}
	precise float f2   = f * f;
	precise float hfsq = 0.5 * f2;
	float		  kf   = float(k);
	if (hu == 0) {
		if (f == 0.0) {
			if (k == 0)
				return 0.0;
			precise float kl = kf * ln2_lo;
			c				 = c + kl;
			precise float kh = kf * ln2_hi;
			return kh + c;
		}
		precise float t23 = 0.66666666666666666 * f;
		precise float om  = 1.0 - t23;
		precise float R	  = hfsq * om;
		if (k == 0)
			return f - R;
		precise float kl = kf * ln2_lo;
		precise float a1 = kl + c;
		precise float a2 = R - a1;
		precise float a3 = a2 - f;
		precise float kh = kf * ln2_hi;
		return kh - a3;
	}
	precise float den = 2.0 + f;
	float		  s	  = div_exact(f, den);
	precise float z	  = s * s;
	precise float p7  = z * Lp7;
	precise float p6  = Lp6 + p7;
	precise float p5  = z * p6;
	precise float p4  = Lp5 + p5;
	precise float p3  = z * p4;
	precise float p2  = Lp4 + p3;
	precise float p1  = z * p2;
	precise float p0  = Lp3 + p1;
	precise float q3  = z * p0;
	precise float q2  = Lp2 + q3;
	precise float q1  = z * q2;
	precise float q0  = Lp1 + q1;
	precise float R	  = z * q0;
	precise float hr  = hfsq + R;
	precise float shr = s * hr;
	if (k == 0) {
		precise float d1 = hfsq - shr;
		return f - d1;
	}
	precise float kl = kf * ln2_lo;
	precise float e1 = kl + c;
	precise float e2 = shr + e1;
	precise float e3 = hfsq - e2;
	precise float e4 = e3 - f;
	precise float kh = kf * ln2_hi;
	return kh - e4;
}

void dd_div(float ah, float al, float bh, float bl, out float qh, out float ql);

float num_rms_scale_dd(float hi, float lo, int n, float eps) {
	float nf = float(n);
	float qh, ql;
	dd_div(hi, lo, nf, 0.0, qh, ql);
	precise float mean = qh + ql;
	float		  v	   = mean + eps;
	return v > 0.0 ? div_exact(1.0, num_sqrt(v)) : 0.0;
}

float num_sigmoid(float x) {
	precise float e = libm_expf(-x);
	precise float d = 1.0 + e;
	return div_exact(1.0, d);
}

uint float_to_half(float f) {
	uint bits = floatBitsToUint(f);
	uint sign = (bits >> 16u) & 0x8000u;
	uint a	  = bits & 0x7FFFFFFFu;
	if (a >= 0x7F800000u)
		return sign | (a > 0x7F800000u ? 0x7E00u : 0x7C00u);
	if (a >= 0x477FF000u)
		return sign | 0x7C00u;
	if (a <= 0x33000000u)
		return sign;
	if (a < 0x38800000u) {
		uint shift = 126u - (a >> 23u);
		uint m	   = (a & 0x7FFFFFu) | 0x800000u;
		uint h	   = m >> shift;
		uint rem   = m & ((1u << shift) - 1u);
		uint half_ = 1u << (shift - 1u);
		if (rem > half_ || (rem == half_ && (h & 1u) == 1u))
			h++;
		return sign | h;
	}
	uint r = a + 0xFFFu + ((a >> 13u) & 1u);
	return sign | ((r - 0x38000000u) >> 13u);
}

float f32_to_f16_to_f32(float f) {
	return half_to_float(float_to_half(f));
}

uint f32_bits(float f) {
	return floatBitsToUint(f);
}
float bits_f32(uint b) {
	return uintBitsToFloat(b);
}

uint exact_div(uint nb, uint db) {
	uint Nn	 = (nb & 0x7FFFFFu) | 0x800000u;
	uint Dd	 = (db & 0x7FFFFFu) | 0x800000u;
	int	 eq	 = int((nb >> 23u) & 0xFFu) - int((db >> 23u) & 0xFFu);
	uint M24 = 0u;
	uint rem;
	int	 me;
	if (Nn >= Dd) {
		me	= eq;
		rem = Nn - Dd;
	} else {
		me	= eq - 1;
		rem = (Nn << 1u) - Dd;
	}
	for (int i = 0; i < 23; i++) {
		rem <<= 1u;
		M24 <<= 1u;
		if (rem >= Dd) {
			rem -= Dd;
			M24 |= 1u;
		}
	}
	uint r2 = rem << 1u;
	if (r2 > Dd || (r2 == Dd && (M24 & 1u) == 1u))
		M24++;
	if (M24 >= (1u << 23)) {
		M24 = 0u;
		me++;
	}
	int fe = me + 127;
	if (fe >= 255)
		return 0x7F800000u;
	if (fe <= 0)
		return 0u;
	return (uint(fe) << 23u) | M24;
}

float div_r(float a, float b) {
	return bits_f32(exact_div(f32_bits(a), f32_bits(b)));
}

int round_away(float f) {
	float af = abs(f);
	float tr = trunc(af);
	float fr = af - tr;
	float r	 = (fr >= 0.5) ? (tr + 1.0) : tr;
	return (f < 0.0) ? -int(r) : int(r);
}

void dd_div(float ah, float al, float bh, float bl, out float qh, out float ql) {
	float q1 = div_exact(ah, bh);
	float ph, pl;
	dd_mul(q1, 0.0, bh, bl, ph, pl);
	float rh = ah, rl = al;
	dd_add(rh, rl, -ph, -pl);
	float q2 = div_exact(rh, bh);
	dd_mul(q2, 0.0, bh, bl, ph, pl);
	dd_add(rh, rl, -ph, -pl);
	float q3 = div_exact(rh, bh);
	float sh = q1, sl = 0.0;
	dd_add(sh, sl, q2, 0.0);
	dd_add(sh, sl, q3, 0.0);
	qh = sh;
	ql = sl;
}

void dd_expm1_pos(float y, out float rh_out, out float rl_out) {
	float ph = uintBitsToFloat(0x2F309231u);
	float pl = uintBitsToFloat(0xA2C5792Fu);
	float rh, rl;
	float n = 0.0;
	if (y < 0.5) {
		rh = y;
		rl = 0.0;
	} else {
		n		 = roundEven(y * 1.44269504088896341);
		float p1 = n * uintBitsToFloat(0x3F316000u);
		dd_two_sum(y, -p1, rh, rl);
		float p2 = n * uintBitsToFloat(0x3990A000u);
		dd_add(rh, rl, -p2, 0.0);
		float p3 = n * uintBitsToFloat(0x347DF474u);
		float e3 = num_fma(n, uintBitsToFloat(0x347DF474u), -p3);
		dd_add(rh, rl, -p3, -e3);
	}
	dd_mul(ph, pl, rh, rl, ph, pl);
	dd_add(ph, pl, uintBitsToFloat(0x310F76C7u), uintBitsToFloat(0x24FF8D89u));
	dd_mul(ph, pl, rh, rl, ph, pl);
	dd_add(ph, pl, uintBitsToFloat(0x32D7322Bu), uintBitsToFloat(0x25FEA89Cu));
	dd_mul(ph, pl, rh, rl, ph, pl);
	dd_add(ph, pl, uintBitsToFloat(0x3493F27Eu), uintBitsToFloat(0xA808760Au));
	dd_mul(ph, pl, rh, rl, ph, pl);
	dd_add(ph, pl, uintBitsToFloat(0x3638EF1Du), uintBitsToFloat(0x292AD8E6u));
	dd_mul(ph, pl, rh, rl, ph, pl);
	dd_add(ph, pl, uintBitsToFloat(0x37D00D01u), uintBitsToFloat(0xAABFCBFDu));
	dd_mul(ph, pl, rh, rl, ph, pl);
	dd_add(ph, pl, uintBitsToFloat(0x39500D01u), uintBitsToFloat(0xAC3FCBFDu));
	dd_mul(ph, pl, rh, rl, ph, pl);
	dd_add(ph, pl, uintBitsToFloat(0x3AB60B61u), uintBitsToFloat(0xAE13E93Fu));
	dd_mul(ph, pl, rh, rl, ph, pl);
	dd_add(ph, pl, uintBitsToFloat(0x3C088889u), uintBitsToFloat(0xAFEEEEEFu));
	dd_mul(ph, pl, rh, rl, ph, pl);
	dd_add(ph, pl, uintBitsToFloat(0x3D2AAAABu), uintBitsToFloat(0xB0AAAAABu));
	dd_mul(ph, pl, rh, rl, ph, pl);
	dd_add(ph, pl, uintBitsToFloat(0x3E2AAAABu), uintBitsToFloat(0xB1AAAAABu));
	dd_mul(ph, pl, rh, rl, ph, pl);
	dd_add(ph, pl, uintBitsToFloat(0x3F000000u), uintBitsToFloat(0x00000000u));
	dd_mul(ph, pl, rh, rl, ph, pl);
	dd_add(ph, pl, uintBitsToFloat(0x3F800000u), uintBitsToFloat(0x00000000u));
	dd_mul(ph, pl, rh, rl, ph, pl);
	if (y >= 0.5) {
		dd_add(ph, pl, 1.0, 0.0);
		int	  ni = int(n);
		float sc = uintBitsToFloat(uint(ni + 127) << 23u);
		if (ni >= 127)
			sc = uintBitsToFloat(uint(126 + 127) << 23u);
		ph *= sc;
		pl *= sc;
		if (ni >= 127) {
			ph *= 2.0;
			pl *= 2.0;
		}
		dd_add(ph, pl, -1.0, 0.0);
	}
	rh_out = ph;
	rl_out = pl;
}

float num_tanh_cr(float x) {
	uint ux	 = floatBitsToUint(x);
	uint ax	 = ux & 0x7FFFFFFFu;
	bool neg = (ux & 0x80000000u) != 0u;
	if (ax > 0x7F800000u)
		return x;
	if (ax >= 0x41102CB3u)
		return neg ? -1.0 : 1.0;
	if (ax < 0x31800000u)
		return x;
	float y = abs(x) * 2.0;
	float th, tl;
	dd_expm1_pos(y, th, tl);
	float dh = th, dl = tl;
	dd_add(dh, dl, 2.0, 0.0);
	float zh, zl;
	dd_div(th, tl, dh, dl, zh, zl);
	return neg ? -zh : zh;
}

float num_tanh(float x) {
#ifdef LIBM_FP64
	uint ux	 = floatBitsToUint(x);
	uint ax	 = ux & 0x7FFFFFFFu;
	uint exp = (ux >> 23u) & 0xFFu;
	if (exp == 0xFFu) {
		if (ax == 0x7F800000u)
			return ux == 0x7F800000u ? 1.0 : -1.0;
		return x + x;
	}
	if (exp <= 0x65u)
		return x;
	if (exp <= 0x72u) {
		precise float x2 = x * x;
		precise float t  = x2 * uintBitsToFloat(0xBEAAAAABu);
		return fma(t, x, x);
	}
	if (ax >= 0x41102CB3u)
		return (ux & 0x80000000u) != 0u ? -1.0 : 1.0;
	const double c0  = 0.14869591254532963LF;
	const double c1  = 1.0666590627970085e-09LF;
	const double c2  = 4.4724281332217524e-07LF;
	const double c3  = 7.653349704714027e-05LF;
	const double c4  = 0.00551287098907202LF;
	const double c5  = 9.376645859884988e-17LF;
	const double c6  = 8.352093632538344e-13LF;
	const double c7  = 0.4820292458786627LF;
	const double c8  = 2.4619801106746077e-08LF;
	const double c9  = 6.510296665448557e-06LF;
	const double c10 = 0.0007262056643542124LF;
	const double c11 = 0.03285595294862704LF;
	const double c12 = 1.2726168760182741e-14LF;
	const double c13 = 3.5204157099784045e-11LF;
	double d0  = double(x);
	double t   = d0 * d0;
	double t2  = t * t;
	double t4  = t2 * t2;
	double p   = fma(t, c0, 1.0LF);
	double p1  = fma(t, c1, c2);
	double p2  = fma(t, c3, c4);
	p          = fma(t2, p2, p);
	double p3  = fma(t, c5, c6);
	p1         = fma(t2, p3, p1);
	p          = fma(t4, p1, p);
	double num = d0 * p;
	double den = fma(t, c7, 1.0LF);
	double a   = fma(t, c8, c9);
	double b   = fma(t, c10, c11);
	double c   = fma(t, c12, c13);
	double d   = fma(t2, c, a);
	den        = fma(t2, b, den);
	den        = fma(t4, d, den);
	return float(num / den);
#else
	return num_tanh_cr(x);
#endif
}

float num_softplus(float x) {
	if (x > 20.0)
		return x;
	if (x < -20.0)
		return num_exp(x);
	return num_log1p(num_exp(x));
}

float num_log1p_cr(float x) {
	if (!(x >= 0.0) || x > 1.0e9)
		return num_log1p(x);
	if (x == 0.0)
		return x;
	if (x < 0.125) {
		float w	 = -x;
		float ah = uintBitsToFloat(0x3D70F0F1u);
		float al = uintBitsToFloat(0xAF70F0F1u);
		dd_mul(ah, al, w, 0.0, ah, al);
		dd_add(ah, al, uintBitsToFloat(0x3D800000u), uintBitsToFloat(0x00000000u));
		dd_mul(ah, al, w, 0.0, ah, al);
		dd_add(ah, al, uintBitsToFloat(0x3D888889u), uintBitsToFloat(0xB16EEEEFu));
		dd_mul(ah, al, w, 0.0, ah, al);
		dd_add(ah, al, uintBitsToFloat(0x3D924925u), uintBitsToFloat(0xB15B6DB7u));
		dd_mul(ah, al, w, 0.0, ah, al);
		dd_add(ah, al, uintBitsToFloat(0x3D9D89D9u), uintBitsToFloat(0xB144EC4Fu));
		dd_mul(ah, al, w, 0.0, ah, al);
		dd_add(ah, al, uintBitsToFloat(0x3DAAAAABu), uintBitsToFloat(0xB12AAAABu));
		dd_mul(ah, al, w, 0.0, ah, al);
		dd_add(ah, al, uintBitsToFloat(0x3DBA2E8Cu), uintBitsToFloat(0xB13A2E8Cu));
		dd_mul(ah, al, w, 0.0, ah, al);
		dd_add(ah, al, uintBitsToFloat(0x3DCCCCCDu), uintBitsToFloat(0xB0CCCCCDu));
		dd_mul(ah, al, w, 0.0, ah, al);
		dd_add(ah, al, uintBitsToFloat(0x3DE38E39u), uintBitsToFloat(0xB0638E39u));
		dd_mul(ah, al, w, 0.0, ah, al);
		dd_add(ah, al, uintBitsToFloat(0x3E000000u), uintBitsToFloat(0x00000000u));
		dd_mul(ah, al, w, 0.0, ah, al);
		dd_add(ah, al, uintBitsToFloat(0x3E124925u), uintBitsToFloat(0xB1DB6DB7u));
		dd_mul(ah, al, w, 0.0, ah, al);
		dd_add(ah, al, uintBitsToFloat(0x3E2AAAABu), uintBitsToFloat(0xB1AAAAABu));
		dd_mul(ah, al, w, 0.0, ah, al);
		dd_add(ah, al, uintBitsToFloat(0x3E4CCCCDu), uintBitsToFloat(0xB14CCCCDu));
		dd_mul(ah, al, w, 0.0, ah, al);
		dd_add(ah, al, uintBitsToFloat(0x3E800000u), uintBitsToFloat(0x00000000u));
		dd_mul(ah, al, w, 0.0, ah, al);
		dd_add(ah, al, uintBitsToFloat(0x3EAAAAABu), uintBitsToFloat(0xB22AAAABu));
		dd_mul(ah, al, w, 0.0, ah, al);
		dd_add(ah, al, uintBitsToFloat(0x3F000000u), uintBitsToFloat(0x00000000u));
		dd_mul(ah, al, w, 0.0, ah, al);
		dd_add(ah, al, uintBitsToFloat(0x3F800000u), uintBitsToFloat(0x00000000u));
		float rh, rl;
		dd_mul(ah, al, x, 0.0, rh, rl);
		return rh;
	}
	precise float u1 = 1.0 + x;
	float		  y0 = log(u1);
	float		  eh, el;
	dd_expm1_pos(y0, eh, el);
	dd_add(eh, el, 1.0, 0.0);
	float uh, ul;
	dd_two_sum(1.0, x, uh, ul);
	float dh = uh, dl = ul;
	dd_add(dh, dl, -eh, -el);
	float qh, ql;
	dd_div(dh, dl, eh, el, qh, ql);
	precise float q2 = qh * qh;
	precise float q3 = 0.5 * q2;
	float		  rh = y0, rl = 0.0;
	dd_add(rh, rl, qh, ql);
	dd_add(rh, rl, -q3, 0.0);
	return rh;
}

#endif
