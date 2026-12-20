#ifndef RMS_REDUCE_GLSL
#define RMS_REDUCE_GLSL

#ifndef RMS_WG
#define RMS_WG 64
#endif

shared float s_rms_hi[RMS_WG];
shared float s_rms_lo[RMS_WG];

float rms_reduce_scale(uint tid, float hi, float lo, int n, float eps) {
	s_rms_hi[tid] = hi;
	s_rms_lo[tid] = lo;
	barrier();
	for (uint r = uint(RMS_WG) / 2u; r > 0u; r >>= 1u) {
		if (tid < r) {
			float h = s_rms_hi[tid];
			float l = s_rms_lo[tid];
			dd_add(h, l, s_rms_hi[tid + r], s_rms_lo[tid + r]);
			s_rms_hi[tid] = h;
			s_rms_lo[tid] = l;
		}
		barrier();
	}
	return num_rms_scale_dd(s_rms_hi[0], s_rms_lo[0], n, eps);
}

vec2 rms_reduce_sum(uint tid, float hi, float lo) {
	s_rms_hi[tid] = hi;
	s_rms_lo[tid] = lo;
	barrier();
	for (uint r = uint(RMS_WG) / 2u; r > 0u; r >>= 1u) {
		if (tid < r) {
			float h = s_rms_hi[tid];
			float l = s_rms_lo[tid];
			dd_add(h, l, s_rms_hi[tid + r], s_rms_lo[tid + r]);
			s_rms_hi[tid] = h;
			s_rms_lo[tid] = l;
		}
		barrier();
	}
	vec2 v = vec2(s_rms_hi[0], s_rms_lo[0]);
	barrier();
	return v;
}

#endif
