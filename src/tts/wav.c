#include "tts/tts.h"

#include <math.h>
#include <stdio.h>

static void put_u32(FILE *f, uint32_t v) {
	uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
	fwrite(b, 1, 4, f);
}

static void put_u16(FILE *f, uint16_t v) {
	uint8_t b[2] = {(uint8_t)v, (uint8_t)(v >> 8)};
	fwrite(b, 1, 2, f);
}

static void write_wav(FILE *f, const float *pcm, int n_samples, int sample_rate) {
	uint32_t data_bytes = (uint32_t)n_samples * 2;
	fwrite("RIFF", 1, 4, f);
	put_u32(f, 36 + data_bytes);
	fwrite("WAVEfmt ", 1, 8, f);
	put_u32(f, 16);
	put_u16(f, 1);
	put_u16(f, 1);
	put_u32(f, (uint32_t)sample_rate);
	put_u32(f, (uint32_t)sample_rate * 2);
	put_u16(f, 2);
	put_u16(f, 16);
	fwrite("data", 1, 4, f);
	put_u32(f, data_bytes);
	for (int i = 0; i < n_samples; i++) {
		float v = pcm[i];
		if (v > 1.0f)
			v = 1.0f;
		if (v < -1.0f)
			v = -1.0f;
		int16_t s = (int16_t)lrintf(v * 32767.0f);
		put_u16(f, (uint16_t)s);
	}
}

status_code tts_write_wav(const char *path, const float *pcm, int n_samples, int sample_rate) {
	FILE *f = fopen(path, "wb");
	if (!f)
		return ERR_IO;
	write_wav(f, pcm, n_samples, sample_rate);
	bool ok = ferror(f) == 0;
	fclose(f);
	return ok ? OK : ERR_IO;
}

char *tts_encode_wav(const float *pcm, int n_samples, int sample_rate, size_t *len) {
	char *buf = NULL;
	FILE *f	  = open_memstream(&buf, len);
	if (!f)
		return NULL;
	write_wav(f, pcm, n_samples, sample_rate);
	fclose(f);
	return buf;
}
