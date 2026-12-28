#include "tokenizer.h"
#include "log.h"
#include <ctype.h>
#include <pthread.h>
#include <stdatomic.h>

#define TOK_CHUNK_CACHE_SLOTS (1u << 17)
#define TOK_CHUNK_CACHE_MAX_ENTRIES (1u << 15)
#define TOK_CHUNK_CACHE_MAX_KEY 512
#define SP_SPACE "\xe2\x96\x81"
#define SP_SPACE_LEN 3

typedef struct {
	const char *p;
	size_t		n;
	uint64_t	h;
	int32_t		id;
	int			locked;
} piece;

typedef struct {
	piece	 *pcs;
	int		  npcs;
	int		  head;
	int		 *prev;
	int		 *next;
	int		 *qprev;
	int		 *qnext;
	int32_t	 *qrank;
	int32_t	 *bucket_head;
	int32_t	 *bucket_tail;
	uint64_t *bits;
	uint32_t  n0;
	uint32_t  n1;
	uint32_t  min_rank;
	uint32_t  qcount;
} bpe_state;

static const int g_byte_to_cp[256] = {
	256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274,
	275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 33,  34,	35,	 36,  37,
	38,	 39,  40,  41,	42,	 43,  44,  45,	46,	 47,  48,  49,	50,	 51,  52,  53,	54,	 55,  56,
	57,	 58,  59,  60,	61,	 62,  63,  64,	65,	 66,  67,  68,	69,	 70,  71,  72,	73,	 74,  75,
	76,	 77,  78,  79,	80,	 81,  82,  83,	84,	 85,  86,  87,	88,	 89,  90,  91,	92,	 93,  94,
	95,	 96,  97,  98,	99,	 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113,
	114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 289, 290, 291, 292, 293, 294,
	295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313,
	314, 315, 316, 317, 318, 319, 320, 321, 322, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170,
	171, 172, 323, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189,
	190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208,
	209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227,
	228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246,
	247, 248, 249, 250, 251, 252, 253, 254, 255,
};

static int g_cp_to_byte[512];

static uint64_t		  g_byte_hash[256];
static uint8_t		  g_is_letter_tab[256];
static uint8_t		  g_is_digit_tab[256];
static uint8_t		  g_is_space_tab[256];
static uint8_t		  g_is_newline_tab[256];
static uint8_t		  g_utf8_len_tab[256];
static uint8_t		  g_cp_letter_latin1[256];
static uint8_t		  g_cp_nonletter_blocks[0x1100 / 8];
static pthread_once_t g_tables_once	   = PTHREAD_ONCE_INIT;
static pthread_once_t g_byte_utf8_once = PTHREAD_ONCE_INIT;

static void tokenizer_tables_ensure_impl(void) {
	for (int i = 0; i < 256; i++) {
		unsigned char c = (unsigned char)i;
		char		  b = (char)c;
		g_byte_hash[i]	= fnv1a(&b, 1);
		g_is_letter_tab[i] =
			(uint8_t)((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= 0x80));
		g_is_digit_tab[i] = (uint8_t)(c >= '0' && c <= '9');
		g_is_space_tab[i] =
			(uint8_t)(c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r');
		g_is_newline_tab[i] = (uint8_t)(c == '\n' || c == '\r');
		g_utf8_len_tab[i]	= (uint8_t)(c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1);
	}
	for (int i = 0; i < 512; i++)
		g_cp_to_byte[i] = -1;
	for (int i = 0; i < 256; i++) {
		int cp = g_byte_to_cp[i];
		if (cp >= 0 && cp < 512)
			g_cp_to_byte[cp] = i;
	}
	for (int cp = 0; cp < 256; cp++) {
		bool letter;
		if (cp < 0x80)
			letter = (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
		else if ((cp >= 0x80 && cp <= 0xA9) || (cp >= 0xAB && cp <= 0xB4) ||
				 (cp >= 0xB6 && cp <= 0xB9) || (cp >= 0xBB && cp <= 0xBF) || cp == 0xD7 ||
				 cp == 0xF7)
			letter = false;
		else
			letter = true;
		g_cp_letter_latin1[cp] = (uint8_t)letter;
	}
	for (int blk = 0x20; blk <= 0x2B; blk++)
		g_cp_nonletter_blocks[blk >> 3] |= (uint8_t)(1u << (blk & 7));
	for (int blk = 0x1F0; blk <= 0x1FF; blk++)
		g_cp_nonletter_blocks[blk >> 3] |= (uint8_t)(1u << (blk & 7));
}

static void tokenizer_tables_ensure(void) {
	pthread_once(&g_tables_once, tokenizer_tables_ensure_impl);
}

static int cp_to_utf8(int cp, char *out) {
	if (cp < 0x80) {
		out[0] = (char)cp;
		return 1;
	}
	if (cp < 0x800) {
		out[0] = (char)(0xC0 | (cp >> 6));
		out[1] = (char)(0x80 | (cp & 0x3F));
		return 2;
	}
	if (cp < 0x10000) {
		out[0] = (char)(0xE0 | (cp >> 12));
		out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
		out[2] = (char)(0x80 | (cp & 0x3F));
		return 3;
	}
	out[0] = (char)(0xF0 | (cp >> 18));
	out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
	out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
	out[3] = (char)(0x80 | (cp & 0x3F));
	return 4;
}

static int utf8_to_cp(const char *s, int len, int *cp) {
	if (len <= 0) {
		*cp = 0;
		return 0;
	}
	unsigned char c = (unsigned char)s[0];
	if (c < 0x80) {
		*cp = c;
		return 1;
	}
	if ((c & 0xE0) == 0xC0 && len >= 2) {
		*cp = ((c & 0x1F) << 6) | ((unsigned char)s[1] & 0x3F);
		return 2;
	}
	if ((c & 0xF0) == 0xE0 && len >= 3) {
		*cp =
			((c & 0x0F) << 12) | (((unsigned char)s[1] & 0x3F) << 6) | ((unsigned char)s[2] & 0x3F);
		return 3;
	}
	if ((c & 0xF8) == 0xF0 && len >= 4) {
		*cp = ((c & 0x07) << 18) | (((unsigned char)s[1] & 0x3F) << 12) |
			  (((unsigned char)s[2] & 0x3F) << 6) | ((unsigned char)s[3] & 0x3F);
		return 4;
	}
	*cp = c;
	return 1;
}

static char	   g_byte_utf8[256][4];
static uint8_t g_byte_utf8_len[256];
static uint8_t g_byte_encode_passthrough[256];
static uint8_t g_byte_decode_passthrough[256];
static void	   gpt2_byte_table_ensure_impl(void) {
	for (int i = 0; i < 256; i++) {
		g_byte_utf8_len[i] = (uint8_t)cp_to_utf8(g_byte_to_cp[i], g_byte_utf8[i]);
		g_byte_encode_passthrough[i] =
			(uint8_t)(g_byte_utf8_len[i] == 1 &&
					  (unsigned char)g_byte_utf8[i][0] == (unsigned char)i);
	}
	for (int i = 0; i < 256; i++)
		g_byte_decode_passthrough[i] = (uint8_t)(i < 0x80 && g_cp_to_byte[i] == i);
}

static void gpt2_byte_table_ensure(void) {
	pthread_once(&g_byte_utf8_once, gpt2_byte_table_ensure_impl);
}

static const char *gpt2_encode_bytes(tokenizer *t, const char *in, size_t in_len, size_t *out_len) {
	gpt2_byte_table_ensure();
	const unsigned char *src = (const unsigned char *)in;
	size_t				 i	 = 0;
	while (i < in_len && g_byte_encode_passthrough[src[i]])
		i++;
	if (i == in_len) {
		*out_len = in_len;
		return in;
	}
	sb_reset(&t->gpt2_scratch);
	sb_reserve(&t->gpt2_scratch, in_len * 2 + 4);
	char *dst = t->gpt2_scratch.p;
	memcpy(dst, src, i);
	size_t at = i;
	while (i < in_len) {
		size_t run_start = i;
		while (i < in_len && g_byte_encode_passthrough[src[i]])
			i++;
		if (i > run_start) {
			memcpy(dst + at, src + run_start, i - run_start);
			at += i - run_start;
		}
		if (i >= in_len)
			break;
		unsigned b = src[i];
		size_t	 n = g_byte_utf8_len[b];
		memcpy(dst + at, g_byte_utf8[b], 4);
		at += n;
		i++;
	}
	dst[at]				= '\0';
	t->gpt2_scratch.len = at;
	*out_len			= at;
	return dst;
}

static int cp_is_letter(int cp) {
	if ((unsigned)cp < 256)
		return g_cp_letter_latin1[(unsigned)cp];
	unsigned blk = (unsigned)cp >> 8;
	if (blk < 0x1100u && (g_cp_nonletter_blocks[blk >> 3] & (1u << (blk & 7))))
		return 0;
	return 1;
}

static int cp_is_digit(int cp) {
	return cp >= '0' && cp <= '9';
}

static int hex_nibble(unsigned char c) {
	if (c >= '0' && c <= '9')
		return c - '0';
	if (c >= 'a' && c <= 'f')
		return c - 'a' + 10;
	if (c >= 'A' && c <= 'F')
		return c - 'A' + 10;
	return -1;
}

static int byte_token_value(const vocab_token *tok) {
	if (tok->text_len != 6 || memcmp(tok->text, "<0x", 3) != 0 || tok->text[5] != '>')
		return -1;
	int hi = hex_nibble((unsigned char)tok->text[3]);
	int lo = hex_nibble((unsigned char)tok->text[4]);
	if (hi < 0 || lo < 0)
		return -1;
	return (hi << 4) | lo;
}

static void hash_insert_h(tok_hash_entry *ht, size_t cap, uint64_t hash, const char *key,
						  size_t klen, int32_t id) {
	uint64_t h = hash & (cap - 1);
	while (ht[h].key) {
		if (ht[h].key_len == klen && memcmp(ht[h].key, key, klen) == 0) {
			return;
		}
		h = (h + 1) & (cap - 1);
	}
	ht[h].key	  = key;
	ht[h].key_len = (uint32_t)klen;
	ht[h].id	  = id;
}

static void hash_insert(tok_hash_entry *ht, size_t cap, const char *key, size_t klen, int32_t id) {
	hash_insert_h(ht, cap, fnv1a(key, klen), key, klen, id);
}

static bool merge_hash_key_eq(const tok_hash_entry *e, const char *a, size_t an, const char *b,
							  size_t bn) {
	return e->key_len == an && memcmp(e->key, a, an) == 0 && e->key[an] == ' ' &&
		   strlen(e->key + an + 1) == bn && memcmp(e->key + an + 1, b, bn) == 0;
}

static void merge_hash_insert(tok_hash_entry *ht, size_t cap, const char *entry, size_t left_len,
							  int32_t id) {
	const char *b  = entry + left_len + 1;
	size_t		bn = strlen(b);
	uint64_t	h  = fnv1a_update(fnv1a(entry, left_len), b, bn) & (cap - 1);
	while (ht[h].key) {
		if (merge_hash_key_eq(&ht[h], entry, left_len, b, bn))
			return;
		h = (h + 1) & (cap - 1);
	}
	ht[h].key	  = entry;
	ht[h].key_len = (uint32_t)left_len;
	ht[h].id	  = id;
}

static int32_t merge_hash_lookup_h(const tok_hash_entry *ht, size_t cap, uint64_t h, const char *a,
								   size_t an, const char *b, size_t bn) {
	h &= (cap - 1);
	while (ht[h].key) {
		if (merge_hash_key_eq(&ht[h], a, an, b, bn))
			return ht[h].id;
		h = (h + 1) & (cap - 1);
	}
	return -1;
}

static int32_t hash_lookup_h(const tok_hash_entry *ht, size_t cap, uint64_t h, const char *key,
							 size_t klen) {
	h &= (cap - 1);
	while (ht[h].key) {
		if (ht[h].key_len == klen && memcmp(ht[h].key, key, klen) == 0) {
			return ht[h].id;
		}
		h = (h + 1) & (cap - 1);
	}
	return -1;
}

static int32_t hash_lookup(const tok_hash_entry *ht, size_t cap, const char *key, size_t klen) {
	return hash_lookup_h(ht, cap, fnv1a(key, klen), key, klen);
}

static int32_t hash_lookup_pair_h(const tok_hash_entry *ht, size_t cap, uint64_t h, const char *a,
								  size_t an, const char *b, size_t bn) {
	size_t klen = an + bn;
	h &= (cap - 1);
	while (ht[h].key) {
		if (ht[h].key_len == klen && memcmp(ht[h].key, a, an) == 0 &&
			memcmp(ht[h].key + an, b, bn) == 0) {
			return ht[h].id;
		}
		h = (h + 1) & (cap - 1);
	}
	return -1;
}

static size_t match_contraction(const char *s, size_t len, size_t i, bool case_insensitive);

static size_t next_pretoken(const char *s, size_t len, size_t *pos) {
	size_t i = *pos;
	if (i >= len)
		return 0;

	unsigned char c	   = (unsigned char)s[i];
	size_t		  clen = match_contraction(s, len, i, false);
	if (clen) {
		*pos = i + clen;
		return clen;
	}

	if (c == ' ' && i + 1 < len && g_is_digit_tab[(unsigned char)s[i + 1]]) {
		size_t j = i + 1;
		while (j < len && g_is_digit_tab[(unsigned char)s[j]])
			j++;
		*pos = j;
		return j - i;
	}

	{
		size_t start = i;
		size_t j	 = i;
		if (j < len) {
			unsigned char ch = (unsigned char)s[j];
			if (!g_is_newline_tab[ch] && !g_is_letter_tab[ch] && !g_is_digit_tab[ch]) {
				j++;
			}
		}
		if (j < len && g_is_letter_tab[(unsigned char)s[j]]) {
			while (j < len && g_is_letter_tab[(unsigned char)s[j]])
				j++;
			*pos = j;
			return j - start;
		}
	}

	if (g_is_digit_tab[c]) {
		size_t j = i;
		while (j < len && g_is_digit_tab[(unsigned char)s[j]])
			j++;
		*pos = j;
		return j - i;
	}

	{
		size_t start = i;
		size_t j	 = i;
		if (j < len && s[j] == ' ')
			j++;
		if (j < len && !g_is_space_tab[(unsigned char)s[j]] &&
			!g_is_letter_tab[(unsigned char)s[j]] && !g_is_digit_tab[(unsigned char)s[j]]) {
			while (j < len && !g_is_space_tab[(unsigned char)s[j]] &&
				   !g_is_letter_tab[(unsigned char)s[j]] && !g_is_digit_tab[(unsigned char)s[j]])
				j++;
			while (j < len && g_is_newline_tab[(unsigned char)s[j]])
				j++;
			*pos = j;
			return j - start;
		}
	}

	{
		size_t start = i;
		size_t j	 = i;
		while (j < len && (s[j] == ' ' || s[j] == '\t'))
			j++;
		if (j < len && g_is_newline_tab[(unsigned char)s[j]]) {
			while (j < len && g_is_newline_tab[(unsigned char)s[j]])
				j++;
			*pos = j;
			return j - start;
		}
	}

	if (g_is_space_tab[c]) {
		size_t j = i;
		while (j < len && g_is_space_tab[(unsigned char)s[j]])
			j++;
		if (j < len && !g_is_space_tab[(unsigned char)s[j]]) {
			if (j > i + 1) {
				j--;
			}
		}
		*pos = j;
		return j - i;
	}

	{
		size_t j = i + 1;
		*pos	 = j;
		return 1;
	}
}

static size_t match_contraction(const char *s, size_t len, size_t i, bool case_insensitive) {
	if (i >= len || s[i] != '\'' || i + 1 >= len)
		return 0;
	unsigned char c1 = (unsigned char)s[i + 1];
	if (case_insensitive)
		c1 = (unsigned char)tolower(c1);
	if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd')
		return 2;
	if (i + 2 < len) {
		unsigned char c2 = (unsigned char)s[i + 2];
		if (case_insensitive)
			c2 = (unsigned char)tolower(c2);
		if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l'))
			return 3;
	}
	return 0;
}

static size_t next_pretoken_unicode(const char *s, size_t len, size_t *pos, int digit_run) {
	size_t i = *pos;
	if (i >= len)
		return 0;

	unsigned char c	   = (unsigned char)s[i];
	size_t		  clen = match_contraction(s, len, i, true);
	if (clen) {
		*pos = i + clen;
		return clen;
	}

	{
		size_t start = i;
		size_t j	 = i;
		int	   cp_len0;
		int	   cp0 = utf8_to_cp(s + j, (int)(len - j), &cp_len0);
		cp_len0	   = cp_len0 > 0 ? cp_len0 : 1;
		if (!g_is_newline_tab[c] && !cp_is_letter(cp0) && !cp_is_digit(cp0))
			j = i + (size_t)cp_len0;
		if (j < len) {
			int j_cp_len;
			int jcp = utf8_to_cp(s + j, (int)(len - j), &j_cp_len);
			if (j_cp_len > 0 && cp_is_letter(jcp)) {
				int cl = j_cp_len;
				for (;;) {
					j += (size_t)cl;
					if (j >= len)
						break;
					int next_cl;
					int cp = utf8_to_cp(s + j, (int)(len - j), &next_cl);
					if (!cp_is_letter(cp))
						break;
					cl = next_cl > 0 ? next_cl : 1;
				}
				*pos = j;
				return j - start;
			}
		}
	}

	if (g_is_digit_tab[c]) {
		size_t j = i;
		int	   n = 0;
		while (j < len && g_is_digit_tab[(unsigned char)s[j]] && n < digit_run) {
			j++;
			n++;
		}
		*pos = j;
		return j - i;
	}

	{
		size_t start = i;
		size_t j	 = i;
		if (j < len && s[j] == ' ')
			j++;
		if (j < len) {
			int cl;
			int cp0 = utf8_to_cp(s + j, (int)(len - j), &cl);
			if (!g_is_space_tab[(unsigned char)s[j]] && !cp_is_letter(cp0) && !cp_is_digit(cp0)) {
				int cl1 = cl > 0 ? cl : 1;
				for (;;) {
					j += (size_t)cl1;
					if (j >= len)
						break;
					int			  cl2;
					int			  cpn = utf8_to_cp(s + j, (int)(len - j), &cl2);
					unsigned char cj  = (unsigned char)s[j];
					if (g_is_space_tab[cj] || cp_is_letter(cpn) || cp_is_digit(cpn))
						break;
					cl1 = cl2 > 0 ? cl2 : 1;
				}
				while (j < len && g_is_newline_tab[(unsigned char)s[j]])
					j++;
				*pos = j;
				return j - start;
			}
		}
	}

	if (g_is_space_tab[c]) {
		size_t start	   = i;
		size_t j		   = i;
		size_t last_nl_end = i;
		while (j < len && g_is_space_tab[(unsigned char)s[j]]) {
			if (g_is_newline_tab[(unsigned char)s[j]])
				last_nl_end = j + 1;
			j++;
		}
		if (last_nl_end > i) {
			*pos = last_nl_end;
			return last_nl_end - start;
		}
		if (j < len && j > i + 1) {
			j--;
		}
		*pos = j;
		return j - start;
	}

	*pos = i + 1;
	return 1;
}

static int soprano_class(int cp) {
	return cp_is_letter(cp) || cp_is_digit(cp) || cp == '_';
}

static size_t next_pretoken_soprano(const char *s, size_t len, size_t *pos) {
	size_t i = *pos;
	if (i >= len)
		return 0;

	int cp_len = 0;
	int cp	   = utf8_to_cp(s + i, (int)(len - i), &cp_len);
	cp_len	   = cp_len > 0 ? cp_len : 1;

	if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v') {
		size_t j = i + (size_t)cp_len;
		while (j < len) {
			int l;
			int c = utf8_to_cp(s + j, (int)(len - j), &l);
			l	  = l > 0 ? l : 1;
			if (c != ' ' && c != '\t' && c != '\n' && c != '\r' && c != '\f' && c != '\v')
				break;
			j += (size_t)l;
		}
		*pos = j;
		return j - i;
	}

	int	   cls = soprano_class(cp);
	size_t j   = i + (size_t)cp_len;
	while (j < len) {
		int l;
		int c = utf8_to_cp(s + j, (int)(len - j), &l);
		l	  = l > 0 ? l : 1;
		if ((c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v') ||
			(soprano_class(c) != cls))
			break;
		j += (size_t)l;
	}
	*pos = j;
	return j - i;
}

static char *soprano_normalize(const char *text, size_t len) {
	char  *out	   = xmalloc(len + 1);
	size_t written = 0;
	bool   space   = false;
	for (size_t i = 0; i < len;) {
		int cp;
		int n = utf8_to_cp(text + i, (int)(len - i), &cp);
		if (n <= 0) {
			n  = 1;
			cp = (unsigned char)text[i];
		}
		if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v') {
			if (!space)
				out[written++] = ' ';
			space = true;
		} else {
			if (cp >= 'A' && cp <= 'Z') {
				out[written++] = (char)(cp + ('a' - 'A'));
			} else {
				memcpy(out + written, text + i, (size_t)n);
				written += (size_t)n;
			}
			space = false;
		}
		i += (size_t)n;
	}
	out[written] = '\0';
	return out;
}

static size_t next_pow2_at_least(size_t x) {
	size_t c = 1;
	while (c < x)
		c <<= 1;
	return c;
}

static size_t bpe_layout_add(size_t off, size_t align, size_t bytes) {
	return ((off + align - 1) & ~(align - 1)) + bytes;
}

static void *bpe_take(uintptr_t *cursor, size_t align, size_t count, size_t elem_size) {
	*cursor = (*cursor + (align - 1)) & ~(uintptr_t)(align - 1);
	void *p = (void *)*cursor;
	*cursor += count * elem_size;
	return p;
}

static int32_t bpe_pair_rank(tokenizer *t, bpe_state *bs, int i) {
	const piece *a = &bs->pcs[i];
	const piece *b = &bs->pcs[bs->next[i]];
	if (a->locked || b->locked)
		return -1;
	uint64_t h = fnv1a_update(a->h, b->p, b->n);
	if (t->has_merges)
		return merge_hash_lookup_h((const tok_hash_entry *)t->merge_hash, t->merge_hash_capacity, h,
								   a->p, a->n, b->p, b->n);
	return hash_lookup_pair_h(t->hash, t->hash_capacity, h, a->p, a->n, b->p, b->n);
}

static void bpe_queue_bit_set(bpe_state *bs, uint32_t r) {
	uint32_t w = r >> 6;
	bs->bits[w] |= 1ull << (r & 63);
	bs->bits[bs->n0 + (w >> 6)] |= 1ull << (w & 63);
}

static void bpe_queue_bit_clear(bpe_state *bs, uint32_t r) {
	uint32_t w = r >> 6;
	bs->bits[w] &= ~(1ull << (r & 63));
	if (bs->bits[w] == 0)
		bs->bits[bs->n0 + (w >> 6)] &= ~(1ull << (w & 63));
}

static void bpe_queue_insert(bpe_state *bs, int node, int32_t rank) {
	bs->qrank[node] = rank;
	if (bs->qcount == 0 || (uint32_t)rank < bs->min_rank)
		bs->min_rank = (uint32_t)rank;
	int h = bs->bucket_head[rank];
	if (h < 0) {
		bs->bucket_head[rank] = node;
		bs->bucket_tail[rank] = node;
		bs->qprev[node]		  = -1;
		bs->qnext[node]		  = -1;
		bpe_queue_bit_set(bs, (uint32_t)rank);
	} else if (node < h) {
		bs->qnext[node]		  = h;
		bs->qprev[node]		  = -1;
		bs->qprev[h]		  = node;
		bs->bucket_head[rank] = node;
	} else {
		int cur = bs->bucket_tail[rank];
		while (cur >= 0 && cur > node)
			cur = bs->qprev[cur];
		int nxt = cur >= 0 ? bs->qnext[cur] : bs->bucket_head[rank];
		if (cur >= 0)
			bs->qnext[cur] = node;
		else
			bs->bucket_head[rank] = node;
		bs->qprev[node] = cur;
		bs->qnext[node] = nxt;
		if (nxt >= 0)
			bs->qprev[nxt] = node;
		else
			bs->bucket_tail[rank] = node;
	}
	bs->qcount++;
}

static void bpe_queue_remove(bpe_state *bs, int node) {
	int32_t rank = bs->qrank[node];
	if (rank < 0)
		return;
	int p = bs->qprev[node];
	int n = bs->qnext[node];
	if (p >= 0)
		bs->qnext[p] = n;
	else
		bs->bucket_head[rank] = n;
	if (n >= 0)
		bs->qprev[n] = p;
	else
		bs->bucket_tail[rank] = p;
	if (bs->bucket_head[rank] < 0)
		bpe_queue_bit_clear(bs, (uint32_t)rank);
	bs->qrank[node] = -1;
	bs->qprev[node] = -1;
	bs->qnext[node] = -1;
	bs->qcount--;
}

static void bpe_queue_set(bpe_state *bs, int node, int32_t rank) {
	if (bs->qrank[node] == rank)
		return;
	if (bs->qrank[node] >= 0)
		bpe_queue_remove(bs, node);
	if (rank >= 0)
		bpe_queue_insert(bs, node, rank);
}

static uint32_t bpe_queue_min_rank(const bpe_state *bs) {
	uint32_t w = bs->min_rank >> 6;
	uint64_t m = bs->bits[w] & (~0ull << (bs->min_rank & 63));
	if (m)
		return (w << 6) + (uint32_t)__builtin_ctzll(m);
	if (w + 1 >= bs->n0)
		return 0;
	uint32_t w0 = w + 1;
	uint32_t g	= w0 >> 6;
	uint64_t gm = bs->bits[bs->n0 + g] & (~0ull << (w0 & 63));
	for (;;) {
		if (gm) {
			uint32_t ww = (g << 6) + (uint32_t)__builtin_ctzll(gm);
			return (ww << 6) + (uint32_t)__builtin_ctzll(bs->bits[ww]);
		}
		g++;
		if (g >= bs->n1)
			return 0;
		gm = bs->bits[bs->n0 + g];
	}
}

static int bpe_queue_pop(bpe_state *bs, int32_t *rank) {
	uint32_t r	  = bpe_queue_min_rank(bs);
	int		 node = bs->bucket_head[r];
	*rank		  = (int32_t)r;
	bpe_queue_remove(bs, node);
	return node;
}

static void bpe_work_reserve(tokenizer *t, size_t need) {
	if (need <= t->bpe_work_cap)
		return;
	size_t new_cap = t->bpe_work_cap ? (size_t)t->bpe_work_cap : 4096;
	while (new_cap < need)
		new_cap *= 2;
	t->bpe_work		= xrealloc(t->bpe_work, new_cap);
	t->bpe_work_cap = (uint32_t)new_cap;
}

static tok_cache_entry *chunk_cache_find_mut(tokenizer *t, const char *key, size_t klen,
											 uint64_t hash, int want_empty) {
	uint32_t mask = t->chunk_cache_cap - 1;
	uint32_t i	  = (uint32_t)(hash & mask);
	for (uint32_t probe = 0; probe <= mask; probe++) {
		tok_cache_entry *e = &t->chunk_cache[i];
		if (t->chunk_cache_gen[i] != t->chunk_cache_gen_id)
			return want_empty ? e : NULL;
		if (e->key_len == klen && memcmp(e->key, key, klen) == 0)
			return e;
		i = (i + 1) & mask;
	}
	return NULL;
}

static void *chunk_cache_arena_alloc(str_arena *a, size_t n) {
	void *p = str_arena_alloc(a, (n + 7u) & ~(size_t)7u);
	return p;
}

static int bpe_encode_uncached(tokenizer *t, const char *text, size_t len, int32_t *out_ids,
							   int max_out, int *n_out) {
	if (len == 0) {
		*n_out = 0;
		return 0;
	}
	if (t->bpe_pcs_cache_cap < len) {
		size_t new_cap = t->bpe_pcs_cache_cap ? (size_t)t->bpe_pcs_cache_cap : 64;
		while (new_cap < len)
			new_cap *= 2;
		t->bpe_pcs_cache	 = xrealloc(t->bpe_pcs_cache, new_cap * sizeof(piece));
		t->bpe_pcs_cache_cap = (uint32_t)new_cap;
	}
	piece *pcs	= t->bpe_pcs_cache;
	int	   npcs = 0;

	size_t char_idx = 0;
	while (char_idx < len) {
		unsigned char c		   = (unsigned char)text[char_idx];
		size_t		  char_len = g_utf8_len_tab[c];

		if (char_idx + char_len > len)
			char_len = 1;

		uint64_t h;
		int32_t	 id;
		if (char_len == 1) {
			h  = g_byte_hash[c];
			id = t->byte_vocab_ids[c];
		} else {
			h  = fnv1a(text + char_idx, char_len);
			id = hash_lookup_h(t->hash, t->hash_capacity, h, text + char_idx, char_len);
		}

		if (id < 0 && t->n_byte_fallback > 0) {
			size_t off = 0;
			while (off < char_len) {
				int			  cp;
				int			  k;
				unsigned char raw;
				if (t->is_sentencepiece) {
					k	= 1;
					cp	= -1;
					raw = (unsigned char)text[char_idx + off];
				} else {
					k = utf8_to_cp(text + char_idx + off, (int)(char_len - off), &cp);
					if (k <= 0) {
						k  = 1;
						cp = -1;
					}
					raw = (unsigned char)text[char_idx + off];
					if (cp >= 0 && cp < 512 && g_cp_to_byte[cp] >= 0)
						raw = (unsigned char)g_cp_to_byte[cp];
				}
				int32_t fid		 = t->byte_fallback_ids[raw];
				pcs[npcs].p		 = text + char_idx + off;
				pcs[npcs].n		 = (size_t)k;
				pcs[npcs].h		 = fnv1a(pcs[npcs].p, pcs[npcs].n);
				pcs[npcs].id	 = (fid >= 0) ? fid : ((t->unk_id >= 0) ? t->unk_id : 0);
				pcs[npcs].locked = (fid >= 0);
				npcs++;
				off += (size_t)k;
			}
			char_idx += char_len;
			continue;
		}
		if (id < 0)
			id = (t->unk_id >= 0) ? t->unk_id : 0;
		pcs[npcs].p		 = text + char_idx;
		pcs[npcs].n		 = char_len;
		pcs[npcs].h		 = h;
		pcs[npcs].id	 = id;
		pcs[npcs].locked = 0;
		npcs++;
		char_idx += char_len;
	}

	size_t work_need = 0;
	for (int i = 0; i < 5; i++)
		work_need = bpe_layout_add(work_need, _Alignof(int), (size_t)npcs * sizeof(int));
	bpe_work_reserve(t, work_need);

	bpe_state bs;
	memset(&bs, 0, sizeof(bs));
	{
		uintptr_t cursor = (uintptr_t)t->bpe_work;
		bs.prev			 = bpe_take(&cursor, _Alignof(int), (size_t)npcs, sizeof(int));
		bs.next			 = bpe_take(&cursor, _Alignof(int), (size_t)npcs, sizeof(int));
		bs.qprev		 = bpe_take(&cursor, _Alignof(int), (size_t)npcs, sizeof(int));
		bs.qnext		 = bpe_take(&cursor, _Alignof(int), (size_t)npcs, sizeof(int));
		bs.qrank		 = bpe_take(&cursor, _Alignof(int), (size_t)npcs, sizeof(int));
		bs.pcs			 = pcs;
		bs.npcs			 = npcs;
		bs.head			 = 0;
		bs.bucket_head	 = t->bpe_bucket_head;
		bs.bucket_tail	 = t->bpe_bucket_tail;
		bs.bits			 = t->bpe_bucket_bits;
		bs.n0			 = (t->bpe_rank_cap + 63u) / 64u;
		bs.n1			 = (bs.n0 + 63u) / 64u;
		bs.min_rank		 = 0;
	}
	for (int i = 0; i < npcs; i++) {
		bs.prev[i]	= i - 1;
		bs.next[i]	= (i + 1 < npcs) ? i + 1 : -1;
		bs.qprev[i] = -1;
		bs.qnext[i] = -1;
		bs.qrank[i] = -1;
	}
	for (int i = 0; i + 1 < npcs; i++) {
		int32_t r = bpe_pair_rank(t, &bs, i);
		if (r >= 0)
			bpe_queue_set(&bs, i, r);
	}

	arr_ensure((void **)&(t->bpe_arena), (len), &(t->bpe_arena_cap), sizeof(*(t->bpe_arena)));
	size_t arena_cap  = t->bpe_arena_cap;
	char  *arena	  = t->bpe_arena;
	size_t arena_used = 0;

	while (bs.qcount > 0) {
		int32_t rank;
		int		nd		  = bpe_queue_pop(&bs, &rank);
		int		nx		  = bs.next[nd];
		int		best_klen = (int)(pcs[nd].n + pcs[nx].n);
		if (arena_used + (size_t)best_klen > arena_cap) {
			uintptr_t old_base = (uintptr_t)arena;
			size_t	  old_used = arena_used;
			size_t	  new_cap  = t->bpe_arena_cap * 2;
			while (arena_used + (size_t)best_klen > new_cap)
				new_cap *= 2;
			char *new_arena	 = xrealloc(arena, new_cap);
			t->bpe_arena	 = new_arena;
			t->bpe_arena_cap = new_cap;
			if ((uintptr_t)new_arena != old_base) {
				for (int i = bs.head; i >= 0; i = bs.next[i]) {
					uintptr_t p = (uintptr_t)pcs[i].p;
					if (p >= old_base && p < old_base + old_used)
						pcs[i].p = new_arena + (p - old_base);
				}
			}
			arena	  = new_arena;
			arena_cap = new_cap;
		}
		char *merged = arena + arena_used;
		arena_used += (size_t)best_klen;
		memcpy(merged, pcs[nd].p, pcs[nd].n);
		memcpy(merged + pcs[nd].n, pcs[nx].p, pcs[nx].n);
		pcs[nd].p	   = merged;
		pcs[nd].n	   = (size_t)best_klen;
		pcs[nd].h	   = fnv1a_update(pcs[nd].h, pcs[nx].p, pcs[nx].n);
		int32_t new_id = t->has_merges ? t->merge_token_ids[rank] : rank;
		pcs[nd].id	   = (new_id >= 0) ? new_id : ((t->unk_id >= 0) ? t->unk_id : 0);

		bpe_queue_set(&bs, nx, -1);
		bs.next[nd] = bs.next[nx];
		if (bs.next[nx] >= 0)
			bs.prev[bs.next[nx]] = nd;

		if (bs.prev[nd] >= 0)
			bpe_queue_set(&bs, bs.prev[nd], bpe_pair_rank(t, &bs, bs.prev[nd]));
		if (bs.next[nd] >= 0)
			bpe_queue_set(&bs, nd, bpe_pair_rank(t, &bs, nd));
	}

	int written = 0;
	for (int i = bs.head; i >= 0; i = bs.next[i]) {
		if (written >= max_out)
			goto fail;
		out_ids[written++] = pcs[i].id;
	}
	*n_out = written;
	return 0;

fail:
	return -1;
}

static int bpe_cache_encode(tokenizer *t, const char *raw, size_t raw_len, int gpt2_encode,
							int32_t *out_ids, int max_out, int *n_out) {
	if (raw_len == 0) {
		*n_out = 0;
		return 0;
	}
	if (raw_len > TOK_CHUNK_CACHE_MAX_KEY) {
		size_t		enc_len = raw_len;
		const char *enc		= raw;
		if (gpt2_encode)
			enc = gpt2_encode_bytes(t, raw, raw_len, &enc_len);
		return bpe_encode_uncached(t, enc, enc_len, out_ids, max_out, n_out);
	}
	uint64_t		 hash = fnv1a(raw, raw_len);
	tok_cache_entry *hit  = chunk_cache_find_mut(t, raw, raw_len, hash, 0);
	if (hit) {
		if ((int)hit->n_ids > max_out)
			return -1;
		memcpy(out_ids, hit->ids, hit->n_ids * sizeof(int32_t));
		*n_out = (int)hit->n_ids;
		return 0;
	}

	size_t		enc_len = raw_len;
	const char *enc		= raw;
	if (gpt2_encode)
		enc = gpt2_encode_bytes(t, raw, raw_len, &enc_len);
	int32_t tmp[TOK_CHUNK_CACHE_MAX_KEY + 1];
	int		n = 0;
	if (bpe_encode_uncached(t, enc, enc_len, tmp, (int)ARRAY_LEN(tmp), &n) != 0)
		return bpe_encode_uncached(t, enc, enc_len, out_ids, max_out, n_out);

	if (n <= (int)ARRAY_LEN(tmp)) {
		if (t->chunk_cache_used >= TOK_CHUNK_CACHE_MAX_ENTRIES) {
			t->chunk_cache_gen_id++;
			if (t->chunk_cache_gen_id == 0) {
				memset(t->chunk_cache_gen, 0, (size_t)t->chunk_cache_cap * sizeof(uint32_t));
				t->chunk_cache_gen_id = 1;
			}
			str_arena_reset(&t->chunk_cache_pool);
			t->chunk_cache_used = 0;
		}
		tok_cache_entry *slot = chunk_cache_find_mut(t, raw, raw_len, hash, 1);
		if (slot) {
			uint32_t idx = (uint32_t)(slot - t->chunk_cache);
			if (t->chunk_cache_gen[idx] != t->chunk_cache_gen_id) {
				char *key = str_arena_alloc(&t->chunk_cache_pool, raw_len);
				memcpy(key, raw, raw_len);
				int32_t *ids =
					chunk_cache_arena_alloc(&t->chunk_cache_pool, (size_t)n * sizeof(int32_t));
				memcpy(ids, tmp, (size_t)n * sizeof(int32_t));
				slot->key				= key;
				slot->ids				= ids;
				slot->key_len			= (uint32_t)raw_len;
				slot->n_ids				= (uint32_t)n;
				t->chunk_cache_gen[idx] = t->chunk_cache_gen_id;
				t->chunk_cache_used++;
			}
		}
	}

	if (n > max_out)
		return -1;
	memcpy(out_ids, tmp, (size_t)n * sizeof(int32_t));
	*n_out = n;
	return 0;
}

int tokenizer_bpe_encode(tokenizer *t, const char *text, size_t len, int32_t *out_ids, int max_out,
						 int *n_out) {
	return bpe_cache_encode(t, text, len, 0, out_ids, max_out, n_out);
}

static int starts_with_sp_space(const char *s, size_t len) {
	return len >= SP_SPACE_LEN && memcmp(s, SP_SPACE, SP_SPACE_LEN) == 0;
}

static void record_word_start_join(tokenizer *t, const char *merge, size_t left_len,
								   size_t right_len) {
	const char *right = merge + left_len + 1;
	if (left_len == 0 || !starts_with_sp_space(right, right_len))
		return;
	unsigned char last = (unsigned char)merge[left_len - 1];
	t->joins_word_start[last >> 3] |= (uint8_t)(1u << (last & 7));
}

static size_t next_word_boundary(const tokenizer *t, const char *s, size_t len, size_t from) {
	if (!t->has_merges)
		return len;
	for (size_t at = from + 1; at < len; at++) {
		const char *lead = memchr(s + at, SP_SPACE[0], len - at);
		if (!lead)
			break;
		at = (size_t)(lead - s);
		if (!starts_with_sp_space(s + at, len - at))
			continue;
		unsigned char previous = (unsigned char)s[at - 1];
		if (!(t->joins_word_start[previous >> 3] & (1u << (previous & 7))))
			return at;
	}
	return len;
}

static int encode_sp_words(tokenizer *t, const char *s, size_t len, int32_t *out_ids, int max_out,
						   int *written) {
	for (size_t start = 0; start < len;) {
		size_t end = next_word_boundary(t, s, len, start);
		int	   n;
		if (tokenizer_bpe_encode(t, s + start, end - start, out_ids + *written, max_out - *written,
								 &n) < 0)
			return -1;
		*written += n;
		start = end;
	}
	return 0;
}

static int encode_sp_segment(tokenizer *t, int32_t *out_ids, int max_out, int *written) {
	if (t->bpe_sp.len == 0)
		return 0;
	int n;
	if (tokenizer_bpe_encode(t, t->bpe_sp.p, t->bpe_sp.len, out_ids + *written, max_out - *written,
							 &n) < 0)
		return -1;
	*written += n;
	sb_reset(&t->bpe_sp);
	return 0;
}

static bool sp_boundary_splits(const tokenizer *t) {
	if (!t->has_merges || t->bpe_sp.len == 0)
		return false;
	unsigned char prev = (unsigned char)t->bpe_sp.p[t->bpe_sp.len - 1];
	return (t->joins_word_start[prev >> 3] & (1u << (prev & 7))) == 0;
}

static int encode_sp_chunk(tokenizer *t, const char *text, size_t start, size_t end,
						   int32_t *out_ids, int max_out, int *written) {
	size_t sub_len	= end - start;
	size_t n_spaces = 0;
	for (size_t i = start; i < end; i++) {
		if (text[i] == ' ')
			n_spaces++;
	}
	if (!t->add_space_prefix && n_spaces == 0)
		return encode_sp_words(t, text + start, sub_len, out_ids, max_out, written);
	sb_reset(&t->bpe_sp);
	sb_reserve(&t->bpe_sp, sub_len + (n_spaces + (t->add_space_prefix ? 1 : 0)) * 3 + 1);
	if (t->add_space_prefix)
		sb_putb(&t->bpe_sp, SP_SPACE, SP_SPACE_LEN);
	size_t i = start;
	while (i < end) {
		size_t j = i;
		while (j < end && text[j] != ' ' &&
			   !((unsigned char)text[j] == (unsigned char)SP_SPACE[0] &&
				 starts_with_sp_space(text + j, end - j)))
			j++;
		if (j > i) {
			sb_putb(&t->bpe_sp, text + i, j - i);
			i = j;
			continue;
		}
		bool literal = text[i] != ' ';
		if (sp_boundary_splits(t)) {
			if (encode_sp_segment(t, out_ids, max_out, written) < 0)
				return -1;
		}
		if (literal) {
			sb_putb(&t->bpe_sp, SP_SPACE, SP_SPACE_LEN);
			i += SP_SPACE_LEN;
		} else {
			sb_putb(&t->bpe_sp, SP_SPACE, SP_SPACE_LEN);
			i++;
		}
	}
	return encode_sp_segment(t, out_ids, max_out, written);
}

static int encode_gpt2_chunk(tokenizer *t, const char *text, size_t start, size_t end,
							 int32_t *out_ids, int max_out, int *written) {
	size_t sub_pos = start;
	while (sub_pos < end) {
		size_t pstart = sub_pos;
		size_t plen;
		if (t->pre_type == TOK_PRE_LLAMA3)
			plen = next_pretoken_unicode(text, end, &sub_pos, 3);
		else if (t->pre_type == TOK_PRE_QWEN35)
			plen = next_pretoken_unicode(text, end, &sub_pos, 1);
		else if (t->pre_type == TOK_PRE_SOPRANO)
			plen = next_pretoken_soprano(text, end, &sub_pos);
		else
			plen = next_pretoken(text, end, &sub_pos);
		if (plen == 0)
			break;
		int n;
		if (bpe_cache_encode(t, text + pstart, plen, t->pre_type != TOK_PRE_SOPRANO,
							 out_ids + *written, max_out - *written, &n) < 0) {
			return -1;
		}
		*written += n;
	}
	return 0;
}

static int encode_text_chunk(tokenizer *t, const char *text, size_t start, size_t end,
							 int32_t *out_ids, int max_out, int *written) {
	if (t->is_sentencepiece)
		return encode_sp_chunk(t, text, start, end, out_ids, max_out, written);
	return encode_gpt2_chunk(t, text, start, end, out_ids, max_out, written);
}

static int emit_special_token(int32_t *out_ids, int max_out, int *written, int32_t id) {
	if (*written >= max_out)
		return -1;
	out_ids[(*written)++] = id;
	return 0;
}

static int32_t ac_step(const tokenizer *t, int32_t state, unsigned char c);

static int32_t find_next_special(const tokenizer *t, const char *text, size_t len, size_t from,
								 size_t *out_at) {
	if (t->ac_n_nodes <= 1)
		return -1;
	int32_t state	   = 0;
	size_t	best_start = SIZE_MAX;
	size_t	best_len   = 0;
	int32_t best_id	   = -1;
	for (size_t p = from; p < len; p++) {
		state	  = ac_step(t, state, (unsigned char)text[p]);
		int32_t m = t->ac_nodes[state].match_id >= 0 ? state : t->ac_nodes[state].out_link;
		for (; m >= 0; m = t->ac_nodes[m].out_link) {
			int32_t id	  = t->ac_nodes[m].match_id;
			size_t	plen  = t->tokens[id].text_len;
			size_t	start = p + 1 - plen;
			if (start < best_start || (start == best_start && plen > best_len)) {
				best_start = start;
				best_len   = plen;
				best_id	   = id;
			}
		}
		if (best_id >= 0 && p + 1 >= best_start + t->ac_max_len)
			break;
	}
	if (best_id < 0)
		return -1;
	*out_at = best_start;
	return best_id;
}

static size_t decode_token_text_into(const tokenizer *t, int32_t id, char *out) {
	const vocab_token *tok = &t->tokens[id];
	if (tok->type == TOK_TYPE_BYTE) {
		int bv = t->token_id_to_byte[id];
		if (bv >= 0) {
			out[0] = (char)bv;
			return 1;
		}
	}
	const char *src		= tok->text;
	size_t		n		= tok->text_len;
	size_t		written = 0;
	size_t		k		= 0;
	if (t->is_sentencepiece) {
		while (k < n) {
			if (k + 2 < n && (unsigned char)src[k] == 0xE2 && (unsigned char)src[k + 1] == 0x96 &&
				(unsigned char)src[k + 2] == 0x81) {
				out[written++] = ' ';
				k += 3;
			} else {
				out[written++] = src[k++];
			}
		}
		return written;
	}
	while (k < n) {
		int cp;
		int kl = utf8_to_cp(src + k, (int)(n - k), &cp);
		if (kl <= 0)
			break;
		int b = (cp < 512) ? g_cp_to_byte[cp] : -1;
		if (b >= 0) {
			out[written++] = (char)b;
		} else {
			memcpy(out + written, src + k, (size_t)kl);
			written += (size_t)kl;
		}
		k += (size_t)kl;
	}
	return written;
}

static _Atomic bool g_warned_no_merges;

static int32_t lookup_first(const tokenizer *t, const char *const *strs, size_t n) {
	for (size_t i = 0; i < n; i++) {
		int32_t id = hash_lookup((const tok_hash_entry *)t->hash, t->hash_capacity, strs[i],
								 strlen(strs[i]));
		if (id >= 0)
			return id;
	}
	return -1;
}

typedef struct {
	int32_t next;
	int32_t target;
	uint8_t ch;
} ac_tmp_edge;

static int32_t ac_find_child(const tokenizer *t, int32_t node, unsigned char c) {
	const tok_ac_node *n  = &t->ac_nodes[node];
	int32_t			   lo = n->first;
	int32_t			   hi = n->first + n->count - 1;
	while (lo <= hi) {
		int32_t		  mid = (lo + hi) >> 1;
		unsigned char mc  = t->ac_edges[mid].ch;
		if (mc == c)
			return t->ac_edges[mid].target;
		if (mc < c)
			lo = mid + 1;
		else
			hi = mid - 1;
	}
	return -1;
}

static int32_t ac_step(const tokenizer *t, int32_t state, unsigned char c) {
	for (;;) {
		int32_t nx = ac_find_child(t, state, c);
		if (nx >= 0)
			return nx;
		if (state == 0)
			return 0;
		state = t->ac_nodes[state].fail;
	}
}

static void ac_build(tokenizer *t) {
	tok_ac_node *nodes	   = xnew(tok_ac_node, 64);
	size_t		 n_nodes   = 1;
	size_t		 cap_nodes = 64;
	ac_tmp_edge *tmp_edges = xnew(ac_tmp_edge, 64);
	size_t		 n_edges   = 0;
	size_t		 cap_edges = 64;
	t->ac_max_len		   = 0;
	nodes[0].first		   = -1;
	nodes[0].count		   = 0;
	nodes[0].fail		   = 0;
	nodes[0].match_id	   = -1;
	nodes[0].out_link	   = -1;

	for (size_t i = 0; i < t->n_tokens; i++) {
		const vocab_token *tok = &t->tokens[i];
		if (tok->type != TOK_TYPE_CONTROL && tok->type != TOK_TYPE_USER_DEFINED)
			continue;
		if (tok->text_len == 0)
			continue;
		if (tok->text_len > t->ac_max_len)
			t->ac_max_len = tok->text_len;
		int32_t node = 0;
		for (size_t k = 0; k < tok->text_len; k++) {
			unsigned char c	  = (unsigned char)tok->text[k];
			int32_t		  nxt = -1;
			for (int32_t e = nodes[node].first; e >= 0; e = tmp_edges[e].next) {
				if (tmp_edges[e].ch == c) {
					nxt = tmp_edges[e].target;
					break;
				}
			}
			if (nxt < 0) {
				if (n_nodes == cap_nodes) {
					cap_nodes *= 2;
					nodes = xrealloc(nodes, cap_nodes * sizeof(tok_ac_node));
				}
				nxt					= (int32_t)n_nodes++;
				nodes[nxt].first	= -1;
				nodes[nxt].count	= 0;
				nodes[nxt].fail		= 0;
				nodes[nxt].match_id = -1;
				nodes[nxt].out_link = -1;
				if (n_edges == cap_edges) {
					cap_edges *= 2;
					tmp_edges = xrealloc(tmp_edges, cap_edges * sizeof(ac_tmp_edge));
				}
				tmp_edges[n_edges].next	  = nodes[node].first;
				tmp_edges[n_edges].target = nxt;
				tmp_edges[n_edges].ch	  = c;
				nodes[node].first		  = (int32_t)n_edges++;
			}
			node = nxt;
		}
		if (nodes[node].match_id < 0)
			nodes[node].match_id = (int32_t)i;
	}

	int32_t *offsets = xnew(int32_t, n_nodes + 1);
	offsets[0]		 = 0;
	for (size_t i = 0; i < n_nodes; i++) {
		int32_t cnt = 0;
		for (int32_t e = nodes[i].first; e >= 0; e = tmp_edges[e].next)
			cnt++;
		offsets[i + 1] = offsets[i] + cnt;
	}
	t->ac_nodes		= xnew(tok_ac_node, n_nodes);
	t->ac_edges		= offsets[n_nodes] ? xnew(tok_ac_edge, offsets[n_nodes]) : NULL;
	t->ac_n_nodes	= (uint32_t)n_nodes;
	t->ac_n_edges	= (uint32_t)offsets[n_nodes];
	int32_t *cursor = xnew(int32_t, n_nodes);
	for (size_t i = 0; i < n_nodes; i++) {
		cursor[i]				= offsets[i];
		t->ac_nodes[i].first	= offsets[i];
		t->ac_nodes[i].count	= offsets[i + 1] - offsets[i];
		t->ac_nodes[i].fail		= 0;
		t->ac_nodes[i].match_id = nodes[i].match_id;
		t->ac_nodes[i].out_link = -1;
		for (int32_t e = nodes[i].first; e >= 0; e = tmp_edges[e].next) {
			int32_t idx				= cursor[i]++;
			t->ac_edges[idx].target = tmp_edges[e].target;
			t->ac_edges[idx].ch		= tmp_edges[e].ch;
		}
		for (int32_t a = offsets[i] + 1; a < offsets[i + 1]; a++) {
			tok_ac_edge key = t->ac_edges[a];
			int32_t		b	= a;
			while (b > offsets[i] && t->ac_edges[b - 1].ch > key.ch) {
				t->ac_edges[b] = t->ac_edges[b - 1];
				b--;
			}
			t->ac_edges[b] = key;
		}
	}
	xfree(cursor);
	xfree(offsets);
	xfree(nodes);
	xfree(tmp_edges);

	int32_t *queue = xnew(int32_t, n_nodes);
	size_t	 qh = 0, qt = 0;
	for (int32_t e = t->ac_nodes[0].first; e < t->ac_nodes[0].first + t->ac_nodes[0].count; e++) {
		int32_t child			= t->ac_edges[e].target;
		t->ac_nodes[child].fail = 0;
		queue[qt++]				= child;
	}
	while (qh < qt) {
		int32_t v = queue[qh++];
		for (int32_t e = t->ac_nodes[v].first; e < t->ac_nodes[v].first + t->ac_nodes[v].count;
			 e++) {
			int32_t		  u	 = t->ac_edges[e].target;
			unsigned char ch = t->ac_edges[e].ch;
			int32_t		  f	 = t->ac_nodes[v].fail;
			int32_t		  nx;
			while (f != 0 && (nx = ac_find_child(t, f, ch)) < 0)
				f = t->ac_nodes[f].fail;
			nx = ac_find_child(t, f, ch);
			if (nx >= 0 && nx != u)
				t->ac_nodes[u].fail = nx;
			else
				t->ac_nodes[u].fail = 0;
			int32_t fu				= t->ac_nodes[u].fail;
			t->ac_nodes[u].out_link = t->ac_nodes[fu].match_id >= 0 ? fu : t->ac_nodes[fu].out_link;
			queue[qt++]				= u;
		}
	}
	xfree(queue);
}

status_code tokenizer_init(tokenizer *t, const gguf_ctx *g) {
	memset(t, 0, sizeof(*t));
	str_arena_init(&t->chunk_cache_pool);
	t->chunk_cache_cap	  = TOK_CHUNK_CACHE_SLOTS;
	t->chunk_cache		  = xnew0(tok_cache_entry, t->chunk_cache_cap);
	t->chunk_cache_gen	  = xnew0(uint32_t, t->chunk_cache_cap);
	t->chunk_cache_gen_id = 1;

	tokenizer_tables_ensure();
	gpt2_byte_table_ensure();

	const char *model_name = NULL;
	if (gguf_get_str(g, "tokenizer.ggml.model", &model_name) != OK) {
		ERROR("tokenizer: missing 'tokenizer.ggml.model'");
		return ERR_FORMAT;
	}

	const char *const *toks;
	size_t			   n_toks;
	if (gguf_get_arr_str(g, "tokenizer.ggml.tokens", &toks, &n_toks) != OK) {
		ERROR("tokenizer: missing 'tokenizer.ggml.tokens'");
		return ERR_FORMAT;
	}

	const int32_t *types;
	size_t		   n_types;
	if (gguf_get_arr_i32(g, "tokenizer.ggml.token_type", &types, &n_types) != OK) {
		ERROR("tokenizer: missing 'tokenizer.ggml.token_type'");
		return ERR_FORMAT;
	}

	if (n_toks != n_types) {
		ERROR("tokenizer: vocab array size mismatch");
		return ERR_FORMAT;
	}
	t->n_tokens = n_toks;
	t->tokens	= xnew0(vocab_token, n_toks);
	for (size_t i = 0; i < n_toks; i++) {
		t->tokens[i].text	  = toks[i];
		t->tokens[i].text_len = strlen(toks[i]);
		t->tokens[i].type	  = types[i];
	}

	size_t cap		 = next_pow2_at_least(n_toks * 2);
	t->hash_capacity = cap;
	t->hash			 = xnew0(tok_hash_entry, cap);
	for (size_t i = 0; i < n_toks; i++) {
		hash_insert((tok_hash_entry *)t->hash, cap, t->tokens[i].text, t->tokens[i].text_len,
					(int32_t)i);
	}

	for (int bi = 0; bi < 256; bi++) {
		t->byte_fallback_ids[bi] = -1;
		t->byte_vocab_ids[bi]	 = -1;
	}
	t->n_byte_fallback = 0;
	for (size_t i = 0; i < n_toks; i++) {
		if (t->tokens[i].text_len == 1) {
			unsigned char b = (unsigned char)t->tokens[i].text[0];
			if (t->byte_vocab_ids[b] < 0)
				t->byte_vocab_ids[b] = (int32_t)i;
		}
		if (t->tokens[i].type == TOK_TYPE_BYTE) {
			int bv = byte_token_value(&t->tokens[i]);
			if (bv >= 0 && t->byte_fallback_ids[bv] < 0) {
				t->byte_fallback_ids[bv] = (int32_t)i;
				t->n_byte_fallback++;
			}
		}
	}
	if (t->n_byte_fallback > 0)
		DEBUG("tokenizer: %u byte-fallback pieces registered", t->n_byte_fallback);

	t->token_id_to_byte = xnew(int16_t, n_toks);
	t->token_char_len	= xnew(uint16_t, n_toks);
	for (size_t i = 0; i < n_toks; i++) {
		t->token_id_to_byte[i] =
			(t->tokens[i].type == TOK_TYPE_BYTE) ? (int16_t)byte_token_value(&t->tokens[i]) : -1;
		if (t->tokens[i].type == TOK_TYPE_BYTE && t->token_id_to_byte[i] >= 0) {
			t->token_char_len[i] = 1;
			continue;
		}
		int			n_chars	 = 0;
		size_t		text_len = t->tokens[i].text_len;
		const char *text	 = t->tokens[i].text;
		for (size_t k = 0; k < text_len;) {
			int cp;
			int kl = utf8_to_cp(text + k, (int)(text_len - k), &cp);
			if (kl <= 0)
				break;
			n_chars++;
			k += (size_t)kl;
		}
		t->token_char_len[i] = (uint16_t)n_chars;
	}

	t->token_decoded_len = xnew(uint16_t, n_toks);

	const char *const *merges	= NULL;
	size_t			   n_merges = 0;
	if (gguf_get_arr_str(g, "tokenizer.ggml.merges", &merges, &n_merges) == OK && n_merges > 0) {
		size_t mcap			   = next_pow2_at_least(n_merges * 2);
		t->merge_hash_capacity = mcap;
		t->merge_hash		   = xnew0(tok_hash_entry, mcap);
		t->merge_token_ids	   = xnew(int32_t, n_merges);
		for (size_t i = 0; i < n_merges; i++)
			t->merge_token_ids[i] = -1;
		for (size_t i = 0; i < n_merges; i++) {
			const char *entry = merges[i];
			const char *sp	  = strchr(entry, ' ');
			if (!sp)
				continue;
			size_t left_len	 = (size_t)(sp - entry);
			size_t right_len = strlen(sp + 1);
			merge_hash_insert((tok_hash_entry *)t->merge_hash, mcap, entry, left_len, (int32_t)i);
			record_word_start_join(t, entry, left_len, right_len);
			t->merge_token_ids[i] =
				hash_lookup_pair_h((const tok_hash_entry *)t->hash, t->hash_capacity,
								   fnv1a_update(fnv1a(entry, left_len), sp + 1, right_len), entry,
								   left_len, sp + 1, right_len);
		}
		t->has_merges = 1;
		DEBUG("tokenizer: loaded %zu BPE merge rules", n_merges);
	} else {
		t->merge_hash		   = NULL;
		t->merge_hash_capacity = 0;
		t->merge_token_ids	   = NULL;
		t->has_merges		   = 0;
		if (!atomic_exchange(&g_warned_no_merges, true))
			WARN("tokenizer: no merge rules in GGUF, using vocab-ID heuristic instead");
	}

	t->bpe_rank_cap = (uint32_t)(t->has_merges ? n_merges : n_toks);
	if (t->bpe_rank_cap == 0)
		t->bpe_rank_cap = 1;
	t->bpe_bucket_head = xnew(int32_t, t->bpe_rank_cap);
	t->bpe_bucket_tail = xnew(int32_t, t->bpe_rank_cap);
	for (uint32_t i = 0; i < t->bpe_rank_cap; i++) {
		t->bpe_bucket_head[i] = -1;
		t->bpe_bucket_tail[i] = -1;
	}
	{
		uint32_t n0		   = (t->bpe_rank_cap + 63u) / 64u;
		uint32_t n1		   = (n0 + 63u) / 64u;
		t->bpe_bucket_bits = xnew0(uint64_t, (size_t)n0 + n1);
	}

	int32_t v;
	if (gguf_get_i32(g, "tokenizer.ggml.bos_token_id", &v) == OK)
		t->bos_id = v;
	else
		t->bos_id = -1;
	if (gguf_get_i32(g, "tokenizer.ggml.eos_token_id", &v) == OK)
		t->eos_id = v;
	else
		t->eos_id = -1;
	if (gguf_get_i32(g, "tokenizer.ggml.eot_token_id", &v) == OK) {
		t->eot_id = v;
	} else {
		static const char *eot_strs[] = {
			"<|eot_id|>",
			"<|im_end|>",
			"<|end|>",
			"<end_of_turn>",
			"<|endoftext|>",
			"<|end_of_text|>",
			"<EOT>",
			"_<EOT>",
			"[EOT]",
			"<\357\275\234end\342\226\201of\342\226\201sentence\357\275\234>",
			"<end_of_utterance>",
			"<turn|>",
		};
		t->eot_id = lookup_first(t, eot_strs, ARRAY_LEN(eot_strs));
	}
	t->n_eog_ids = 0;
	if (t->eos_id >= 0 && t->n_eog_ids < (uint32_t)ARRAY_LEN(t->eog_ids))
		t->eog_ids[t->n_eog_ids++] = t->eos_id;
	if (t->eot_id >= 0 && t->eot_id != t->eos_id && t->n_eog_ids < (uint32_t)ARRAY_LEN(t->eog_ids))
		t->eog_ids[t->n_eog_ids++] = t->eot_id;
	{
		static const char *eog_strs[] = {"<eos>", "<|tool_response>"};
		for (size_t ei = 0; ei < ARRAY_LEN(eog_strs); ei++) {
			const char *single[1] = {eog_strs[ei]};
			int32_t		id		  = lookup_first(t, single, 1);
			if (id < 0)
				continue;
			bool seen = false;
			for (uint32_t j = 0; j < t->n_eog_ids; j++)
				seen = seen || t->eog_ids[j] == id;
			if (!seen && t->n_eog_ids < (uint32_t)ARRAY_LEN(t->eog_ids))
				t->eog_ids[t->n_eog_ids++] = id;
		}
	}
	if (gguf_get_i32(g, "tokenizer.ggml.padding_token_id", &v) == OK)
		t->pad_id = v;
	else
		t->pad_id = -1;
	if (gguf_get_i32(g, "tokenizer.ggml.unknown_token_id", &v) == OK)
		t->unk_id = v;
	else
		t->unk_id = -1;

	int b;
	if (gguf_get_bool(g, "tokenizer.ggml.add_bos_token", &b) == OK)
		t->add_bos = b;

	t->is_sentencepiece = 0;
	if (model_name) {
		if (strstr(model_name, "gemma") || strstr(model_name, "spm") || strstr(model_name, "t5") ||
			strstr(model_name, "llama")) {
			t->is_sentencepiece = 1;
		}
	} else {
		t->add_bos = (t->bos_id >= 0);
	}

	{
		size_t max_text = 1;
		for (size_t i = 0; i < n_toks; i++) {
			if (t->tokens[i].text_len > max_text)
				max_text = t->tokens[i].text_len;
		}
		char  *tmp	   = xmalloc(max_text);
		size_t off	   = 0;
		t->decoded_off = xnew(int32_t, n_toks);
		for (size_t i = 0; i < n_toks; i++) {
			t->decoded_off[i]		= (int32_t)off;
			size_t dlen				= decode_token_text_into(t, (int32_t)i, tmp);
			t->token_decoded_len[i] = (uint16_t)dlen;
			off += dlen;
		}
		t->decoded_pool = xmalloc(off ? off : 1);
		for (size_t i = 0; i < n_toks; i++) {
			if (t->token_decoded_len[i] > 0)
				decode_token_text_into(t, (int32_t)i, t->decoded_pool + t->decoded_off[i]);
		}
		xfree(tmp);
	}

	t->add_space_prefix = 0;
	if (gguf_get_bool(g, "tokenizer.ggml.add_space_prefix", &b) == OK) {
		t->add_space_prefix = b;
	} else if (t->is_sentencepiece && model_name && strstr(model_name, "llama")) {
		t->add_space_prefix = 1;
	}

	t->pre_type			   = TOK_PRE_GPT2;
	const char *pre_str	   = NULL;
	status_code pre_status = gguf_get_str(g, "tokenizer.ggml.pre", &pre_str);
	if (pre_status != OK)
		pre_status = gguf_get_str(g, "tokenizer.ggml.pretokenizer", &pre_str);
	if (pre_status == OK && pre_str) {
		if (strstr(pre_str, "llama3") || strstr(pre_str, "llama-bpe")) {
			t->pre_type = TOK_PRE_LLAMA3;
		} else if (strstr(pre_str, "qwen")) {
			t->pre_type = TOK_PRE_QWEN35;
		} else if (strstr(pre_str, "soprano")) {
			t->pre_type = TOK_PRE_SOPRANO;
		}
	} else if (!t->is_sentencepiece && model_name && (strstr(model_name, "gpt2") == NULL)) {
		WARN("tokenizer: pretokenizer unset, assuming GPT-2 regex (wrong for some models)");
	}
	if (gguf_get_bool(g, "tokenizer.ggml.add_eos_token", &b) == OK)
		t->add_eos = b;
	else
		t->add_eos = 0;

	ac_build(t);

	return OK;
}

void tokenizer_free(tokenizer *t) {
	xfree(t->tokens);
	xfree(t->token_id_to_byte);
	xfree(t->token_decoded_len);
	xfree(t->token_char_len);
	xfree(t->decoded_off);
	xfree(t->decoded_pool);
	xfree((void *)t->hash);
	xfree((void *)t->merge_hash);
	xfree(t->merge_token_ids);
	str_arena_free(&t->chunk_cache_pool);
	xfree(t->chunk_cache);
	xfree(t->chunk_cache_gen);
	xfree(t->bpe_bucket_head);
	xfree(t->bpe_bucket_tail);
	xfree(t->bpe_bucket_bits);
	xfree(t->ac_nodes);
	xfree(t->ac_edges);
	xfree(t->bpe_pcs_cache);
	xfree(t->bpe_work);
	xfree(t->bpe_arena);
	sb_free(&t->bpe_sp);
	sb_free(&t->gpt2_scratch);
	memset(t, 0, sizeof(*t));
}

int tokenizer_is_eog(const tokenizer *t, int32_t id) {
	if (id < 0)
		return 0;
	for (uint32_t i = 0; i < t->n_eog_ids; i++)
		if (id == t->eog_ids[i])
			return 1;
	return 0;
}

size_t tokenizer_token_decoded_len(const tokenizer *t, int32_t id) {
	if (id < 0 || (size_t)id >= t->n_tokens)
		return 0;
	return (size_t)t->token_decoded_len[id];
}

int tokenizer_token_count_for_bytes(const tokenizer *t, const int32_t *ids, int n,
									size_t max_bytes) {
	size_t out		 = 0;
	int	   cur_owner = -1;
	for (int i = 0; i < n; i++) {
		int32_t id = ids[i];
		if (id < 0 || (size_t)id >= t->n_tokens)
			break;
		size_t c	   = (size_t)t->token_char_len[id];
		size_t can_add = max_bytes - out;
		size_t add	   = c < can_add ? c : can_add;
		out += add;
		cur_owner = i;
		if (out >= max_bytes)
			break;
	}
	return cur_owner + 1;
}

int32_t tokenizer_find_token(const tokenizer *t, const char *text) {
	if (t->hash) {
		int32_t id =
			hash_lookup((const tok_hash_entry *)t->hash, t->hash_capacity, text, strlen(text));
		if (id >= 0 && (size_t)id < t->n_tokens)
			return id;
	}

	return -1;
}

int tokenizer_encode_with_specials(tokenizer *t, const char *text, int add_specials,
								   int32_t *out_ids, int max_out, profile *prof) {
	profile_scope ps	  = profile_begin(prof, STAGE_TOKENIZE_ENCODE);
	int			  written = 0;

	if (add_specials && t->add_bos && t->bos_id >= 0 &&
		emit_special_token(out_ids, max_out, &written, t->bos_id) < 0) {
		profile_end(prof, &ps);
		return -1;
	}

	size_t len = strlen(text);
	if (t->pre_type == TOK_PRE_SOPRANO) {
		char  *normalized = soprano_normalize(text, len);
		size_t nlen		  = strlen(normalized);
		int	   rc		  = encode_text_chunk(t, normalized, 0, nlen, out_ids, max_out, &written);
		xfree(normalized);
		profile_end(prof, &ps);
		return rc < 0 ? -1 : written;
	}
	if (t->ac_n_nodes <= 1) {
		if (len > 0 && encode_text_chunk(t, text, 0, len, out_ids, max_out, &written) < 0) {
			profile_end(prof, &ps);
			return -1;
		}
	} else {
		size_t pos = 0;
		while (pos < len) {
			size_t	best_at;
			int32_t best_id = find_next_special(t, text, len, pos, &best_at);

			if (best_id < 0) {
				if (encode_text_chunk(t, text, pos, len, out_ids, max_out, &written) < 0) {
					profile_end(prof, &ps);
					return -1;
				}
				break;
			}

			if (best_at > pos) {
				if (encode_text_chunk(t, text, pos, best_at, out_ids, max_out, &written) < 0) {
					profile_end(prof, &ps);
					return -1;
				}
			}

			if (emit_special_token(out_ids, max_out, &written, best_id) < 0) {
				profile_end(prof, &ps);
				return -1;
			}
			pos = best_at + t->tokens[best_id].text_len;
		}
	}

	if (add_specials && t->add_eos && t->eos_id >= 0 &&
		emit_special_token(out_ids, max_out, &written, t->eos_id) < 0) {
		profile_end(prof, &ps);
		return -1;
	}

	profile_end(prof, &ps);
	return written;
}

int tokenizer_decode(tokenizer *t, const int32_t *ids, int n_ids, char *out, int max_out,
					 profile *prof) {
	profile_scope ps = profile_begin(prof, STAGE_TOKENIZE_DECODE);
	if (max_out <= 0)
		goto fail;
	size_t limit = (size_t)max_out - 1;
	size_t pos	 = 0;
	for (int i = 0; i < n_ids; i++) {
		int32_t id = ids[i];
		if (id < 0 || (size_t)id >= t->n_tokens)
			continue;
		size_t dlen = (size_t)t->token_decoded_len[id];
		if (pos + dlen > limit)
			goto fail;
		memcpy(out + pos, t->decoded_pool + t->decoded_off[id], dlen);
		pos += dlen;
	}
	out[pos] = '\0';
	profile_end(prof, &ps);
	return (int)pos;

fail:
	profile_end(prof, &ps);
	return -1;
}
