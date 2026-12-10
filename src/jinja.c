#include "jinja.h"
#include "json.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define JINJA_MAX_BLOCK_DEPTH 100
#define JINJA_MAX_RANGE_ELEMS (1 << 20)

typedef struct {
	char   **msgs;
	uint32_t n;
	uint32_t cap;
} strlist;

typedef struct {
	jinja_value **vals;
	uint32_t	  n;
	uint32_t	  cap;
} jinja_arena;

typedef enum {
	TOK_TEXT,
	TOK_EXPR_OPEN,
	TOK_EXPR_CLOSE,
	TOK_STMT_OPEN,
	TOK_STMT_CLOSE,
	TOK_IDENT,
	TOK_STRING,
	TOK_NUMBER,
	TOK_DOT,
	TOK_LBRACKET,
	TOK_RBRACKET,
	TOK_LPAREN,
	TOK_RPAREN,
	TOK_COMMA,
	TOK_COLON,
	TOK_LBRACE,
	TOK_RBRACE,
	TOK_OP,
	TOK_PIPE,
	TOK_UNKNOWN,
	TOK_EOF,
} tok_type;

typedef struct {
	tok_type	type;
	const char *start;
	uint32_t	len;
	bool		strip_left;
	bool		strip_right;
} token;

typedef struct {
	const char *src;
	uint32_t	len;
	uint32_t	pos;
	token	   *toks;
	uint32_t	n_toks;
	uint32_t	cap_toks;
	strlist		diagnostics;
	char	   *errbuf;
	uint32_t	errbuf_len;
	uint32_t	text_start;
	bool		next_strip_left;
	bool		next_trim_nl;
	uint32_t	tag_start;
	bool		tag_is_expr;
	bool		tag_strip_after;
} lexer;

typedef enum {
	EX_STRING,
	EX_NUMBER,
	EX_IDENT,
	EX_ATTR,
	EX_INDEX,
	EX_SLICE,
	EX_BINOP,
	EX_NOT,
	EX_FILTER,
	EX_ISDEFINED,
	EX_CALL,
	EX_LIST,
	EX_DICT,
	EX_TERNARY,
	EX_METHODCALL,
	EX_DYNINDEX,
} expr_kind;

typedef struct expr_arg {
	char			 *name;
	struct expr_node *val;
	struct expr_arg	 *next;
} expr_arg;

typedef struct expr_node {
	expr_kind		   kind;
	char			  *str;
	char			  *op;
	struct expr_node  *a, *b, *c, *step;
	expr_arg		  *args;
	struct expr_node **items;
	uint32_t		   n_items;
	struct expr_node **dict_keys;
	struct expr_node **dict_vals;
	uint32_t		   n_dict;
	jinja_value		  *cached_string;
} expr_node;

typedef enum {
	ST_TEXT,
	ST_OUTPUT,
	ST_IF,
	ST_FOR,
	ST_LIST,
	ST_SET,
	ST_MACRO,
	ST_GENERATION,
	ST_NOOP,
	ST_BREAK,
} stmt_kind;

typedef struct macro_param {
	char			   *name;
	struct expr_node   *default_val;
	struct macro_param *next;
} macro_param;

typedef struct stmt_node {
	stmt_kind		   kind;
	char			  *text;
	expr_node		  *expr;
	expr_node		  *cond;
	struct stmt_node  *then_body;
	struct stmt_node  *else_body;
	char			  *loop_var;
	char			  *loop_var2;
	expr_node		  *iterable;
	struct stmt_node  *body;
	struct stmt_node **items;
	uint32_t		   n_items;
	char			  *set_name;
	char			  *set_attr;
	expr_node		  *set_val;
	char			  *macro_name;
	macro_param		  *macro_params;
	struct stmt_node  *macro_body;
	struct stmt_node  *next;
} stmt_node;

typedef struct {
	lexer	*lx;
	uint32_t pos;
	char	*errbuf;
	uint32_t errbuf_len;
	bool	 failed;
	strlist	 diagnostics;
	strlist	 features;
	uint16_t depth;
} parser;

typedef struct scope_entry {
	char			   *name;
	jinja_value		   *val;
	struct scope_entry *next;
} scope_entry;

typedef struct scope {
	scope_entry	 *entries;
	struct scope *parent;
} scope;

typedef struct {
	scope	*sc;
	char	*errbuf;
	size_t	 errbuf_len;
	bool	 failed;
	uint16_t call_depth;
	bool	 break_hit;
} eval_ctx;

typedef jinja_value *(*jinja_filter_fn)(eval_ctx *ctx, jinja_value *base, expr_arg *args);
typedef jinja_value *(*jinja_method_fn)(eval_ctx *ctx, jinja_value *base, expr_arg *args,
										const char *name);

static const char *g_op_words[]	  = {"and", "or", "not", "in", "is", NULL};
static const char *k_test_names[] = {
	"none",	   "null",	   "Null",	 "defined", "undefined", "string",
	"mapping", "iterable", "number", "integer", "float",	 "sequence",
	"boolean", "true",	   "false",	 "dict",	NULL,
};
static const char *k_supported_ops[] = {
	"and", "or", "+", "-", "==", "!=", ">", "<", ">=", "<=", "in", NULL};

static _Thread_local jinja_arena *g_render_arena	 = NULL;
static _Thread_local jinja_arena *g_suspended_arena	 = NULL;
static _Thread_local time_t		  g_jinja_time_shift = 0;

static expr_node	  *parse_expr(parser *p);
static stmt_node	  *parse_block(parser *p);
static int			   filter_name_supported(const char *name);
static int			   method_name_supported(const char *name);
static int			   test_name_supported(const char *name);
static void			   exec_stmts(eval_ctx *ctx, stmt_node *s, str_builder *out);
static jinja_value	  *eval_expr(eval_ctx *ctx, expr_node *e);
static jinja_filter_fn lookup_filter(const char *name);

static void strlist_add(strlist *sl, char *msg) {
	arr_reserve((void **)&(sl->msgs), (sl->n), &(sl->cap), sizeof(*(sl->msgs)));
	sl->msgs[sl->n++] = msg;
}

static void strlist_free(strlist *sl) {
	if (!sl)
		return;
	for (size_t i = 0; i < sl->n; i++)
		xfree(sl->msgs[i]);
	xfree(sl->msgs);
	sl->msgs = NULL;
	sl->n = sl->cap = 0;
}

static void strlist_report(const strlist *sl, char *errbuf, size_t errbuf_len) {
	str_builder sb;
	sb_init(&sb);
	for (size_t i = 0; i < sl->n; i++) {
		if (i)
			sb_puts(&sb, "\n");
		sb_puts(&sb, sl->msgs[i]);
	}
	if (errbuf_len)
		snprintf(errbuf, errbuf_len, "%s", sb.p);
	sb_free(&sb);
}

void jinja_set_time_shift(time_t seconds) {
	g_jinja_time_shift = seconds;
}

static void arena_free_shallow(jinja_value *v) {
	if (!v || v->persistent)
		return;
	switch (v->type) {
	case JV_STRING:
		xfree(v->as.s);
		break;
	case JV_DICT: {
		jinja_dict_entry *e = v->as.dict;
		while (e) {
			jinja_dict_entry *next = e->next;
			xfree(e->key);
			xfree(e);
			e = next;
		}
		xfree(v->dict_buckets);
		break;
	}
	case JV_LIST:
		xfree(v->as.list.items);
		break;
	default:
		break;
	}
	xfree(v);
}

static void arena_free_all(jinja_arena *a) {
	if (!a)
		return;
	for (size_t i = 0; i < a->n; i++)
		arena_free_shallow(a->vals[i]);
	xfree(a->vals);
}

static void arena_track(jinja_value *v) {
	jinja_arena *a = g_render_arena;
	if (!a)
		return;
	arr_reserve((void **)&(a->vals), (a->n), &(a->cap), sizeof(*(a->vals)));
	a->vals[a->n++] = v;
}

jinja_value *jinja_none(void) {
	jinja_value *v = xmalloc(sizeof(*v));
	v->type		   = JV_NONE;
	arena_track(v);
	return v;
}

jinja_value *jinja_bool(int b) {
	jinja_value *v = xmalloc(sizeof(*v));
	v->type		   = JV_BOOL;
	v->as.b		   = !!b;
	arena_track(v);
	return v;
}

jinja_value *jinja_int(int64_t n) {
	jinja_value *v			 = xmalloc(sizeof(*v));
	v->type					 = JV_INT;
	v->as.integer.value		 = n;
	v->as.integer.text_ready = false;
	arena_track(v);
	return v;
}

static const char *jinja_int_text(const jinja_value *v) {
	jinja_value *m = (jinja_value *)v;
	if (!m->as.integer.text_ready) {
		snprintf(m->as.integer.text, sizeof(m->as.integer.text), "%" PRId64, m->as.integer.value);
		m->as.integer.text_ready = true;
	}
	return m->as.integer.text;
}

static uint32_t jinja_dict_hash(const char *key) {
	uint32_t h = 2166136261u;
	while (*key) {
		h ^= (unsigned char)*key++;
		h *= 16777619u;
	}
	return h;
}

static void jinja_dict_rehash(jinja_value *d, uint32_t cap) {
	jinja_dict_entry **buckets = xcalloc(cap, sizeof(*buckets));
	for (jinja_dict_entry *e = d->as.dict; e; e = e->next) {
		uint32_t idx = jinja_dict_hash(e->key) & (cap - 1);
		e->hnext	 = buckets[idx];
		buckets[idx] = e;
	}
	xfree(d->dict_buckets);
	d->dict_buckets		= buckets;
	d->dict_buckets_cap = cap;
}

static jinja_dict_entry *jinja_dict_find(jinja_value *d, const char *key) {
	if (!d || d->type != JV_DICT)
		return NULL;
	if (d->dict_buckets) {
		uint32_t idx = jinja_dict_hash(key) & (d->dict_buckets_cap - 1);
		for (jinja_dict_entry *e = d->dict_buckets[idx]; e; e = e->hnext)
			if (!strcmp(e->key, key))
				return e;
		return NULL;
	}
	for (jinja_dict_entry *e = d->as.dict; e; e = e->next)
		if (!strcmp(e->key, key))
			return e;
	return NULL;
}

jinja_value *jinja_float(double n) {
	jinja_value *v		 = xmalloc(sizeof(*v));
	v->type				 = JV_FLOAT;
	v->as.floating.value = n;
	for (int precision = 1; precision <= 17; precision++) {
		snprintf(v->as.floating.text, sizeof(v->as.floating.text), "%.*g", precision, n);
		if (!isfinite(n) || strtod(v->as.floating.text, NULL) == n)
			break;
	}
	if (isfinite(n) && !strchr(v->as.floating.text, '.') && !strchr(v->as.floating.text, 'e')) {
		size_t _len = strlen(v->as.floating.text);
		if (_len + 2 < sizeof(v->as.floating.text))
			strcpy(v->as.floating.text + _len, ".0");
	}
	arena_track(v);
	return v;
}

jinja_value *jinja_string(const char *s) {
	jinja_value *v = xmalloc(sizeof(*v));
	v->type		   = JV_STRING;
	v->as.s		   = xstrdup(s ? s : "");
	arena_track(v);
	return v;
}

static jinja_value *jinja_string_n(const char *s, size_t n) {
	jinja_value *v = xmalloc(sizeof(*v));
	v->type		   = JV_STRING;
	v->as.s		   = xmalloc(n + 1);
	if (n)
		memcpy(v->as.s, s, n);
	v->as.s[n] = '\0';
	arena_track(v);
	return v;
}

static jinja_value *jinja_string_take(char *s) {
	jinja_value *v = xmalloc(sizeof(*v));
	v->type		   = JV_STRING;
	v->as.s		   = s ? s : xstrdup("");
	arena_track(v);
	return v;
}

jinja_value *jinja_dict(void) {
	jinja_value *v		= xmalloc(sizeof(*v));
	v->type				= JV_DICT;
	v->as.dict			= NULL;
	v->dict_buckets		= NULL;
	v->dict_buckets_cap = 0;
	v->dict_n			= 0;
	v->dict_tail		= NULL;
	arena_track(v);
	return v;
}

jinja_value *jinja_list(void) {
	jinja_value *v	 = xmalloc(sizeof(*v));
	v->type			 = JV_LIST;
	v->as.list.items = NULL;
	v->as.list.n	 = 0;
	v->as.list.cap	 = 0;
	arena_track(v);
	return v;
}

void jinja_dict_set(jinja_value *d, const char *key, jinja_value *val) {
	jinja_dict_entry *existing = jinja_dict_find(d, key);
	if (existing) {
		existing->val = val;
		return;
	}
	jinja_dict_entry *e = xmalloc(sizeof(*e));
	e->key				= xstrdup(key);
	e->val				= val;
	e->next				= NULL;
	e->hnext			= NULL;
	d->dict_n++;
	if (d->dict_tail)
		d->dict_tail->next = e;
	else
		d->as.dict = e;
	d->dict_tail = e;
	if (d->dict_buckets) {
		uint32_t idx		 = jinja_dict_hash(key) & (d->dict_buckets_cap - 1);
		e->hnext			 = d->dict_buckets[idx];
		d->dict_buckets[idx] = e;
	} else if (d->dict_n > 8) {
		jinja_dict_rehash(d, 32);
	}
}

void jinja_list_append(jinja_value *l, jinja_value *val) {
	arr_reserve((void **)&(l->as.list.items), (l->as.list.n), &(l->as.list.cap),
				sizeof(*(l->as.list.items)));
	l->as.list.items[l->as.list.n++] = val;
}

static void jinja_value_free_impl(jinja_value *v, bool force) {
	if (!v || (v->persistent && !force))
		return;
	switch (v->type) {
	case JV_STRING:
		xfree(v->as.s);
		break;
	case JV_DICT: {
		jinja_dict_entry *e = v->as.dict;
		while (e) {
			jinja_dict_entry *next = e->next;
			xfree(e->key);
			jinja_value_free_impl(e->val, force);
			xfree(e);
			e = next;
		}
		xfree(v->dict_buckets);
		break;
	}
	case JV_LIST:
		for (size_t i = 0; i < v->as.list.n; i++)
			jinja_value_free_impl(v->as.list.items[i], force);
		xfree(v->as.list.items);
		break;
	default:
		break;
	}
	xfree(v);
}

void jinja_value_free(jinja_value *v) {
	jinja_value_free_impl(v, false);
}

void jinja_value_mark_persistent(jinja_value *v) {
	if (!v)
		return;
	v->persistent = true;
	if (v->type == JV_DICT)
		for (jinja_dict_entry *e = v->as.dict; e; e = e->next)
			jinja_value_mark_persistent(e->val);
	else if (v->type == JV_LIST)
		for (size_t i = 0; i < v->as.list.n; i++)
			jinja_value_mark_persistent(v->as.list.items[i]);
}

void jinja_value_free_persistent(jinja_value *v) {
	jinja_value_free_impl(v, true);
}

void jinja_persistent_begin(void) {
	g_suspended_arena = g_render_arena;
	g_render_arena	  = NULL;
}

void jinja_persistent_end(void) {
	g_render_arena	  = g_suspended_arena;
	g_suspended_arena = NULL;
}

static jinja_value *dict_get(const jinja_value *d, const char *key) {
	if (!d || d->type != JV_DICT)
		return NULL;
	jinja_dict_entry *e = jinja_dict_find((jinja_value *)d, key);
	return e ? e->val : NULL;
}

static int truthy(const jinja_value *v) {
	if (!v)
		return 0;
	switch (v->type) {
	case JV_NONE:
		return 0;
	case JV_BOOL:
		return v->as.b;
	case JV_INT:
		return v->as.integer.value != 0;
	case JV_FLOAT:
		return v->as.floating.value != 0.0;
	case JV_STRING:
		return v->as.s[0] != '\0';
	case JV_LIST:
		return v->as.list.n > 0;
	case JV_DICT:
		return v->as.dict != NULL;
	case JV_MACRO:
		return 1;
	}
	return 0;
}

static const char *value_as_cstr(const jinja_value *v) {
	if (!v)
		return "";
	if (v->type == JV_STRING)
		return v->as.s;
	if (v->type == JV_INT)
		return jinja_int_text(v);
	if (v->type == JV_FLOAT)
		return v->as.floating.text;
	if (v->type == JV_NONE)
		return "";
	if (v->type == JV_BOOL)
		return v->as.b ? "True" : "False";
	return "";
}

static void lex_push(lexer *lx, tok_type type, const char *start, size_t len, int strip_left,
					 int strip_right) {
	arr_reserve((void **)&(lx->toks), (lx->n_toks), &(lx->cap_toks), sizeof(*(lx->toks)));
	token *t	   = &lx->toks[lx->n_toks++];
	t->type		   = type;
	t->start	   = start;
	t->len		   = len;
	t->strip_left  = strip_left;
	t->strip_right = strip_right;
}

static size_t lex_lstrip_text_end(const char *src, size_t tstart, size_t tag_start) {
	size_t e = tag_start;
	while (e > tstart && (src[e - 1] == ' ' || src[e - 1] == '\t'))
		e--;
	if (e == tag_start)
		return tag_start;
	if (e > tstart)
		return src[e - 1] == '\n' ? e : tag_start;
	if (tstart == 0 || src[tstart - 1] == '\n')
		return e;
	return tag_start;
}

static void lex_flush_text(lexer *lx, const char *src, size_t tag_start,
						   int strip_left_of_text_before, int apply_lstrip) {
	size_t tstart = lx->text_start;
	size_t tend	  = tag_start;
	if (!lx->next_strip_left && lx->next_trim_nl && tend > tstart && src[tstart] == '\n')
		tstart++;
	lx->next_trim_nl = 0;
	if (apply_lstrip && !lx->next_strip_left)
		tend = lex_lstrip_text_end(src, tstart, tag_start);
	if (tend > tstart || strip_left_of_text_before)
		lex_push(lx, TOK_TEXT, src + tstart, tend - tstart, lx->next_strip_left,
				 strip_left_of_text_before);
}

static int is_ident_start(char c) {
	return isalpha((unsigned char)c) || c == '_';
}
static int is_ident_char(char c) {
	return isalnum((unsigned char)c) || c == '_';
}

static int lex_word_is_op(const char *s, size_t n) {
	for (int i = 0; g_op_words[i]; i++)
		if (strlen(g_op_words[i]) == n && !strncmp(g_op_words[i], s, n))
			return 1;
	return 0;
}

static status_code lex_comment(lexer *lx, const char *src) {
	size_t start = lx->pos;
	lx->pos += 2;
	int strip_left_of_text_before = 0;
	if (lx->pos < lx->len && src[lx->pos] == '-') {
		strip_left_of_text_before = 1;
		lx->pos++;
	}
	int strip_left_of_text_after = 0;
	for (;;) {
		if (lx->pos >= lx->len) {
			snprintf(lx->errbuf, lx->errbuf_len, "unterminated comment at offset %zu", start);
			return ERR_FORMAT;
		}
		if (src[lx->pos] == '-' && !strncmp(src + lx->pos + 1, "#}", 2)) {
			lx->pos += 3;
			strip_left_of_text_after = 1;
			break;
		}
		if (!strncmp(src + lx->pos, "#}", 2)) {
			lx->pos += 2;
			break;
		}
		lx->pos++;
	}
	lex_flush_text(lx, src, start, strip_left_of_text_before, 1);
	lx->text_start		= lx->pos;
	lx->next_strip_left = strip_left_of_text_after;
	lx->next_trim_nl	= !strip_left_of_text_after;
	return OK;
}

static status_code lex_tag_inner(lexer *lx, const char *src) {
	const char *close = lx->tag_is_expr ? "}}" : "%}";
	for (;;) {
		while (lx->pos < lx->len && isspace((unsigned char)src[lx->pos]))
			lx->pos++;
		if (lx->pos >= lx->len) {
			snprintf(lx->errbuf, lx->errbuf_len, "unterminated tag at offset %u", lx->tag_start);
			return ERR_FORMAT;
		}
		if (src[lx->pos] == '-' && !strncmp(src + lx->pos + 1, close, 2)) {
			lex_push(lx, lx->tag_is_expr ? TOK_EXPR_CLOSE : TOK_STMT_CLOSE, src + lx->pos, 3, 1, 0);
			lx->pos += 3;
			lx->tag_strip_after = 1;
			break;
		}
		if (!strncmp(src + lx->pos, close, 2)) {
			lex_push(lx, lx->tag_is_expr ? TOK_EXPR_CLOSE : TOK_STMT_CLOSE, src + lx->pos, 2, 0, 0);
			lx->pos += 2;
			break;
		}
		char c = src[lx->pos];
		if (c == '\'' || c == '"') {
			char   q = c;
			size_t s = ++lx->pos;
			while (lx->pos < lx->len && src[lx->pos] != q) {
				if (src[lx->pos] == '\\' && lx->pos + 1 < lx->len)
					lx->pos++;
				lx->pos++;
			}
			lex_push(lx, TOK_STRING, src + s, lx->pos - s, 0, 0);
			if (lx->pos < lx->len)
				lx->pos++;
		} else if (isdigit((unsigned char)c)) {
			size_t s = lx->pos;
			while (lx->pos < lx->len && isdigit((unsigned char)src[lx->pos]))
				lx->pos++;
			if (lx->pos + 1 < lx->len && src[lx->pos] == '.' &&
				isdigit((unsigned char)src[lx->pos + 1])) {
				lx->pos++;
				while (lx->pos < lx->len && isdigit((unsigned char)src[lx->pos]))
					lx->pos++;
			}
			lex_push(lx, TOK_NUMBER, src + s, lx->pos - s, 0, 0);
		} else if (is_ident_start(c)) {
			size_t s = lx->pos;
			while (lx->pos < lx->len && is_ident_char(src[lx->pos]))
				lx->pos++;
			size_t n = lx->pos - s;
			lex_push(lx, lex_word_is_op(src + s, n) ? TOK_OP : TOK_IDENT, src + s, n, 0, 0);
		} else if (c == '.') {
			lex_push(lx, TOK_DOT, src + lx->pos, 1, 0, 0);
			lx->pos++;
		} else if (c == '[') {
			lex_push(lx, TOK_LBRACKET, src + lx->pos, 1, 0, 0);
			lx->pos++;
		} else if (c == ']') {
			lex_push(lx, TOK_RBRACKET, src + lx->pos, 1, 0, 0);
			lx->pos++;
		} else if (c == '(') {
			lex_push(lx, TOK_LPAREN, src + lx->pos, 1, 0, 0);
			lx->pos++;
		} else if (c == ')') {
			lex_push(lx, TOK_RPAREN, src + lx->pos, 1, 0, 0);
			lx->pos++;
		} else if (c == ',') {
			lex_push(lx, TOK_COMMA, src + lx->pos, 1, 0, 0);
			lx->pos++;
		} else if (c == ':') {
			lex_push(lx, TOK_COLON, src + lx->pos, 1, 0, 0);
			lx->pos++;
		} else if (c == '{') {
			lex_push(lx, TOK_LBRACE, src + lx->pos, 1, 0, 0);
			lx->pos++;
		} else if (c == '}') {
			lex_push(lx, TOK_RBRACE, src + lx->pos, 1, 0, 0);
			lx->pos++;
		} else if (c == '|') {
			lex_push(lx, TOK_PIPE, src + lx->pos, 1, 0, 0);
			lx->pos++;
		} else if (c == '=' && src[lx->pos + 1] == '=') {
			lex_push(lx, TOK_OP, src + lx->pos, 2, 0, 0);
			lx->pos += 2;
		} else if (c == '!' && src[lx->pos + 1] == '=') {
			lex_push(lx, TOK_OP, src + lx->pos, 2, 0, 0);
			lx->pos += 2;
		} else if ((c == '>' || c == '<') && src[lx->pos + 1] == '=') {
			lex_push(lx, TOK_OP, src + lx->pos, 2, 0, 0);
			lx->pos += 2;
		} else if (c == '>' || c == '<') {
			lex_push(lx, TOK_OP, src + lx->pos, 1, 0, 0);
			lx->pos++;
		} else if (c == '+' || c == '-' || c == '=' || c == '~') {
			lex_push(lx, TOK_OP, src + lx->pos, 1, 0, 0);
			lx->pos++;
		} else {
			char msg[128];
			snprintf(msg, sizeof(msg), "unsupported character '%c' at offset %u", c, lx->pos);
			strlist_add(&lx->diagnostics, xstrdup(msg));
			lex_push(lx, TOK_UNKNOWN, src + lx->pos, 1, 0, 0);
			lx->pos++;
		}
	}
	return OK;
}

static status_code jinja_lex(const char *src, lexer *lx, char *errbuf, size_t errbuf_len) {
	lx->src = src;
	lx->len = strlen(src);
	if (lx->len > 0 && src[lx->len - 1] == '\n')
		lx->len--;
	lx->pos				= 0;
	lx->toks			= NULL;
	lx->n_toks			= 0;
	lx->cap_toks		= 0;
	lx->errbuf			= errbuf;
	lx->errbuf_len		= errbuf_len;
	lx->text_start		= 0;
	lx->next_strip_left = 0;
	lx->next_trim_nl	= 0;

	while (lx->pos < lx->len) {
		if (!strncmp(src + lx->pos, "{#", 2)) {
			status_code sc = lex_comment(lx, src);
			if (sc != OK)
				return sc;
			continue;
		}
		if (!strncmp(src + lx->pos, "{{", 2) || !strncmp(src + lx->pos, "{%", 2)) {
			int	   is_expr = src[lx->pos + 1] == '{';
			size_t start   = lx->pos;
			lx->pos += 2;
			int strip_left_of_text_before = 0;
			if (lx->pos < lx->len && src[lx->pos] == '-') {
				strip_left_of_text_before = 1;
				lx->pos++;
			}
			if (start > lx->text_start || lx->next_strip_left)
				lex_flush_text(lx, src, start, strip_left_of_text_before, !is_expr);
			lex_push(lx, is_expr ? TOK_EXPR_OPEN : TOK_STMT_OPEN, src + start, lx->pos - start, 0,
					 0);

			lx->tag_start		= start;
			lx->tag_is_expr		= is_expr;
			lx->tag_strip_after = 0;
			status_code sc		= lex_tag_inner(lx, src);
			if (sc != OK)
				return sc;

			lx->text_start		= lx->pos;
			lx->next_strip_left = lx->tag_strip_after;
			lx->next_trim_nl	= !is_expr && !lx->tag_strip_after;
		} else {
			lx->pos++;
		}
	}
	if (lx->len > lx->text_start || lx->next_strip_left)
		lex_flush_text(lx, src, lx->len, 0, 0);
	lex_push(lx, TOK_EOF, src + lx->len, 0, 0, 0);
	return OK;
}

static token *pcur(parser *p) {
	return &p->lx->toks[p->pos];
}
static token *padvance(parser *p) {
	token *t = pcur(p);
	if (t->type != TOK_EOF)
		p->pos++;
	return t;
}
static int ptok_is(parser *p, tok_type t) {
	return pcur(p)->type == t;
}
static int ptok_ident_is(parser *p, const char *s) {
	token *t = pcur(p);
	return t->type == TOK_IDENT && strlen(s) == t->len && !strncmp(t->start, s, t->len);
}
static int ptok_op_is(parser *p, const char *s) {
	token *t = pcur(p);
	return t->type == TOK_OP && strlen(s) == t->len && !strncmp(t->start, s, t->len);
}
static char *tok_dup(token *t) {
	char *s = xmalloc(t->len + 1);
	memcpy(s, t->start, t->len);
	s[t->len] = '\0';
	return s;
}

static char *str_unescape(const char *s, size_t len) {
	char  *out = xmalloc(len + 1);
	size_t oi  = 0;
	for (size_t i = 0; i < len; i++) {
		if (s[i] != '\\' || i + 1 >= len) {
			out[oi++] = s[i];
			continue;
		}
		char e = s[++i];
		switch (e) {
		case 'n':
			out[oi++] = '\n';
			break;
		case 't':
			out[oi++] = '\t';
			break;
		case 'r':
			out[oi++] = '\r';
			break;
		case 'b':
			out[oi++] = '\b';
			break;
		case 'f':
			out[oi++] = '\f';
			break;
		case 'v':
			out[oi++] = '\v';
			break;
		case 'a':
			out[oi++] = '\a';
			break;
		case '\\':
			out[oi++] = '\\';
			break;
		case '\'':
			out[oi++] = '\'';
			break;
		case '"':
			out[oi++] = '"';
			break;
		case '0':
			out[oi++] = '\0';
			break;
		default:
			out[oi++] = e;
			break;
		}
	}
	out[oi] = '\0';
	return out;
}

static void perr(parser *p, const char *msg) {
	str_builder sb;
	sb_init(&sb);
	sb_puts(&sb, "parse error: ");
	sb_puts(&sb, msg);
	strlist_add(&p->diagnostics, sb_finish(&sb));
	p->failed = 1;
}

static void expect_stmt_close(parser *p, const char *context) {
	if (!ptok_is(p, TOK_STMT_CLOSE)) {
		char buf[256];
		snprintf(buf, sizeof(buf), "expected '%%}' after %s", context);
		perr(p, buf);
	} else {
		padvance(p);
	}
}

static expr_arg *parse_call_args(parser *p) {
	expr_arg *head = NULL, *tail = NULL;
	padvance(p);
	while (!ptok_is(p, TOK_RPAREN) && !ptok_is(p, TOK_EOF)) {
		expr_arg *arg = xmalloc(sizeof(*arg));
		memset(arg, 0, sizeof(*arg));
		if (ptok_is(p, TOK_IDENT)) {
			size_t save = p->pos;
			char  *nm	= tok_dup(pcur(p));
			padvance(p);
			if (ptok_op_is(p, "=")) {
				padvance(p);
				arg->name = nm;
				arg->val  = parse_expr(p);
			} else {
				xfree(nm);
				p->pos	 = save;
				arg->val = parse_expr(p);
			}
		} else {
			arg->val = parse_expr(p);
		}
		if (!head)
			head = tail = arg;
		else {
			tail->next = arg;
			tail	   = arg;
		}
		if (ptok_is(p, TOK_COMMA))
			padvance(p);
		else
			break;
	}
	if (!ptok_is(p, TOK_RPAREN))
		perr(p, "expected ')'");
	else
		padvance(p);
	return head;
}

static expr_node *parse_primary(parser *p) {
	if (ptok_op_is(p, "-")) {
		padvance(p);
		expr_node *operand = parse_primary(p);
		expr_node *zero	   = xmalloc(sizeof(*zero));
		memset(zero, 0, sizeof(*zero));
		zero->kind	 = EX_NUMBER;
		zero->str	 = xstrdup("0");
		expr_node *n = xmalloc(sizeof(*n));
		memset(n, 0, sizeof(*n));
		n->kind = EX_BINOP;
		n->op	= xstrdup("-");
		n->a	= zero;
		n->b	= operand;
		return n;
	}
	expr_node *n = xmalloc(sizeof(*n));
	memset(n, 0, sizeof(*n));
	if (ptok_is(p, TOK_STRING)) {
		n->kind = EX_STRING;
		n->str	= str_unescape(pcur(p)->start, pcur(p)->len);
		padvance(p);
	} else if (ptok_is(p, TOK_NUMBER)) {
		n->kind = EX_NUMBER;
		n->str	= tok_dup(pcur(p));
		padvance(p);
	} else if (ptok_is(p, TOK_LBRACE)) {
		padvance(p);
		n->kind = EX_DICT;
		while (!ptok_is(p, TOK_RBRACE) && !ptok_is(p, TOK_EOF)) {
			expr_node *key = parse_expr(p);
			if (!ptok_is(p, TOK_COLON)) {
				perr(p, "expected ':' in dict literal");
				break;
			}
			padvance(p);
			expr_node *val			= parse_expr(p);
			n->dict_keys			= xrealloc(n->dict_keys, (n->n_dict + 1) * sizeof(expr_node *));
			n->dict_vals			= xrealloc(n->dict_vals, (n->n_dict + 1) * sizeof(expr_node *));
			n->dict_keys[n->n_dict] = key;
			n->dict_vals[n->n_dict] = val;
			n->n_dict++;
			if (ptok_is(p, TOK_COMMA))
				padvance(p);
			else
				break;
		}
		if (!ptok_is(p, TOK_RBRACE))
			perr(p, "expected '}'");
		else
			padvance(p);
	} else if (ptok_is(p, TOK_LBRACKET)) {
		padvance(p);
		n->kind = EX_LIST;
		while (!ptok_is(p, TOK_RBRACKET) && !ptok_is(p, TOK_EOF)) {
			expr_node *item		   = parse_expr(p);
			n->items			   = xrealloc(n->items, (n->n_items + 1) * sizeof(expr_node *));
			n->items[n->n_items++] = item;
			if (ptok_is(p, TOK_COMMA))
				padvance(p);
			else
				break;
		}
		if (!ptok_is(p, TOK_RBRACKET))
			perr(p, "expected ']'");
		else
			padvance(p);
	} else if (ptok_is(p, TOK_IDENT)) {
		n->str = tok_dup(pcur(p));
		padvance(p);
		if (ptok_is(p, TOK_LPAREN)) {
			n->kind = EX_CALL;
			n->args = parse_call_args(p);
		} else {
			n->kind = EX_IDENT;
		}
	} else if (ptok_is(p, TOK_LPAREN)) {
		padvance(p);
		xfree(n);
		n = parse_expr(p);
		if (ptok_is(p, TOK_COMMA)) {
			expr_node *tuple = xmalloc(sizeof(*tuple));
			memset(tuple, 0, sizeof(*tuple));
			tuple->kind					   = EX_LIST;
			tuple->items				   = xrealloc(NULL, sizeof(expr_node *));
			tuple->items[tuple->n_items++] = n;
			while (ptok_is(p, TOK_COMMA)) {
				padvance(p);
				if (ptok_is(p, TOK_RPAREN))
					break;
				expr_node *item = parse_expr(p);
				tuple->items = xrealloc(tuple->items, (tuple->n_items + 1) * sizeof(expr_node *));
				tuple->items[tuple->n_items++] = item;
			}
			n = tuple;
		}
		if (!ptok_is(p, TOK_RPAREN))
			perr(p, "expected ')'");
		else
			padvance(p);
	} else {
		perr(p, "expected expression");
		n->kind = EX_STRING;
		n->str	= xstrdup("");
	}

	for (;;) {
		if (ptok_is(p, TOK_DOT)) {
			padvance(p);
			if (!ptok_is(p, TOK_IDENT) && !ptok_is(p, TOK_NUMBER)) {
				perr(p, "expected identifier after '.'");
				break;
			}
			expr_node *attr = xmalloc(sizeof(*attr));
			memset(attr, 0, sizeof(*attr));
			attr->str = tok_dup(pcur(p));
			attr->a	  = n;
			padvance(p);
			if (ptok_is(p, TOK_LPAREN)) {
				attr->kind = EX_METHODCALL;
				attr->args = parse_call_args(p);
			} else {
				attr->kind = EX_ATTR;
			}
			n = attr;
		} else if (ptok_is(p, TOK_LBRACKET)) {
			padvance(p);
			expr_node *attr = xmalloc(sizeof(*attr));
			memset(attr, 0, sizeof(*attr));
			if (ptok_is(p, TOK_COLON)) {
				attr->kind = EX_SLICE;
				padvance(p);
				if (!ptok_is(p, TOK_RBRACKET) && !ptok_is(p, TOK_COLON))
					attr->c = parse_expr(p);
			} else if (ptok_is(p, TOK_STRING)) {
				attr->kind = EX_ATTR;
				attr->str  = str_unescape(pcur(p)->start, pcur(p)->len);
				padvance(p);
			} else if (ptok_is(p, TOK_NUMBER)) {
				expr_node *start = xmalloc(sizeof(*start));
				memset(start, 0, sizeof(*start));
				start->kind = EX_STRING;
				start->str	= tok_dup(pcur(p));
				padvance(p);
				if (ptok_is(p, TOK_COLON)) {
					attr->kind = EX_SLICE;
					attr->b	   = start;
					padvance(p);
					if (!ptok_is(p, TOK_RBRACKET) && !ptok_is(p, TOK_COLON))
						attr->c = parse_expr(p);
				} else {
					attr->kind = EX_INDEX;
					attr->str  = start->str;
					xfree(start);
				}
			} else {
				expr_node *start = parse_expr(p);
				if (ptok_is(p, TOK_COLON)) {
					attr->kind = EX_SLICE;
					attr->b	   = start;
					padvance(p);
					if (!ptok_is(p, TOK_RBRACKET) && !ptok_is(p, TOK_COLON))
						attr->c = parse_expr(p);
				} else {
					attr->kind = EX_DYNINDEX;
					attr->b	   = start;
				}
			}
			if (attr->kind == EX_SLICE && ptok_is(p, TOK_COLON)) {
				padvance(p);
				if (!ptok_is(p, TOK_RBRACKET))
					attr->step = parse_expr(p);
			}
			attr->a = n;
			if (!ptok_is(p, TOK_RBRACKET))
				perr(p, "expected ']'");
			else
				padvance(p);
			n = attr;
		} else {
			break;
		}
	}
	return n;
}

static expr_node *parse_filter(parser *p) {
	expr_node *n = parse_primary(p);
	while (ptok_is(p, TOK_PIPE)) {
		padvance(p);
		if (!ptok_is(p, TOK_IDENT)) {
			perr(p, "expected filter name");
			break;
		}
		expr_node *f = xmalloc(sizeof(*f));
		memset(f, 0, sizeof(*f));
		f->kind = EX_FILTER;
		f->str	= tok_dup(pcur(p));
		f->a	= n;
		padvance(p);
		if (ptok_is(p, TOK_LPAREN))
			f->args = parse_call_args(p);
		n = f;
	}
	return n;
}

static expr_node *parse_concat(parser *p) {
	expr_node *n = parse_filter(p);
	for (;;) {
		if (ptok_op_is(p, "+") || ptok_op_is(p, "~")) {
			padvance(p);
			expr_node *rhs = parse_filter(p);
			expr_node *b   = xmalloc(sizeof(*b));
			memset(b, 0, sizeof(*b));
			b->kind = EX_BINOP;
			b->op	= xstrdup("+");
			b->a	= n;
			b->b	= rhs;
			n		= b;
		} else if (ptok_op_is(p, "-")) {
			padvance(p);
			expr_node *rhs = parse_filter(p);
			expr_node *b   = xmalloc(sizeof(*b));
			memset(b, 0, sizeof(*b));
			b->kind = EX_BINOP;
			b->op	= xstrdup("-");
			b->a	= n;
			b->b	= rhs;
			n		= b;
		} else {
			break;
		}
	}
	return n;
}

static expr_node *parse_comparison(parser *p) {
	if (ptok_op_is(p, "not")) {
		padvance(p);
		expr_node *n = xmalloc(sizeof(*n));
		memset(n, 0, sizeof(*n));
		n->kind = EX_NOT;
		n->a	= parse_comparison(p);
		return n;
	}
	expr_node *n = parse_concat(p);
	for (;;) {
		const char *op = NULL;
		if (ptok_op_is(p, "=="))
			op = "==";
		else if (ptok_op_is(p, "!="))
			op = "!=";
		else if (ptok_op_is(p, "in"))
			op = "in";
		else if (ptok_op_is(p, "not")) {
			size_t save = p->pos;
			padvance(p);
			if (ptok_op_is(p, "in")) {
				padvance(p);
				expr_node *rhs	   = parse_concat(p);
				expr_node *in_node = xmalloc(sizeof(*in_node));
				memset(in_node, 0, sizeof(*in_node));
				in_node->kind	= EX_BINOP;
				in_node->op		= xstrdup("in");
				in_node->a		= n;
				in_node->b		= rhs;
				expr_node *notn = xmalloc(sizeof(*notn));
				memset(notn, 0, sizeof(*notn));
				notn->kind = EX_NOT;
				notn->a	   = in_node;
				n		   = notn;
				continue;
			}
			p->pos = save;
			break;
		} else if (ptok_op_is(p, ">"))
			op = ">";
		else if (ptok_op_is(p, "<"))
			op = "<";
		else if (ptok_op_is(p, ">="))
			op = ">=";
		else if (ptok_op_is(p, "<="))
			op = "<=";
		else if (ptok_op_is(p, "is")) {
			padvance(p);
			int negate = 0;
			if (ptok_op_is(p, "not")) {
				negate = 1;
				padvance(p);
			}
			char *test_name = NULL;
			if (ptok_is(p, TOK_IDENT)) {
				test_name = tok_dup(pcur(p));
				padvance(p);
			}
			expr_node *b = xmalloc(sizeof(*b));
			memset(b, 0, sizeof(*b));
			b->kind = EX_ISDEFINED;
			b->a	= n;
			b->b	= NULL;
			b->str	= test_name;
			if (negate) {
				expr_node *notn = xmalloc(sizeof(*notn));
				memset(notn, 0, sizeof(*notn));
				notn->kind = EX_NOT;
				notn->a	   = b;
				n		   = notn;
			} else {
				n = b;
			}
			continue;
		} else
			break;
		padvance(p);
		expr_node *rhs = parse_concat(p);
		expr_node *b   = xmalloc(sizeof(*b));
		memset(b, 0, sizeof(*b));
		b->kind = EX_BINOP;
		b->op	= xstrdup(op);
		b->a	= n;
		b->b	= rhs;
		n		= b;
	}
	return n;
}

static expr_node *parse_binop_left_assoc(parser		*p, expr_node *(*next)(parser *),
										 const char *op_token) {
	expr_node *n = next(p);
	while (ptok_op_is(p, op_token)) {
		padvance(p);
		expr_node *rhs = next(p);
		expr_node *b   = xmalloc(sizeof(*b));
		memset(b, 0, sizeof(*b));
		b->kind = EX_BINOP;
		b->op	= xstrdup(op_token);
		b->a	= n;
		b->b	= rhs;
		n		= b;
	}
	return n;
}

static expr_node *parse_and(parser *p) {
	return parse_binop_left_assoc(p, parse_comparison, "and");
}

static expr_node *parse_or(parser *p) {
	return parse_binop_left_assoc(p, parse_and, "or");
}

static expr_node *parse_expr(parser *p) {
	expr_node *n = parse_or(p);
	if (ptok_ident_is(p, "if")) {
		padvance(p);
		expr_node *cond		= parse_or(p);
		expr_node *else_val = NULL;
		if (ptok_ident_is(p, "else")) {
			padvance(p);
			else_val = parse_expr(p);
		}
		expr_node *t = xmalloc(sizeof(*t));
		memset(t, 0, sizeof(*t));
		t->kind = EX_TERNARY;
		t->a	= n;
		t->c	= cond;
		t->b	= else_val;
		n		= t;
	}
	return n;
}

static stmt_node *new_stmt(stmt_kind k) {
	stmt_node *s = xmalloc(sizeof(*s));
	memset(s, 0, sizeof(*s));
	s->kind = k;
	return s;
}

static int stmt_kw_is(parser *p, const char *kw) {
	return ptok_is(p, TOK_IDENT) && ptok_ident_is(p, kw);
}

static void parse_if_tail(parser *p, stmt_node *s) {
	if (stmt_kw_is(p, "elif")) {
		padvance(p);
		stmt_node *inner = new_stmt(ST_IF);
		inner->cond		 = parse_expr(p);
		expect_stmt_close(p, "elif condition");
		inner->then_body = parse_block(p);
		parse_if_tail(p, inner);
		s->else_body		   = new_stmt(ST_LIST);
		s->else_body->items	   = xmalloc(sizeof(stmt_node *));
		s->else_body->items[0] = inner;
		s->else_body->n_items  = 1;
	} else if (stmt_kw_is(p, "else")) {
		padvance(p);
		expect_stmt_close(p, "else");
		s->else_body = parse_block(p);
		if (!stmt_kw_is(p, "endif"))
			perr(p, "expected 'endif'");
		else
			padvance(p);
	} else if (stmt_kw_is(p, "endif")) {
		padvance(p);
	} else {
		perr(p, "expected 'endif'");
	}
}

static stmt_node *parse_if_stmt(parser *p) {
	padvance(p);
	stmt_node *s = new_stmt(ST_IF);
	s->cond		 = parse_expr(p);
	expect_stmt_close(p, "if condition");
	s->then_body = parse_block(p);
	parse_if_tail(p, s);
	expect_stmt_close(p, "endif");
	return s;
}

static stmt_node *parse_for_stmt(parser *p) {
	padvance(p);
	stmt_node *s = new_stmt(ST_FOR);
	if (!ptok_is(p, TOK_IDENT))
		perr(p, "expected loop variable");
	s->loop_var = tok_dup(pcur(p));
	padvance(p);
	if (ptok_is(p, TOK_COMMA)) {
		padvance(p);
		if (!ptok_is(p, TOK_IDENT))
			perr(p, "expected second loop variable");
		s->loop_var2 = tok_dup(pcur(p));
		padvance(p);
	}
	if (!ptok_op_is(p, "in"))
		perr(p, "expected 'in'");
	else
		padvance(p);
	s->iterable = parse_expr(p);
	expect_stmt_close(p, "for");
	s->body = parse_block(p);
	if (!stmt_kw_is(p, "endfor"))
		perr(p, "expected 'endfor'");
	else
		padvance(p);
	expect_stmt_close(p, "endfor");
	return s;
}

static stmt_node *parse_set_stmt(parser *p) {
	padvance(p);
	if (!ptok_is(p, TOK_IDENT)) {
		perr(p, "expected variable name after set");
		while (!ptok_is(p, TOK_STMT_CLOSE) && !ptok_is(p, TOK_EOF))
			padvance(p);
		if (ptok_is(p, TOK_STMT_CLOSE))
			padvance(p);
		return new_stmt(ST_NOOP);
	}
	stmt_node *s = new_stmt(ST_SET);
	s->set_name	 = tok_dup(pcur(p));
	padvance(p);
	if (ptok_is(p, TOK_DOT)) {
		padvance(p);
		if (!ptok_is(p, TOK_IDENT))
			perr(p, "expected attribute name after '.'");
		else {
			s->set_attr = tok_dup(pcur(p));
			padvance(p);
		}
	}
	if (ptok_op_is(p, "=")) {
		padvance(p);
		s->set_val = parse_expr(p);
		expect_stmt_close(p, "set");
	} else if (ptok_is(p, TOK_STMT_CLOSE)) {
		padvance(p);
		s->body = parse_block(p);
		if (!stmt_kw_is(p, "endset"))
			perr(p, "expected 'endset'");
		else
			padvance(p);
		expect_stmt_close(p, "endset");
	} else {
		perr(p, "expected '=' after set target");
	}
	return s;
}

static stmt_node *parse_macro_stmt(parser *p) {
	padvance(p);
	if (!ptok_is(p, TOK_IDENT)) {
		perr(p, "expected macro name");
	}
	stmt_node *s  = new_stmt(ST_MACRO);
	s->macro_name = tok_dup(pcur(p));
	padvance(p);
	if (ptok_is(p, TOK_LPAREN)) {
		padvance(p);
		macro_param *ptail = NULL;
		while (!ptok_is(p, TOK_RPAREN) && !ptok_is(p, TOK_EOF)) {
			if (!ptok_is(p, TOK_IDENT)) {
				perr(p, "expected parameter name");
				break;
			}
			macro_param *mp = xmalloc(sizeof(*mp));
			memset(mp, 0, sizeof(*mp));
			mp->name = tok_dup(pcur(p));
			padvance(p);
			if (ptok_op_is(p, "=")) {
				padvance(p);
				mp->default_val = parse_expr(p);
			}
			if (!s->macro_params)
				s->macro_params = mp;
			else
				ptail->next = mp;
			ptail = mp;
			if (ptok_is(p, TOK_COMMA))
				padvance(p);
			else
				break;
		}
		if (!ptok_is(p, TOK_RPAREN))
			perr(p, "expected ')' after macro params");
		else
			padvance(p);
	}
	expect_stmt_close(p, "macro signature");
	s->macro_body = parse_block(p);
	if (!stmt_kw_is(p, "endmacro"))
		perr(p, "expected 'endmacro'");
	else
		padvance(p);
	expect_stmt_close(p, "endmacro");
	return s;
}

static stmt_node *parse_statement_tag(parser *p, int *is_block_end) {
	*is_block_end = 0;

	if (stmt_kw_is(p, "if"))
		return parse_if_stmt(p);

	if (stmt_kw_is(p, "for"))
		return parse_for_stmt(p);

	if (stmt_kw_is(p, "endif") || stmt_kw_is(p, "endfor") || stmt_kw_is(p, "else") ||
		stmt_kw_is(p, "elif") || stmt_kw_is(p, "endmacro") || stmt_kw_is(p, "endset") ||
		stmt_kw_is(p, "endgeneration")) {
		*is_block_end = 1;
		return NULL;
	}

	if (stmt_kw_is(p, "set"))
		return parse_set_stmt(p);

	if (stmt_kw_is(p, "generation")) {
		stmt_node *s = new_stmt(ST_GENERATION);
		padvance(p);
		expect_stmt_close(p, "generation tag");
		s->body = parse_block(p);
		if (!stmt_kw_is(p, "endgeneration"))
			perr(p, "expected 'endgeneration'");
		else
			padvance(p);
		expect_stmt_close(p, "endgeneration");
		return s;
	}

	if (stmt_kw_is(p, "macro"))
		return parse_macro_stmt(p);

	if (stmt_kw_is(p, "break") || stmt_kw_is(p, "continue")) {
		stmt_node *s = new_stmt(stmt_kw_is(p, "break") ? ST_BREAK : ST_NOOP);
		padvance(p);
		expect_stmt_close(p, "break/continue");
		return s;
	}

	perr(p, "unsupported statement");
	while (!ptok_is(p, TOK_STMT_CLOSE) && !ptok_is(p, TOK_EOF))
		padvance(p);
	if (ptok_is(p, TOK_STMT_CLOSE))
		padvance(p);
	return new_stmt(ST_NOOP);
}

static stmt_node *parse_block(parser *p) {
	stmt_node *head = NULL, *tail = NULL;
	if (++p->depth > JINJA_MAX_BLOCK_DEPTH) {
		char buf[128];
		snprintf(buf, sizeof(buf), "template nesting too deep (>%d) at token offset %zu",
				 JINJA_MAX_BLOCK_DEPTH, pcur(p)->start ? (size_t)(pcur(p)->start - p->lx->src) : 0);
		perr(p, buf);
		p->depth--;
		return NULL;
	}
	for (;;) {
		if (ptok_is(p, TOK_EOF))
			break;
		if (ptok_is(p, TOK_TEXT)) {
			token *t = pcur(p);
			padvance(p);
			size_t start = 0, len = t->len;
			if (t->strip_left)
				while (start < len && isspace((unsigned char)t->start[start]))
					start++;
			while (t->strip_right && len > start && isspace((unsigned char)t->start[len - 1]))
				len--;
			if (len == start)
				continue;
			stmt_node *s = new_stmt(ST_TEXT);
			s->text		 = xmalloc(len - start + 1);
			memcpy(s->text, t->start + start, len - start);
			s->text[len - start] = '\0';
			if (!head)
				head = tail = s;
			else {
				tail->next = s;
				tail	   = s;
			}
			continue;
		}
		if (ptok_is(p, TOK_EXPR_OPEN)) {
			padvance(p);
			stmt_node *s = new_stmt(ST_OUTPUT);
			s->expr		 = parse_expr(p);
			if (!ptok_is(p, TOK_EXPR_CLOSE))
				perr(p, "expected '}}'");
			else
				padvance(p);
			if (!head)
				head = tail = s;
			else {
				tail->next = s;
				tail	   = s;
			}
			continue;
		}
		if (ptok_is(p, TOK_STMT_OPEN)) {
			padvance(p);
			int		   is_end;
			stmt_node *s = parse_statement_tag(p, &is_end);
			if (is_end) {
				p->depth--;
				return head;
			}
			if (!head)
				head = tail = s;
			else {
				tail->next = s;
				tail	   = s;
			}
			continue;
		}
		perr(p, "unexpected token");
		padvance(p);
	}
	p->depth--;
	return head;
}

static int list_has(const char **list, const char *s) {
	for (int i = 0; list[i]; i++)
		if (!strcmp(list[i], s))
			return 1;
	return 0;
}

static void report_unsupported_fn(parser *p, const char *name, int (*supported)(const char *),
								  const char *prefix, const char *suffix) {
	if (name && !supported(name)) {
		char buf[128];
		snprintf(buf, sizeof(buf), "%s%s%s", prefix, name, suffix);
		strlist_add(&p->features, xstrdup(buf));
	}
}
static void report_unsupported(parser *p, const char *name, const char **table, const char *prefix,
							   const char *suffix) {
	if (name && !list_has(table, name)) {
		char buf[128];
		snprintf(buf, sizeof(buf), "%s%s%s", prefix, name, suffix);
		strlist_add(&p->features, xstrdup(buf));
	}
}

static void scan_expr(parser *p, expr_node *e) {
	if (!e)
		return;
	switch (e->kind) {
	case EX_FILTER:
		report_unsupported_fn(p, e->str, filter_name_supported, "unsupported filter '", "'");
		scan_expr(p, e->a);
		for (expr_arg *a = e->args; a; a = a->next)
			scan_expr(p, a->val);
		break;
	case EX_METHODCALL:
		report_unsupported_fn(p, e->str, method_name_supported, "unsupported method '", "()'");
		scan_expr(p, e->a);
		for (expr_arg *a = e->args; a; a = a->next)
			scan_expr(p, a->val);
		break;
	case EX_ISDEFINED:
		report_unsupported_fn(p, e->str, test_name_supported, "unsupported test 'is ", "'");
		scan_expr(p, e->a);
		break;
	case EX_BINOP: {
		report_unsupported(p, e->op, k_supported_ops, "unsupported operator '", "'");
		scan_expr(p, e->a);
		scan_expr(p, e->b);
		break;
	}
	case EX_NOT:
	case EX_TERNARY:
	case EX_ATTR:
	case EX_INDEX:
	case EX_DYNINDEX:
	case EX_CALL:
		scan_expr(p, e->a);
		scan_expr(p, e->b);
		scan_expr(p, e->c);
		for (expr_arg *a = e->args; a; a = a->next)
			scan_expr(p, a->val);
		break;
	case EX_SLICE:
		scan_expr(p, e->a);
		scan_expr(p, e->b);
		scan_expr(p, e->c);
		scan_expr(p, e->step);
		break;
	case EX_LIST:
		for (size_t i = 0; i < e->n_items; i++)
			scan_expr(p, e->items[i]);
		break;
	case EX_DICT:
		for (size_t i = 0; i < e->n_dict; i++) {
			scan_expr(p, e->dict_keys[i]);
			scan_expr(p, e->dict_vals[i]);
		}
		break;
	default:
		break;
	}
}

static void scan_stmt(parser *p, stmt_node *s) {
	for (; s; s = s->next) {
		scan_expr(p, s->expr);
		scan_expr(p, s->cond);
		scan_stmt(p, s->then_body);
		scan_stmt(p, s->else_body);
		scan_expr(p, s->iterable);
		scan_stmt(p, s->body);
		scan_expr(p, s->set_val);
		scan_stmt(p, s->macro_body);
		for (size_t i = 0; i < s->n_items; i++)
			scan_stmt(p, s->items[i]);
	}
}

jinja_program *jinja_compile(const char *template_src, char *errbuf, size_t errbuf_len) {
	lexer	lx		= {0};
	strlist lx_diag = {0};
	if (jinja_lex(template_src, &lx, errbuf, errbuf_len) != OK) {
		strlist_free(&lx_diag);
		xfree(lx.toks);
		return NULL;
	}

	parser p	 = {0};
	p.lx		 = &lx;
	p.pos		 = 0;
	p.errbuf	 = errbuf;
	p.errbuf_len = errbuf_len;
	p.failed	 = 0;

	for (size_t i = 0; i < lx.diagnostics.n; i++)
		strlist_add(&p.diagnostics, xstrdup(lx.diagnostics.msgs[i]));
	strlist_free(&lx.diagnostics);

	if (p.diagnostics.n)
		p.failed = 1;

	jinja_program *prog = parse_block(&p);
	scan_stmt(&p, prog);

	strlist combined = {0};
	for (size_t i = 0; i < p.diagnostics.n; i++)
		strlist_add(&combined, xstrdup(p.diagnostics.msgs[i]));
	for (size_t i = 0; i < p.features.n; i++)
		strlist_add(&combined, xstrdup(p.features.msgs[i]));

	if (combined.n) {
		strlist_report(&combined, errbuf, errbuf_len);
		strlist_free(&combined);
		strlist_free(&p.diagnostics);
		strlist_free(&p.features);
		xfree(lx.toks);
		jinja_program_free(prog);
		return NULL;
	}

	strlist_free(&p.diagnostics);
	strlist_free(&p.features);
	xfree(lx.toks);
	return prog;
}

static void expr_free(expr_node *e) {
	if (!e)
		return;
	xfree(e->str);
	xfree(e->op);
	expr_free(e->a);
	expr_free(e->b);
	expr_free(e->c);
	expr_free(e->step);
	for (expr_arg *arg = e->args; arg;) {
		expr_arg *next = arg->next;
		xfree(arg->name);
		expr_free(arg->val);
		xfree(arg);
		arg = next;
	}
	for (size_t i = 0; i < e->n_items; i++)
		expr_free(e->items[i]);
	xfree(e->items);
	if (e->cached_string)
		jinja_value_free_persistent(e->cached_string);
	xfree(e);
}

static void macro_params_free(macro_param *mp) {
	while (mp) {
		macro_param *next = mp->next;
		xfree(mp->name);
		expr_free(mp->default_val);
		xfree(mp);
		mp = next;
	}
}

static void stmt_free(stmt_node *s) {
	while (s) {
		stmt_node *next = s->next;
		xfree(s->text);
		expr_free(s->expr);
		expr_free(s->cond);
		stmt_free(s->then_body);
		stmt_free(s->else_body);
		xfree(s->loop_var);
		xfree(s->loop_var2);
		expr_free(s->iterable);
		stmt_free(s->body);
		for (size_t i = 0; i < s->n_items; i++)
			stmt_free(s->items[i]);
		xfree(s->items);
		xfree(s->set_name);
		xfree(s->set_attr);
		expr_free(s->set_val);
		xfree(s->macro_name);
		macro_params_free(s->macro_params);
		stmt_free(s->macro_body);
		xfree(s);
		s = next;
	}
}

void jinja_program_free(jinja_program *prog) {
	if (!prog)
		return;
	stmt_free(prog);
}

static jinja_value *scope_lookup(scope *sc, const char *name) {
	for (scope *s = sc; s; s = s->parent)
		for (scope_entry *e = s->entries; e; e = e->next)
			if (!strcmp(e->name, name))
				return e->val;
	return NULL;
}

static void scope_assign(scope *sc, const char *name, jinja_value *val) {
	for (scope_entry *e = sc->entries; e; e = e->next) {
		if (!strcmp(e->name, name)) {
			e->val = val;
			return;
		}
	}
	scope_entry *e = xmalloc(sizeof(*e));
	e->name		   = xstrdup(name);
	e->val		   = val;
	e->next		   = sc->entries;
	sc->entries	   = e;
}

static void scope_free_entries(scope *sc) {
	scope_entry *e = sc->entries;
	while (e) {
		scope_entry *next = e->next;
		xfree(e->name);
		xfree(e);
		e = next;
	}
}

static void everr(eval_ctx *ctx, const char *msg) {
	if (!ctx->failed)
		snprintf(ctx->errbuf, ctx->errbuf_len, "render error: %s", msg);
	ctx->failed = 1;
}

static void bind_one_param(scope *call_sc, macro_param *mp, expr_arg *args, expr_arg **cur_pos,
						   eval_ctx *ctx) {
	jinja_value *bound = NULL;
	int			 found = 0;
	for (expr_arg *a = args; a; a = a->next) {
		if (a->name && !strcmp(a->name, mp->name)) {
			bound = eval_expr(ctx, a->val);
			found = 1;
			break;
		}
	}
	if (!found && *cur_pos && !(*cur_pos)->name) {
		bound = eval_expr(ctx, (*cur_pos)->val);
		found = 1;
		do {
			*cur_pos = (*cur_pos)->next;
		} while (*cur_pos && (*cur_pos)->name);
	}
	if (!found && mp->default_val)
		bound = eval_expr(ctx, mp->default_val);
	if (!found && !mp->default_val)
		bound = jinja_none();
	scope_assign(call_sc, mp->name, bound);
}

static jinja_value *call_macro(eval_ctx *ctx, jinja_value *macro_val, expr_arg *args) {
	stmt_node *def = macro_val->as.macro;
	if (ctx->call_depth > 200) {
		everr(ctx, "macro recursion too deep");
		return jinja_string("");
	}
	scope call_sc;
	call_sc.entries = NULL;
	call_sc.parent	= ctx->sc;

	macro_param *mp		 = def->macro_params;
	expr_arg	*cur_pos = args;
	while (cur_pos && cur_pos->name)
		cur_pos = cur_pos->next;

	for (; mp; mp = mp->next)
		bind_one_param(&call_sc, mp, args, &cur_pos, ctx);

	scope *saved = ctx->sc;
	ctx->sc		 = &call_sc;
	ctx->call_depth++;
	str_builder sb;
	sb_init(&sb);
	exec_stmts(ctx, def->macro_body, &sb);
	ctx->call_depth--;
	ctx->sc = saved;
	scope_free_entries(&call_sc);

	jinja_value *out = jinja_string_take(sb_finish(&sb));
	return out;
}

static int dictsort_cmp(const void *a, const void *b) {
	const jinja_dict_entry *ea = *(const jinja_dict_entry *const *)a;
	const jinja_dict_entry *eb = *(const jinja_dict_entry *const *)b;
	return strcmp(ea->key, eb->key);
}

static jinja_value *dictsort_value(const jinja_value *base) {
	jinja_value *out = jinja_list();
	if (!base || base->type != JV_DICT)
		return out;
	size_t n = 0;
	for (jinja_dict_entry *e = base->as.dict; e; e = e->next)
		n++;
	jinja_dict_entry **arr = xmalloc(n * sizeof(*arr));
	size_t			   i   = 0;
	for (jinja_dict_entry *e = base->as.dict; e; e = e->next)
		arr[i++] = e;
	qsort(arr, n, sizeof(*arr), dictsort_cmp);
	for (i = 0; i < n; i++) {
		jinja_value *pair = jinja_list();
		jinja_list_append(pair, jinja_string(arr[i]->key));
		jinja_list_append(pair, arr[i]->val);
		jinja_list_append(out, pair);
	}
	xfree(arr);
	return out;
}

static void json_append_str(str_builder *sb, const char *s) {
	sb_putb(sb, "\"", 1);
	json_escape_append(sb, s, strlen(s));
	sb_putb(sb, "\"", 1);
}

static void json_newline(str_builder *sb, int indent, int level) {
	static const char spaces[] = "                                                                ";
	sb_putb(sb, "\n", 1);
	int n = indent * level;
	while (n > 0) {
		int chunk = n < (int)sizeof(spaces) - 1 ? n : (int)sizeof(spaces) - 1;
		sb_putb(sb, spaces, (size_t)chunk);
		n -= chunk;
	}
}

static void json_to_json(str_builder *sb, const jinja_value *v, int indent, int level) {
	if (!v) {
		sb_puts(sb, "null");
		return;
	}
	switch (v->type) {
	case JV_NONE:
		sb_puts(sb, "null");
		break;
	case JV_BOOL:
		sb_puts(sb, v->as.b ? "true" : "false");
		break;
	case JV_INT:
		sb_puts(sb, jinja_int_text(v));
		break;
	case JV_FLOAT:
		sb_puts(sb, isfinite(v->as.floating.value) ? v->as.floating.text : "null");
		break;
	case JV_STRING:
		json_append_str(sb, v->as.s);
		break;
	case JV_DICT: {
		if (!v->as.dict) {
			sb_puts(sb, "{}");
			break;
		}
		sb_putb(sb, "{", 1);
		int first = 1;
		for (jinja_dict_entry *e = v->as.dict; e; e = e->next) {
			if (!first)
				sb_puts(sb, indent > 0 ? "," : ", ");
			first = 0;
			if (indent > 0)
				json_newline(sb, indent, level + 1);
			json_append_str(sb, e->key);
			sb_puts(sb, ": ");
			json_to_json(sb, e->val, indent, level + 1);
		}
		if (indent > 0)
			json_newline(sb, indent, level);
		sb_putb(sb, "}", 1);
		break;
	}
	case JV_LIST: {
		if (v->as.list.n == 0) {
			sb_puts(sb, "[]");
			break;
		}
		sb_putb(sb, "[", 1);
		for (size_t i = 0; i < v->as.list.n; i++) {
			if (i)
				sb_puts(sb, indent > 0 ? "," : ", ");
			if (indent > 0)
				json_newline(sb, indent, level + 1);
			json_to_json(sb, v->as.list.items[i], indent, level + 1);
		}
		if (indent > 0)
			json_newline(sb, indent, level);
		sb_putb(sb, "]", 1);
		break;
	}
	case JV_MACRO:
		json_append_str(sb, value_as_cstr(v));
		break;
	}
}

static char *trim_dup(const char *s, int left, int right) {
	if (left)
		while (*s && isspace((unsigned char)*s))
			s++;
	char  *dup = xstrdup(s);
	size_t n   = strlen(dup);
	if (right)
		while (n > 0 && isspace((unsigned char)dup[n - 1]))
			dup[--n] = '\0';
	return dup;
}

static jinja_value *filter_trim(eval_ctx *ctx, jinja_value *base, expr_arg *args) {
	(void)ctx;
	(void)args;
	char *dup = trim_dup(value_as_cstr(base), 1, 1);
	return jinja_string_take(dup);
}

static jinja_value *filter_default(eval_ctx *ctx, jinja_value *base, expr_arg *args) {
	if (truthy(base))
		return base;
	return args ? eval_expr(ctx, args->val) : jinja_string("");
}

static jinja_value *filter_length(eval_ctx *ctx, jinja_value *base, expr_arg *args) {
	(void)ctx;
	(void)args;
	size_t n = 0;
	if (base && base->type == JV_LIST)
		n = base->as.list.n;
	else if (base && base->type == JV_STRING)
		n = strlen(base->as.s);
	return jinja_int((int64_t)n);
}

static jinja_value *filter_upper(eval_ctx *ctx, jinja_value *base, expr_arg *args) {
	(void)ctx;
	(void)args;
	char *dup = xstrdup(value_as_cstr(base));
	for (char *c = dup; *c; c++)
		*c = toupper((unsigned char)*c);
	return jinja_string_take(dup);
}

static jinja_value *filter_capitalize(eval_ctx *ctx, jinja_value *base, expr_arg *args) {
	(void)ctx;
	(void)args;
	char *dup = xstrdup(value_as_cstr(base));
	if (dup[0])
		dup[0] = toupper((unsigned char)dup[0]);
	for (char *c = dup + 1; *c; c++)
		*c = tolower((unsigned char)*c);
	return jinja_string_take(dup);
}

static jinja_value *filter_replace(eval_ctx *ctx, jinja_value *base, expr_arg *args) {
	const char *old_s = args ? value_as_cstr(eval_expr(ctx, args->val)) : "";
	const char *new_s = args && args->next ? value_as_cstr(eval_expr(ctx, args->next->val)) : "";
	const char *str	  = value_as_cstr(base);
	str_builder sb;
	sb_init(&sb);
	str_replace_all(&sb, str, old_s, new_s);
	return jinja_string_take(sb_finish(&sb));
}

static jinja_value *filter_lower(eval_ctx *ctx, jinja_value *base, expr_arg *args) {
	(void)ctx;
	(void)args;
	char *dup = xstrdup(value_as_cstr(base));
	for (char *c = dup; *c; c++)
		*c = tolower((unsigned char)*c);
	return jinja_string_take(dup);
}

static jinja_value *filter_dictsort(eval_ctx *ctx, jinja_value *base, expr_arg *args) {
	(void)ctx;
	(void)args;
	return dictsort_value(base);
}

static const jinja_value *sort_key(const jinja_value *v, const char *attr) {
	if (attr && attr[0] && v && v->type == JV_DICT)
		return dict_get(v, attr);
	return v;
}

static int sort_key_cmp(const jinja_value *a, const jinja_value *b, const char *attr) {
	a = sort_key(a, attr);
	b = sort_key(b, attr);
	if (a && b && a->type == JV_INT && b->type == JV_INT)
		return (a->as.integer.value > b->as.integer.value) -
			   (a->as.integer.value < b->as.integer.value);
	if (a && b && a->type == JV_FLOAT && b->type == JV_FLOAT)
		return (a->as.floating.value > b->as.floating.value) -
			   (a->as.floating.value < b->as.floating.value);
	return strcmp(value_as_cstr(a), value_as_cstr(b));
}

typedef struct {
	jinja_value *item;
	size_t		 index;
	const char	*attr;
} sort_item;

static int sort_item_cmp(const void *a, const void *b) {
	const sort_item *ia = a;
	const sort_item *ib = b;
	int				 c	= sort_key_cmp(ia->item, ib->item, ia->attr);
	if (c)
		return c;
	return (ia->index > ib->index) - (ia->index < ib->index);
}

static jinja_value *filter_sort(eval_ctx *ctx, jinja_value *base, expr_arg *args) {
	const char *attr = "";
	for (expr_arg *a = args; a; a = a->next)
		if (a->name && !strcmp(a->name, "attribute"))
			attr = value_as_cstr(eval_expr(ctx, a->val));
	if (!base || base->type != JV_LIST)
		return base;
	size_t n = base->as.list.n;
	if (n < 2)
		return base;
	sort_item *items = xmalloc(n * sizeof(*items));
	for (size_t i = 0; i < n; i++)
		items[i] = (sort_item){base->as.list.items[i], i, attr};
	qsort(items, n, sizeof(*items), sort_item_cmp);
	for (size_t i = 0; i < n; i++)
		base->as.list.items[i] = items[i].item;
	xfree(items);
	return base;
}

static jinja_value *filter_int(eval_ctx *ctx, jinja_value *base, expr_arg *args) {
	(void)ctx;
	(void)args;
	return jinja_int(base && base->type == JV_INT ? base->as.integer.value
												  : strtoll(value_as_cstr(base), NULL, 10));
}

static jinja_value *filter_first(eval_ctx *ctx, jinja_value *base, expr_arg *args) {
	(void)ctx;
	(void)args;
	if (base && base->type == JV_LIST && base->as.list.n > 0)
		return base->as.list.items[0];
	return jinja_none();
}

static jinja_value *filter_last(eval_ctx *ctx, jinja_value *base, expr_arg *args) {
	(void)ctx;
	(void)args;
	if (base && base->type == JV_LIST && base->as.list.n > 0)
		return base->as.list.items[base->as.list.n - 1];
	return jinja_none();
}

static jinja_value *filter_join(eval_ctx *ctx, jinja_value *base, expr_arg *args) {
	const char *sep = args ? value_as_cstr(eval_expr(ctx, args->val)) : "";
	str_builder sb;
	sb_init(&sb);
	if (base && base->type == JV_LIST) {
		for (size_t i = 0; i < base->as.list.n; i++) {
			if (i)
				sb_puts(&sb, sep);
			sb_puts(&sb, value_as_cstr(base->as.list.items[i]));
		}
	}
	return jinja_string_take(sb_finish(&sb));
}

static jinja_value *filter_tojson(eval_ctx *ctx, jinja_value *base, expr_arg *args) {
	int indent = 0;
	for (expr_arg *a = args; a; a = a->next) {
		if (a->name && !strcmp(a->name, "indent")) {
			jinja_value *iv = eval_expr(ctx, a->val);
			if (iv && iv->type == JV_INT)
				indent = (int)iv->as.integer.value;
		}
	}
	str_builder sb;
	sb_init(&sb);
	json_to_json(&sb, base, indent, 0);
	return jinja_string_take(sb_finish(&sb));
}

static jinja_value *filter_passthrough(eval_ctx *ctx, jinja_value *base, expr_arg *args) {
	(void)ctx;
	(void)args;
	return base;
}

static jinja_value *filter_string(eval_ctx *ctx, jinja_value *base, expr_arg *args) {
	(void)ctx;
	(void)args;
	return jinja_string(value_as_cstr(base));
}

static jinja_value *filter_items(eval_ctx *ctx, jinja_value *base, expr_arg *args) {
	(void)ctx;
	(void)args;
	jinja_value *out = jinja_list();
	if (base && base->type == JV_DICT) {
		for (jinja_dict_entry *en = base->as.dict; en; en = en->next) {
			jinja_value *pair = jinja_list();
			jinja_list_append(pair, jinja_string(en->key));
			jinja_list_append(pair, en->val);
			jinja_list_append(out, pair);
		}
	}
	return out;
}

static jinja_value *filter_map(eval_ctx *ctx, jinja_value *base, expr_arg *args) {
	const char	   *fname	= args ? value_as_cstr(eval_expr(ctx, args->val)) : "";
	jinja_filter_fn item_fn = lookup_filter(fname);
	jinja_value	   *out		= jinja_list();
	if (base && base->type == JV_LIST) {
		for (size_t i = 0; i < base->as.list.n; i++) {
			jinja_value *item = base->as.list.items[i];
			jinja_list_append(out, item_fn ? item_fn(ctx, item, NULL) : item);
		}
	}
	return out;
}

static const struct {
	const char	   *name;
	jinja_filter_fn fn;
} k_filter_table[] = {
	{"trim", filter_trim},		  {"default", filter_default},		 {"length", filter_length},
	{"upper", filter_upper},	  {"capitalize", filter_capitalize}, {"replace", filter_replace},
	{"lower", filter_lower},	  {"dictsort", filter_dictsort},	 {"sort", filter_sort},
	{"int", filter_int},		  {"first", filter_first},			 {"last", filter_last},
	{"join", filter_join},		  {"tojson", filter_tojson},		 {"list", filter_passthrough},
	{"safe", filter_passthrough}, {"string", filter_string},		 {"items", filter_items},
	{"map", filter_map},
};

static int test_name_supported(const char *name) {
	return list_has(k_test_names, name);
}

static jinja_filter_fn lookup_filter(const char *name) {
	if (!name)
		return NULL;
	for (size_t i = 0; i < sizeof(k_filter_table) / sizeof(k_filter_table[0]); i++) {
		if (!strcmp(name, k_filter_table[i].name))
			return k_filter_table[i].fn;
	}
	return NULL;
}

static int filter_name_supported(const char *name) {
	return lookup_filter(name) != NULL;
}

static jinja_value *eval_filter(eval_ctx *ctx, expr_node *e) {
	jinja_value	   *base = eval_expr(ctx, e->a);
	jinja_filter_fn fn	 = lookup_filter(e->str);
	if (fn)
		return fn(ctx, base, e->args);
	return base;
}

static jinja_value *method_get(eval_ctx *ctx, jinja_value *base, expr_arg *args, const char *name) {
	(void)name;
	const char	*key = args ? value_as_cstr(eval_expr(ctx, args->val)) : "";
	jinja_value *v	 = dict_get(base, key);
	if (v)
		return v;
	if (args && args->next)
		return eval_expr(ctx, args->next->val);
	return jinja_none();
}

static jinja_value *method_split(eval_ctx *ctx, jinja_value *base, expr_arg *args,
								 const char *name) {
	(void)ctx;
	(void)name;
	const char	*sep = args ? value_as_cstr(eval_expr(ctx, args->val)) : NULL;
	const char	*s	 = value_as_cstr(base);
	jinja_value *out = jinja_list();
	if (!sep || !*sep) {
		jinja_list_append(out, jinja_string(s));
		return out;
	}
	size_t		seplen = strlen(sep);
	const char *cursor = s;
	for (;;) {
		const char *hit = strstr(cursor, sep);
		if (!hit) {
			jinja_list_append(out, jinja_string(cursor));
			break;
		}
		size_t partlen = (size_t)(hit - cursor);
		jinja_list_append(out, jinja_string_n(cursor, partlen));
		cursor = hit + seplen;
	}
	return out;
}

static jinja_value *method_strip(eval_ctx *ctx, jinja_value *base, expr_arg *args,
								 const char *name) {
	(void)ctx;
	(void)args;
	int	  left	= strcmp(name, "rstrip") != 0;
	int	  right = strcmp(name, "lstrip") != 0;
	char *dup	= trim_dup(value_as_cstr(base), left, right);
	return jinja_string_take(dup);
}

static jinja_value *method_startswith(eval_ctx *ctx, jinja_value *base, expr_arg *args,
									  const char *name) {
	const char *prefix = args ? value_as_cstr(eval_expr(ctx, args->val)) : "";
	const char *s	   = value_as_cstr(base);
	size_t		n	   = strlen(prefix);
	int res = !strcmp(name, "startswith") ? !strncmp(s, prefix, n)
										  : (strlen(s) >= n && !strcmp(s + strlen(s) - n, prefix));
	return jinja_bool(res);
}

static jinja_value *method_filter_alias(eval_ctx *ctx, jinja_value *base, expr_arg *args,
										const char *name) {
	jinja_filter_fn fn = lookup_filter(name);
	if (fn)
		return fn(ctx, base, args);
	return base;
}

static const struct {
	const char	   *name;
	jinja_method_fn fn;
} k_method_table[] = {
	{"get", method_get},
	{"split", method_split},
	{"replace", method_filter_alias},
	{"strip", method_strip},
	{"lstrip", method_strip},
	{"rstrip", method_strip},
	{"trim", method_strip},
	{"items", method_filter_alias},
	{"join", method_filter_alias},
	{"lower", method_filter_alias},
	{"upper", method_filter_alias},
	{"capitalize", method_filter_alias},
	{"startswith", method_startswith},
	{"endswith", method_startswith},
};

static jinja_method_fn lookup_method(const char *name) {
	if (!name)
		return NULL;
	for (size_t i = 0; i < sizeof(k_method_table) / sizeof(k_method_table[0]); i++) {
		if (!strcmp(name, k_method_table[i].name))
			return k_method_table[i].fn;
	}
	return NULL;
}

static int method_name_supported(const char *name) {
	return lookup_method(name) != NULL;
}

static jinja_value *eval_methodcall(eval_ctx *ctx, expr_node *e) {
	jinja_value	   *base = eval_expr(ctx, e->a);
	jinja_method_fn fn	 = lookup_method(e->str);
	if (fn)
		return fn(ctx, base, e->args, e->str);
	everr(ctx, "unsupported method call");
	return jinja_none();
}

static int is_numeric(const jinja_value *v) {
	return v && (v->type == JV_INT || v->type == JV_FLOAT);
}

static long double numeric_value(const jinja_value *v) {
	return v->type == JV_INT ? (long double)v->as.integer.value : (long double)v->as.floating.value;
}

static int scalar_equal(const jinja_value *a, const jinja_value *b) {
	if (!a || !b)
		return a == b;
	if (is_numeric(a) && is_numeric(b))
		return numeric_value(a) == numeric_value(b);
	return a->type == b->type && !strcmp(value_as_cstr(a), value_as_cstr(b));
}

static jinja_value *eval_binop(eval_ctx *ctx, expr_node *e) {
	if (!strcmp(e->op, "and") || !strcmp(e->op, "or")) {
		jinja_value *left = eval_expr(ctx, e->a);
		if (truthy(left) == (!strcmp(e->op, "or")))
			return left;
		return eval_expr(ctx, e->b);
	}
	if (!strcmp(e->op, "+")) {
		jinja_value *a	= eval_expr(ctx, e->a);
		jinja_value *b	= eval_expr(ctx, e->b);
		const char	*as = value_as_cstr(a);
		const char	*bs = value_as_cstr(b);
		if (is_numeric(a) && is_numeric(b)) {
			if (a->type == JV_INT && b->type == JV_INT) {
				int64_t sum;
				if (!__builtin_add_overflow(a->as.integer.value, b->as.integer.value, &sum))
					return jinja_int(sum);
			}
			return jinja_float((double)(numeric_value(a) + numeric_value(b)));
		}
		if (a && b && a->type == JV_LIST && b->type == JV_LIST) {
			jinja_value *out = jinja_list();
			for (size_t i = 0; i < a->as.list.n; i++)
				jinja_list_append(out, a->as.list.items[i]);
			for (size_t i = 0; i < b->as.list.n; i++)
				jinja_list_append(out, b->as.list.items[i]);
			return out;
		}
		str_builder sb;
		sb_init(&sb);
		sb_puts(&sb, as);
		sb_puts(&sb, bs);
		return jinja_string_take(sb_finish(&sb));
	}
	if (!strcmp(e->op, "-")) {
		jinja_value *a = eval_expr(ctx, e->a);
		jinja_value *b = eval_expr(ctx, e->b);
		if (is_numeric(a) && is_numeric(b)) {
			if (a->type == JV_INT && b->type == JV_INT) {
				int64_t difference;
				if (!__builtin_sub_overflow(a->as.integer.value, b->as.integer.value, &difference))
					return jinja_int(difference);
			}
			return jinja_float((double)(numeric_value(a) - numeric_value(b)));
		}
		long la = atol(value_as_cstr(a));
		long lb = atol(value_as_cstr(b));
		char buf[32];
		snprintf(buf, sizeof(buf), "%ld", la - lb);
		return jinja_string(buf);
	}
	if (!strcmp(e->op, "==") || !strcmp(e->op, "!=")) {
		jinja_value *a	= eval_expr(ctx, e->a);
		jinja_value *b	= eval_expr(ctx, e->b);
		int			 eq = scalar_equal(a, b);
		return jinja_bool(!strcmp(e->op, "==") ? eq : !eq);
	}
	if (!strcmp(e->op, ">") || !strcmp(e->op, "<") || !strcmp(e->op, ">=") ||
		!strcmp(e->op, "<=")) {
		jinja_value *a	= eval_expr(ctx, e->a);
		jinja_value *b	= eval_expr(ctx, e->b);
		long double	 la = is_numeric(a) ? numeric_value(a) : atol(value_as_cstr(a));
		long double	 lb = is_numeric(b) ? numeric_value(b) : atol(value_as_cstr(b));
		int			 r;
		if (!strcmp(e->op, ">"))
			r = la > lb;
		else if (!strcmp(e->op, "<"))
			r = la < lb;
		else if (!strcmp(e->op, ">="))
			r = la >= lb;
		else
			r = la <= lb;
		return jinja_bool(r);
	}
	if (!strcmp(e->op, "in")) {
		jinja_value *needle = eval_expr(ctx, e->a);
		jinja_value *hay	= eval_expr(ctx, e->b);
		if (hay && hay->type == JV_DICT) {
			const char *needle_s = value_as_cstr(needle);
			for (jinja_dict_entry *en = hay->as.dict; en; en = en->next)
				if (!strcmp(en->key, needle_s))
					return jinja_bool(1);
			return jinja_bool(0);
		}
		if (hay && hay->type == JV_LIST) {
			for (size_t i = 0; i < hay->as.list.n; i++)
				if (scalar_equal(hay->as.list.items[i], needle))
					return jinja_bool(1);
			return jinja_bool(0);
		}
		return jinja_bool(strstr(value_as_cstr(hay), value_as_cstr(needle)) != NULL);
	}
	everr(ctx, "unsupported operator");
	return jinja_none();
}

static jinja_value *eval_expr(eval_ctx *ctx, expr_node *e) {
	if (ctx->failed || !e)
		return jinja_none();
	switch (e->kind) {
	case EX_STRING:
		if (!e->cached_string) {
			jinja_persistent_begin();
			e->cached_string = jinja_string(e->str);
			jinja_value_mark_persistent(e->cached_string);
			jinja_persistent_end();
		}
		return e->cached_string;
	case EX_NUMBER: {
		if (strchr(e->str, '.'))
			return jinja_float(strtod(e->str, NULL));
		errno		= 0;
		long long n = strtoll(e->str, NULL, 10);
		return errno == ERANGE ? jinja_float(strtod(e->str, NULL)) : jinja_int(n);
	}
	case EX_IDENT: {
		static const struct {
			const char *name;
			int			kind;
		} kw[] = {{"true", 1}, {"True", 1}, {"false", 0}, {"False", 0},
				  {"none", 2}, {"None", 2}, {NULL, 0}};
		for (int i = 0; kw[i].name; i++) {
			if (!strcmp(e->str, kw[i].name)) {
				if (kw[i].kind == 1)
					return jinja_bool(1);
				if (kw[i].kind == 0)
					return jinja_bool(0);
				return jinja_none();
			}
		}
		jinja_value *v = scope_lookup(ctx->sc, e->str);
		return v ? v : jinja_none();
	}
	case EX_LIST: {
		jinja_value *out = jinja_list();
		for (size_t i = 0; i < e->n_items; i++)
			jinja_list_append(out, eval_expr(ctx, e->items[i]));
		return out;
	}
	case EX_DICT: {
		jinja_value *out = jinja_dict();
		for (size_t i = 0; i < e->n_dict; i++) {
			jinja_value *key = eval_expr(ctx, e->dict_keys[i]);
			const char	*ks	 = (key && key->type == JV_STRING) ? key->as.s : NULL;
			jinja_value *val = eval_expr(ctx, e->dict_vals[i]);
			if (ks)
				jinja_dict_set(out, ks, val);
		}
		return out;
	}
	case EX_TERNARY: {
		if (truthy(eval_expr(ctx, e->c)))
			return eval_expr(ctx, e->a);
		return e->b ? eval_expr(ctx, e->b) : jinja_none();
	}
	case EX_ATTR: {
		jinja_value *base = eval_expr(ctx, e->a);
		if (base && base->type == JV_LIST && e->str[0] &&
			e->str[strspn(e->str, "0123456789")] == '\0') {
			long idx = atol(e->str);
			long n	 = (long)base->as.list.n;
			if (idx < 0)
				idx += n;
			if (idx < 0 || idx >= n)
				return jinja_none();
			return base->as.list.items[idx];
		}
		jinja_value *v = dict_get(base, e->str);
		return v ? v : jinja_none();
	}
	case EX_INDEX: {
		jinja_value *base = eval_expr(ctx, e->a);
		long		 idx  = atol(e->str);
		if (!base || base->type != JV_LIST || idx < 0 || (size_t)idx >= base->as.list.n)
			return jinja_none();
		return base->as.list.items[idx];
	}
	case EX_SLICE: {
		jinja_value *base = eval_expr(ctx, e->a);
		if (!base)
			return jinja_none();
		long n;
		if (base->type == JV_STRING)
			n = (long)strlen(base->as.s);
		else if (base->type == JV_LIST)
			n = (long)base->as.list.n;
		else
			return jinja_none();

		long step = 1;
		if (e->step)
			step = atol(value_as_cstr(eval_expr(ctx, e->step)));
		if (step == 0)
			step = 1;

		long start = step > 0 ? 0 : n - 1;
		long end   = step > 0 ? n : -1;
		if (e->b) {
			start = atol(value_as_cstr(eval_expr(ctx, e->b)));
			if (start < 0)
				start += n;
			start = start < 0 ? (step > 0 ? 0 : -1) : (start > n ? n : start);
			if (step < 0 && start >= n)
				start = n - 1;
		}
		if (e->c) {
			end = atol(value_as_cstr(eval_expr(ctx, e->c)));
			if (end < 0)
				end += n;
			if (step > 0)
				end = end < 0 ? 0 : (end > n ? n : end);
			else
				end = end < -1 ? -1 : (end >= n ? n - 1 : end);
		}

		jinja_value *out  = base->type == JV_STRING ? NULL : jinja_list();
		size_t		 cap  = base->type == JV_STRING ? (size_t)(n > 0 ? n : 0) + 1 : 0;
		char		*sbuf = base->type == JV_STRING ? xmalloc(cap) : NULL;
		size_t		 slen = 0;
		if (step > 0) {
			for (long i = start; i < end; i += step) {
				if (base->type == JV_STRING)
					sbuf[slen++] = base->as.s[i];
				else
					jinja_list_append(out, base->as.list.items[i]);
			}
		} else {
			for (long i = start; i > end; i += step) {
				if (base->type == JV_STRING)
					sbuf[slen++] = base->as.s[i];
				else
					jinja_list_append(out, base->as.list.items[i]);
			}
		}
		if (base->type == JV_STRING) {
			sbuf[slen]		 = '\0';
			jinja_value *res = jinja_string_n(sbuf, slen);
			xfree(sbuf);
			return res;
		}
		return out;
	}
	case EX_DYNINDEX: {
		jinja_value *base = eval_expr(ctx, e->a);
		jinja_value *key  = eval_expr(ctx, e->b);
		if (base && base->type == JV_STRING) {
			long idx = atol(value_as_cstr(key));
			long n	 = (long)strlen(base->as.s);
			if (idx < 0)
				idx += n;
			if (idx < 0 || idx >= n)
				return jinja_none();
			return jinja_string_n(base->as.s + idx, 1);
		}
		if (base && base->type == JV_LIST) {
			long idx = atol(value_as_cstr(key));
			long n	 = (long)base->as.list.n;
			if (idx < 0)
				idx += n;
			if (idx < 0 || idx >= n)
				return jinja_none();
			return base->as.list.items[idx];
		}
		if (base && base->type == JV_DICT) {
			jinja_value *v = dict_get(base, value_as_cstr(key));
			return v ? v : jinja_none();
		}
		return jinja_none();
	}
	case EX_NOT:
		return jinja_bool(!truthy(eval_expr(ctx, e->a)));
	case EX_CALL: {
		if (!strcmp(e->str, "raise_exception")) {
			everr(ctx, "template raised an exception");
			return jinja_none();
		}
		if (!strcmp(e->str, "namespace")) {
			jinja_value *out = jinja_dict();
			for (expr_arg *a = e->args; a; a = a->next)
				if (a->name)
					jinja_dict_set(out, a->name, eval_expr(ctx, a->val));
			return out;
		}
		if (!strcmp(e->str, "range")) {
			long	  lo = 0, hi = 0;
			expr_arg *a0 = e->args;
			expr_arg *a1 = a0 ? a0->next : NULL;
			if (a0 && a1) {
				lo = atol(value_as_cstr(eval_expr(ctx, a0->val)));
				hi = atol(value_as_cstr(eval_expr(ctx, a1->val)));
			} else if (a0) {
				hi = atol(value_as_cstr(eval_expr(ctx, a0->val)));
			}
			long	  step = 1;
			expr_arg *a2   = a1 ? a1->next : NULL;
			if (a2)
				step = atol(value_as_cstr(eval_expr(ctx, a2->val)));
			jinja_value *out  = jinja_list();
			long		 span = step > 0 ? hi - lo : lo - hi;
			if (step != 0 && span > 0) {
				long count = (span + (step > 0 ? step : -step) - 1) / (step > 0 ? step : -step);
				if (count > JINJA_MAX_RANGE_ELEMS) {
					char buf[128];
					snprintf(buf, sizeof(buf), "range() exceeds %d elements",
							 JINJA_MAX_RANGE_ELEMS);
					everr(ctx, buf);
					return out;
				}
			}
			if (step > 0)
				for (long i = lo; i < hi; i += step)
					jinja_list_append(out, jinja_int(i));
			else if (step < 0)
				for (long i = lo; i > hi; i += step)
					jinja_list_append(out, jinja_int(i));
			return out;
		}
		if (!strcmp(e->str, "strftime_now")) {
			const char *fmt = e->args ? value_as_cstr(eval_expr(ctx, e->args->val)) : "%d %b %Y";
			time_t		now = time(NULL) + g_jinja_time_shift;
			struct tm	tm;
			localtime_r(&now, &tm);
			char buf[128];
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-nonliteral"
			strftime(buf, sizeof(buf), fmt, &tm);
#pragma GCC diagnostic pop
			return jinja_string(buf);
		}
		jinja_value *macro = scope_lookup(ctx->sc, e->str);
		if (macro && macro->type == JV_MACRO)
			return call_macro(ctx, macro, e->args);
		return jinja_none();
	}
	case EX_METHODCALL:
		return eval_methodcall(ctx, e);
	case EX_ISDEFINED: {
		jinja_value *v	  = eval_expr(ctx, e->a);
		const char	*test = e->str ? e->str : "defined";
		if (!strcmp(test, "none") || !strcmp(test, "Null") || !strcmp(test, "null")) {
			int is_none = !v || v->type == JV_NONE;
			return jinja_bool(is_none);
		}
		if (!strcmp(test, "undefined") || !strcmp(test, "defined")) {
			int is_none = !v || v->type == JV_NONE;
			return jinja_bool(!strcmp(test, "undefined") ? is_none : !is_none);
		}
		if (!strcmp(test, "string"))
			return jinja_bool(v && v->type == JV_STRING);
		if (!strcmp(test, "mapping") || !strcmp(test, "dict"))
			return jinja_bool(v && v->type == JV_DICT);
		if (!strcmp(test, "iterable"))
			return jinja_bool(v && (v->type == JV_LIST || v->type == JV_STRING));
		if (!strcmp(test, "number"))
			return jinja_bool(v && (v->type == JV_INT || v->type == JV_FLOAT));
		if (!strcmp(test, "integer"))
			return jinja_bool(v && v->type == JV_INT);
		if (!strcmp(test, "float"))
			return jinja_bool(v && v->type == JV_FLOAT);
		if (!strcmp(test, "sequence"))
			return jinja_bool(v && v->type == JV_LIST);
		if (!strcmp(test, "boolean"))
			return jinja_bool(v && v->type == JV_BOOL);
		if (!strcmp(test, "true"))
			return jinja_bool(v && v->type == JV_BOOL && v->as.b);
		if (!strcmp(test, "false"))
			return jinja_bool(v && v->type == JV_BOOL && !v->as.b);
		everr(ctx, "unsupported test");
		return jinja_none();
	}
	case EX_FILTER:
		return eval_filter(ctx, e);
	case EX_BINOP:
		return eval_binop(ctx, e);
	}
	return jinja_none();
}

static void exec_stmt(eval_ctx *ctx, stmt_node *s, str_builder *out) {
	if (ctx->failed)
		return;
	switch (s->kind) {
	case ST_TEXT:
		sb_puts(out, s->text);
		return;
	case ST_OUTPUT: {
		jinja_value *v = eval_expr(ctx, s->expr);
		sb_puts(out, value_as_cstr(v));
		return;
	}
	case ST_IF:
		if (truthy(eval_expr(ctx, s->cond)))
			exec_stmts(ctx, s->then_body, out);
		else if (s->else_body)
			exec_stmts(ctx, s->else_body, out);
		return;
	case ST_FOR: {
		jinja_value *iter = eval_expr(ctx, s->iterable);
		if (!iter || iter->type == JV_NONE) {
			return;
		}
		if (iter->type != JV_LIST && iter->type != JV_DICT && iter->type != JV_STRING) {
			everr(ctx, "for loop over non-list");
			return;
		}

		jinja_value **items	   = NULL;
		size_t		  n		   = 0;
		jinja_value	 *key_list = NULL;
		if (iter->type == JV_LIST) {
			items = iter->as.list.items;
			n	  = iter->as.list.n;
		} else if (iter->type == JV_DICT) {
			size_t dict_n = 0;
			for (jinja_dict_entry *en = iter->as.dict; en; en = en->next)
				dict_n++;
			key_list = jinja_list();
			for (jinja_dict_entry *en = iter->as.dict; en; en = en->next)
				jinja_list_append(key_list, jinja_string(en->key));
			items = key_list->as.list.items;
			n	  = dict_n;
		} else {
			size_t slen = strlen(iter->as.s);
			key_list	= jinja_list();
			for (size_t k = 0; k < slen; k++) {
				char buf[2];
				buf[0] = iter->as.s[k];
				buf[1] = '\0';
				jinja_list_append(key_list, jinja_string(buf));
			}
			items = key_list->as.list.items;
			n	  = slen;
		}

		scope loop_sc;
		loop_sc.entries = NULL;
		loop_sc.parent	= ctx->sc;

		jinja_value *loop_obj = jinja_dict();
		jinja_dict_set(loop_obj, "index0", jinja_int(0));
		jinja_dict_set(loop_obj, "index", jinja_int(1));
		jinja_dict_set(loop_obj, "first", jinja_bool(1));
		jinja_dict_set(loop_obj, "last", jinja_bool(0));
		jinja_dict_set(loop_obj, "previtem", jinja_none());
		jinja_dict_set(loop_obj, "nextitem", jinja_none());
		scope_assign(&loop_sc, "loop", loop_obj);

		jinja_dict_entry *le_index0	 = jinja_dict_find(loop_obj, "index0");
		jinja_dict_entry *le_index	 = jinja_dict_find(loop_obj, "index");
		jinja_dict_entry *le_first	 = jinja_dict_find(loop_obj, "first");
		jinja_dict_entry *le_last	 = jinja_dict_find(loop_obj, "last");
		jinja_dict_entry *le_prev	 = jinja_dict_find(loop_obj, "previtem");
		jinja_dict_entry *le_next	 = jinja_dict_find(loop_obj, "nextitem");
		jinja_value		 *idx0_val	 = le_index0->val;
		jinja_value		 *idx_val	 = le_index->val;
		jinja_value		 *bool_true	 = jinja_bool(1);
		jinja_value		 *bool_false = jinja_bool(0);
		jinja_value		 *none_val	 = jinja_none();
		for (size_t i = 0; i < n && !ctx->failed; i++) {
			jinja_value *item = items[i];
			if (s->loop_var2 && item && item->type == JV_LIST && item->as.list.n >= 2) {
				scope_assign(&loop_sc, s->loop_var, item->as.list.items[0]);
				scope_assign(&loop_sc, s->loop_var2, item->as.list.items[1]);
			} else {
				scope_assign(&loop_sc, s->loop_var, item);
			}

			idx0_val->as.integer.value		= (int64_t)i;
			idx0_val->as.integer.text_ready = false;
			idx_val->as.integer.value		= (int64_t)(i + 1);
			idx_val->as.integer.text_ready	= false;
			le_first->val					= (i == 0) ? bool_true : bool_false;
			le_last->val					= (i == n - 1) ? bool_true : bool_false;
			le_prev->val					= (i > 0) ? items[i - 1] : none_val;
			le_next->val					= (i + 1 < n) ? items[i + 1] : none_val;

			scope *saved   = ctx->sc;
			ctx->sc		   = &loop_sc;
			ctx->break_hit = 0;
			exec_stmts(ctx, s->body, out);
			ctx->sc = saved;
			if (ctx->break_hit) {
				ctx->break_hit = 0;
				break;
			}
		}
		scope_free_entries(&loop_sc);
		return;
	}
	case ST_SET: {
		jinja_value *val;
		if (s->set_val) {
			val = eval_expr(ctx, s->set_val);
		} else {
			str_builder sb;
			sb_init(&sb);
			exec_stmts(ctx, s->body, &sb);
			val = jinja_string_take(sb_finish(&sb));
		}
		if (s->set_attr) {
			jinja_value *target = scope_lookup(ctx->sc, s->set_name);
			if (!target || target->type != JV_DICT) {
				everr(ctx, "set attribute on non-namespace value");
				return;
			}
			jinja_dict_set(target, s->set_attr, val);
		} else {
			scope_assign(ctx->sc, s->set_name, val);
		}
		return;
	}
	case ST_MACRO: {
		jinja_value *mval = xmalloc(sizeof(*mval));
		mval->type		  = JV_MACRO;
		mval->as.macro	  = s;
		arena_track(mval);
		scope_assign(ctx->sc, s->macro_name, mval);
		return;
	}
	case ST_LIST:
		for (size_t i = 0; i < s->n_items && !ctx->failed; i++)
			exec_stmt(ctx, s->items[i], out);
		return;
	case ST_GENERATION:
		exec_stmts(ctx, s->body, out);
		return;
	case ST_NOOP:
		return;
	case ST_BREAK:
		ctx->break_hit = 1;
		return;
	}
}

static void exec_stmts(eval_ctx *ctx, stmt_node *s, str_builder *out) {
	for (; s && !ctx->failed && !ctx->break_hit; s = s->next)
		exec_stmt(ctx, s, out);
}

status_code jinja_render(jinja_program *prog, jinja_value *globals, char **out, char *errbuf,
						 size_t errbuf_len) {
	jinja_arena	 arena = {0};
	jinja_arena *outer = g_render_arena;
	g_render_arena	   = &arena;

	scope global_sc;
	global_sc.entries = NULL;
	global_sc.parent  = NULL;
	if (globals && globals->type == JV_DICT) {
		for (jinja_dict_entry *e = globals->as.dict; e; e = e->next) {
			scope_entry *se	  = xmalloc(sizeof(*se));
			se->name		  = xstrdup(e->key);
			se->val			  = e->val;
			se->next		  = global_sc.entries;
			global_sc.entries = se;
		}
	}

	eval_ctx ctx;
	ctx.sc		   = &global_sc;
	ctx.errbuf	   = errbuf;
	ctx.errbuf_len = errbuf_len;
	ctx.failed	   = 0;
	ctx.call_depth = 0;
	ctx.break_hit  = 0;

	str_builder sb;
	sb_init(&sb);
	sb_reserve(&sb, 4096);
	exec_stmts(&ctx, prog, &sb);

	scope_free_entries(&global_sc);

	arena_free_all(&arena);
	g_render_arena = outer;

	if (ctx.failed) {
		sb_free(&sb);
		*out = NULL;
		return ERR_FORMAT;
	}

	*out = sb_finish(&sb);
	return OK;
}
