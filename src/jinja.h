#ifndef JINJA_H
#define JINJA_H

#include "common.h"

#include <time.h>

typedef enum {
	JV_NONE = 0,
	JV_BOOL,
	JV_INT,
	JV_FLOAT,
	JV_STRING,
	JV_DICT,
	JV_LIST,
	JV_MACRO,
} jinja_value_type;

typedef struct jinja_value		jinja_value;
typedef struct jinja_dict_entry jinja_dict_entry;
typedef struct stmt_node		stmt_node;

struct jinja_dict_entry {
	char			 *key;
	jinja_value		 *val;
	jinja_dict_entry *next;
	jinja_dict_entry *hnext;
};

struct jinja_value {
	jinja_value_type type;
	bool			 persistent;
	union {
		bool b;
		struct {
			int64_t value;
			char	text[32];
			bool	text_ready;
		} integer;
		struct {
			double value;
			char   text[64];
		} floating;
		char			 *s;
		jinja_dict_entry *dict;
		struct {
			jinja_value **items;
			uint32_t	  n;
			uint32_t	  cap;
		} list;
		stmt_node *macro;
	} as;
	jinja_dict_entry **dict_buckets;
	uint32_t		   dict_buckets_cap;
	uint32_t		   dict_n;
	jinja_dict_entry  *dict_tail;
};

jinja_value *jinja_none(void);
jinja_value *jinja_bool(int b);
jinja_value *jinja_int(int64_t n);
jinja_value *jinja_float(double n);
jinja_value *jinja_string(const char *s);
jinja_value *jinja_dict(void);
jinja_value *jinja_list(void);
void		 jinja_dict_set(jinja_value *d, const char *key, jinja_value *val);
void		 jinja_list_append(jinja_value *l, jinja_value *val);
void		 jinja_value_free(jinja_value *v);
void		 jinja_value_mark_persistent(jinja_value *v);
void		 jinja_value_free_persistent(jinja_value *v);
void		 jinja_persistent_begin(void);
void		 jinja_persistent_end(void);

typedef struct stmt_node jinja_program;

jinja_program *jinja_compile(const char *template_src, char *errbuf, size_t errbuf_len);
void		   jinja_program_free(jinja_program *prog);

status_code jinja_render(jinja_program *prog, jinja_value *globals, char **out, char *errbuf,
						 size_t errbuf_len);

void jinja_set_time_shift(time_t seconds);

#endif
