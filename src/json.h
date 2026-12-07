#ifndef JSON_H
#define JSON_H

#include <json-c/json.h>

#include <stddef.h>
#include <stdint.h>

#include "common.h"

void   json_escape_append(str_builder *sb, const char *s, size_t n);
size_t json_escape_buf(const char *in, size_t in_len, char *out, size_t out_cap);

struct json_object *json_get(struct json_object *o, const char *key);
const char		   *json_get_str(struct json_object *o, const char *key, const char *fallback);
double				json_get_num(struct json_object *o, const char *key, double fallback);
int64_t				json_get_int(struct json_object *o, const char *key, int64_t fallback);
int					json_get_bool(struct json_object *o, const char *key, int fallback);
struct json_object *json_get_obj(struct json_object *o, const char *key);
struct json_object *json_get_arr(struct json_object *o, const char *key);

void json_set_str(struct json_object *o, const char *key, const char *val);
void json_set_int(struct json_object *o, const char *key, int32_t val);

struct json_object *json_parse_len_ex_code(const char *s, size_t len, size_t *used,
										   enum json_tokener_error *code);
struct json_object *json_parse_len_ex(const char *s, size_t len, size_t *used, const char **err);
struct json_object *json_parse_len(const char *s, size_t len, const char **err);
struct json_object *json_parse_first(const char *s, const char **err);

typedef struct {
	struct json_object *arr;
	size_t				idx;
	size_t				len;
} json_arr_iter;

json_arr_iter json_arr_begin(struct json_object *arr);
int			  json_arr_next(json_arr_iter *it, struct json_object **out);

#endif
