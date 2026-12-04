#ifndef LOADER_H
#define LOADER_H

#include "loader/gguf.h"

status_code loader_load(gguf_ctx *ctx, const char *path);
status_code loader_load_metadata(gguf_ctx *ctx, const char *path);

#endif
