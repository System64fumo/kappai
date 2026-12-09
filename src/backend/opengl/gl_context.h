#ifndef GL_CONTEXT_H
#define GL_CONTEXT_H

#include "common.h"
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <gbm.h>
#include <GLES3/gl31.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
	EGLDisplay		   dpy;
	EGLContext		   ctx;
	EGLConfig		   cfg;
	struct gbm_device *gbm;
	int				   drm_fd;

	int has_compute;
	int max_wg_size;
	int max_wg_size_arr[3];
	int max_wg_invocations;
	int max_shared_bytes;
	int max_ssbo_bindings;
	int max_dispatch[3];

	int	   unified_memory;
	size_t video_memory_bytes;

	char renderer[128];
} gl_context;

status_code gl_context_init(gl_context *out, int node_index);

void gl_context_free(gl_context *ctx);

status_code gl_context_probe(void);

void gl_enumerate_render_nodes(void);

int gl_render_node_count(void);

int gl_render_node_at(int device_index);

status_code gl_render_node_identity(int node_index, char *out, size_t cap);
status_code gl_render_node_name(int node_index, char *out, size_t cap);

bool gl_render_node_uma(int node_index);

#endif
