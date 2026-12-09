#include "gl_context.h"
#include "backend/backend.h"
#include "common.h"
#include "log.h"

#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#define GL_MAX_RENDER_NODES 8

static int	g_gl_node_indices[GL_MAX_RENDER_NODES];
static char g_gl_node_names[GL_MAX_RENDER_NODES][128];
static int	g_gl_node_count = -1;

static int g_probed = -1;

static int open_render_node_fd(int node_index) {
	if (node_index < 0 || node_index >= GL_MAX_RENDER_NODES)
		return -1;
	char path[64];
	snprintf(path, sizeof(path), "/dev/dri/renderD%d", 128 + node_index);
	return open(path, O_RDWR | O_CLOEXEC);
}

static void gl_enumerate_render_nodes_impl(void) {
	if (g_gl_node_count >= 0)
		return;
	g_gl_node_count = 0;
	for (int i = 0; i < GL_MAX_RENDER_NODES; i++) {
		gl_context tmp;
		memset(&tmp, 0, sizeof(tmp));
		if (gl_context_init(&tmp, i) == OK) {
			snprintf(g_gl_node_names[i], sizeof(g_gl_node_names[i]), "%s", tmp.renderer);
			gl_context_free(&tmp);
			if (g_gl_node_count < GL_MAX_RENDER_NODES)
				g_gl_node_indices[g_gl_node_count++] = i;
		}
	}
}

static bool sysfs_read_u64(int fd, const char *link, uint64_t *out) {
	struct stat st;
	if (fstat(fd, &st) != 0)
		return false;
	char path[160];
	snprintf(path, sizeof(path), "/sys/dev/char/%u:%u/device/%s", (unsigned)major(st.st_rdev),
			 (unsigned)minor(st.st_rdev), link);
	FILE *f = fopen(path, "r");
	if (!f)
		return false;
	unsigned long long v  = 0;
	bool			   ok = fscanf(f, "%llu", &v) == 1;
	fclose(f);
	if (ok)
		*out = (uint64_t)v;
	return ok;
}

static void query_memory_topology(gl_context *ctx) {
	ctx->unified_memory		= 1;
	ctx->video_memory_bytes = 0;

	uint64_t vram = 0;
	if (sysfs_read_u64(ctx->drm_fd, "mem_info_vram_total", &vram) && vram > 0) {
		ctx->unified_memory		= 0;
		ctx->video_memory_bytes = (size_t)vram;
	}
}

void gl_enumerate_render_nodes(void) {
	gl_enumerate_render_nodes_impl();
}

int gl_render_node_count(void) {
	if (g_gl_node_count < 0)
		gl_enumerate_render_nodes_impl();
	return g_gl_node_count;
}

int gl_render_node_at(int device_index) {
	if (g_gl_node_count < 0)
		gl_enumerate_render_nodes_impl();
	if (device_index < 0 || device_index >= g_gl_node_count)
		return -1;
	return g_gl_node_indices[device_index];
}

status_code gl_render_node_identity(int node_index, char *out, size_t cap) {
	int fd = open_render_node_fd(node_index);
	if (fd < 0)
		return ERR_UNSUPPORTED;
	int			drm_index = node_index;
	struct stat st;
	status_code s = ERR_UNSUPPORTED;
	if (fstat(fd, &st) == 0) {
		char path[192];
		snprintf(path, sizeof(path), "/sys/dev/char/%u:%u/device/uevent",
				 (unsigned)major(st.st_rdev), (unsigned)minor(st.st_rdev));
		FILE *f = fopen(path, "r");
		if (f) {
			char line[128];
			while (fgets(line, sizeof(line), f)) {
				if (strncmp(line, "PCI_SLOT_NAME=", 14) != 0)
					continue;
				size_t slot_len = strlen(line);
				while (slot_len > 14 && (line[slot_len - 1] == '\n' || line[slot_len - 1] == '\r'))
					line[--slot_len] = '\0';
				snprintf(out, cap, "PCI:%s", line + 14);
				s = OK;
				break;
			}
			fclose(f);
		}
	}
	close(fd);
	return s;
}

status_code gl_render_node_name(int node_index, char *out, size_t cap) {
	if (g_gl_node_count < 0)
		gl_enumerate_render_nodes_impl();
	if (node_index < 0 || node_index >= GL_MAX_RENDER_NODES || !g_gl_node_names[node_index][0])
		return ERR_UNSUPPORTED;
	snprintf(out, cap, "%s", g_gl_node_names[node_index]);
	return OK;
}

bool gl_render_node_uma(int node_index) {
	int fd = open_render_node_fd(node_index);
	if (fd < 0)
		return false;
	uint64_t vram	  = 0;
	bool	 discrete = sysfs_read_u64(fd, "mem_info_vram_total", &vram) && vram > 0;
	close(fd);
	return !discrete;
}

status_code gl_context_probe(void) {
	if (g_probed >= 0)
		return g_probed == 1 ? OK : ERR_UNSUPPORTED;

	EGLDisplay prev_dpy	 = eglGetCurrentDisplay();
	EGLContext prev_ctx	 = eglGetCurrentContext();
	EGLSurface prev_draw = eglGetCurrentSurface(EGL_DRAW);
	EGLSurface prev_read = eglGetCurrentSurface(EGL_READ);

	gl_enumerate_render_nodes_impl();
	status_code s = (g_gl_node_count > 0) ? OK : ERR_UNSUPPORTED;
	if (s == OK) {
		g_probed = 1;
	} else {
		g_probed = 0;
	}

	if (prev_ctx != EGL_NO_CONTEXT && prev_dpy != EGL_NO_DISPLAY)
		eglMakeCurrent(prev_dpy, prev_draw, prev_read, prev_ctx);

	return s == OK ? OK : ERR_UNSUPPORTED;
}

status_code gl_context_init(gl_context *out, int node_index) {
	memset(out, 0, sizeof(*out));

	int fd = open_render_node_fd(node_index);
	if (fd < 0) {
		DEBUG("gl: render node %d unavailable", node_index);
		return ERR_UNSUPPORTED;
	}
	int drm_index = node_index;

	struct gbm_device *gbm = gbm_create_device(fd);
	if (!gbm) {
		DEBUG("gl: gbm_create_device failed on renderD%d", drm_index);
		close(fd);
		return ERR_UNSUPPORTED;
	}

	EGLDisplay dpy = eglGetPlatformDisplay(EGL_PLATFORM_GBM_MESA, gbm, NULL);
	if (dpy == EGL_NO_DISPLAY) {
		DEBUG("gl: eglGetPlatformDisplay failed");
		gbm_device_destroy(gbm);
		close(fd);
		return ERR_UNSUPPORTED;
	}

	EGLint major = 0, minor = 0;
	if (!eglInitialize(dpy, &major, &minor)) {
		DEBUG("gl: eglInitialize failed (eglErr=0x%04x)", (unsigned)eglGetError());
		gbm_device_destroy(gbm);
		close(fd);
		return ERR_UNSUPPORTED;
	}

	if (!eglBindAPI(EGL_OPENGL_ES_API)) {
		ERROR("gl: eglBindAPI(ES) failed");
		eglTerminate(dpy);
		gbm_device_destroy(gbm);
		close(fd);
		return ERR_UNSUPPORTED;
	}

	static const EGLint config_attribs[] = {
		EGL_RENDERABLE_TYPE,
		EGL_OPENGL_ES3_BIT_KHR,
		EGL_NONE,
	};
	EGLConfig cfg;
	EGLint	  cfg_count = 0;
	if (!eglChooseConfig(dpy, config_attribs, &cfg, 1, &cfg_count) || cfg_count < 1) {
		ERROR("gl: eglChooseConfig failed (eglErr=0x%04x)", (unsigned)eglGetError());
		eglTerminate(dpy);
		gbm_device_destroy(gbm);
		close(fd);
		return ERR_UNSUPPORTED;
	}

	static const EGLint ctx31_attribs[] = {
		EGL_CONTEXT_CLIENT_VERSION, 3, EGL_CONTEXT_MINOR_VERSION_KHR, 1, EGL_NONE,
	};
	EGLint ctx30_attribs[] = {
		EGL_CONTEXT_CLIENT_VERSION,
		3,
		EGL_NONE,
	};

	EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx31_attribs);
	if (ctx == EGL_NO_CONTEXT) {
		EGLint e = eglGetError();
		DEBUG("gl: GLES 3.1 context creation failed (eglErr=0x%04x); trying 3.0", (unsigned)e);
		ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx30_attribs);
	}
	if (ctx == EGL_NO_CONTEXT) {
		ERROR("gl: eglCreateContext failed (eglErr=0x%04x)", (unsigned)eglGetError());
		eglTerminate(dpy);
		gbm_device_destroy(gbm);
		close(fd);
		return ERR_UNSUPPORTED;
	}

	if (!eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) {
		ERROR("gl: eglMakeCurrent(surfaceless) failed (eglErr=0x%04x)", (unsigned)eglGetError());
		eglDestroyContext(dpy, ctx);
		eglTerminate(dpy);
		gbm_device_destroy(gbm);
		close(fd);
		return ERR_UNSUPPORTED;
	}

	GLint has_compute = 0;
	glGetIntegerv(GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS, &has_compute);
	int usable = (has_compute > 0) && (glGetError() == GL_NO_ERROR);

	out->dpy				= dpy;
	out->ctx				= ctx;
	out->cfg				= cfg;
	out->gbm				= gbm;
	out->drm_fd				= fd;
	out->has_compute		= usable ? 1 : 0;
	out->max_wg_invocations = has_compute > 0 ? has_compute : 0;
	query_memory_topology(out);

	if (usable) {
		for (int i = 0; i < 3; i++)
			glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_SIZE, (GLuint)i, &out->max_wg_size_arr[i]);
		out->max_wg_size = out->max_wg_size_arr[0];
		for (int i = 0; i < 3; i++)
			glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_COUNT, (GLuint)i, &out->max_dispatch[i]);
		GLint shared = 0;
		glGetIntegerv(GL_MAX_COMPUTE_SHARED_MEMORY_SIZE, &shared);
		out->max_shared_bytes = shared;
		GLint bindings		  = 0;
		glGetIntegerv(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS, &bindings);
		out->max_ssbo_bindings = bindings;

		GLenum drain;
		while ((drain = glGetError()) != GL_NO_ERROR) {
			DEBUG("gl: drained GL error 0x%04x during context init queries", (unsigned)drain);
		}
	}

	const GLubyte *renderer = glGetString(GL_RENDERER);
	snprintf(out->renderer, sizeof(out->renderer), "%s",
			 renderer ? (const char *)renderer : "(unknown)");

	if (!usable) {
		WARN("gl: GLES 3.1 context created but compute appears unavailable; "
			 "backend will be unusable until a real GPU driver is installed");
	}

	DEBUG("gl: EGL/GLES 3.1 context up on %s (compute=%d, max_wg=%d, shared=%dKB, bindings=%d)",
		  out->renderer, out->has_compute, out->max_wg_size, out->max_shared_bytes / 1024,
		  out->max_ssbo_bindings);
	return OK;
}

void gl_context_free(gl_context *ctx) {
	if (!ctx)
		return;
	if (ctx->ctx) {
		eglMakeCurrent(ctx->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
		eglDestroyContext(ctx->dpy, ctx->ctx);
	}
	if (ctx->dpy)
		eglTerminate(ctx->dpy);
	if (ctx->gbm)
		gbm_device_destroy(ctx->gbm);
	if (ctx->drm_fd >= 0)
		close(ctx->drm_fd);
	eglReleaseThread();
	memset(ctx, 0, sizeof(*ctx));
}
