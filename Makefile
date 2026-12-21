SRC_DIR     := src
OUT_DIR     := build
OBJ_DIR     := $(OUT_DIR)/src
CONFIG_FILE := $(OUT_DIR)/config.mk

PKG_CONFIG ?= pkg-config
GLSLC      ?= glslc
OBJCOPY    ?= objcopy
OBJDUMP    ?= objdump
STRIP      ?= strip

BUILD        ?= debug
BACKENDS     ?=
CPU_ARCH_OPT ?= 1
TSAN         ?= 0
TASK_BACKEND ?= auto

.DEFAULT_GOAL := all
comma := ,
space := $(subst ,, )

ifeq ($(filter config,$(MAKECMDGOALS)),)
-include $(CONFIG_FILE)
endif

ifneq ($(filter-out config clean help format,$(or $(MAKECMDGOALS),all)),)
  ifeq ($(wildcard $(CONFIG_FILE)),)
    $(error No build configuration found. Run 'make config' first)
  endif
endif

ifeq ($(filter $(BUILD),debug release),)
  $(error Invalid BUILD='$(BUILD)'. Valid options: debug release)
endif
ifeq ($(filter $(TASK_BACKEND),auto ucontext pthread),)
  $(error Invalid TASK_BACKEND='$(TASK_BACKEND)'. Valid options: auto ucontext pthread)
endif

AVAILABLE_BACKENDS := $(sort $(notdir $(patsubst %/,%,$(filter-out %/cpu/ %/rpc/,$(wildcard $(SRC_DIR)/backend/*/)))))
BACKEND_LIST       := $(sort $(subst $(comma), ,$(subst ",,$(BACKENDS))))
ifneq ($(filter-out $(AVAILABLE_BACKENDS),$(BACKEND_LIST)),)
  $(error Unknown backend(s): $(filter-out $(AVAILABLE_BACKENDS),$(BACKEND_LIST)). Available: $(AVAILABLE_BACKENDS))
endif
HAS_VULKAN := $(filter vulkan,$(BACKEND_LIST))
HAS_OPENGL := $(filter opengl,$(BACKEND_LIST))
HAS_ROCKET := $(filter rocket,$(BACKEND_LIST))

UNAME     := $(shell uname -sm)
HOST_OS   := $(word 1,$(UNAME))
HOST_ARCH := $(word 2,$(UNAME))
CPU_ARCH  := $(if $(filter arm64,$(HOST_ARCH)),aarch64,$(HOST_ARCH))

SHLIB_SUFFIX    := .so
SHLIB_LDFLAGS   := -shared
RPATH_ORIGIN    := $$ORIGIN
ENGINE_ID_FLAGS := -Wl,-soname,libkappai$(SHLIB_SUFFIX)
DL_LIBS         := -ldl
ifeq ($(HOST_OS),Darwin)
  SHLIB_SUFFIX    := .dylib
  SHLIB_LDFLAGS   := -dynamiclib
  RPATH_ORIGIN    := @loader_path
  ENGINE_ID_FLAGS := -Wl,-install_name,@rpath/libkappai$(SHLIB_SUFFIX)
endif
ifneq ($(filter Darwin FreeBSD OpenBSD NetBSD DragonFly,$(HOST_OS)),)
  DL_LIBS :=
endif

cc_option  = $(shell printf 'int main(void) { return 0; }\n' | $(CC) -Werror $(1) -x c -c -o /dev/null - >/dev/null 2>&1 && printf '%s' '$(1)')
pkg       = $(shell $(PKG_CONFIG) --cflags --libs $(1) 2>/dev/null)
pkg_libs  = $(filter -l% -L% -Wl%,$(1))
pkg_flags = $(filter-out -l% -L% -Wl%,$(1))

PKG_ALL    := $(or $(call pkg,json-c libmicrohttpd ncurses),-ljson-c -lmicrohttpd -lncurses)
PKG_CFLAGS := $(call pkg_flags,$(PKG_ALL)) $(addprefix -I,$(patsubst %/json-c,%,$(filter %/json-c,$(PKG_ALL))))
PKG_LIBS   := $(call pkg_libs,$(PKG_ALL))

DETECTED_ARCH_FLAGS = $(shell $(CC) -### -E - -march=native 2>&1 | sed -rn '/cc1/!d;s/(\")|(^.* - )//g;s/ -dumpbase -//g;p')

ifeq ($(origin ARCH_FLAGS),undefined)
  ARCH_FLAGS :=
endif

BASE_FLAGS := -I$(SRC_DIR) -std=c11 -D_DEFAULT_SOURCE -D_FILE_OFFSET_BITS=64 -MMD -MP \
              $(PKG_CFLAGS)
MATH_FLAGS := -fno-math-errno -fno-trapping-math -fno-signed-zeros

ifeq ($(BUILD),debug)
  SANITIZE_FLAGS := $(if $(filter 1,$(TSAN)),-fsanitize=thread,-fsanitize=address,undefined -fno-sanitize-recover=undefined)
  CFLAGS  := $(BASE_FLAGS) -DKAPPAI_DEBUG -O2 -g -fno-omit-frame-pointer $(SANITIZE_FLAGS) \
             -Wall -Wextra -Wformat=2 $(MATH_FLAGS) $(ARCH_FLAGS)
  LDFLAGS := -lm -lpthread $(SANITIZE_FLAGS)
else
  RELEASE_FLAGS := -funroll-loops -funroll-all-loops -ftree-vectorize -fvect-cost-model=unlimited \
                   -fivopts -fweb -frename-registers -fprefetch-loop-arrays
  RELEASE_FLAGS := $(or $(call cc_option,$(RELEASE_FLAGS)),$(foreach f,$(RELEASE_FLAGS),$(call cc_option,$(f))))
  LTO_FLAGS ?= $(call cc_option,-flto=auto)
  CFLAGS  := $(BASE_FLAGS) -O3 $(RELEASE_FLAGS) -g $(MATH_FLAGS) $(ARCH_FLAGS)
  LDFLAGS := -lm -lpthread
  ifeq ($(HOST_OS),Linux)
    SPLIT_DEBUG = $(call split_debug,$@)
  endif
endif

define split_debug
	@$(OBJCOPY) --only-keep-debug $1 $1.debug
	@$(STRIP) --strip-unneeded $1
	@$(OBJCOPY) --add-gnu-debuglink=$1.debug $1
	@echo "  DBG     $1.debug"
endef

HAVE_UCONTEXT :=
ifneq ($(filter ucontext autorelease,$(TASK_BACKEND) $(TASK_BACKEND)$(BUILD)),)
  HAVE_UCONTEXT := $(shell printf '\043include <ucontext.h>\nstatic void entry(void) {}\nint main(void) { ucontext_t a = {0}, b = {0}; if (getcontext(&a)) return 1; makecontext(&a, entry, 0); return swapcontext(&a, &b); }\n' | $(CC) -std=c11 -D_DEFAULT_SOURCE -D_XOPEN_SOURCE=700 -D_DARWIN_C_SOURCE -Werror=implicit-function-declaration -Werror=deprecated-declarations -x c - -o /dev/null >/dev/null 2>&1 && echo 1)
  ifeq ($(HAVE_UCONTEXT)$(TASK_BACKEND),ucontext)
    $(error Native ucontext APIs are unavailable to $(CC); use TASK_BACKEND=pthread)
  endif
endif
TASK_CFLAGS := $(if $(HAVE_UCONTEXT),-DKAPPAI_TASK_UCONTEXT=1)

objs = $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(1))

LIB_SRCS := $(wildcard $(SRC_DIR)/*.c $(SRC_DIR)/recipe/*.c $(SRC_DIR)/models/*.c \
                       $(SRC_DIR)/moe/*.c $(SRC_DIR)/diffusion/*.c $(SRC_DIR)/tts/*.c \
                       $(SRC_DIR)/rpc/*.c $(SRC_DIR)/loader/*.c $(SRC_DIR)/monitor/monitor.c) \
                       $(SRC_DIR)/backend/backend.c $(SRC_DIR)/backend/cpu/topology.c
SERVER_SHARED  := $(OBJ_DIR)/server/openai.o $(OBJ_DIR)/server/task.o $(OBJ_DIR)/server/toolcall.o
LIB_OBJS       := $(call objs,$(LIB_SRCS))
CLI_OBJS       := $(call objs,$(wildcard $(SRC_DIR)/cli/*.c))
SERVER_OBJS    := $(call objs,$(wildcard $(SRC_DIR)/server/*.c))
DIFFUSION_OBJS := $(call objs,$(wildcard $(SRC_DIR)/diffusion/cli/*.c))
TTS_OBJS       := $(call objs,$(wildcard $(SRC_DIR)/tts/cli/*.c))
RPC_SERVER_OBJS := $(call objs,$(wildcard $(SRC_DIR)/rpc/server/*.c))
TUI_OBJS       := $(call objs,$(wildcard $(SRC_DIR)/tui/*.c)) $(SERVER_SHARED)
TEST_OBJS      := $(call objs,$(wildcard $(SRC_DIR)/test/*.c)) $(OBJ_DIR)/server/task.o \
                  $(OBJ_DIR)/server/toolcall.o

$(SERVER_SHARED) $(OBJ_DIR)/test/test_server_task.o: CFLAGS += $(TASK_CFLAGS)

ENGINE          := $(OUT_DIR)/libkappai$(SHLIB_SUFFIX)
BACKEND_DIR     := $(OUT_DIR)/backends
BACKEND_OBJ_DIR := $(OUT_DIR)/backend_obj
BACKEND_CFLAGS  := $(CFLAGS) -fvisibility=hidden
ENGINE_LDFLAGS  := -L$(OUT_DIR) -lkappai -Wl,-rpath,'$(RPATH_ORIGIN)' $(LDFLAGS)
BACKEND_LDFLAGS := $(SHLIB_LDFLAGS) -L$(OUT_DIR) -lkappai -Wl,-rpath,'$(RPATH_ORIGIN)/..' $(LDFLAGS) $(LTO_FLAGS)

backend_objs = $(addprefix $(BACKEND_OBJ_DIR)/backend/,$(1))
cpu_objs     = $(call backend_objs,cpu/common.o cpu/nn_ops.o cpu/$(1)/core.o cpu/$(1)/quants.o)

A64_QUANT_VARIANTS := base dotprod i8mm sve
A64_QUANT_OBJS     := $(foreach v,$(A64_QUANT_VARIANTS),$(BACKEND_OBJ_DIR)/backend/cpu/aarch64/quants_$(v).o)
a64_cpu_objs       = $(call backend_objs,cpu/common.o cpu/nn_ops.o cpu/aarch64/core.o \
                                            cpu/aarch64/quants_dispatch.o) $(A64_QUANT_OBJS)

BACKEND_LIBS :=
BACKEND_OBJS :=

define add_backend
BACKEND_OBJS += $(2)
$$(BACKEND_DIR)/libkappai_$(1)$$(SHLIB_SUFFIX): $(2) | $$(ENGINE)
	@mkdir -p $$(@D)
	@echo "  LD(b)   $$@"
	@$$(CC) $$(BACKEND_CFLAGS) $(2) $$(BACKEND_LDFLAGS) $(3) -o $$@
	$$(SPLIT_DEBUG)
endef

define use_backend
BACKEND_LIBS += $$(BACKEND_DIR)/libkappai_$(1)$$(SHLIB_SUFFIX)
endef

ARCH_OPT := $(if $(filter 1,$(CPU_ARCH_OPT)),$(filter aarch64 x86_64,$(CPU_ARCH)),)
SCALAR_LIB := $(BACKEND_DIR)/libkappai_cpu_scalar$(SHLIB_SUFFIX)

SCALAR_FLAGS := -ffp-contract=off -fno-fast-math -fno-tree-vectorize
SCALAR_COMMON_OBJ := $(BACKEND_OBJ_DIR)/backend/cpu/common_scalar.o
SCALAR_NN_OBJ     := $(BACKEND_OBJ_DIR)/backend/cpu/nn_ops_scalar.o
$(SCALAR_COMMON_OBJ): $(SRC_DIR)/backend/cpu/common.c $(CONFIG_FILE)
	@mkdir -p $(@D)
	@echo "  CC(b)   $< (scalar)"
	@$(CC) $(BACKEND_CFLAGS) -DCPU_SCALAR_GENERIC -fPIC -I$(SRC_DIR) -c $< -o $@
$(SCALAR_NN_OBJ): $(SRC_DIR)/backend/cpu/nn_ops.c $(CONFIG_FILE)
	@mkdir -p $(@D)
	@echo "  CC(b)   $< (scalar)"
	@$(CC) $(BACKEND_CFLAGS) -DCPU_SCALAR_GENERIC -fPIC -I$(SRC_DIR) -c $< -o $@
SCALAR_OBJS := $(SCALAR_COMMON_OBJ) $(SCALAR_NN_OBJ) \
               $(call backend_objs,cpu/scalar/core.o cpu/scalar/quants.o)
$(SCALAR_OBJS): BACKEND_CFLAGS += $(SCALAR_FLAGS)

$(eval $(call add_backend,cpu_scalar,$(SCALAR_OBJS),))
$(eval $(call add_backend,rpc,$(call backend_objs,rpc/rpc.o),))
$(eval $(call use_backend,rpc))

ifeq ($(ARCH_OPT),)
  $(eval $(call use_backend,cpu_scalar))
else
  ifeq ($(CPU_ARCH),aarch64)
    $(eval $(call add_backend,cpu_$(CPU_ARCH),$(call a64_cpu_objs),))
  else
    X86_QUANT_VARIANTS   := avx2 avx512
    X86_QUANT_FLAGS_avx2   := -mavx2 -mfma -mf16c -mprefer-vector-width=256
    X86_QUANT_FLAGS_avx512 := $(X86_QUANT_FLAGS_avx2) -mavx512f -mavx512bw -mavx512dq -mavx512vl \
                              -mavx512vnni
    X86_BASE_FLAGS := $(X86_QUANT_FLAGS_avx2)
    X86_CPU_OBJS := $(call backend_objs,cpu/common.o cpu/nn_ops.o cpu/$(CPU_ARCH)/core.o \
                                   cpu/$(CPU_ARCH)/quants_dispatch.o) \
                    $(foreach v,$(X86_QUANT_VARIANTS),\
                      $(BACKEND_OBJ_DIR)/backend/cpu/$(CPU_ARCH)/quants_$(v).o)
    $(X86_CPU_OBJS): BACKEND_CFLAGS += $(X86_BASE_FLAGS)
    $(eval $(call add_backend,cpu_$(CPU_ARCH),$(X86_CPU_OBJS),))
  endif
  $(eval $(call use_backend,cpu_$(CPU_ARCH)))
  $(OUT_DIR)/kappai-test: $(SCALAR_LIB)
endif

ifneq ($(HAS_VULKAN),)
  VK_PKG  := $(or $(call pkg,vulkan),-lvulkan)
  VK_OBJS := $(call backend_objs,vulkan/vulkan.o)
  $(eval $(call add_backend,vulkan,$(VK_OBJS),$(call pkg_libs,$(VK_PKG))))
  $(eval $(call use_backend,vulkan))
  $(VK_OBJS): BACKEND_CFLAGS += -I$(OBJ_DIR)/backend/vulkan -I$(SRC_DIR)/backend/vulkan $(call pkg_flags,$(VK_PKG))
endif

ifneq ($(HAS_OPENGL),)
  GL_PKG  := $(or $(call pkg,egl glesv2 gbm),-lEGL -lGLESv2 -lgbm)
  GL_OBJS := $(call backend_objs,opengl/opengl.o opengl/gl_context.o)
  $(eval $(call add_backend,opengl,$(GL_OBJS),$(call pkg_libs,$(GL_PKG))))
  $(eval $(call use_backend,opengl))
  $(GL_OBJS): BACKEND_CFLAGS += -I$(OBJ_DIR)/backend/opengl -I$(SRC_DIR)/backend/opengl $(call pkg_flags,$(GL_PKG))
endif

ifneq ($(HAS_ROCKET),)
  RKT_OBJS := $(call backend_objs,rocket/rocket.o rocket/lut.o rocket/native.o rocket/matmul.o rocket/device.o rocket/emit.o rocket/dcomp.o)
  $(eval $(call add_backend,rocket,$(RKT_OBJS),))
  $(eval $(call use_backend,rocket))
endif

ifneq ($(HAS_VULKAN),)

VK_SRC      := $(SRC_DIR)/backend/vulkan/shaders
VK_OUT      := $(OBJ_DIR)/backend/vulkan
VK_INCLUDES := $(wildcard $(VK_SRC)/*.glsl) $(SRC_DIR)/backend/opengl/shaders/numeric.glsl
VK_SPVS     :=

define vk_rule
VK_SPVS += $(VK_OUT)/$(1).spv
$(VK_OUT)/$(1).spv: $(VK_SRC)/$(2).comp $(VK_INCLUDES)
	@mkdir -p $$(@D)
	@echo "  GLSLC   $(1).spv"
	@$(GLSLC) -O --target-env=vulkan1.1 -I$(VK_SRC) -I$(SRC_DIR)/backend/opengl/shaders $(3) $$< -o $$@
endef

vk  = $(eval $(call vk_rule,$(1),$(2),$(3)))
rms = $(call vk,rmsnorm$(1)_batch,rmsnorm,$(2) -DBATCHED)


VK_PLAIN := argmax argmax_reduce sample_topk sample_final sample_penalty sample_radix_hist sample_radix_select sample_gather sample_large_final sample_full_sum sample_full_draw moe_gather moe_combine moe_router attention attention_flash embd_lookup \
            kv_put kv_shift_gather q8_quant attn_decode attn_merge qk_norm_rope dequant mem_read \
            ffn_activate_fused_batch layernorm_modulate rope_table attention_dense im2col \
            upsample_shortcut hc_init hc_final hc_post hc_pre_coef hc_pre_mix kda_conv kda_l2norm \
            kda_gate kda_delta kda_out mla_absorb_q mla_absorb_attn mla_kv_put mla_attention \
            gdn_conv gdn_heads shortconv
VK_MATMUL := matmul_q4_0 matmul_q4_1 matmul_q5_0 matmul_q5_1 matmul_q8_0 matmul_q3_k matmul_q4_k matmul_q5_k \
             matmul_q6_k matmul_iq3_s matmul_iq2_s matmul_iq2_xxs \
             matmul_iq3_xxs matmul_iq4_xs
VK_QCORE := q4_0 q4_1 q5_0 q5_1 q8_0 iq4_nl
VK_KQ    := q4_k q5_k q6_k q3_k
VK_DENSE := f32 f16 bf16

VK_TYPES := $(VK_QCORE) $(VK_KQ) $(VK_DENSE)
VK_DEFS  := $(join $(addsuffix :,$(VK_TYPES)),$(shell echo $(VK_TYPES) | tr a-z A-Z))
def       = -D$(patsubst $(1):%,%,$(filter $(1):%,$(VK_DEFS)))
VK_IQ    := iq2_xxs iq2_s iq3_xxs iq3_s
VK_RP    := q4_0 q8_0 iq4_nl q4_1 q5_0 q5_1 q4_k q6_k
VK_RP_QC := q4_0 q8_0 iq4_nl q4_1 q5_0 q5_1
upper_def = -D$(shell echo $(1) | tr a-z A-Z)

$(foreach s,$(VK_PLAIN),$(call vk,$(s),$(s),))
$(foreach s,$(VK_MATMUL),$(call vk,$(s)_batch,matmul_legacy,$(call upper_def,$(patsubst matmul_%,%,$(s))) -DBATCHED))
$(foreach t,$(VK_RP),$(call vk,matmul_$(t)_repacked_batch,matmul_tiled,$(call def,$(t)) -DREPACKED))
$(call vk,matmul_q5_k_repacked_iq,matmul_repacked_iq,-DQ5_K -DREPACKED_GROUP_BYTES=1440u -DREPACKED_QS_OFFSET=0u -DREPACKED_BLOCK_BYTES=180u)
$(call vk,matmul_iq4_xs_repacked_iq,matmul_repacked_iq,-DIQ4_XS -DREPACKED_GROUP_BYTES=1104u -DREPACKED_QS_OFFSET=80u -DREPACKED_BLOCK_BYTES=136u)
$(call vk,matmul_iq2_xxs_repacked_iq,matmul_repacked_iq,-DIQ2_XXS -DREPACKED_GROUP_BYTES=1104u -DREPACKED_QS_OFFSET=80u -DREPACKED_BLOCK_BYTES=136u)
$(call vk,matmul_iq2_s_repacked_iq,matmul_repacked_iq,-DIQ2_S -DREPACKED_GROUP_BYTES=1168u -DREPACKED_QS_OFFSET=144u -DREPACKED_BLOCK_BYTES=146u)
$(call vk,matmul_iq3_xxs_repacked_iq,matmul_repacked_iq,-DIQ3_XXS -DREPACKED_GROUP_BYTES=1104u -DREPACKED_QS_OFFSET=80u -DREPACKED_BLOCK_BYTES=136u)
$(call vk,matmul_iq3_s_repacked_iq,matmul_repacked_iq,-DIQ3_S -DREPACKED_GROUP_BYTES=1072u -DREPACKED_QS_OFFSET=48u -DREPACKED_BLOCK_BYTES=134u)
$(call vk,matmul_q4_k_repacked_iq_tile,matmul_repacked_iq_tile,-DQ4_K -DREPACKED_GROUP_BYTES=1152u -DREPACKED_QS_OFFSET=0u)
$(call vk,matmul_q5_k_repacked_iq_tile,matmul_repacked_iq_tile,-DQ5_K -DREPACKED_GROUP_BYTES=1440u -DREPACKED_QS_OFFSET=0u)
$(call vk,matmul_iq4_xs_repacked_iq_tile,matmul_repacked_iq_tile,-DIQ4_XS -DREPACKED_GROUP_BYTES=1104u -DREPACKED_QS_OFFSET=80u)
$(call vk,matmul_iq4_xs_repacked_iq_tile_m1,matmul_repacked_iq_tile,-DIQ4_XS -DREPACKED_GROUP_BYTES=1104u -DREPACKED_QS_OFFSET=80u -DMAX_COLS=1 -DROWS=128)
$(call vk,matmul_iq2_xxs_repacked_iq_tile,matmul_repacked_iq_tile,-DIQ2_XXS -DREPACKED_GROUP_BYTES=1104u -DREPACKED_QS_OFFSET=80u)
$(call vk,matmul_iq2_s_repacked_iq_tile,matmul_repacked_iq_tile,-DIQ2_S -DREPACKED_GROUP_BYTES=1168u -DREPACKED_QS_OFFSET=144u)
$(call vk,matmul_iq3_xxs_repacked_iq_tile,matmul_repacked_iq_tile,-DIQ3_XXS -DREPACKED_GROUP_BYTES=1104u -DREPACKED_QS_OFFSET=80u)
$(call vk,matmul_iq3_s_repacked_iq_tile,matmul_repacked_iq_tile,-DIQ3_S -DREPACKED_GROUP_BYTES=1072u -DREPACKED_QS_OFFSET=48u)
$(call vk,matvec_iq4_xs_repacked_iq,matvec_repacked_iq,-DIQ4_XS -DREPACKED_GROUP_BYTES=1104u -DREPACKED_QS_OFFSET=80u)
$(call vk,matmul_f32_batch,matmul_dense,-DBATCHED -DW_F32)
$(call vk,matmul_f16_batch,matmul_dense,-DBATCHED -DW_F16)
$(call vk,matmul_bf16_batch,matmul_dense,-DBATCHED -DW_BF16)
$(call vk,matmul_f32_sg_batch,matmul_dense,-DBATCHED -DW_F32 -DUSE_SUBGROUP)
$(call vk,matmul_f16_sg_batch,matmul_dense,-DBATCHED -DW_F16 -DUSE_SUBGROUP)
$(call vk,matmul_bf16_sg_batch,matmul_dense,-DBATCHED -DW_BF16 -DUSE_SUBGROUP)
$(call vk,argmax_sg,argmax,-DUSE_SUBGROUP)
$(call vk,argmax_reduce_sg,argmax_reduce,-DUSE_SUBGROUP)
$(call vk,attn_merge_sg,attn_merge,-DUSE_SUBGROUP)
$(call vk,q8_quant_sg,q8_quant,-DUSE_SUBGROUP)
$(call vk,q8k_quant_sg,q8_quant,-DQ8K -DUSE_SUBGROUP)
$(call vk,matmul_q4_0_dual_batch,matmul_legacy,-DQ4_0 -DNMAT_DUAL -DBATCHED)
$(call vk,matmul_q4_k_dual_batch,matmul_legacy,-DQ4_K -DNMAT_DUAL -DBATCHED)
$(call vk,matmul_q6_k_dual_batch,matmul_legacy,-DQ6_K -DNMAT_DUAL -DBATCHED)
$(call vk,matmul_q4_0_triple_batch,matmul_legacy,-DQ4_0 -DNMAT_TRIPLE -DBATCHED)
$(call vk,matmul_iq4_nl_batch,matmul_legacy,-DIQ4_NL -DBATCHED)
$(foreach t,$(VK_QCORE),$(call vk,q_matvec_$(t),matvec,-DMV_QCORE $(call def,$(t))))
$(foreach t,$(VK_QCORE),$(call vk,q_matmul_$(t),q_matmul,$(call def,$(t))))
$(foreach t,$(VK_RP_QC),$(call vk,q_matvec_$(t)_repacked,matvec,-DMV_QCORE $(call def,$(t)) -DREPACKED))
$(foreach t,$(VK_RP_QC),$(call vk,q_matmul_$(t)_repacked,q_matmul,$(call def,$(t)) -DREPACKED))
$(foreach t,q4_0 q4_1 q5_0 q8_0,$(call vk,matvec_qcore_rows_$(t)_repacked,matvec_qcore_rows,$(call def,$(t)) -DREPACKED -DROWS=16))
$(call vk,matvec_qcore_rows_q5_1_repacked,matvec_qcore_rows,$(call def,q5_1) -DREPACKED -DROWS=32)
$(call vk,matvec_qcore_rows_iq4_nl_repacked,matvec_qcore_rows,-DIQ4_NL -DREPACKED -DROWS=64)
$(foreach t,q4_0 q8_0 iq4_nl q4_k bf16 f16 f32 q6_k,$(call vk,mmf_$(t),matmul_tiled,$(call def,$(t))))
$(foreach t,$(VK_IQ),$(call vk,mmf_$(t),matmul_tiled,$(call upper_def,$(t))))
$(call vk,matmul_iq2s_tile,matmul_iq2s_tile,-DIQ2_S)
$(foreach t,q4_k bf16 f16 f32 q6_k,$(call vk,mvk_$(t),matvec,-DMV_MVK $(call def,$(t))))
$(foreach t,$(VK_IQ),$(call vk,mvk_$(t),matvec,-DMV_MVK $(call upper_def,$(t))))
$(foreach t,$(VK_KQ),$(call vk,kq_matvec_$(t),matvec,-DMV_KQ $(call def,$(t))))
$(call vk,kq_matvec_q4_k_repacked,matvec,-DMV_KQ $(call def,q4_k) -DREPACKED)
$(call vk,kq_matvec_q4_k_repacked_nocache,matvec,-DMV_KQ $(call def,q4_k) -DREPACKED -DQ4K_NO_CACHE)
$(call vk,kq_matvec_q6_k_repacked,matvec,-DMV_KQ $(call def,q6_k) -DREPACKED)
$(call vk,kq_matvec_q5_k_repacked,matvec,-DMV_KQ $(call def,q5_k) -DREPACKED)
$(foreach t,$(VK_DENSE),$(call vk,dense_matvec_$(t),matvec,-DMV_DENSE $(call def,$(t))))
$(foreach t,f32 f16 bf16,$(call vk,dense_rp_mv_$(t),dense_rp,-DMODE_MV $(call def,$(t))))
$(foreach t,f32 f16 bf16,$(call vk,dense_rp_gemm_$(t),dense_rp,-DMODE_GEMM $(call def,$(t))))
$(foreach t,f32 f16 bf16,$(call vk,dense_rp_gemmn_$(t),dense_rp,-DMODE_GEMM -DNARROW $(call def,$(t))))
$(call vk,q8k_quant,q8_quant,-DQ8K)
$(call vk,rope_batch,rope,-DBATCHED)
$(call vk,rope_ext_batch,rope,-DHAS_FF -DBATCHED)
$(call vk,rope_qk_batch,rope_qk,-DBATCHED)
$(call vk,attention_batch,attention,-DBATCHED)
$(call vk,attention_flash_batch,attention_flash,-DBATCHED)
$(call vk,ffn_activate_batch,ffn_activate,-DBATCHED)
$(call vk,ffn_activate_batch_f64,ffn_activate,-DBATCHED -DLIBM_FP64)
$(call vk,ffn_activate_fused_batch_f64,ffn_activate_fused_batch,-DLIBM_FP64)
$(call vk,elementwise_batch,elementwise,-DBATCHED)
$(foreach s,hc_pre_coef hc_pre_mix kda_gate kda_out gdn_heads attention_flash,$(call vk,$(s)_f64,$(s),-DLIBM_FP64))
$(call vk,qk_norm_rope_f64,qk_norm_rope,-DLIBM_FP64)
$(call vk,elementwise_batch_f64,elementwise,-DBATCHED -DLIBM_FP64)
$(call vk,mla_kv_put_f64,mla_kv_put,-DLIBM_FP64)
$(call vk,attention_flash_batch_f64,attention_flash,-DBATCHED -DLIBM_FP64)
$(call vk,moe_router_f64,moe_router,-DLIBM_FP64)

$(call rms,,-DHAS_WEIGHT)
$(call rms,_noweight,)
$(call rms,_per_head,-DHAS_WEIGHT -DPER_HEAD)
$(call rms,_sg,-DHAS_WEIGHT -DUSE_SUBGROUP)
$(call rms,_noweight_sg,-DUSE_SUBGROUP)
$(call vk,rmsnorm_batch_f64,rmsnorm,-DBATCHED -DHAS_WEIGHT -DLIBM_FP64)
$(call vk,rmsnorm_noweight_batch_f64,rmsnorm,-DBATCHED -DLIBM_FP64)
$(call vk,rmsnorm_sg_batch_f64,rmsnorm,-DBATCHED -DHAS_WEIGHT -DUSE_SUBGROUP -DLIBM_FP64)
$(call vk,rmsnorm_noweight_sg_batch_f64,rmsnorm,-DBATCHED -DUSE_SUBGROUP -DLIBM_FP64)
$(call rms,_per_head_sg,-DHAS_WEIGHT -DPER_HEAD -DUSE_SUBGROUP)
$(call rms,_noweight_per_head_sg,-DPER_HEAD -DUSE_SUBGROUP)
$(call rms,_add,-DHAS_WEIGHT -DUSE_SUBGROUP -DADD_RESIDUAL)
$(call vk,rmsnorm_add_batch_f64,rmsnorm,-DBATCHED -DHAS_WEIGHT -DADD_RESIDUAL -DLIBM_FP64)
$(call rms,_sg_quant,-DHAS_WEIGHT -DUSE_SUBGROUP -DQUANT_OUT)
$(call rms,_add_norm,-DHAS_WEIGHT -DUSE_SUBGROUP -DADD_RESIDUAL -DNORM2 -DQUANT_OUT)
$(call rms,_noweight_per_head,-DPER_HEAD)

VK_HEADER := $(VK_OUT)/shaders_embedded.h

$(VK_OBJS): $(VK_HEADER)

$(VK_HEADER): $(VK_SPVS)
	@mkdir -p $(@D)
	@echo "  GEN     $@"
	@printf '#ifndef SHADERS_H\n#define SHADERS_H\n\n#include <stdint.h>\n#include <stddef.h>\n\n' > $@
	@for spv in $^; do \
	        name=$$(basename $$spv .spv); \
	        varname=$$(echo "shader_$${name}_spv" | tr '-' '_'); \
	        printf 'static const uint32_t %s[] = {\n' "$$varname" >> $@; \
	        od -v -An -tx4 "$$spv" | sed 's/[0-9a-f]\{8\}/0x&,/g' >> $@; \
	        printf '};\n' >> $@; \
	        printf 'static const size_t %s_len = sizeof(%s);\n\n' "$$varname" "$$varname" >> $@; \
	done
	@printf '#endif\n' >> $@

endif

ifneq ($(HAS_OPENGL),)

GL_SRC          := $(SRC_DIR)/backend/opengl/shaders
GL_COMP_SHADERS := $(sort $(wildcard $(GL_SRC)/*.comp))
GL_SHADERS      := $(sort $(GL_COMP_SHADERS) $(wildcard $(GL_SRC)/*.glsl))
GL_HEADER       := $(OBJ_DIR)/backend/opengl/shaders_embedded.h
GL_SHADER_STAMP := $(OBJ_DIR)/backend/opengl/shader_check.stamp

$(GL_OBJS): $(GL_HEADER)

$(GL_SHADER_STAMP): $(GL_SHADERS) $(firstword $(MAKEFILE_LIST))
	@mkdir -p $(@D)
	@echo "  CHECK   OpenGL shaders"
	@set -e; \
	check() { $(GLSLC) -I$(GL_SRC) -fshader-stage=comp --target-env=opengl $$2 "$$1" -o /dev/null; }; \
	for comp in $(GL_COMP_SHADERS); do \
		base=$$(basename $$comp .comp); \
		case $$base in \
		matmul_legacy) \
			check "$$comp" ""; \
			check "$$comp" "-DQ4_0"; \
			check "$$comp" "-DIQ4_NL"; \
			check "$$comp" "-DQ4_1"; \
			check "$$comp" "-DQ5_0"; \
			check "$$comp" "-DQ5_1"; \
			check "$$comp" "-DQ4_0 -DREPACKED"; \
			check "$$comp" "-DIQ4_NL -DREPACKED"; \
			check "$$comp" "-DQ4_1 -DREPACKED"; \
			check "$$comp" "-DQ5_0 -DREPACKED"; \
			check "$$comp" "-DQ5_1 -DREPACKED"; \
			check "$$comp" "-DQ4_0 -DMT=4"; \
			check "$$comp" "-DQ4_0 -DMT=4 -DREPACKED"; \
			check "$$comp" "-DIQ4_NL -DMT=4 -DREPACKED"; \
			check "$$comp" "-DQ4_1 -DMT=4"; \
			check "$$comp" "-DQ5_0 -DMT=4"; \
			check "$$comp" "-DQ5_1 -DMT=4"; \
			check "$$comp" "-DQ8_0"; \
			check "$$comp" "-DQ8_0 -DHAS_DOT"; \
			check "$$comp" "-DQ8_0 -DREPACKED"; \
			check "$$comp" "-DQ8_0 -DHAS_DOT -DREPACKED"; \
			check "$$comp" "-DQ8_0 -DMT=4 -DREPACKED"; \
			check "$$comp" "-DQ8_0 -DMT=4 -DREPACKED -DHAS_DOT"; \
			;; \
		matmul_k) \
			check "$$comp" ""; \
			check "$$comp" "-DQ5K"; \
			check "$$comp" "-DQ6_K"; \
			check "$$comp" "-DREPACKED"; \
			check "$$comp" "-DQ5K -DREPACKED"; \
			check "$$comp" "-DQ6_K -DREPACKED"; \
			;; \
		matmul_iq2_xxs) \
			check "$$comp" ""; \
			check "$$comp" "-DIQ2_S"; \
			check "$$comp" "-DIQ3_XXS"; \
			check "$$comp" "-DIQ3_S"; \
			check "$$comp" "-DIQ3_S -DREPACKED"; \
			check "$$comp" "-DIQ4_XS"; \
			;; \
		matmul_mm) \
			check "$$comp" ""; \
			check "$$comp" "-DIQ4_NL"; \
			check "$$comp" "-DQ4_0"; \
			check "$$comp" "-DQ8_0"; \
			;; \
		matmul_dense) \
			check "$$comp" ""; \
			check "$$comp" "-DBF16"; \
			check "$$comp" "-DMT=4"; \
			check "$$comp" "-DBF16 -DMT=4"; \
			check "$$comp" "-DF32"; \
			check "$$comp" "-DF32 -DMT=4"; \
			check "$$comp" "-DF32 -DFUSED_ACT"; \
			check "$$comp" "-DF32 -DFUSED_ACT -DMT=4"; \
			;; \
		embd_lookup_f16) \
			check "$$comp" ""; \
			check "$$comp" "-DF32"; \
			check "$$comp" "-DBF16"; \
			;; \
		quantize_x) \
			check "$$comp" ""; \
			check "$$comp" "-DFUSED_ACT"; \
			check "$$comp" "-DFUSED_NORM"; \
			;; \
		quantize_q8_k) \
			check "$$comp" ""; \
			check "$$comp" "-DFUSED_ACT"; \
			;; \
		*) \
			check "$$comp" ""; \
			;; \
		esac; \
	done
	@touch $@

$(GL_HEADER): $(GL_SHADERS) $(GL_SHADER_STAMP)
	@mkdir -p $(@D)
	@echo "  GEN     $@"
	@printf '#ifndef SHADERS_H\n#define SHADERS_H\n\n' > $@
	@for comp in $(GL_SHADERS); do \
	        name=$$(basename $$comp); \
	        name=$${name%.*}; \
	        varname="gl_shader_$${name}_src"; \
	        printf 'static const char %s[] = {\n' "$$varname" >> $@; \
	        od -v -An -tu1 "$$comp" | tr -s ' ' '\n' | grep -v '^$$' | sed 's/$$/,/' | tr '\n' ' ' >> $@; \
	        printf '0x00\n};\n\n' >> $@; \
	done
	@printf '#endif\n' >> $@

endif

.PHONY: all backends libkappai kappai kappai-cli kappai-server kappai-diffusion kappai-tts kappai-rpc-server kappai-test kappai-monitor
.PHONY: config help clean format tidy shader-check spill-check

shader-check: $(GL_SHADER_STAMP) $(VK_SPVS)

spill-check: $(BACKEND_DIR)/libkappai_cpu_aarch64$(SHLIB_SUFFIX)
	@$(OBJDUMP) -d $< | awk '\
		/^[0-9a-f]+ <.*>:/ { f = $$2; gsub(/[<>:]/, "", f); next } \
		/\[sp/ && /(^|[[:space:]])(stp|str)[[:space:]]+q/ { st[f]++ } \
		/\[sp/ && /(^|[[:space:]])(ldp|ldr)[[:space:]]+q/ { ld[f]++ } \
		END { for (f in st) printf "%6d %6d  %s\n", st[f], ld[f] + 0, f }' | \
		sort -k1,1nr -k2,2nr | head -30 | \
		awk 'BEGIN { print "  STACKQ   LOADQ  FUNCTION" } { print "  " $$0 }'

all: backends kappai kappai-cli kappai-server kappai-diffusion kappai-tts kappai-rpc-server
backends: $(BACKEND_LIBS)
libkappai: $(ENGINE)

define link_binary
$(1): $(OUT_DIR)/$(1)
$(OUT_DIR)/$(1): $(2) | $$(ENGINE) $$(BACKEND_LIBS)
	@echo "  LD      $$@"
	@$$(CC) $$(CFLAGS) $(2) $$(ENGINE_LDFLAGS) $(3) -o $$@
	$$(SPLIT_DEBUG)
endef

$(eval $(call link_binary,kappai,$(TUI_OBJS),$(PKG_LIBS)))
$(eval $(call link_binary,kappai-cli,$(CLI_OBJS),$(PKG_LIBS)))
$(eval $(call link_binary,kappai-server,$(SERVER_OBJS),$(PKG_LIBS)))
$(eval $(call link_binary,kappai-diffusion,$(DIFFUSION_OBJS),$(PKG_LIBS)))
$(eval $(call link_binary,kappai-tts,$(TTS_OBJS),$(PKG_LIBS)))
$(eval $(call link_binary,kappai-rpc-server,$(RPC_SERVER_OBJS),$(PKG_LIBS)))
$(eval $(call link_binary,kappai-test,$(TEST_OBJS),$(PKG_LIBS)))

kappai-monitor: $(OUT_DIR)/kappai-monitor
$(OUT_DIR)/kappai-monitor: $(SRC_DIR)/monitor/viewer.c $(CONFIG_FILE) | $(ENGINE)
	@echo "  CC      $<"
	@$(CC) $(BASE_FLAGS) -O2 -g -Wall -Wextra -MF $@.d -I$(SRC_DIR) $< -o $@ \
		$(ENGINE_LDFLAGS) $(PKG_LIBS)

$(ENGINE): $(LIB_OBJS)
	@echo "  LD      $@"
	@$(CC) $(SHLIB_LDFLAGS) $(ENGINE_ID_FLAGS) $(CFLAGS) $^ $(LDFLAGS) $(PKG_LIBS) $(DL_LIBS) -o $@
	$(SPLIT_DEBUG)

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c $(CONFIG_FILE)
	@mkdir -p $(@D)
	@echo "  CC      $<"
	@$(CC) $(CFLAGS) -fPIC -I$(SRC_DIR) -c $< -o $@

$(BACKEND_OBJ_DIR)/%.o: $(SRC_DIR)/%.c $(CONFIG_FILE)
	@mkdir -p $(@D)
	@echo "  CC(b)   $<"
	@$(CC) $(BACKEND_CFLAGS) $(LTO_FLAGS) -fPIC -I$(SRC_DIR) -c $< -o $@

A64_QUANT_FLAGS_base    := -march=armv8-a
A64_QUANT_FLAGS_dotprod := -march=armv8.2-a+dotprod
A64_QUANT_FLAGS_i8mm    := -march=armv8.2-a+dotprod+i8mm
A64_QUANT_FLAGS_sve     := -march=armv8.2-a+sve+dotprod

define a64_quant_rule
$(BACKEND_OBJ_DIR)/backend/cpu/aarch64/quants_$(1).o: $(SRC_DIR)/backend/cpu/aarch64/quants.c \
		$(SRC_DIR)/backend/cpu/aarch64/quants_variant.h $(CONFIG_FILE)
	@mkdir -p $$(@D)
	@echo "  CC(b)   $$< ($(1))"
	@$$(CC) $$(BACKEND_CFLAGS) $$(A64_QUANT_FLAGS_$(1)) -DCPU_QUANTS_VARIANT=$(1) \
		-include $$(SRC_DIR)/backend/cpu/aarch64/quants_variant.h \
		-MMD -MP -MF $$@.d -fPIC -I$$(SRC_DIR) -c $$< -o $$@

endef

$(foreach v,$(A64_QUANT_VARIANTS),$(eval $(call a64_quant_rule,$(v))))

define x86_quant_rule
$(BACKEND_OBJ_DIR)/backend/cpu/x86_64/quants_$(1).o: $(SRC_DIR)/backend/cpu/x86_64/quants.c \
		$(SRC_DIR)/backend/cpu/x86_64/quants_variant.h $(CONFIG_FILE)
	@mkdir -p $$(@D)
	@echo "  CC(b)   $$< ($(1))"
	@$$(CC) $$(BACKEND_CFLAGS) $$(X86_QUANT_FLAGS_$(1)) -DCPU_QUANTS_VARIANT=$(1) \
		-include $$(SRC_DIR)/backend/cpu/x86_64/quants_variant.h \
		-MMD -MP -MF $$@.d -fPIC -I$$(SRC_DIR) -c $$< -o $$@

endef

$(foreach v,$(X86_QUANT_VARIANTS),$(eval $(call x86_quant_rule,$(v))))

-include $(sort $(LIB_OBJS:.o=.d) $(CLI_OBJS:.o=.d) $(SERVER_OBJS:.o=.d) $(DIFFUSION_OBJS:.o=.d) $(TTS_OBJS:.o=.d) $(RPC_SERVER_OBJS:.o=.d) \
                $(TUI_OBJS:.o=.d) $(TEST_OBJS:.o=.d) $(BACKEND_OBJS:.o=.d) $(BACKEND_OBJS:.o=.o.d)) $(OUT_DIR)/kappai-monitor.d

config:
	@mkdir -p $(OUT_DIR)
	@printf 'BUILD = %s\nBACKENDS = %s\nCPU_ARCH_OPT = %s\nTSAN = %s\nTASK_BACKEND = %s\nARCH_FLAGS = %s\n' \
		'$(BUILD)' '$(BACKEND_LIST)' '$(CPU_ARCH_OPT)' '$(TSAN)' '$(TASK_BACKEND)' '$(ARCH_FLAGS)' > $(CONFIG_FILE).new
	@if cmp -s $(CONFIG_FILE).new $(CONFIG_FILE) 2>/dev/null; then rm $(CONFIG_FILE).new; \
		else mv $(CONFIG_FILE).new $(CONFIG_FILE); fi
	@cat $(CONFIG_FILE)

help:
	@echo "make config [BUILD=debug|release] [BACKENDS=$(subst $(space),$(comma),$(AVAILABLE_BACKENDS))]"
	@echo "            [CPU_ARCH_OPT=0|1] [TSAN=0|1] [TASK_BACKEND=auto|ucontext|pthread]"
	@echo "make                  kappai, kappai-cli, kappai-server, kappai-diffusion, kappai-tts, kappai-rpc-server"
	@echo "make kappai-test      backend regression tests"
	@echo "make kappai-monitor   monitor viewer"
	@echo "make clean | format | tidy | spill-check"

clean:
	rm -rf $(OUT_DIR)

NPROC       = $(shell getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)
ALL_SRCS    = $(shell find $(SRC_DIR) -type f \( -name "*.c" -o -name "*.cpp" \))
ALL_FILES   = $(ALL_SRCS) $(shell find $(SRC_DIR) -type f \( -name "*.h" -o -name "*.hpp" -o -name "*.comp" -o -name "*.glsl" \))
TIDY_LOG    := $(OUT_DIR)/tidy.log
TIDY_SRCS    = $(filter-out $(foreach a,$(filter-out $(CPU_ARCH),aarch64 x86_64),$(SRC_DIR)/backend/cpu/$(a)/%),$(ALL_SRCS))

format:
	@command -v clang-format >/dev/null 2>&1 || { echo "clang-format not found"; exit 1; }
	@printf '%s\n' $(ALL_FILES) | xargs -P $(NPROC) -I {} sh -c ' \
		echo "  FMT     {}"; \
		clang-format -i -style=file {}; \
		if [ -s {} ] && [ "$$(tail -c1 {})" != "" ]; then printf "\n" >> {}; fi; \
		chmod 644 {}'

tidy:
	@command -v clang-tidy >/dev/null 2>&1 || { echo "clang-tidy not found"; exit 1; }
	@mkdir -p $(OUT_DIR)
	@: > $(TIDY_LOG)
	@printf '%s\n' $(TIDY_SRCS) | xargs -P $(NPROC) -n 1 sh -c ' \
		echo "  TIDY    $$1"; \
		case "$$1" in \
		*/opengl/*) inc="-I$(OBJ_DIR)/backend/opengl";; \
		*/vulkan/*) inc="-I$(OBJ_DIR)/backend/vulkan";; \
		esac; \
		clang-tidy --config-file=.clang-tidy "$$1" -- $(filter-out -fvect-cost-model=% $(ARCH_FLAGS),$(CFLAGS)) $$inc -I$(SRC_DIR) >> $(TIDY_LOG) 2>&1 || true' sh
	@echo "  TIDY    done, see $(TIDY_LOG)"
