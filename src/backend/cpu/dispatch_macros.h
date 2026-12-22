#ifndef CPU_DISPATCH_MACROS_H
#define CPU_DISPATCH_MACROS_H

#define CPU_EXTERN_VOID(name, params, args) extern void CPU_DISPATCH_SYMBOL(name) params;
#define CPU_EXTERN_FLOAT(name, params, args) extern float CPU_DISPATCH_SYMBOL(name) params;
#define CPU_IMPL_ENTRY(name, params, args) .name = CPU_DISPATCH_SYMBOL(name),
#define CPU_DECLARE_VARIANT()                                                                      \
	CPU_QUANT_VOID_FUNCS(CPU_EXTERN_VOID)                                                          \
	CPU_QUANT_FLOAT_FUNCS(CPU_EXTERN_FLOAT)
#define CPU_DEFINE_VARIANT(name)                                                                   \
	static const cpu_quants_impl name = {CPU_QUANT_VOID_FUNCS(CPU_IMPL_ENTRY)                      \
											 CPU_QUANT_FLOAT_FUNCS(CPU_IMPL_ENTRY)};

#define CPU_WRAP_VOID(name, params, args)                                                          \
	void name params {                                                                             \
		g_impl->name args;                                                                         \
	}
#define CPU_WRAP_FLOAT(name, params, args)                                                         \
	float name params {                                                                            \
		return g_impl->name args;                                                                  \
	}

#endif
