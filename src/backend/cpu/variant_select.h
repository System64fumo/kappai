#ifndef CPU_VARIANT_SELECT_H
#define CPU_VARIANT_SELECT_H

static bool variant_parse(const char *text, cpu_variant *out) {
	for (int v = 0; v < CPU_VARIANT_COUNT; v++) {
		if (strcmp(text, cpu_variant_name((cpu_variant)v)) == 0) {
			*out = (cpu_variant)v;
			return true;
		}
	}
	return false;
}

static cpu_variant select_variant(void) {
	const char *requested = getenv("KAPPAI_CPU_VARIANT");
	if (requested && *requested && strcmp(requested, "auto") != 0) {
		cpu_variant variant;
		if (!variant_parse(requested, &variant)) {
			WARN("cpu: unknown KAPPAI_CPU_VARIANT '%s'; using automatic selection", requested);
		} else if (!cpu_variant_available(variant)) {
			WARN("cpu: KAPPAI_CPU_VARIANT '%s' is not supported by this CPU; using automatic "
				 "selection",
				 requested);
		} else {
			INFO("cpu: using forced quant variant '%s'", requested);
			return variant;
		}
	}
	return cpu_variant_select();
}

static void __attribute__((constructor)) cpu_quants_dispatch_init(void) {
	g_variant = select_variant();
	g_impl	  = impl_for(g_variant);
}

#endif
