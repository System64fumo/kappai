#ifndef SIGINT_H
#define SIGINT_H

#include "common.h"

#include <signal.h>
#include <string.h>

static volatile sig_atomic_t g_interrupt;

static void on_sigint(int sig) {
	UNUSED(sig);
	g_interrupt = 1;
}

static void install_sigint_handler(int flags) {
	struct sigaction sa;
	memset(&sa, 0, sizeof(sa));
	sa.sa_handler = on_sigint;
	sa.sa_flags	  = flags;
	sigemptyset(&sa.sa_mask);
	sigaction(SIGINT, &sa, NULL);
}

#endif
