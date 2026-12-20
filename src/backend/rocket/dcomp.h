#ifndef ROCKET_DCOMP_H
#define ROCKET_DCOMP_H

#include <stddef.h>
#include <stdint.h>

#define RKT_DCOMP_NORMAL_REGNUM 0x55555555u
#define RKT_DCOMP_LANES 16

size_t rkt_dcomp_bound(int k, int n);
int	   rkt_dcomp_promising(const uint8_t *native, size_t bytes);
int	   rkt_dcomp_encode(const uint8_t *native, int k, int n, uint8_t *dst, size_t dst_cap,
						uint32_t amounts[16], size_t *out_bytes);

#endif
