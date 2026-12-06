#ifndef HIX1_KERNEL_ARGS_H
#define HIX1_KERNEL_ARGS_H

#include <stdint.h>

/* Vektor-1 gfx900 kernel ABI invariants (Wave64, 0B register scratch). */
#define HIX1_WAVE_SIZE 64u
#define HIX1_HEAD_DIM 64u
#define HIX1_GATE_DIMS 12u
#define HIX1_CANON_TAPS 4u
#define HIX1_ATTN_SPLITS 16u
#define HIX1_LOG2E 1.4426950408889634f

#endif /* HIX1_KERNEL_ARGS_H */
