#ifndef QUANT_LAYOUT_GLSL
#define QUANT_LAYOUT_GLSL

#if defined(Q8_0)
#define SUB_BYTES 34u
#define NRAW 3
#define BLOCK_U16 17u
#define QS_U16 1u
#define RP_BLOCK_BYTES 34u
#define RP_BLOCK_ELEMS 32u
#define RP_GROUP_BYTES 272u
#elif defined(Q4_0) || defined(IQ4_NL)
#define SUB_BYTES 18u
#define NRAW 3
#define BLOCK_U16 9u
#define QS_U16 1u
#define RP_BLOCK_BYTES 18u
#define RP_BLOCK_ELEMS 32u
#define RP_GROUP_BYTES 144u
#elif defined(Q4_K)
#define SUB_BYTES 18u
#define NRAW 6
#define RP_BLOCK_BYTES 144u
#define RP_BLOCK_ELEMS 256u
#define RP_GROUP_BYTES 1152u
#elif defined(Q4_1)
#define SUB_BYTES 20u
#define NRAW 3
#define BLOCK_U16 10u
#define QS_U16 2u
#define RP_BLOCK_BYTES 20u
#define RP_BLOCK_ELEMS 32u
#define RP_GROUP_BYTES 160u
#elif defined(Q5_0)
#define SUB_BYTES 22u
#define NRAW 4
#define BLOCK_U16 11u
#define QS_U16 3u
#define RP_BLOCK_BYTES 22u
#define RP_BLOCK_ELEMS 32u
#define RP_GROUP_BYTES 176u
#elif defined(Q5_1)
#define SUB_BYTES 24u
#define NRAW 4
#define BLOCK_U16 12u
#define QS_U16 4u
#define RP_BLOCK_BYTES 24u
#define RP_BLOCK_ELEMS 32u
#define RP_GROUP_BYTES 192u
#elif defined(Q5_K)
#define BLOCK256 176u
#define NRAW 6
#elif defined(Q6_K)
#define BLOCK256 210u
#define NRAW 6
#define RP_BLOCK_BYTES 210u
#define RP_BLOCK_ELEMS 256u
#define RP_GROUP_BYTES 1680u
#elif defined(IQ2_XXS)
#define BLOCK256 66u
#define NRAW 3
#elif defined(IQ2_S)
#define BLOCK256 82u
#define NRAW 5
#elif defined(IQ3_XXS)
#define BLOCK256 98u
#define NRAW 4
#elif defined(IQ3_S)
#define BLOCK256 110u
#define NRAW 6
#elif defined(IQ4_XS)
#define BLOCK256 136u
#define NRAW 3
#elif defined(F32)
#define SUB_BYTES 128u
#define NRAW 8
#else
#define SUB_BYTES 64u
#define NRAW 4
#endif

#endif
