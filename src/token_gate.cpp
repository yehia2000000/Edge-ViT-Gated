#include "../include/token_gate.hpp"

unsigned int expert_queues[NUM_TOKEN_QUEUES][NUM_PATCHES];
fm_t expert_scores[NUM_TOKEN_QUEUES][NUM_PATCHES];
unsigned int expert_queue_lens[NUM_TOKEN_QUEUES];

static unsigned int reuse_tokens[NUM_PATCHES];
static unsigned int reuse_srcs[NUM_PATCHES][REUSE_TAPS];
static fm_t reuse_weights[NUM_PATCHES][REUSE_TAPS];
static unsigned int reuse_count;

void set_active_tokens(const unsigned int active_list[NUM_PATCHES], unsigned int num_active)
{
    #pragma HLS inline off

    unsigned int n = (num_active > NUM_PATCHES) ? NUM_PATCHES : num_active;

    FOR_EACH(i, n)
    {
        #pragma HLS pipeline
        #pragma HLS loop_tripcount min=1 max=NUM_PATCHES avg=NUM_PATCHES
        expert_queues[ACTIVE_QUEUE][i] = active_list[i];
        expert_scores[ACTIVE_QUEUE][i] = fm_t(1);
    }
    expert_queue_lens[ACTIVE_QUEUE] = n;
}

void set_reuse_table(
    const unsigned int reuse_list[NUM_PATCHES],
    const unsigned int reuse_src[NUM_PATCHES][REUSE_TAPS],
    const wt_reuse_t reuse_w[NUM_PATCHES][REUSE_TAPS],
    unsigned int num_reused
)
{
    #pragma HLS inline off
    #pragma HLS array_partition variable=reuse_srcs complete dim=2
    #pragma HLS array_partition variable=reuse_weights complete dim=2

    unsigned int n = (num_reused > NUM_PATCHES) ? NUM_PATCHES : num_reused;

    FOR_EACH(j, n)
    {
        #pragma HLS loop_tripcount min=0 max=NUM_PATCHES avg=NUM_PATCHES/2
        #pragma HLS pipeline II=REUSE_TAPS
        reuse_tokens[j] = reuse_list[j];
        FOR_EACH(tap, REUSE_TAPS)
        {
            reuse_srcs[j][tap] = reuse_src[j][tap];
            reuse_weights[j][tap] = fm_t(reuse_w[j][tap]);
        }
    }
    reuse_count = n;
}

void apply_reuse(patch_blocks_t x, patch_blocks_t cache_prev)
{
    #pragma HLS inline off

    FOR_EACH(j, reuse_count)
    {
        #pragma HLS loop_tripcount min=0 max=NUM_PATCHES avg=NUM_PATCHES/2
        unsigned int t = reuse_tokens[j];
        FOR_EACH(dim_block, NUM_FEATURE_BLOCKS)
        {
            // REUSE_TAPS reads from one AXI port per output block
            #pragma HLS pipeline II=REUSE_TAPS
            fm_block_t acc;
            FOR_EACH(d, FEATURE_BLOCK_SIZE)
            {
                acc[d] = 0;
            }
            FOR_EACH(tap, REUSE_TAPS)
            {
                fm_block_t src = cache_prev[reuse_srcs[j][tap]][dim_block];
                fm_t w = reuse_weights[j][tap];
                FOR_EACH(d, FEATURE_BLOCK_SIZE)
                {
                    acc[d] += src[d] * w;
                }
            }
            x[t][dim_block] = acc;
        }
    }
}

void copy_patches(patch_blocks_t src, patch_blocks_t dst)
{
    #pragma HLS inline off

    fm_block_t* src_blocks = reinterpret_cast<fm_block_t*>(src);
    fm_block_t* dst_blocks = reinterpret_cast<fm_block_t*>(dst);

    FOR_EACH(i, NUM_PATCHES * NUM_FEATURE_BLOCKS)
    {
        #pragma HLS pipeline
        dst_blocks[i] = src_blocks[i];
    }
}
