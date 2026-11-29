#include "../include/attention.hpp"
#include "../include/linear.hpp"
#include "../include/token_gate.hpp"
#include <hls_math.h>
#include <hls_stream.h>

// ============================================================================
// Edge-MoE attention, gated on query rows.
//
// The upstream code runs nq = NUM_PATCHES queries against NUM_PATCHES keys. Here the
// number of queries is a runtime value nq (the active-token queue), while keys and
// values stay dense:
//   * queries are gathered in queue order: query slot j = token expert_queues[0][j]
//   * scores and softmax info are stored per query slot (compact)
//   * attn x V results are scattered back to row expert_queues[0][j]
// The skewed pipeline (query offset o starts at key o and finishes at key o-1 of the
// next block) is unchanged; only the loop bounds and the "last block" checks use nq
// instead of NUM_PATCHES. With nq == NUM_PATCHES and an identity queue the arithmetic
// and the order of every stream are identical to upstream.
// ============================================================================

static constexpr unsigned int DIM_PER_HEAD = FEATURE_DIM / NUM_HEADS;
static constexpr unsigned int Q_BLOCKS_MAX = (NUM_PATCHES + ATTN_MATMUL_PARALLEL - 1) / ATTN_MATMUL_PARALLEL;

fm_t attn_scale;

void read_q(hls::stream<fm_block_t>& q_stream, patch_blocks_t q, unsigned int nq)
{
    #pragma HLS inline off

    FOR_EACH(slot, nq)
    {
        #pragma HLS loop_tripcount min=1 max=NUM_PATCHES avg=NUM_PATCHES
        unsigned int patch = expert_queues[ACTIVE_QUEUE][slot];
        FOR_BLOCK(in_dim, FEATURE_DIM, FEATURE_BLOCK_SIZE)
        {
            #pragma HLS pipeline

            q_stream << q[patch][in_dim_block];
        }
    }
}

void read_kv(hls::stream<fm_block_t>& k_stream, patch_blocks_t k, unsigned int nq)
{
    #pragma HLS inline off

    constexpr unsigned int q_patch_step = ATTN_MATMUL_PARALLEL;
    const unsigned int q_patch_limit = nq + ATTN_MATMUL_PARALLEL - 1;
    const unsigned int overflow_iters = q_patch_limit % q_patch_step;

    for (unsigned int q_patch_base = 0; q_patch_base < q_patch_limit; q_patch_base += q_patch_step)
    {
        #pragma HLS loop_tripcount min=1 max=Q_BLOCKS_MAX avg=Q_BLOCKS_MAX
        FOR_EACH(k_patch, NUM_PATCHES)
        {
            FOR_BLOCK(dim, FEATURE_DIM, FEATURE_BLOCK_SIZE)
            {
                #pragma HLS pipeline
                if (overflow_iters > 0 && q_patch_base >= nq && k_patch >= overflow_iters) return;

                k_stream << k[k_patch][dim_block];
            }
        }
    }
}

void compute_q_matmul_k(
    hls::stream<attn_parallel_t>& attn_stream,
    hls::stream<fm_block_t>& q_stream,
    hls::stream<fm_block_t>& k_stream,
    unsigned int nq
)
{
    #pragma HLS inline off

    fm_blocks_t q_blocks[ATTN_MATMUL_PARALLEL];
    #pragma HLS array_partition variable=q_blocks complete dim=1

    // Score accumulators. Upstream added every dim block into its head's accumulator, a
    // loop-carried dependence of distance 1 that HLS cannot close at 300 MHz (II = 2).
    // Here the addends of two consecutive dim blocks are summed first (even block parked in
    // pair_prev, odd block adds it), so each accumulator is touched only on odd blocks:
    // distance 2. Fixed-point addition is exact, so the result is bit-identical.
    fm_t attn_blocks[ATTN_MATMUL_PARALLEL][NUM_HEADS];
    #pragma HLS array_partition variable=attn_blocks complete dim=1
    #pragma HLS array_partition variable=attn_blocks complete dim=2
    fm_t pair_prev[ATTN_MATMUL_PARALLEL];
    #pragma HLS array_partition variable=pair_prev complete dim=1

    static_assert(ATTN_MATMUL_PARALLEL < NUM_PATCHES, "ATTN_MATMUL_PARALLEL must be less than NUM_PATCHES");
    static_assert((DIM_PER_HEAD / FEATURE_BLOCK_SIZE) % 2 == 0, "pairwise accumulation needs an even number of blocks per head");

    constexpr unsigned int q_patch_step = ATTN_MATMUL_PARALLEL;
    const unsigned int q_patch_limit = nq + ATTN_MATMUL_PARALLEL - 1;
    const unsigned int overflow_iters = q_patch_limit % q_patch_step;

    for (unsigned int q_patch_base = 0; q_patch_base < q_patch_limit; q_patch_base += q_patch_step)
    {
        #pragma HLS loop_tripcount min=1 max=Q_BLOCKS_MAX avg=Q_BLOCKS_MAX
        FOR_EACH(k_patch, NUM_PATCHES)
        {
            FOR_BLOCK(dim, FEATURE_DIM, FEATURE_BLOCK_SIZE)
            {
                #pragma HLS pipeline
                #pragma HLS dependence variable=attn_blocks inter true distance=2
                if (overflow_iters > 0 && q_patch_base >= nq && k_patch >= overflow_iters) return;

                if (k_patch < ATTN_MATMUL_PARALLEL && q_patch_base + k_patch < nq)
                {
                    q_stream >> q_blocks[k_patch][dim_block];
                }

                fm_block_t k_block;
                k_stream >> k_block;

                static_assert(DIM_PER_HEAD % FEATURE_BLOCK_SIZE == 0, "DIM_PER_HEAD must be a multiple of FEATURE_BLOCK_SIZE");
                constexpr unsigned int blocks_per_head = DIM_PER_HEAD / FEATURE_BLOCK_SIZE;
                unsigned int head = dim_block / blocks_per_head;
                bool odd_block = (dim_block & 1) != 0;
                bool first_pair = (dim_block % blocks_per_head) == 1;   // first odd block of a head
                FOR_OFFSET_UNSAFE(q_patch)
                {
                    fm_block_t q_block = q_blocks[q_patch_offset][dim_block];

                    fm_t attn_addend = 0;
                    FOR_OFFSET(dim)
                    {
                        attn_addend += q_block[dim_offset] * k_block[dim_offset];
                    }
                    attn_addend *= attn_scale;
                    if (!odd_block)
                    {
                        pair_prev[q_patch_offset] = attn_addend;
                    }
                    else
                    {
                        // attn_blocks is read and written on odd blocks only (true distance 2);
                        // the first pair of each head starts it from zero
                        fm_t pair_sum = pair_prev[q_patch_offset] + attn_addend;
                        fm_t acc = first_pair ? fm_t(0) : attn_blocks[q_patch_offset][head];
                        attn_blocks[q_patch_offset][head] = acc + pair_sum;
                    }
                }

                if (dim_block == dim_iters - 1)
                {
                    #pragma HLS occurrence cycle=dim_iters

                    attn_parallel_t finalized;
                    FOR_OFFSET_UNSAFE(q_patch)
                    {
                        FOR_EACH(head, NUM_HEADS)
                        {
                            finalized[q_patch_offset][head] = attn_blocks[q_patch_offset][head];
                        }
                    }
                    attn_stream << finalized;
                }
            }
        }
    }
}

void finalize_attn(
    hls::stream<attn_parallel_t>& qxk_stream,
    hls::stream<heads_t>& attn_stream,
    hls::stream<softmax_info_row_t>& attn_softmax_info_stream,
    unsigned int nq
)
{
    #pragma HLS inline off

    fm_t softmax_sums[ATTN_MATMUL_PARALLEL][NUM_HEADS];
    #pragma HLS array_partition variable=softmax_sums complete dim=1
    #pragma HLS array_partition variable=softmax_sums complete dim=2
    fm_t softmax_biases[ATTN_MATMUL_PARALLEL][NUM_HEADS];
    #pragma HLS array_partition variable=softmax_biases complete dim=1
    #pragma HLS array_partition variable=softmax_biases complete dim=2

    heads_t attn_blocks[ATTN_MATMUL_PARALLEL];
    #pragma HLS array_partition variable=attn_blocks complete dim=1

    constexpr unsigned int q_patch_unadjusted_step = ATTN_MATMUL_PARALLEL;
    const unsigned int q_patch_unadjusted_limit = nq + ATTN_MATMUL_PARALLEL - 1;
    const unsigned int overflow_iters = q_patch_unadjusted_limit % q_patch_unadjusted_step;

    for (unsigned int q_patch_unadjusted_base = 0, q_patch_unadjusted_block = 0;
         q_patch_unadjusted_base < q_patch_unadjusted_limit;
         q_patch_unadjusted_base += q_patch_unadjusted_step, q_patch_unadjusted_block++)
    {
        #pragma HLS loop_tripcount min=1 max=Q_BLOCKS_MAX avg=Q_BLOCKS_MAX
        FOR_EACH(k_patch, NUM_PATCHES)
        {
            FOR_OFFSET_UNSAFE(q_patch_unadjusted)
            {
                #pragma HLS pipeline
                #pragma HLS dependence variable=softmax_sums inter true distance=q_patch_unadjusted_step
                #pragma HLS dependence variable=softmax_biases inter true distance=q_patch_unadjusted_step
                if (overflow_iters > 0 && q_patch_unadjusted_base >= nq && k_patch >= overflow_iters) return;

                if (q_patch_unadjusted_offset == 0)
                {
                    #pragma HLS occurrence cycle=q_patch_unadjusted_step
                    attn_parallel_t attn_blocks_packed;
                    qxk_stream >> attn_blocks_packed;
                    FOR_EACH(unpack_idx, ATTN_MATMUL_PARALLEL)
                    {
                        attn_blocks[unpack_idx] = attn_blocks_packed[unpack_idx];
                    }
                }

                softmax_info_row_t softmax_info_row;
                FOR_EACH(head, NUM_HEADS)
                {
                    fm_t attn_head = attn_blocks[q_patch_unadjusted_offset][head];
                    fm_t curr_softmax_sum = 0.0;
                    fm_t curr_softmax_bias = ap_fixed_min<fm_t>();
                    if (k_patch != q_patch_unadjusted_offset)
                    {
                        curr_softmax_sum = softmax_sums[q_patch_unadjusted_offset][head];
                        curr_softmax_bias = softmax_biases[q_patch_unadjusted_offset][head];
                    }

                    auto exp_arg_noclip = curr_softmax_bias - attn_head;
                    bool is_new_bias = hls::signbit(exp_arg_noclip);
                    fm_t exp_arg = (is_new_bias) ? fm_t(exp_arg_noclip) : fm_t(-exp_arg_noclip);
                    fm_t exp = hls::exp(exp_arg);
                    if (is_new_bias)
                    {
                        curr_softmax_sum *= exp;
                        curr_softmax_sum += 1;
                        curr_softmax_bias = attn_head;
                    }
                    else
                    {
                        curr_softmax_sum += exp;
                    }

                    fm_t curr_softmax_sum_recip = hls::recip(curr_softmax_sum);
                    softmax_sums[q_patch_unadjusted_offset][head] = curr_softmax_sum;
                    softmax_biases[q_patch_unadjusted_offset][head] = curr_softmax_bias;
                    softmax_info_row[head * 2] = curr_softmax_sum_recip;
                    softmax_info_row[head * 2 + 1] = curr_softmax_bias;
                }

                unsigned int q_patch = (k_patch >= q_patch_unadjusted_offset) ? q_patch_unadjusted : q_patch_unadjusted - ATTN_MATMUL_PARALLEL;
                bool q_patch_valid = ((k_patch >= q_patch_unadjusted_offset) || (q_patch_unadjusted_block > 0)) && (q_patch < nq);
                if (q_patch_valid && k_patch == ((q_patch_unadjusted_offset == 0) ? (NUM_PATCHES - 1) : (q_patch_unadjusted_offset - 1)))
                {
                    #pragma HLS occurrence cycle=(NUM_PATCHES + 1)
                    attn_softmax_info_stream << softmax_info_row;
                }
                attn_stream << attn_blocks[q_patch_unadjusted_offset];
            }
        }
    }
}

void write_attn(
    hls::stream<heads_t>& attn_stream,
    qxk_out_t attn,
    unsigned int nq
)
{
    #pragma HLS inline off

    constexpr unsigned int q_patch_step = ATTN_MATMUL_PARALLEL;
    const unsigned int q_patch_limit = nq + ATTN_MATMUL_PARALLEL - 1;
    const unsigned int q_patch_block_limit = q_patch_limit / q_patch_step;
    const unsigned int overflow_iters = q_patch_limit % q_patch_step;

    FOR_EACH(q_patch_block, q_patch_block_limit)
    {
        #pragma HLS loop_tripcount min=1 max=Q_BLOCKS_MAX avg=Q_BLOCKS_MAX
        FOR_EACH(k_patch, NUM_PATCHES)
        {
            FOR_EACH(q_patch_offset, q_patch_step)
            {
                #pragma HLS pipeline
                attn_stream >> attn[q_patch_block][k_patch][q_patch_offset];
            }
        }
    }
    FOR_EACH(k_patch, overflow_iters)
    {
        #pragma HLS loop_tripcount min=0 max=ATTN_MATMUL_PARALLEL-1
        FOR_EACH(q_patch_offset, q_patch_step)
        {
            #pragma HLS pipeline
            attn_stream >> attn[q_patch_block_limit][k_patch][q_patch_offset];
        }
    }
}

void write_attn_softmax_info(
    hls::stream<softmax_info_row_t>& attn_softmax_info_stream,
    softmax_info_t attn_softmax_info,
    unsigned int nq
)
{
    #pragma HLS inline off

    FOR_EACH(q_patch, nq)
    {
        #pragma HLS loop_tripcount min=1 max=NUM_PATCHES avg=NUM_PATCHES
        #pragma HLS pipeline
        attn_softmax_info_stream >> attn_softmax_info[q_patch];
    }
}

void compute_q_matmul_k(
    patch_blocks_t q,
    patch_blocks_t k,
    qxk_out_t attn,
    softmax_info_t attn_softmax_info,
    unsigned int nq
)
{
    #pragma HLS inline off
    #pragma HLS dataflow

    hls::stream<fm_block_t> q_stream("q_stream");
    hls::stream<fm_block_t> k_stream("k_stream");
    hls::stream<attn_parallel_t> qxk_stream("qxk_stream");
    hls::stream<heads_t> attn_stream("attn_stream");
    hls::stream<softmax_info_row_t> attn_softmax_info_stream("attn_softmax_info_stream");

    read_q(q_stream, q, nq);
    read_kv(k_stream, k, nq);
    compute_q_matmul_k(qxk_stream, q_stream, k_stream, nq);
    finalize_attn(qxk_stream, attn_stream, attn_softmax_info_stream, nq);
    write_attn(attn_stream, attn, nq);
    write_attn_softmax_info(attn_softmax_info_stream, attn_softmax_info, nq);
}

void read_attn(
    hls::stream<heads_t>& attn_stream,
    qxk_out_t attn,
    unsigned int nq
)
{
    #pragma HLS inline off

    constexpr unsigned int q_patch_step = ATTN_MATMUL_PARALLEL;
    const unsigned int q_patch_limit = nq + ATTN_MATMUL_PARALLEL - 1;
    const unsigned int q_patch_block_limit = q_patch_limit / q_patch_step;
    const unsigned int overflow_iters = q_patch_limit % q_patch_step;

    FOR_EACH(q_patch_block, q_patch_block_limit)
    {
        #pragma HLS loop_tripcount min=1 max=Q_BLOCKS_MAX avg=Q_BLOCKS_MAX
        FOR_EACH(k_patch, NUM_PATCHES)
        {
            FOR_EACH(q_patch_offset, q_patch_step)
            {
                #pragma HLS pipeline
                attn_stream << attn[q_patch_block][k_patch][q_patch_offset];
            }
        }
    }
    FOR_EACH(k_patch, overflow_iters)
    {
        #pragma HLS loop_tripcount min=0 max=ATTN_MATMUL_PARALLEL-1
        FOR_EACH(q_patch_offset, q_patch_step)
        {
            #pragma HLS pipeline
            attn_stream << attn[q_patch_block_limit][k_patch][q_patch_offset];
        }
    }
}

void prepare_attn(
    hls::stream<heads_t>& attn_stream,
    hls::stream<attn_parallel_t>& qxk_out_stream,
    unsigned int nq
)
{
    #pragma HLS inline off

    heads_t attn_blocks[ATTN_MATMUL_PARALLEL];
    #pragma HLS array_partition variable=attn_blocks complete dim=1

    constexpr unsigned int q_patch_step = ATTN_MATMUL_PARALLEL;
    const unsigned int q_patch_limit = nq + ATTN_MATMUL_PARALLEL - 1;
    const unsigned int overflow_iters = q_patch_limit % q_patch_step;

    for (unsigned int q_patch_base = 0; q_patch_base < q_patch_limit; q_patch_base += q_patch_step)
    {
        #pragma HLS loop_tripcount min=1 max=Q_BLOCKS_MAX avg=Q_BLOCKS_MAX
        FOR_EACH(k_patch, NUM_PATCHES)
        {
            FOR_OFFSET_UNSAFE(q_patch)
            {
                #pragma HLS pipeline
                if (overflow_iters > 0 && q_patch_base >= nq && k_patch >= overflow_iters) return;

                attn_stream >> attn_blocks[q_patch_offset];
                if (q_patch_offset == q_patch_step - 1)
                {
                    #pragma HLS occurrence cycle=q_patch_step
                    attn_parallel_t attn_packed;
                    FOR_EACH(pack_idx, ATTN_MATMUL_PARALLEL)
                    {
                        attn_packed[pack_idx] = attn_blocks[pack_idx];
                    }
                    qxk_out_stream << attn_packed;
                }
            }
        }
    }
}

void read_attn_softmax_info(
    hls::stream<softmax_info_row_t>& attn_softmax_info_stream,
    softmax_info_t attn_softmax_info,
    unsigned int nq
)
{
    #pragma HLS inline off

    FOR_EACH(q_patch, nq)
    {
        #pragma HLS loop_tripcount min=1 max=NUM_PATCHES avg=NUM_PATCHES
        #pragma HLS pipeline
        attn_softmax_info_stream << attn_softmax_info[q_patch];
    }
}

void write_attn_matmul_v(
    patch_blocks_t attn_matmul_v,
    hls::stream<fm_block_t>& attn_matmul_v_stream,
    unsigned int nq
)
{
    #pragma HLS inline off

    FOR_EACH(slot, nq)
    {
        #pragma HLS loop_tripcount min=1 max=NUM_PATCHES avg=NUM_PATCHES
        unsigned int patch = expert_queues[ACTIVE_QUEUE][slot];
        FOR_BLOCK(dim, FEATURE_DIM, FEATURE_BLOCK_SIZE)
        {
            #pragma HLS pipeline

            attn_matmul_v_stream >> attn_matmul_v[patch][dim_block];
        }
    }
}

void compute_attn_matmul_v(
    hls::stream<fm_block_t>& attn_matmul_v_stream,
    hls::stream<attn_parallel_t>& qxk_out_stream,
    hls::stream<softmax_info_row_t>& attn_softmax_info_stream,
    hls::stream<fm_block_t>& v_stream,
    unsigned int nq
)
{
    #pragma HLS inline off

    fm_blocks_t acc_blocks[ATTN_MATMUL_PARALLEL];
    #pragma HLS array_partition variable=acc_blocks complete dim=1
    fm_t attn[ATTN_MATMUL_PARALLEL][NUM_HEADS];
    #pragma HLS array_partition variable=attn complete dim=1
    #pragma HLS array_partition variable=attn complete dim=2
    softmax_info_row_t attn_softmax_info[ATTN_MATMUL_PARALLEL];
    #pragma HLS array_partition variable=attn_softmax_info complete dim=1

    constexpr unsigned int attn_patch_step = ATTN_MATMUL_PARALLEL;
    const unsigned int attn_patch_limit = nq + ATTN_MATMUL_PARALLEL - 1;
    const unsigned int overflow_iters = attn_patch_limit % attn_patch_step;

    for (unsigned int attn_patch_base = 0, attn_patch_block = 0;
         attn_patch_base < attn_patch_limit;
         attn_patch_base += attn_patch_step, attn_patch_block++)
    {
        #pragma HLS loop_tripcount min=1 max=Q_BLOCKS_MAX avg=Q_BLOCKS_MAX
        FOR_EACH(v_patch, NUM_PATCHES)
        {
            FOR_BLOCK(dim, FEATURE_DIM, FEATURE_BLOCK_SIZE)
            {
                #pragma HLS pipeline
                if (overflow_iters > 0 && attn_patch_base >= nq && v_patch >= overflow_iters) return;

                if (dim_block == 0)
                {
                    #pragma HLS occurrence cycle=dim_iters

                    if (v_patch < ATTN_MATMUL_PARALLEL && attn_patch_base + v_patch < nq)
                    {
                        attn_softmax_info_stream >> attn_softmax_info[v_patch];
                    }

                    attn_parallel_t attn_packed;
                    qxk_out_stream >> attn_packed;
                    FOR_OFFSET_UNSAFE(attn_patch)
                    {
                        FOR_EACH(head, NUM_HEADS)
                        {
                            fm_t softmax_sum_recip = attn_softmax_info[attn_patch_offset][head * 2];
                            fm_t softmax_bias = attn_softmax_info[attn_patch_offset][head * 2 + 1];
                            attn[attn_patch_offset][head] = (
                                hls::exp(fm_t(attn_packed[attn_patch_offset][head] - softmax_bias))
                                * softmax_sum_recip
                            );
                        }
                    }
                }

                fm_block_t v_block;
                v_stream >> v_block;

                static_assert(DIM_PER_HEAD % FEATURE_BLOCK_SIZE == 0, "DIM_PER_HEAD must be a multiple of FEATURE_BLOCK_SIZE");
                unsigned int head = dim_block / (DIM_PER_HEAD / FEATURE_BLOCK_SIZE);
                FOR_OFFSET_UNSAFE(attn_patch)
                {
                    fm_block_t acc_block;
                    FOR_OFFSET(dim)
                    {
                        acc_block[dim_offset] = v_block[dim_offset] * attn[attn_patch_offset][head];
                    }

                    if (v_patch != attn_patch_offset)
                    {
                        acc_block += acc_blocks[attn_patch_offset][dim_block];
                    }
                    acc_blocks[attn_patch_offset][dim_block] = acc_block;
                }

                if (v_patch == NUM_PATCHES - 1)
                {
                    if (attn_patch_base < nq)
                    {
                        attn_matmul_v_stream << acc_blocks[0][dim_block];
                    }
                }
                else if (v_patch < ATTN_MATMUL_PARALLEL - 1 && attn_patch_block > 0)
                {
                    attn_matmul_v_stream << acc_blocks[v_patch + 1][dim_block];
                }
            }
        }
    }
}

void compute_attn_matmul_v(
    patch_blocks_t v,
    qxk_out_t attn,
    softmax_info_t attn_softmax_info,
    patch_blocks_t attn_matmul_v,
    unsigned int nq
)
{
    #pragma HLS inline off
    #pragma HLS dataflow

    hls::stream<fm_block_t> attn_matmul_v_stream("attn_matmul_v_stream");
    hls::stream<heads_t> attn_stream("attn_stream");
    hls::stream<attn_parallel_t> qxk_out_stream("qxk_out_stream");
    hls::stream<softmax_info_row_t> attn_softmax_info_stream("attn_softmax_info_stream");
    hls::stream<fm_block_t> v_stream("v_stream");

    read_kv(v_stream, v, nq);
    read_attn(attn_stream, attn, nq);
    read_attn_softmax_info(attn_softmax_info_stream, attn_softmax_info, nq);
    prepare_attn(attn_stream, qxk_out_stream, nq);
    compute_attn_matmul_v(attn_matmul_v_stream, qxk_out_stream, attn_softmax_info_stream, v_stream, nq);
    write_attn_matmul_v(attn_matmul_v, attn_matmul_v_stream, nq);
}
