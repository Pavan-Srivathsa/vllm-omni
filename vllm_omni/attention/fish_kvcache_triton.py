# tell the style checker that capital-letter argument names are fine
# ruff: noqa: N803

from __future__ import annotations                              # lets newer type hints work

import torch                                                    # PyTorch, for tensors

try:                                                            # try to load Triton, it may not be installed
    import triton                                               # Triton: write GPU kernels in Python
    import triton.language as tl                                # tl = the commands used inside a kernel
# Triton is missing or broken (like on your Mac)
except Exception as exc:  # pragma: no cover - depends on optional Triton install
    triton = None                                               # mark Triton as not there
    tl = None                                                   # same for tl
    _LOAD_ERROR: Exception | None = exc                         # keep the error so we can show it later
else:                                                           # Triton loaded fine
    _LOAD_ERROR = None                                          # so there is no error to keep

_BLOCK_SIZE = 16                                                # one cache block holds 16 tokens
_HEAD_DIM = 128                                                 # each head works with 128 numbers
_BLOCK_N = 128                                                  # the kernel reads 128 tokens per loop step (8 cache blocks)


def is_available() -> bool:                                     # can we use the fast kernel at all?
    # yes only if Triton loaded with no error
    return _LOAD_ERROR is None and triton is not None and tl is not None


def load_error() -> Exception | None:                           # why did Triton fail to load?
    return _LOAD_ERROR                                          # give back the saved error (None if all is fine)


if is_available():                                              # only build the kernels if Triton is there

    @triton.jit                                                 # compile the function below into a GPU kernel
    def _small_decode_kernel(                                   # KERNEL 1: short inputs, up to 1,024 tokens
        Q,                                                      # queries: [users, query heads, 128]
        K,                                                      # cached keys: [blocks, 16, KV heads, 128]
        V,                                                      # cached values: same shape as K
        BLOCK_TABLE,                                            # which physical blocks each user owns
        SEQ_LENS,                                               # how many tokens each user has
        OUT,                                                    # where the answer is written
        SCALE: tl.constexpr,                                    # 1 / sqrt(128), constexpr = fixed when compiled
        MAX_SEQ_LEN: tl.constexpr,                              # passed in, but never used in this kernel (our PR idea)
        MAX_BLOCKS_PER_SEQ: tl.constexpr,                       # width of the block table
        NUM_Q_HEADS: tl.constexpr,                              # number of query heads
        NUM_KV_HEADS: tl.constexpr,                             # number of KV heads
        KV_GROUP: tl.constexpr,                                 # how many query heads share one KV head
        BLOCK_H: tl.constexpr,                                  # KV_GROUP rounded up to 1, 2, 4, 8...
        BLOCK_D: tl.constexpr,                                  # head size, 128
        BLOCK_N: tl.constexpr,                                  # tokens read per step, 128
        GUARD_MAX_SEQ_LEN: tl.constexpr,                        # 0 = no limit, else skip users longer than this
    ):
        batch_id = tl.program_id(0)                             # which user this copy works on
        kv_head = tl.program_id(1)                              # which KV head this copy works on

        offs_h = tl.arange(0, BLOCK_H)                          # 0, 1, 2... one slot per query head in the group
        offs_d = tl.arange(0, BLOCK_D)                          # 0 to 127, one per number in the head
        offs_n = tl.arange(0, BLOCK_N)                          # 0 to 127, one per token in this step
        q_heads = kv_head * KV_GROUP + offs_h                   # the query heads that share this KV head
        mask_h = offs_h < KV_GROUP                              # True for real heads, False for padding slots

        # where this user's queries sit in memory
        q_offsets = batch_id * NUM_Q_HEADS * BLOCK_D + q_heads[:, None] * BLOCK_D + offs_d[None, :]
        # load the queries, padding slots become 0
        q = tl.load(Q + q_offsets, mask=mask_h[:, None], other=0.0)

        seq_len = tl.load(SEQ_LENS + batch_id)                  # load this user's token count
        if GUARD_MAX_SEQ_LEN and seq_len > GUARD_MAX_SEQ_LEN:   # too long for this kernel?
            return                                              # then stop, the split kernels handle this user

        m_i = tl.full((BLOCK_H,), -float("inf"), tl.float32)    # m: biggest score so far, starts at -infinity
        l_i = tl.zeros((BLOCK_H,), tl.float32)                  # l: total so far, starts at 0
        acc = tl.zeros((BLOCK_H, BLOCK_D), tl.float32)          # acc: answer so far, starts at 0

        start_n = 0                                             # start at token 0
        while start_n < seq_len:                                # keep going until all tokens are read
            cur_n = start_n + offs_n                            # token numbers for this step
            mask_n = cur_n < seq_len                            # True for real tokens, False past the end
            logical_block = cur_n // 16                         # which logical block each token is in (token 37 -> 2)
            block_offset = cur_n - logical_block * 16           # position inside that block (token 37 -> 5)
            physical_block = tl.load(                           # look up the physical block in the block table
                # this user's row, then the logical block
                BLOCK_TABLE + batch_id * MAX_BLOCKS_PER_SEQ + logical_block,
                mask=mask_n,                                    # only look up real tokens
                other=0,                                        # fake tokens get 0, they are hidden later
            )

            kv_offsets = (                                      # exact spot in memory of each token's K and V
                # block x 16 + position, then pick the KV head
                (physical_block[:, None] * 16 + block_offset[:, None]) * NUM_KV_HEADS + kv_head
            ) * BLOCK_D + offs_d[None, :]                       # x 128 numbers per head, + each number's place
            # load the keys, fake tokens become 0
            k = tl.load(K + kv_offsets, mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * SCALE                 # scores: query times every key, then scaled
            # fake heads and tokens get -infinity, so share 0
            qk = tl.where(mask_h[:, None] & mask_n[None, :], qk, -float("inf"))

            # load the values from the same spots
            v = tl.load(V + kv_offsets, mask=mask_n[:, None], other=0.0)
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))         # new biggest score: old max or this step's max
            p = tl.exp(qk - m_new[:, None])                     # this step's shares, not divided yet
            alpha = tl.exp(m_i - m_new)                         # how much to shrink the old totals (your "scale")
            # shrink old answer, add this step's shares x values
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            l_i = l_i * alpha + tl.sum(p, axis=1)               # shrink old total, add this step's shares
            m_i = m_new                                         # remember the new biggest score
            start_n += BLOCK_N                                  # move on to the next 128 tokens

        denom = tl.where(l_i > 0.0, l_i, 1.0)                   # avoid dividing by 0
        # final answer = acc / l (0 if there were no tokens)
        result = tl.where(l_i[:, None] > 0.0, acc / denom[:, None], 0.0)
        # where this answer goes in the output
        out_offsets = batch_id * NUM_Q_HEADS * BLOCK_D + q_heads[:, None] * BLOCK_D + offs_d[None, :]
        # write the answer, real heads only
        tl.store(OUT + out_offsets, result, mask=mask_h[:, None])

    @triton.jit                                                 # compile the function below into a GPU kernel
    def _split_partial_decode_kernel(                           # KERNEL 2: long inputs, each copy does one 1,024-token piece
        Q,                                                      # queries
        K,                                                      # cached keys
        V,                                                      # cached values
        BLOCK_TABLE,                                            # which physical blocks each user owns
        SEQ_LENS,                                               # how many tokens each user has
        PARTIAL_M,                                              # save each piece's m here
        PARTIAL_L,                                              # save each piece's l here
        PARTIAL_ACC,                                            # save each piece's acc here
        SCALE: tl.constexpr,                                    # 1 / sqrt(128)
        MAX_BLOCKS_PER_SEQ: tl.constexpr,                       # width of the block table
        NUM_Q_HEADS: tl.constexpr,                              # number of query heads
        NUM_KV_HEADS: tl.constexpr,                             # number of KV heads
        KV_GROUP: tl.constexpr,                                 # query heads per KV head
        BLOCK_H: tl.constexpr,                                  # KV_GROUP rounded up to 1, 2, 4, 8...
        BLOCK_D: tl.constexpr,                                  # head size, 128
        BLOCK_N: tl.constexpr,                                  # tokens read per step, 128
        SPLIT_TOKENS: tl.constexpr,                             # tokens per piece, 1,024
        BATCH_SIZE: tl.constexpr,                               # number of users
        MIN_SEQ_LEN: tl.constexpr,                              # skip users shorter than this (1,025)
    ):
        batch_id = tl.program_id(0)                             # which user
        kv_head = tl.program_id(1)                              # which KV head
        split_id = tl.program_id(2)                             # which 1,024-token piece (new compared to kernel 1)

        offs_h = tl.arange(0, BLOCK_H)                          # query head slots
        offs_d = tl.arange(0, BLOCK_D)                          # 0 to 127, numbers in the head
        offs_n = tl.arange(0, BLOCK_N)                          # 0 to 127, tokens in this step
        q_heads = kv_head * KV_GROUP + offs_h                   # the query heads that share this KV head
        mask_h = offs_h < KV_GROUP                              # True for real heads, False for padding

        # where this piece's m and l are saved
        partial_head_offsets = (split_id * BATCH_SIZE + batch_id) * NUM_Q_HEADS + q_heads
        # where this piece's acc is saved
        partial_acc_offsets = partial_head_offsets[:, None] * BLOCK_D + offs_d[None, :]

        seq_len = tl.load(SEQ_LENS + batch_id)                  # load this user's token count
        if MIN_SEQ_LEN and seq_len < MIN_SEQ_LEN:               # short user? kernel 1 already did it
            return                                              # so stop

        m_i = tl.full((BLOCK_H,), -float("inf"), tl.float32)    # m starts at -infinity
        l_i = tl.zeros((BLOCK_H,), tl.float32)                  # l starts at 0
        acc = tl.zeros((BLOCK_H, BLOCK_D), tl.float32)          # acc starts at 0

        split_begin = split_id * SPLIT_TOKENS                   # first token of this piece
        if split_begin >= seq_len:                              # this user has no tokens in this piece?
            # save an empty m
            tl.store(PARTIAL_M + partial_head_offsets, m_i, mask=mask_h)
            # save an empty l
            tl.store(PARTIAL_L + partial_head_offsets, l_i, mask=mask_h)
            # save an empty acc
            tl.store(PARTIAL_ACC + partial_acc_offsets, acc, mask=mask_h[:, None])
            return                                              # and stop

        # where this user's queries sit in memory
        q_offsets = batch_id * NUM_Q_HEADS * BLOCK_D + q_heads[:, None] * BLOCK_D + offs_d[None, :]
        # load the queries
        q = tl.load(Q + q_offsets, mask=mask_h[:, None], other=0.0)

        # walk through this piece, 128 tokens at a time
        for split_offset in tl.range(0, SPLIT_TOKENS, BLOCK_N):
            cur_n = split_begin + split_offset + offs_n         # token numbers for this step
            mask_n = cur_n < seq_len                            # True for real tokens, False past the end
            logical_block = cur_n // 16                         # which logical block each token is in
            block_offset = cur_n - logical_block * 16           # position inside that block
            physical_block = tl.load(                           # look up the physical block
                # this user's row, then the logical block
                BLOCK_TABLE + batch_id * MAX_BLOCKS_PER_SEQ + logical_block,
                mask=mask_n,                                    # only look up real tokens
                other=0,                                        # fake tokens get 0
            )

            kv_offsets = (                                      # exact spot in memory of each token's K and V
                # block x 16 + position, then pick the KV head
                (physical_block[:, None] * 16 + block_offset[:, None]) * NUM_KV_HEADS + kv_head
            ) * BLOCK_D + offs_d[None, :]                       # x 128 numbers per head, + each number's place
            # load the keys
            k = tl.load(K + kv_offsets, mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * SCALE                 # scores: query times every key, then scaled
            # fake heads and tokens get -infinity
            qk = tl.where(mask_h[:, None] & mask_n[None, :], qk, -float("inf"))

            # load the values
            v = tl.load(V + kv_offsets, mask=mask_n[:, None], other=0.0)
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))         # new biggest score
            p = tl.exp(qk - m_new[:, None])                     # this step's shares, not divided yet
            alpha = tl.exp(m_i - m_new)                         # how much to shrink the old totals
            # update the answer so far
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            l_i = l_i * alpha + tl.sum(p, axis=1)               # update the total so far
            m_i = m_new                                         # remember the new biggest score

        # save this piece's m (no dividing yet)
        tl.store(PARTIAL_M + partial_head_offsets, m_i, mask=mask_h)
        # save this piece's l
        tl.store(PARTIAL_L + partial_head_offsets, l_i, mask=mask_h)
        # save this piece's acc
        tl.store(PARTIAL_ACC + partial_acc_offsets, acc, mask=mask_h[:, None])

    @triton.jit                                                 # compile the function below into a GPU kernel
    def _split_combine_decode_kernel(                           # KERNEL 3: join all the pieces into one answer
        SEQ_LENS,                                               # how many tokens each user has
        PARTIAL_M,                                              # m from every piece
        PARTIAL_L,                                              # l from every piece
        PARTIAL_ACC,                                            # acc from every piece
        OUT,                                                    # where the final answer is written
        NUM_Q_HEADS: tl.constexpr,                              # number of query heads
        NUM_KV_HEADS: tl.constexpr,                             # number of KV heads
        KV_GROUP: tl.constexpr,                                 # query heads per KV head
        BLOCK_H: tl.constexpr,                                  # KV_GROUP rounded up to 1, 2, 4, 8...
        BLOCK_D: tl.constexpr,                                  # head size, 128
        BATCH_SIZE: tl.constexpr,                               # number of users
        NUM_SPLITS: tl.constexpr,                               # number of pieces
        MIN_SEQ_LEN: tl.constexpr,                              # skip users shorter than this (1,025)
    ):
        batch_id = tl.program_id(0)                             # which user
        kv_head = tl.program_id(1)                              # which KV head

        seq_len = tl.load(SEQ_LENS + batch_id)                  # load this user's token count
        if MIN_SEQ_LEN and seq_len < MIN_SEQ_LEN:               # short user? kernel 1 already did it
            return                                              # so stop

        offs_h = tl.arange(0, BLOCK_H)                          # query head slots
        offs_d = tl.arange(0, BLOCK_D)                          # 0 to 127, numbers in the head
        q_heads = kv_head * KV_GROUP + offs_h                   # the query heads that share this KV head
        mask_h = offs_h < KV_GROUP                              # True for real heads, False for padding

        # biggest score over all pieces, starts at -infinity
        global_m = tl.full((BLOCK_H,), -float("inf"), tl.float32)
        for split_id in tl.range(0, NUM_SPLITS):                # first pass: go through every piece
            # where this piece's m is saved
            partial_head_offsets = (split_id * BATCH_SIZE + batch_id) * NUM_Q_HEADS + q_heads
            # load this piece's m
            split_m = tl.load(PARTIAL_M + partial_head_offsets, mask=mask_h, other=-float("inf"))
            global_m = tl.maximum(global_m, split_m)            # keep the biggest one

        global_l = tl.zeros((BLOCK_H,), tl.float32)             # total over all pieces, starts at 0
        acc = tl.zeros((BLOCK_H, BLOCK_D), tl.float32)          # answer over all pieces, starts at 0
        for split_id in tl.range(0, NUM_SPLITS):                # second pass: go through every piece again
            # where this piece's m and l are saved
            partial_head_offsets = (split_id * BATCH_SIZE + batch_id) * NUM_Q_HEADS + q_heads
            # load this piece's m
            split_m = tl.load(PARTIAL_M + partial_head_offsets, mask=mask_h, other=-float("inf"))
            # load this piece's l
            split_l = tl.load(PARTIAL_L + partial_head_offsets, mask=mask_h, other=0.0)
            weight = tl.exp(split_m - global_m)                 # shrink factor, same idea as alpha
            # where this piece's acc is saved
            partial_acc_offsets = partial_head_offsets[:, None] * BLOCK_D + offs_d[None, :]
            # load this piece's acc
            split_acc = tl.load(PARTIAL_ACC + partial_acc_offsets, mask=mask_h[:, None], other=0.0)
            global_l += split_l * weight                        # add this piece's total, shrunk to match
            acc += split_acc * weight[:, None]                  # add this piece's answer, shrunk to match

        denom = tl.where(global_l > 0.0, global_l, 1.0)         # avoid dividing by 0
        # final answer = acc / l
        result = tl.where(global_l[:, None] > 0.0, acc / denom[:, None], 0.0)
        # where this answer goes in the output
        out_offsets = batch_id * NUM_Q_HEADS * BLOCK_D + q_heads[:, None] * BLOCK_D + offs_d[None, :]
        # write the answer, real heads only
        tl.store(OUT + out_offsets, result, mask=mask_h[:, None])


def fish_decode_kvcache_attn_triton(                            # THE LAUNCHER: normal Python that starts the kernels
    query: torch.Tensor,                                        # queries: [users, query heads, 128]
    key_cache: torch.Tensor,                                    # cached keys
    value_cache: torch.Tensor,                                  # cached values
    block_table: torch.Tensor,                                  # which physical blocks each user owns
    seq_lens: torch.Tensor,                                     # how many tokens each user has
    out: torch.Tensor,                                          # where the answer goes
    *,                                                          # everything below must be passed by name
    scale: float,                                               # 1 / sqrt(128)
    max_seq_len: int,                                           # longest input in this batch (upper limit)
    small_path_max_seq_len: int,                                # 1,024, the limit for kernel 1
    long_split_tokens: int,                                     # 1,024, the size of each piece
    partial_m: torch.Tensor,                                    # scratch space for each piece's m
    partial_l: torch.Tensor,                                    # scratch space for each piece's l
    partial_acc: torch.Tensor,                                  # scratch space for each piece's acc
) -> torch.Tensor:                                              # gives back the filled "out" tensor
    if not is_available():                                      # no Triton?
        # then stop with a clear error
        raise RuntimeError(f"Fish Triton attention is unavailable: {_LOAD_ERROR!r}")
    batch_size, num_q_heads, head_dim = query.shape             # read the sizes from the query
    block_size = key_cache.shape[1]                             # tokens per block, should be 16
    num_kv_heads = key_cache.shape[2]                           # number of KV heads
    if head_dim != _HEAD_DIM or block_size != _BLOCK_SIZE:      # wrong head size or block size?
        # stop, this kernel only knows 128 and 16
        raise RuntimeError("Fish Triton attention only supports head_dim=128 and block_size=16")
    if num_q_heads % num_kv_heads != 0:                         # query heads must split evenly over KV heads
        # if not, stop
        raise RuntimeError("num_q_heads must be divisible by num_kv_heads")

    kv_group = num_q_heads // num_kv_heads                      # query heads per KV head
    block_h = triton.next_power_of_2(kv_group)                  # round up to 1, 2, 4, 8... for the GPU
    max_blocks_per_seq = block_table.shape[1]                   # width of the block table

    if max_seq_len <= small_path_max_seq_len:                   # SHORT PATH: everyone fits in 1,024 tokens
        _small_decode_kernel[(batch_size, num_kv_heads)](       # start one copy per user, per KV head
            query,                                              # Q
            key_cache,                                          # K
            value_cache,                                        # V
            block_table,                                        # BLOCK_TABLE
            seq_lens,                                           # SEQ_LENS
            out,                                                # OUT
            SCALE=float(scale),                                 # attention scaling
            MAX_SEQ_LEN=int(max_seq_len),                       # passed in, but the kernel never uses it
            MAX_BLOCKS_PER_SEQ=max_blocks_per_seq,              # block table width
            NUM_Q_HEADS=num_q_heads,                            # query heads
            NUM_KV_HEADS=num_kv_heads,                          # KV heads
            KV_GROUP=kv_group,                                  # query heads per KV head
            BLOCK_H=block_h,                                    # the rounded-up group size
            BLOCK_D=head_dim,                                   # head size, 128
            BLOCK_N=_BLOCK_N,                                   # 128 tokens per step
            GUARD_MAX_SEQ_LEN=0,                                # 0 = no length limit needed here
            num_warps=4,                                        # 4 groups of 32 GPU threads per copy
            num_stages=3,                                       # overlap loading and math to save time
        )
        return out                                              # done, short path ends here

    _small_decode_kernel[(batch_size, num_kv_heads)](           # LONG PATH, step 1: kernel 1 does the short users
        query,                                                  # Q
        key_cache,                                              # K
        value_cache,                                            # V
        block_table,                                            # BLOCK_TABLE
        seq_lens,                                               # SEQ_LENS
        out,                                                    # OUT
        SCALE=float(scale),                                     # attention scaling
        MAX_SEQ_LEN=small_path_max_seq_len,                     # passed in, but the kernel never uses it
        MAX_BLOCKS_PER_SEQ=max_blocks_per_seq,                  # block table width
        NUM_Q_HEADS=num_q_heads,                                # query heads
        NUM_KV_HEADS=num_kv_heads,                              # KV heads
        KV_GROUP=kv_group,                                      # query heads per KV head
        BLOCK_H=block_h,                                        # the rounded-up group size
        BLOCK_D=head_dim,                                       # head size, 128
        BLOCK_N=_BLOCK_N,                                       # 128 tokens per step
        GUARD_MAX_SEQ_LEN=small_path_max_seq_len,               # skip users with more than 1,024 tokens
        num_warps=4,                                            # 4 groups of 32 GPU threads per copy
        num_stages=3,                                           # overlap loading and math
    )
    # how many pieces, rounded up (3,000 tokens -> 3)
    num_splits = triton.cdiv(int(max_seq_len), long_split_tokens)
    # the scratch space size we need
    expected_partial_acc_shape = (num_splits, batch_size, num_q_heads, head_dim)
    if tuple(partial_acc.shape) != expected_partial_acc_shape:  # is the scratch space the right size?
        raise RuntimeError(                                     # if not, stop with an error
            # the message
            "Fish Triton long attention workspace shape mismatch: "
            # what we needed and what we got
            f"expected partial_acc={expected_partial_acc_shape}, got {tuple(partial_acc.shape)}"
        )
    # step 2: one copy per user, KV head and piece
    _split_partial_decode_kernel[(batch_size, num_kv_heads, num_splits)](
        query,                                                  # Q
        key_cache,                                              # K
        value_cache,                                            # V
        block_table,                                            # BLOCK_TABLE
        seq_lens,                                               # SEQ_LENS
        partial_m,                                              # m is saved here
        partial_l,                                              # l is saved here
        partial_acc,                                            # acc is saved here
        SCALE=float(scale),                                     # attention scaling
        MAX_BLOCKS_PER_SEQ=max_blocks_per_seq,                  # block table width
        NUM_Q_HEADS=num_q_heads,                                # query heads
        NUM_KV_HEADS=num_kv_heads,                              # KV heads
        KV_GROUP=kv_group,                                      # query heads per KV head
        BLOCK_H=block_h,                                        # the rounded-up group size
        BLOCK_D=head_dim,                                       # head size, 128
        BLOCK_N=_BLOCK_N,                                       # 128 tokens per step
        SPLIT_TOKENS=long_split_tokens,                         # 1,024 tokens per piece
        BATCH_SIZE=batch_size,                                  # number of users
        MIN_SEQ_LEN=small_path_max_seq_len + 1,                 # only users with 1,025 tokens or more
        num_warps=4,                                            # 4 groups of 32 GPU threads per copy
        num_stages=3,                                           # overlap loading and math
    )
    _split_combine_decode_kernel[(batch_size, num_kv_heads)](   # step 3: join the pieces, one copy per user and KV head
        seq_lens,                                               # SEQ_LENS
        partial_m,                                              # m from every piece
        partial_l,                                              # l from every piece
        partial_acc,                                            # acc from every piece
        out,                                                    # OUT, the final answer
        NUM_Q_HEADS=num_q_heads,                                # query heads
        NUM_KV_HEADS=num_kv_heads,                              # KV heads
        KV_GROUP=kv_group,                                      # query heads per KV head
        BLOCK_H=block_h,                                        # the rounded-up group size
        BLOCK_D=head_dim,                                       # head size, 128
        BATCH_SIZE=batch_size,                                  # number of users
        NUM_SPLITS=num_splits,                                  # number of pieces
        MIN_SEQ_LEN=small_path_max_seq_len + 1,                 # only users with 1,025 tokens or more
        num_warps=4,                                            # 4 groups of 32 GPU threads per copy
        num_stages=3,                                           # overlap loading and math
    )
    return out                                                  # done, the answer is in "out"