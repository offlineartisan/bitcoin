// Copyright (c) The Bitcoin Core developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifdef ENABLE_AVX2

#include <attributes.h>
#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace chacha20_avx2 {
namespace {

// RFC 8439 Section 2.3 "expand 32-byte k" in little-endian 32-bit words.
constexpr uint32_t SIGMA0{0x61707865U};
constexpr uint32_t SIGMA1{0x3320646eU};
constexpr uint32_t SIGMA2{0x79622d32U};
constexpr uint32_t SIGMA3{0x6b206574U};

constexpr size_t BLOCKLEN{64};

__m256i ALWAYS_INLINE Load256(const std::byte* ptr) noexcept
{
    __m256i v;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
}

void ALWAYS_INLINE Store256(std::byte* ptr, __m256i v) noexcept
{
    std::memcpy(ptr, &v, sizeof(v));
}

// Rotate each 32-bit lane left by 16 bits via byte shuffle [2,3,0,1] per dword.
// Constructing the mask inline allows compilers to fold it as a memory operand of vpshufb,
// keeping all 16 YMM registers available for the 8-block state matrix.
__m256i ALWAYS_INLINE Rot16(__m256i x) noexcept
{
    const __m256i mask = _mm256_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13,
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
    return _mm256_shuffle_epi8(x, mask);
}

// Rotate each 32-bit lane left by 8 bits via byte shuffle [3,0,1,2] per dword.
__m256i ALWAYS_INLINE Rot8(__m256i x) noexcept
{
    const __m256i mask = _mm256_setr_epi8(
        3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14,
        3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14);
    return _mm256_shuffle_epi8(x, mask);
}

__m256i ALWAYS_INLINE Rot12(__m256i x) noexcept
{
    return _mm256_or_si256(_mm256_slli_epi32(x, 12), _mm256_srli_epi32(x, 20));
}

__m256i ALWAYS_INLINE Rot7(__m256i x) noexcept
{
    return _mm256_or_si256(_mm256_slli_epi32(x, 7), _mm256_srli_epi32(x, 25));
}

void ALWAYS_INLINE QuarterRound(__m256i& a, __m256i& b, __m256i& c, __m256i& d) noexcept
{
    a = _mm256_add_epi32(a, b);
    d = Rot16(_mm256_xor_si256(d, a));
    c = _mm256_add_epi32(c, d);
    b = Rot12(_mm256_xor_si256(b, c));
    a = _mm256_add_epi32(a, b);
    d = Rot8(_mm256_xor_si256(d, a));
    c = _mm256_add_epi32(c, d);
    b = Rot7(_mm256_xor_si256(b, c));
}

// Shift rows 1, 2, 3 left by 1, 2, 3 words inside each 128-bit lane to align diagonals.
void ALWAYS_INLINE AlignDiagonals(__m256i& r1, __m256i& r2, __m256i& r3) noexcept
{
    r1 = _mm256_shuffle_epi32(r1, _MM_SHUFFLE(0, 3, 2, 1));
    r2 = _mm256_shuffle_epi32(r2, _MM_SHUFFLE(1, 0, 3, 2));
    r3 = _mm256_shuffle_epi32(r3, _MM_SHUFFLE(2, 1, 0, 3));
}

void ALWAYS_INLINE UnalignDiagonals(__m256i& r1, __m256i& r2, __m256i& r3) noexcept
{
    r1 = _mm256_shuffle_epi32(r1, _MM_SHUFFLE(2, 1, 0, 3));
    r2 = _mm256_shuffle_epi32(r2, _MM_SHUFFLE(1, 0, 3, 2));
    r3 = _mm256_shuffle_epi32(r3, _MM_SHUFFLE(0, 3, 2, 1));
}

template <bool IS_CRYPT>
void ALWAYS_INLINE StoreHalf32(std::byte* out, const std::byte* in, __m256i ks) noexcept
{
    if constexpr (IS_CRYPT) {
        Store256(out, _mm256_xor_si256(ks, Load256(in)));
    } else {
        Store256(out, ks);
    }
}

template <bool IS_CRYPT>
void ALWAYS_INLINE StoreHorizPair(std::byte* out, const std::byte* in,
                                  __m256i r0, __m256i r1, __m256i r2, __m256i r3) noexcept
{
    const __m256i b0_lo = _mm256_permute2x128_si256(r0, r1, 0x20);
    const __m256i b0_hi = _mm256_permute2x128_si256(r2, r3, 0x20);
    const __m256i b1_lo = _mm256_permute2x128_si256(r0, r1, 0x31);
    const __m256i b1_hi = _mm256_permute2x128_si256(r2, r3, 0x31);

    if constexpr (IS_CRYPT) {
        Store256(out + 0, _mm256_xor_si256(b0_lo, Load256(in + 0)));
        Store256(out + 32, _mm256_xor_si256(b0_hi, Load256(in + 32)));
        Store256(out + 64, _mm256_xor_si256(b1_lo, Load256(in + 64)));
        Store256(out + 96, _mm256_xor_si256(b1_hi, Load256(in + 96)));
    } else {
        Store256(out + 0, b0_lo);
        Store256(out + 32, b0_hi);
        Store256(out + 64, b1_lo);
        Store256(out + 96, b1_hi);
    }
}

// In-place 8x8 transpose of 32-bit words across 8 AVX2 registers.
void ALWAYS_INLINE Transpose8x8(__m256i& r0, __m256i& r1, __m256i& r2, __m256i& r3,
                                __m256i& r4, __m256i& r5, __m256i& r6, __m256i& r7) noexcept
{
    const __m256i t0 = _mm256_unpacklo_epi32(r0, r1);
    const __m256i t1 = _mm256_unpackhi_epi32(r0, r1);
    const __m256i t2 = _mm256_unpacklo_epi32(r2, r3);
    const __m256i t3 = _mm256_unpackhi_epi32(r2, r3);
    const __m256i t4 = _mm256_unpacklo_epi32(r4, r5);
    const __m256i t5 = _mm256_unpackhi_epi32(r4, r5);
    const __m256i t6 = _mm256_unpacklo_epi32(r6, r7);
    const __m256i t7 = _mm256_unpackhi_epi32(r6, r7);

    const __m256i u0 = _mm256_unpacklo_epi64(t0, t2);
    const __m256i u1 = _mm256_unpackhi_epi64(t0, t2);
    const __m256i u2 = _mm256_unpacklo_epi64(t1, t3);
    const __m256i u3 = _mm256_unpackhi_epi64(t1, t3);
    const __m256i u4 = _mm256_unpacklo_epi64(t4, t6);
    const __m256i u5 = _mm256_unpackhi_epi64(t4, t6);
    const __m256i u6 = _mm256_unpacklo_epi64(t5, t7);
    const __m256i u7 = _mm256_unpackhi_epi64(t5, t7);

    r0 = _mm256_permute2x128_si256(u0, u4, 0x20);
    r1 = _mm256_permute2x128_si256(u1, u5, 0x20);
    r2 = _mm256_permute2x128_si256(u2, u6, 0x20);
    r3 = _mm256_permute2x128_si256(u3, u7, 0x20);
    r4 = _mm256_permute2x128_si256(u0, u4, 0x31);
    r5 = _mm256_permute2x128_si256(u1, u5, 0x31);
    r6 = _mm256_permute2x128_si256(u2, u6, 0x31);
    r7 = _mm256_permute2x128_si256(u3, u7, 0x31);
}

__m256i ALWAYS_INLINE LoadBroadcast128(const uint32_t words[4]) noexcept
{
    __m128i lo;
    std::memcpy(&lo, words, sizeof(lo));
    return _mm256_broadcastsi128_si256(lo);
}

__m256i ALWAYS_INLINE MakeRow0() noexcept
{
    return _mm256_setr_epi32(
        static_cast<int>(SIGMA0), static_cast<int>(SIGMA1), static_cast<int>(SIGMA2), static_cast<int>(SIGMA3),
        static_cast<int>(SIGMA0), static_cast<int>(SIGMA1), static_cast<int>(SIGMA2), static_cast<int>(SIGMA3));
}

__m256i ALWAYS_INLINE MakeRow3Pair(uint32_t ctr, uint32_t j13, uint32_t j14, uint32_t j15) noexcept
{
    return _mm256_setr_epi32(
        static_cast<int>(ctr), static_cast<int>(j13), static_cast<int>(j14), static_cast<int>(j15),
        static_cast<int>(ctr + 1), static_cast<int>(j13), static_cast<int>(j14), static_cast<int>(j15));
}

// Vertical 8-block kernel: each of the 16 YMM registers holds one state word across 8 consecutive blocks.
// Caller guarantees j12 <= 0xfffffff8 so counters j12..j12+7 do not wrap within this batch.
template <bool IS_CRYPT>
void ALWAYS_INLINE Process8Blocks(const uint32_t state[12], uint32_t j12, uint32_t j13,
                                  const std::byte* in, std::byte* out) noexcept
{
    const __m256i ctr_offsets = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

    __m256i x0 = _mm256_set1_epi32(static_cast<int>(SIGMA0));
    __m256i x1 = _mm256_set1_epi32(static_cast<int>(SIGMA1));
    __m256i x2 = _mm256_set1_epi32(static_cast<int>(SIGMA2));
    __m256i x3 = _mm256_set1_epi32(static_cast<int>(SIGMA3));
    __m256i x4 = _mm256_set1_epi32(static_cast<int>(state[0]));
    __m256i x5 = _mm256_set1_epi32(static_cast<int>(state[1]));
    __m256i x6 = _mm256_set1_epi32(static_cast<int>(state[2]));
    __m256i x7 = _mm256_set1_epi32(static_cast<int>(state[3]));
    __m256i x8 = _mm256_set1_epi32(static_cast<int>(state[4]));
    __m256i x9 = _mm256_set1_epi32(static_cast<int>(state[5]));
    __m256i x10 = _mm256_set1_epi32(static_cast<int>(state[6]));
    __m256i x11 = _mm256_set1_epi32(static_cast<int>(state[7]));
    __m256i x12 = _mm256_add_epi32(_mm256_set1_epi32(static_cast<int>(j12)), ctr_offsets);
    __m256i x13 = _mm256_set1_epi32(static_cast<int>(j13));
    __m256i x14 = _mm256_set1_epi32(static_cast<int>(state[10]));
    __m256i x15 = _mm256_set1_epi32(static_cast<int>(state[11]));

    for (int i = 0; i < 10; ++i) {
        QuarterRound(x0, x4, x8, x12);
        QuarterRound(x1, x5, x9, x13);
        QuarterRound(x2, x6, x10, x14);
        QuarterRound(x3, x7, x11, x15);
        QuarterRound(x0, x5, x10, x15);
        QuarterRound(x1, x6, x11, x12);
        QuarterRound(x2, x7, x8, x13);
        QuarterRound(x3, x4, x9, x14);
    }

    x0 = _mm256_add_epi32(x0, _mm256_set1_epi32(static_cast<int>(SIGMA0)));
    x1 = _mm256_add_epi32(x1, _mm256_set1_epi32(static_cast<int>(SIGMA1)));
    x2 = _mm256_add_epi32(x2, _mm256_set1_epi32(static_cast<int>(SIGMA2)));
    x3 = _mm256_add_epi32(x3, _mm256_set1_epi32(static_cast<int>(SIGMA3)));
    x4 = _mm256_add_epi32(x4, _mm256_set1_epi32(static_cast<int>(state[0])));
    x5 = _mm256_add_epi32(x5, _mm256_set1_epi32(static_cast<int>(state[1])));
    x6 = _mm256_add_epi32(x6, _mm256_set1_epi32(static_cast<int>(state[2])));
    x7 = _mm256_add_epi32(x7, _mm256_set1_epi32(static_cast<int>(state[3])));

    // Transpose and write words 0..7 first to free 8 YMM registers before transposing words 8..15.
    Transpose8x8(x0, x1, x2, x3, x4, x5, x6, x7);
    StoreHalf32<IS_CRYPT>(out + 0 * BLOCKLEN, IS_CRYPT ? in + 0 * BLOCKLEN : nullptr, x0);
    StoreHalf32<IS_CRYPT>(out + 1 * BLOCKLEN, IS_CRYPT ? in + 1 * BLOCKLEN : nullptr, x1);
    StoreHalf32<IS_CRYPT>(out + 2 * BLOCKLEN, IS_CRYPT ? in + 2 * BLOCKLEN : nullptr, x2);
    StoreHalf32<IS_CRYPT>(out + 3 * BLOCKLEN, IS_CRYPT ? in + 3 * BLOCKLEN : nullptr, x3);
    StoreHalf32<IS_CRYPT>(out + 4 * BLOCKLEN, IS_CRYPT ? in + 4 * BLOCKLEN : nullptr, x4);
    StoreHalf32<IS_CRYPT>(out + 5 * BLOCKLEN, IS_CRYPT ? in + 5 * BLOCKLEN : nullptr, x5);
    StoreHalf32<IS_CRYPT>(out + 6 * BLOCKLEN, IS_CRYPT ? in + 6 * BLOCKLEN : nullptr, x6);
    StoreHalf32<IS_CRYPT>(out + 7 * BLOCKLEN, IS_CRYPT ? in + 7 * BLOCKLEN : nullptr, x7);

    x8 = _mm256_add_epi32(x8, _mm256_set1_epi32(static_cast<int>(state[4])));
    x9 = _mm256_add_epi32(x9, _mm256_set1_epi32(static_cast<int>(state[5])));
    x10 = _mm256_add_epi32(x10, _mm256_set1_epi32(static_cast<int>(state[6])));
    x11 = _mm256_add_epi32(x11, _mm256_set1_epi32(static_cast<int>(state[7])));
    x12 = _mm256_add_epi32(x12, _mm256_add_epi32(_mm256_set1_epi32(static_cast<int>(j12)), ctr_offsets));
    x13 = _mm256_add_epi32(x13, _mm256_set1_epi32(static_cast<int>(j13)));
    x14 = _mm256_add_epi32(x14, _mm256_set1_epi32(static_cast<int>(state[10])));
    x15 = _mm256_add_epi32(x15, _mm256_set1_epi32(static_cast<int>(state[11])));

    Transpose8x8(x8, x9, x10, x11, x12, x13, x14, x15);
    StoreHalf32<IS_CRYPT>(out + 0 * BLOCKLEN + 32, IS_CRYPT ? in + 0 * BLOCKLEN + 32 : nullptr, x8);
    StoreHalf32<IS_CRYPT>(out + 1 * BLOCKLEN + 32, IS_CRYPT ? in + 1 * BLOCKLEN + 32 : nullptr, x9);
    StoreHalf32<IS_CRYPT>(out + 2 * BLOCKLEN + 32, IS_CRYPT ? in + 2 * BLOCKLEN + 32 : nullptr, x10);
    StoreHalf32<IS_CRYPT>(out + 3 * BLOCKLEN + 32, IS_CRYPT ? in + 3 * BLOCKLEN + 32 : nullptr, x11);
    StoreHalf32<IS_CRYPT>(out + 4 * BLOCKLEN + 32, IS_CRYPT ? in + 4 * BLOCKLEN + 32 : nullptr, x12);
    StoreHalf32<IS_CRYPT>(out + 5 * BLOCKLEN + 32, IS_CRYPT ? in + 5 * BLOCKLEN + 32 : nullptr, x13);
    StoreHalf32<IS_CRYPT>(out + 6 * BLOCKLEN + 32, IS_CRYPT ? in + 6 * BLOCKLEN + 32 : nullptr, x14);
    StoreHalf32<IS_CRYPT>(out + 7 * BLOCKLEN + 32, IS_CRYPT ? in + 7 * BLOCKLEN + 32 : nullptr, x15);
}

// Horizontal 6-block kernel (3 block-pairs in 12 YMM registers, zero register spills).
// Matches exact 384-byte MuHash3072::ToNum3072 keystreams and 6-7 block payloads.
template <bool IS_CRYPT>
void ALWAYS_INLINE Process6Blocks(const uint32_t state[12], uint32_t j12, uint32_t j13,
                                  const std::byte* in, std::byte* out) noexcept
{
    const __m256i init0 = MakeRow0();
    const __m256i init1 = LoadBroadcast128(&state[0]);
    const __m256i init2 = LoadBroadcast128(&state[4]);
    const __m256i init3a = MakeRow3Pair(j12 + 0, j13, state[10], state[11]);
    const __m256i init3b = MakeRow3Pair(j12 + 2, j13, state[10], state[11]);
    const __m256i init3c = MakeRow3Pair(j12 + 4, j13, state[10], state[11]);

    __m256i a0 = init0, a1 = init1, a2 = init2, a3 = init3a;
    __m256i b0 = init0, b1 = init1, b2 = init2, b3 = init3b;
    __m256i c0 = init0, c1 = init1, c2 = init2, c3 = init3c;

    for (int i = 0; i < 10; ++i) {
        QuarterRound(a0, a1, a2, a3);
        QuarterRound(b0, b1, b2, b3);
        QuarterRound(c0, c1, c2, c3);
        AlignDiagonals(a1, a2, a3);
        AlignDiagonals(b1, b2, b3);
        AlignDiagonals(c1, c2, c3);
        QuarterRound(a0, a1, a2, a3);
        QuarterRound(b0, b1, b2, b3);
        QuarterRound(c0, c1, c2, c3);
        UnalignDiagonals(a1, a2, a3);
        UnalignDiagonals(b1, b2, b3);
        UnalignDiagonals(c1, c2, c3);
    }

    a0 = _mm256_add_epi32(a0, init0);
    a1 = _mm256_add_epi32(a1, init1);
    a2 = _mm256_add_epi32(a2, init2);
    a3 = _mm256_add_epi32(a3, init3a);
    StoreHorizPair<IS_CRYPT>(out + 0 * BLOCKLEN, IS_CRYPT ? in + 0 * BLOCKLEN : nullptr, a0, a1, a2, a3);

    b0 = _mm256_add_epi32(b0, init0);
    b1 = _mm256_add_epi32(b1, init1);
    b2 = _mm256_add_epi32(b2, init2);
    b3 = _mm256_add_epi32(b3, init3b);
    StoreHorizPair<IS_CRYPT>(out + 2 * BLOCKLEN, IS_CRYPT ? in + 2 * BLOCKLEN : nullptr, b0, b1, b2, b3);

    c0 = _mm256_add_epi32(c0, init0);
    c1 = _mm256_add_epi32(c1, init1);
    c2 = _mm256_add_epi32(c2, init2);
    c3 = _mm256_add_epi32(c3, init3c);
    StoreHorizPair<IS_CRYPT>(out + 4 * BLOCKLEN, IS_CRYPT ? in + 4 * BLOCKLEN : nullptr, c0, c1, c2, c3);
}

// Horizontal 4-block kernel (2 block-pairs in 8 YMM registers).
template <bool IS_CRYPT>
void ALWAYS_INLINE Process4Blocks(const uint32_t state[12], uint32_t j12, uint32_t j13,
                                  const std::byte* in, std::byte* out) noexcept
{
    const __m256i init0 = MakeRow0();
    const __m256i init1 = LoadBroadcast128(&state[0]);
    const __m256i init2 = LoadBroadcast128(&state[4]);
    const __m256i init3a = MakeRow3Pair(j12 + 0, j13, state[10], state[11]);
    const __m256i init3b = MakeRow3Pair(j12 + 2, j13, state[10], state[11]);

    __m256i a0 = init0, a1 = init1, a2 = init2, a3 = init3a;
    __m256i b0 = init0, b1 = init1, b2 = init2, b3 = init3b;

    for (int i = 0; i < 10; ++i) {
        QuarterRound(a0, a1, a2, a3);
        QuarterRound(b0, b1, b2, b3);
        AlignDiagonals(a1, a2, a3);
        AlignDiagonals(b1, b2, b3);
        QuarterRound(a0, a1, a2, a3);
        QuarterRound(b0, b1, b2, b3);
        UnalignDiagonals(a1, a2, a3);
        UnalignDiagonals(b1, b2, b3);
    }

    a0 = _mm256_add_epi32(a0, init0);
    a1 = _mm256_add_epi32(a1, init1);
    a2 = _mm256_add_epi32(a2, init2);
    a3 = _mm256_add_epi32(a3, init3a);
    StoreHorizPair<IS_CRYPT>(out + 0 * BLOCKLEN, IS_CRYPT ? in + 0 * BLOCKLEN : nullptr, a0, a1, a2, a3);

    b0 = _mm256_add_epi32(b0, init0);
    b1 = _mm256_add_epi32(b1, init1);
    b2 = _mm256_add_epi32(b2, init2);
    b3 = _mm256_add_epi32(b3, init3b);
    StoreHorizPair<IS_CRYPT>(out + 2 * BLOCKLEN, IS_CRYPT ? in + 2 * BLOCKLEN : nullptr, b0, b1, b2, b3);
}

// Horizontal 2-block kernel (1 block-pair in 4 YMM registers).
template <bool IS_CRYPT>
void ALWAYS_INLINE Process2Blocks(const uint32_t state[12], uint32_t j12, uint32_t j13,
                                  const std::byte* in, std::byte* out) noexcept
{
    const __m256i init0 = MakeRow0();
    const __m256i init1 = LoadBroadcast128(&state[0]);
    const __m256i init2 = LoadBroadcast128(&state[4]);
    const __m256i init3 = MakeRow3Pair(j12, j13, state[10], state[11]);

    __m256i a0 = init0, a1 = init1, a2 = init2, a3 = init3;

    for (int i = 0; i < 10; ++i) {
        QuarterRound(a0, a1, a2, a3);
        AlignDiagonals(a1, a2, a3);
        QuarterRound(a0, a1, a2, a3);
        UnalignDiagonals(a1, a2, a3);
    }

    a0 = _mm256_add_epi32(a0, init0);
    a1 = _mm256_add_epi32(a1, init1);
    a2 = _mm256_add_epi32(a2, init2);
    a3 = _mm256_add_epi32(a3, init3);
    StoreHorizPair<IS_CRYPT>(out, in, a0, a1, a2, a3);
}

template <bool IS_CRYPT>
size_t Process(uint32_t state[12], const std::byte* in, std::byte* out, size_t blocks) noexcept
{
    uint32_t j12 = state[8];
    uint32_t j13 = state[9];
    size_t done = 0;

    while (blocks - done >= 2) {
        const size_t rem = blocks - done;
        const uint64_t avail = uint64_t{0x100000000ULL} - j12;

        if (rem >= 8 && avail >= 8) {
            size_t rem8 = rem;
            uint64_t avail8 = avail;
            do {
                Process8Blocks<IS_CRYPT>(state, j12, j13, in, out);
                if constexpr (IS_CRYPT) in += 8 * BLOCKLEN;
                out += 8 * BLOCKLEN;
                done += 8;
                rem8 -= 8;
                avail8 -= 8;
                if (avail8 == 0) {
                    j12 = 0;
                    ++j13;
                    avail8 = uint64_t{0x100000000ULL};
                } else {
                    j12 += 8;
                }
            } while (rem8 >= 8 && avail8 >= 8);
        } else if (rem >= 6 && avail >= 6) {
            Process6Blocks<IS_CRYPT>(state, j12, j13, in, out);
            if constexpr (IS_CRYPT) in += 6 * BLOCKLEN;
            out += 6 * BLOCKLEN;
            done += 6;
            if (avail == 6) {
                j12 = 0;
                ++j13;
            } else {
                j12 += 6;
            }
        } else if (rem >= 4 && avail >= 4) {
            Process4Blocks<IS_CRYPT>(state, j12, j13, in, out);
            if constexpr (IS_CRYPT) in += 4 * BLOCKLEN;
            out += 4 * BLOCKLEN;
            done += 4;
            if (avail == 4) {
                j12 = 0;
                ++j13;
            } else {
                j12 += 4;
            }
        } else if (avail >= 2) {
            Process2Blocks<IS_CRYPT>(state, j12, j13, in, out);
            if constexpr (IS_CRYPT) in += 2 * BLOCKLEN;
            out += 2 * BLOCKLEN;
            done += 2;
            if (avail == 2) {
                j12 = 0;
                ++j13;
            } else {
                j12 += 2;
            }
        } else {
            // Only 1 block remains before 32-bit counter wraparound (j12 == 0xffffffff);
            // let the caller process that block on the scalar path.
            break;
        }
    }

    state[8] = j12;
    state[9] = j13;
    return done;
}

} // namespace

size_t Keystream(uint32_t state[12], std::byte* out, size_t blocks) noexcept
{
    return Process<false>(state, nullptr, out, blocks);
}

size_t Crypt(uint32_t state[12], const std::byte* in, std::byte* out, size_t blocks) noexcept
{
    return Process<true>(state, in, out, blocks);
}

} // namespace chacha20_avx2

#endif // ENABLE_AVX2
