// Quicksilver MSL Prelude — compatible with TurboNAX & MLX custom Metal kernel bodies.
#include <metal_stdlib>
#include <metal_math>

using namespace metal;

typedef bfloat bfloat16_t;
typedef half float16_t;

#ifndef METAL_FUNC
#define METAL_FUNC static inline
#endif

#ifndef MLX_MTL_PRAGMA_UNROLL
#define MLX_MTL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")
#endif

inline uint16_t bfloat16_to_uint16(const bfloat16_t x) {
    return as_type<uint16_t>(x);
}

inline bfloat16_t uint16_to_bfloat16(const uint16_t x) {
    return as_type<bfloat16_t>(x);
}

// Public-MSL `bfloat16_t` math & SIMD overloads (matching MLX `bf16_math.h` semantics
// so `metal::abs(bf)`, `metal::exp(bf)`, `simd_sum(bf)`, etc. are unambiguous in MSL 3.2/4.1).
namespace metal {
METAL_FUNC bfloat16_t abs(bfloat16_t x) { return static_cast<bfloat16_t>(metal::fabs(static_cast<float>(x))); }
METAL_FUNC bfloat16_t fabs(bfloat16_t x) { return static_cast<bfloat16_t>(metal::fabs(static_cast<float>(x))); }
METAL_FUNC bfloat16_t exp(bfloat16_t x) { return static_cast<bfloat16_t>(metal::exp(static_cast<float>(x))); }
METAL_FUNC bfloat16_t exp2(bfloat16_t x) { return static_cast<bfloat16_t>(metal::exp2(static_cast<float>(x))); }
METAL_FUNC bfloat16_t log(bfloat16_t x) { return static_cast<bfloat16_t>(metal::log(static_cast<float>(x))); }
METAL_FUNC bfloat16_t log2(bfloat16_t x) { return static_cast<bfloat16_t>(metal::log2(static_cast<float>(x))); }
METAL_FUNC bfloat16_t log10(bfloat16_t x) { return static_cast<bfloat16_t>(metal::log10(static_cast<float>(x))); }
METAL_FUNC bfloat16_t sqrt(bfloat16_t x) { return static_cast<bfloat16_t>(metal::sqrt(static_cast<float>(x))); }
METAL_FUNC bfloat16_t rsqrt(bfloat16_t x) { return static_cast<bfloat16_t>(metal::rsqrt(static_cast<float>(x))); }
METAL_FUNC bfloat16_t sin(bfloat16_t x) { return static_cast<bfloat16_t>(metal::sin(static_cast<float>(x))); }
METAL_FUNC bfloat16_t cos(bfloat16_t x) { return static_cast<bfloat16_t>(metal::cos(static_cast<float>(x))); }
METAL_FUNC bfloat16_t tan(bfloat16_t x) { return static_cast<bfloat16_t>(metal::tan(static_cast<float>(x))); }
METAL_FUNC bfloat16_t tanh(bfloat16_t x) { return static_cast<bfloat16_t>(metal::tanh(static_cast<float>(x))); }
METAL_FUNC bfloat16_t ceil(bfloat16_t x) { return static_cast<bfloat16_t>(metal::ceil(static_cast<float>(x))); }
METAL_FUNC bfloat16_t floor(bfloat16_t x) { return static_cast<bfloat16_t>(metal::floor(static_cast<float>(x))); }
METAL_FUNC bfloat16_t round(bfloat16_t x) { return static_cast<bfloat16_t>(metal::round(static_cast<float>(x))); }
METAL_FUNC bfloat16_t trunc(bfloat16_t x) { return static_cast<bfloat16_t>(metal::trunc(static_cast<float>(x))); }
METAL_FUNC bfloat16_t fma(bfloat16_t a, bfloat16_t b, bfloat16_t c) {
    return static_cast<bfloat16_t>(metal::fma(static_cast<float>(a), static_cast<float>(b), static_cast<float>(c)));
}
METAL_FUNC bfloat16_t pow(bfloat16_t a, bfloat16_t b) {
    return static_cast<bfloat16_t>(metal::pow(static_cast<float>(a), static_cast<float>(b)));
}
METAL_FUNC bfloat16_t min(bfloat16_t a, bfloat16_t b) {
    return static_cast<bfloat16_t>(metal::fmin(static_cast<float>(a), static_cast<float>(b)));
}
METAL_FUNC bfloat16_t max(bfloat16_t a, bfloat16_t b) {
    return static_cast<bfloat16_t>(metal::fmax(static_cast<float>(a), static_cast<float>(b)));
}
METAL_FUNC bfloat16_t fmin(bfloat16_t a, bfloat16_t b) {
    return static_cast<bfloat16_t>(metal::fmin(static_cast<float>(a), static_cast<float>(b)));
}
METAL_FUNC bfloat16_t fmax(bfloat16_t a, bfloat16_t b) {
    return static_cast<bfloat16_t>(metal::fmax(static_cast<float>(a), static_cast<float>(b)));
}
METAL_FUNC bfloat16_t simd_sum(bfloat16_t x) {
    return static_cast<bfloat16_t>(metal::simd_sum(static_cast<float>(x)));
}
METAL_FUNC bfloat16_t simd_max(bfloat16_t x) {
    return static_cast<bfloat16_t>(metal::simd_max(static_cast<float>(x)));
}
METAL_FUNC bfloat16_t simd_min(bfloat16_t x) {
    return static_cast<bfloat16_t>(metal::simd_min(static_cast<float>(x)));
}
METAL_FUNC bfloat16_t simd_shuffle_xor(bfloat16_t x, uint16_t mask) {
    return uint16_to_bfloat16(metal::simd_shuffle_xor(bfloat16_to_uint16(x), mask));
}
METAL_FUNC bfloat16_t simd_shuffle_down(bfloat16_t x, uint16_t delta) {
    return uint16_to_bfloat16(metal::simd_shuffle_down(bfloat16_to_uint16(x), delta));
}
METAL_FUNC bfloat16_t simd_shuffle_up(bfloat16_t x, uint16_t delta) {
    return uint16_to_bfloat16(metal::simd_shuffle_up(bfloat16_to_uint16(x), delta));
}
METAL_FUNC bfloat16_t simd_shuffle(bfloat16_t x, uint16_t lane) {
    return uint16_to_bfloat16(metal::simd_shuffle(bfloat16_to_uint16(x), lane));
}
} // namespace metal

template <typename T, typename U>
inline T ceildiv(T N, U M) {
    return (N + M - 1) / M;
}

inline float log1p(float x) {
    float xp1 = 1.0f + x;
    if (xp1 == metal::numeric_limits<float>::infinity()) {
        return metal::numeric_limits<float>::infinity();
    }
    if (xp1 == 1.0f) return x;
    return x * (metal::log(xp1) / (xp1 - 1.0f));
}

inline bfloat16_t log1p(bfloat16_t x) {
    float xp1 = 1.0f + static_cast<float>(x);
    if (xp1 == metal::numeric_limits<float>::infinity()) {
        return metal::numeric_limits<bfloat16_t>::infinity();
    }
    if (xp1 == 1.0f) return x;
    return bfloat16_t(static_cast<float>(x) * (metal::log(xp1) / (xp1 - 1.0f)));
}

template <typename U>
struct WorkPerThread {
    static_assert(sizeof(U) <= 8, "Type too large");
    static constexpr constant int n = 8 / sizeof(U);
};

template <typename U>
struct Limits {
    static constexpr constant U max = metal::numeric_limits<U>::max();
    static constexpr constant U min = metal::numeric_limits<U>::min();
    static constexpr constant U finite_max = metal::numeric_limits<U>::max();
    static constexpr constant U finite_min = metal::numeric_limits<U>::min();
};

#define QS_INSTANTIATE_FLOAT_LIMIT(type) \
template <> struct Limits<type> { \
    static constexpr constant type max = metal::numeric_limits<type>::infinity(); \
    static constexpr constant type min = -metal::numeric_limits<type>::infinity(); \
    static constexpr constant type finite_max = metal::numeric_limits<type>::max(); \
    static constexpr constant type finite_min = -metal::numeric_limits<type>::max(); \
};

QS_INSTANTIATE_FLOAT_LIMIT(half)
QS_INSTANTIATE_FLOAT_LIMIT(float)
QS_INSTANTIATE_FLOAT_LIMIT(bfloat16_t)
#undef QS_INSTANTIATE_FLOAT_LIMIT

template <>
struct Limits<bool> {
    static constexpr constant bool max = true;
    static constexpr constant bool min = false;
};

template <typename IdxT = int64_t>
METAL_FUNC IdxT elem_to_loc(
    IdxT elem,
    constant const int* shape,
    constant const int64_t* strides,
    int ndim) {
    IdxT loc = 0;
    for (int i = ndim - 1; i >= 0 && elem > 0; --i) {
        loc += (elem % shape[i]) * IdxT(strides[i]);
        elem /= shape[i];
    }
    return loc;
}

template <typename IdxT = int64_t>
METAL_FUNC IdxT elem_to_loc(
    uint3 elem,
    constant const int* shape,
    constant const int64_t* strides,
    int ndim) {
    IdxT loc = IdxT(elem.x) * IdxT(strides[ndim - 1]) + IdxT(elem.y) * IdxT(strides[ndim - 2]);
    for (int d = ndim - 3; d >= 0; --d) {
        loc += IdxT(elem.z % shape[d]) * IdxT(strides[d]);
        elem.z /= shape[d];
    }
    return loc;
}
