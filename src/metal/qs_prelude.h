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
