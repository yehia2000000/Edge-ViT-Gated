// Minimal hls::vector shim for C simulation with g++ (not for synthesis).
#ifndef HLS_VECTOR_SHIM_H
#define HLS_VECTOR_SHIM_H
#include <cstddef>
namespace hls {
template <typename T, size_t N>
struct vector {
    T data[N];
    vector() {}
    template <typename S> vector(const S& s) { for (size_t i = 0; i < N; i++) data[i] = s; }
    vector(const vector& o) { for (size_t i = 0; i < N; i++) data[i] = o.data[i]; }
    vector& operator=(const vector& o) { for (size_t i = 0; i < N; i++) data[i] = o.data[i]; return *this; }
    template <typename S> vector& operator=(const S& s) { for (size_t i = 0; i < N; i++) data[i] = s; return *this; }
    T& operator[](size_t i) { return data[i]; }
    const T& operator[](size_t i) const { return data[i]; }
    static constexpr size_t size() { return N; }
#define HLS_VEC_OP(op) \
    vector& operator op##=(const vector& o) { for (size_t i = 0; i < N; i++) data[i] op##= o.data[i]; return *this; } \
    template <typename S> vector& operator op##=(const S& s) { for (size_t i = 0; i < N; i++) data[i] op##= s; return *this; } \
    friend vector operator op(vector a, const vector& b) { a op##= b; return a; } \
    template <typename S> friend vector operator op(vector a, const S& s) { a op##= s; return a; }
    HLS_VEC_OP(+) HLS_VEC_OP(-) HLS_VEC_OP(*) HLS_VEC_OP(/)
#undef HLS_VEC_OP
    vector operator-() const { vector r; for (size_t i = 0; i < N; i++) r.data[i] = -data[i]; return r; }
};
}
#endif
