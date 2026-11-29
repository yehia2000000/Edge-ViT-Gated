// Minimal hls_math shim for C simulation: computes in double, rounds back.
#ifndef HLS_MATH_SHIM_H
#define HLS_MATH_SHIM_H
#include <cmath>
#include <ap_fixed.h>
namespace hls {
template <int W, int I, ap_q_mode Q, ap_o_mode O, int N>
ap_fixed<W, I, Q, O, N> exp(const ap_fixed<W, I, Q, O, N>& x) { return ap_fixed<W, I, Q, O, N>(std::exp(x.to_double())); }
template <int W, int I, ap_q_mode Q, ap_o_mode O, int N>
ap_fixed<W, I, Q, O, N> sqrt(const ap_fixed<W, I, Q, O, N>& x) { return ap_fixed<W, I, Q, O, N>(std::sqrt(x.to_double())); }
template <int W, int I, ap_q_mode Q, ap_o_mode O, int N>
ap_fixed<W, I, Q, O, N> recip(const ap_fixed<W, I, Q, O, N>& x) { return ap_fixed<W, I, Q, O, N>(1.0 / x.to_double()); }
template <int W, int I, ap_q_mode Q, ap_o_mode O, int N>
bool signbit(const ap_fixed<W, I, Q, O, N>& x) { return x < 0; }
inline bool signbit(double x) { return std::signbit(x); }
}
#endif
