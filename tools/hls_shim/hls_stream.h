// Minimal hls::stream shim for C simulation (unbounded FIFO).
#ifndef HLS_STREAM_SHIM_H
#define HLS_STREAM_SHIM_H
#include <deque>
#include <cstdio>
#include <cstdlib>
namespace hls {
template <typename T>
class stream {
    std::deque<T> q;
public:
    stream() {}
    explicit stream(const char*) {}
    void write(const T& v) { q.push_back(v); }
    T read() {
        if (q.empty()) { std::fprintf(stderr, "hls::stream shim: read from empty stream\n"); std::abort(); }
        T v = q.front(); q.pop_front(); return v;
    }
    void read(T& v) { v = read(); }
    stream& operator<<(const T& v) { write(v); return *this; }
    stream& operator>>(T& v) { v = read(); return *this; }
    bool empty() const { return q.empty(); }
    size_t size() const { return q.size(); }
};
}
#endif
