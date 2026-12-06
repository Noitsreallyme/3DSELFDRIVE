// The ncnn 20261020 Android prebuilt (its bundled glslang) was compiled against a newer libc++
// that exports std::__hash_memory (used by std::hash<std::string>). The NDK r29 libc++ we link
// statically does not have it yet, so provide it here. Any good byte hash works: it is only
// used inside glslang's own unordered containers. 64-bit FNV-1a.
#include <cstddef>
#include <cstdint>

namespace std { inline namespace __ndk1 {
size_t __hash_memory(const void* p, size_t n) noexcept {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return static_cast<size_t>(h);
}
}}
