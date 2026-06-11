// Single TU compiling the implementations of the vendored
// single-header C libraries. The headers themselves are
// exposed to Zig through translate-c (see c.h); this file
// is linked into every artifact that links the engine.

#define CGLTF_IMPLEMENTATION
#include <cgltf.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
