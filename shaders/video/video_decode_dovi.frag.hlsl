// video_decode for frames with Dolby Vision metadata. A program of its own: the base layer of every
// other stream need not carry the uniforms of the reshaping curves.

#define DOLBY_VISION
#include "video_decode.frag.hlsl"
