// The pixel formats of the OpenGL backend on a real context, OpenGL ES 3.0 and OpenGL 3.3 core
// (EGL, no window): every format either makes a texture that takes an upload without a GL
// error, or is turned down. B, G, R, A formats, which OpenGL ES has no upload format for, are
// read back and compared. And the format wrapFramebuffer finds a framebuffer to have.
//
// Exits 0 with a SKIP line where EGL gives no context.

#include <EGL/egl.h>
#include <EGL/eglext.h>

#include <regfx/backend_gl.hpp>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "../support/check.hpp"

using namespace regfx;

namespace {

// (Not glad's: its pointers are only loaded by an application that uses it.)
struct GL {
  GLenum (*GetError)() = nullptr;
  void (*GenFramebuffers)(GLsizei, GLuint*) = nullptr;
  void (*BindFramebuffer)(GLenum, GLuint) = nullptr;
  void (*FramebufferTexture2D)(GLenum, GLenum, GLenum, GLuint, GLint) = nullptr;
  GLenum (*CheckFramebufferStatus)(GLenum) = nullptr;
  void (*ReadPixels)(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void*) = nullptr;
  void (*DeleteFramebuffers)(GLsizei, const GLuint*) = nullptr;
  const GLubyte* (*GetString)(GLenum) = nullptr;
  void (*GetIntegerv)(GLenum, GLint*) = nullptr;
  void (*Enable)(GLenum) = nullptr;
  void (*Disable)(GLenum) = nullptr;

  auto load() -> bool {
#define LOAD(name) name = reinterpret_cast<decltype(name)>(eglGetProcAddress("gl" #name));
    LOAD(GetError)
    LOAD(GenFramebuffers)
    LOAD(BindFramebuffer)
    LOAD(FramebufferTexture2D)
    LOAD(CheckFramebufferStatus)
    LOAD(ReadPixels)
    LOAD(DeleteFramebuffers)
    LOAD(GetString)
    LOAD(GetIntegerv)
    LOAD(Enable)
    LOAD(Disable)
#undef LOAD
    return GetError && GenFramebuffers && BindFramebuffer && FramebufferTexture2D && CheckFramebufferStatus && ReadPixels &&
           DeleteFramebuffers && GetString && GetIntegerv && Enable && Disable;
  }
};

struct Format {
  PixelFormat format;
  const char* name;
  uint32_t bytes;       // per pixel
  bool always;          // every context has it
  bool always_a_target; // and can draw into it
};

const Format FORMATS[] = {
    {PixelFormat::R8Unorm, "R8Unorm", 1, true, true},
    {PixelFormat::R16Unorm, "R16Unorm", 2, false, false},
    {PixelFormat::R8G8Unorm, "R8G8Unorm", 2, true, true},
    {PixelFormat::R16G16Unorm, "R16G16Unorm", 4, false, false},
    {PixelFormat::R16G16Uint, "R16G16Uint", 4, true, true},
    {PixelFormat::R8G8B8A8Unorm, "R8G8B8A8Unorm", 4, true, true},
    {PixelFormat::R8G8B8A8UnormSrgb, "R8G8B8A8UnormSrgb", 4, true, true},
    {PixelFormat::B8G8R8A8Unorm, "B8G8R8A8Unorm", 4, true, true},
    {PixelFormat::B8G8R8A8UnormSrgb, "B8G8R8A8UnormSrgb", 4, true, true},
    {PixelFormat::R10G10B10A2Unorm, "R10G10B10A2Unorm", 4, true, true},
    {PixelFormat::B10G10R10A2Unorm, "B10G10R10A2Unorm", 4, true, true},
    {PixelFormat::R16G16B16A16Unorm, "R16G16B16A16Unorm", 8, false, false},
    {PixelFormat::R16G16B16A16Uint, "R16G16B16A16Uint", 8, true, true},
    {PixelFormat::R16G16B16A16Float, "R16G16B16A16Float", 8, true, false},
    {PixelFormat::R32G32B32A32Float, "R32G32B32A32Float", 16, true, false},
};

constexpr uint32_t N = 4; // the textures are N x N

/// Level 0 of `texture` through a framebuffer of the test's own.
template <typename T>
auto readBack(const GL& gl, GLDevice& device, Texture* texture, GLenum format, GLenum type) -> std::vector<T> {
  std::vector<T> pixels(N * N * (type == GL_UNSIGNED_BYTE ? 4 : 1));
  GLuint fbo = 0;
  gl.GenFramebuffers(1, &fbo);
  gl.BindFramebuffer(GL_FRAMEBUFFER, fbo);
  gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, device.getNativeHandle(texture), 0);
  if (gl.CheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
    gl.ReadPixels(0, 0, N, N, format, type, pixels.data());
  } else {
    pixels.clear();
  }
  gl.BindFramebuffer(GL_FRAMEBUFFER, 0);
  gl.DeleteFramebuffers(1, &fbo);
  return pixels;
}

void checkFormats(const GL& gl, GLDevice& device, const char* api) {
  auto cmd = device.createCommandBuffer();
  CHECK(cmd != nullptr);
  if (!cmd) return;

  for (const Format& f : FORMATS) {
    while (gl.GetError() != GL_NO_ERROR) {
    }
    TextureDesc desc;
    desc.size = {N, N};
    desc.pixel_format = f.format;
    desc.usage = RG_TEXTURE_USAGE_SHADER_READ;
    Arc<Texture> texture = device.createTexture(desc);
    CHECK_MSG(gl.GetError() == GL_NO_ERROR, "%s %s: createTexture left a GL error", api, f.name);
    if (!texture) {
      CHECK_MSG(!f.always, "%s %s: no texture", api, f.name);
      std::printf("%-6s %-20s not supported\n", api, f.name);
      continue;
    }

    // Pixel i of a 4 byte format: B, G, R, A = 10 + i, 20 + i, 30 + i, 255 for the 8 bit
    // ones; the 10 bit ones have 100 + i in their lowest field, 200 + i, 300 + i, alpha 3.
    std::vector<uint8_t> pixels(N * N * f.bytes);
    for (uint32_t i = 0; i < N * N; i++) {
      uint8_t* p = pixels.data() + size_t(i) * f.bytes;
      if (f.format == PixelFormat::R10G10B10A2Unorm || f.format == PixelFormat::B10G10R10A2Unorm) {
        const uint32_t v = (100 + i) | ((200 + i) << 10) | ((300 + i) << 20) | (3u << 30);
        std::memcpy(p, &v, 4);
      } else if (f.format == PixelFormat::R16G16B16A16Float || f.format == PixelFormat::R32G32B32A32Float) {
        std::memset(p, 0, f.bytes); // (0.0 in both)
      } else {
        for (uint32_t b = 0; b < f.bytes; b++) {
          p[b] = b == 3 && f.bytes == 4 ? 255 : static_cast<uint8_t>(10 * (b + 1) + i);
        }
      }
    }
    BufferDesc buffer_desc;
    buffer_desc.size = pixels.size();
    buffer_desc.usage = RG_BUFFER_USAGE_TRANSFER_SRC;
    Arc<Buffer> buffer = device.createBuffer(buffer_desc);
    CHECK(buffer != nullptr);
    if (!buffer) continue;
    buffer->copyHostBuffer(0, ByteView(pixels.data(), pixels.size()));

    cmd->reset();
    cmd->begin();
    BlitPassEncoder* blit = cmd->beginBlitPass();
    blit->copyBufferToTexture(BufferView {buffer, Range {0, pixels.size()}}, texture, 0, 0, {N, N});
    cmd->endBlitPass(blit);
    cmd->end();
    device.getGraphicsQueue()->submit(cmd.get());
    device.getGraphicsQueue()->waitIdle();
    const GLenum upload_error = gl.GetError();
    CHECK_MSG(upload_error == GL_NO_ERROR, "%s %s: the upload left GL error 0x%04X", api, f.name, upload_error);

    // What a shader reads: R, G, B, A, whatever order the pixels were given in.
    const char* read = "";
    if (f.format == PixelFormat::R8G8B8A8Unorm || f.format == PixelFormat::R8G8B8A8UnormSrgb || f.format == PixelFormat::B8G8R8A8Unorm ||
        f.format == PixelFormat::B8G8R8A8UnormSrgb) {
      const bool bgra = f.format == PixelFormat::B8G8R8A8Unorm || f.format == PixelFormat::B8G8R8A8UnormSrgb;
      const auto got = readBack<uint8_t>(gl, device, texture.get(), GL_RGBA, GL_UNSIGNED_BYTE);
      CHECK_MSG(!got.empty(), "%s %s: cannot be read back", api, f.name);
      bool same = !got.empty();
      for (uint32_t i = 0; same && i < N * N; i++) {
        const uint8_t r = static_cast<uint8_t>((bgra ? 30 : 10) + i), g = static_cast<uint8_t>(20 + i), b = static_cast<uint8_t>((bgra ? 10 : 30) + i);
        same = got[i * 4] == r && got[i * 4 + 1] == g && got[i * 4 + 2] == b && got[i * 4 + 3] == 255;
      }
      CHECK_MSG(same, "%s %s: the pixels read back differ from the upload", api, f.name);
      read = same ? ", read back" : "";
    } else if (f.format == PixelFormat::R10G10B10A2Unorm || f.format == PixelFormat::B10G10R10A2Unorm) {
      const bool bgra = f.format == PixelFormat::B10G10R10A2Unorm;
      const auto got = readBack<uint32_t>(gl, device, texture.get(), GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV);
      CHECK_MSG(!got.empty(), "%s %s: cannot be read back", api, f.name);
      bool same = !got.empty();
      for (uint32_t i = 0; same && i < N * N; i++) {
        const uint32_t r = (bgra ? 300 : 100) + i, g = 200 + i, b = (bgra ? 100 : 300) + i;
        same = got[i] == (r | (g << 10) | (b << 20) | (3u << 30));
      }
      CHECK_MSG(same, "%s %s: the pixels read back differ from the upload", api, f.name);
      read = same ? ", read back" : "";
    }

    // The same format as a target: made, or turned down, never a texture that cannot be drawn into.
    desc.usage = RG_TEXTURE_USAGE_SHADER_READ | RG_TEXTURE_USAGE_RENDER_TARGET;
    Arc<Texture> target = device.createTexture(desc);
    CHECK_MSG(gl.GetError() == GL_NO_ERROR, "%s %s: createTexture of a target left a GL error", api, f.name);
    CHECK_MSG(target || !f.always_a_target, "%s %s: no render target", api, f.name);
    std::printf("%-6s %-20s texture%s, %s\n", api, f.name, read, target ? "render target" : "no render target");
  }

  // No format at all is no texture, and the levels are those the size has.
  TextureDesc desc;
  desc.size = {N, N};
  CHECK(device.createTexture(desc) == nullptr);
  desc.pixel_format = PixelFormat::R8G8B8A8Unorm;
  desc.mip_levels = 99;
  Arc<Texture> mipped = device.createTexture(desc);
  CHECK(mipped != nullptr);
  if (mipped) CHECK(mipped->getDesc().mip_levels == 3);
  CHECK(gl.GetError() == GL_NO_ERROR);
}

/// wrapFramebuffer asks GL what the framebuffer is made of, and leaves the bindings and the error
/// state as they were.
void checkWrappedFormats(const GL& gl, GLDevice& device, const char* api) {
  while (gl.GetError() != GL_NO_ERROR) {
  }
  const Arc<Texture> window = device.wrapFramebuffer(0, Ownership::Borrowed, {16, 16});
  CHECK(window != nullptr);
  if (window) CHECK_MSG(window->getDesc().pixel_format == PixelFormat::R8G8B8A8Unorm, "%s: the window is not R8G8B8A8Unorm", api);
  CHECK_MSG(gl.GetError() == GL_NO_ERROR, "%s: wrapping the window left a GL error", api);

  // `made`: the texture behind the framebuffer. An sRGB one is encoded into by OpenGL ES, and by
  // OpenGL when GL_FRAMEBUFFER_SRGB is on: it is not taken for a plain unorm one then.
  const struct {
    PixelFormat made, found;
    const char* name;
    bool framebuffer_srgb = false;
  } cases[] = {
      {PixelFormat::R8G8B8A8Unorm, PixelFormat::R8G8B8A8Unorm, "R8G8B8A8Unorm"},
      {PixelFormat::R10G10B10A2Unorm, PixelFormat::R10G10B10A2Unorm, "R10G10B10A2Unorm"},
      {PixelFormat::R16G16B16A16Float, PixelFormat::R16G16B16A16Float, "R16G16B16A16Float"},
      {PixelFormat::R32G32B32A32Float, PixelFormat::R32G32B32A32Float, "R32G32B32A32Float"},
      {PixelFormat::R16G16B16A16Uint, PixelFormat::Unknown, "R16G16B16A16Uint"},
      {PixelFormat::R8G8B8A8UnormSrgb, device.isES() ? PixelFormat::Unknown : PixelFormat::R8G8B8A8Unorm, "R8G8B8A8UnormSrgb"},
      {PixelFormat::R8G8B8A8UnormSrgb, PixelFormat::Unknown, "R8G8B8A8UnormSrgb, encoding", true},
  };
  for (const auto& c : cases) {
    if (c.framebuffer_srgb && device.isES()) continue; // (nothing to turn on)
    TextureDesc desc;
    desc.size = {N, N};
    desc.pixel_format = c.made;
    desc.usage = RG_TEXTURE_USAGE_SHADER_READ | RG_TEXTURE_USAGE_RENDER_TARGET;
    const Arc<Texture> texture = device.createTexture(desc);
    if (!texture) {
      std::printf("%-6s %s: no render target, not wrapped\n", api, c.name);
      continue;
    }
    GLuint fbos[2] = {0, 0}; // what is wrapped, and what is bound meanwhile
    gl.GenFramebuffers(2, fbos);
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbos[0]);
    gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, device.getNativeHandle(texture.get()), 0);
    gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    gl.BindFramebuffer(GL_READ_FRAMEBUFFER, fbos[1]);
    if (c.framebuffer_srgb) gl.Enable(GL_FRAMEBUFFER_SRGB);
    const Arc<Texture> wrapped = device.wrapFramebuffer(fbos[0], Ownership::Borrowed, {N, N});
    if (c.framebuffer_srgb) gl.Disable(GL_FRAMEBUFFER_SRGB);
    CHECK_MSG(wrapped != nullptr, "%s %s: not wrapped", api, c.name);
    if (wrapped) {
      CHECK_MSG(wrapped->getDesc().pixel_format == c.found, "%s %s: wrapped as format %d, expected %d", api, c.name,
                static_cast<int>(wrapped->getDesc().pixel_format), static_cast<int>(c.found));
    }
    GLint draw = -1, read = -1;
    gl.GetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &draw);
    gl.GetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &read);
    CHECK_MSG(draw == 0 && read == static_cast<GLint>(fbos[1]), "%s %s: wrapFramebuffer changed the bindings", api, c.name);
    // One with nothing attached is refused.
    CHECK(device.wrapFramebuffer(fbos[1], Ownership::Borrowed, {N, N}) == nullptr);
    CHECK_MSG(gl.GetError() == GL_NO_ERROR, "%s %s: wrapFramebuffer left a GL error", api, c.name);
    gl.BindFramebuffer(GL_FRAMEBUFFER, 0);
    gl.DeleteFramebuffers(2, fbos);
  }
}

/// A context of `api` (EGL_OPENGL_ES_API: 3.0, EGL_OPENGL_API: 3.3 core) on a pbuffer.
auto run(EGLDisplay display, EGLenum api, const char* name) -> bool {
  if (!eglBindAPI(api)) return false;
  const bool es = api == EGL_OPENGL_ES_API;
  const EGLint config_attribs[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, es ? EGL_OPENGL_ES3_BIT : EGL_OPENGL_BIT, EGL_RED_SIZE, 8,
                                   EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_NONE};
  EGLConfig config = nullptr;
  EGLint count = 0;
  if (!eglChooseConfig(display, config_attribs, &config, 1, &count) || count == 0) return false;
  const EGLint es_attribs[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 0, EGL_NONE};
  const EGLint gl_attribs[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 3, EGL_CONTEXT_OPENGL_PROFILE_MASK,
                               EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE};
  EGLContext context = eglCreateContext(display, config, EGL_NO_CONTEXT, es ? es_attribs : gl_attribs);
  if (context == EGL_NO_CONTEXT) return false;
  const EGLint surface_attribs[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE};
  EGLSurface surface = eglCreatePbufferSurface(display, config, surface_attribs);
  bool ran = false;
  if (surface != EGL_NO_SURFACE && eglMakeCurrent(display, surface, surface, context)) {
    GL gl;
    if (gl.load()) {
      std::printf("%s: %s\n", name, reinterpret_cast<const char*>(gl.GetString(GL_VERSION)));
      std::unique_ptr<GLDevice> device(GLDevice::Create([](const char* proc) -> void* { return reinterpret_cast<void*>(eglGetProcAddress(proc)); }));
      CHECK(device != nullptr);
      if (device) {
        CHECK(device->isES() == es);
        checkFormats(gl, *device, name);
        checkWrappedFormats(gl, *device, name);
        ran = true;
      }
    }
    eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
  }
  if (surface != EGL_NO_SURFACE) eglDestroySurface(display, surface);
  eglDestroyContext(display, context);
  return ran;
}

} // namespace

int main() {
  EGLDisplay display = EGL_NO_DISPLAY;
  const char* client_extensions = eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS);
  if (client_extensions && std::strstr(client_extensions, "EGL_MESA_platform_surfaceless")) {
    display = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
  }
  if (display == EGL_NO_DISPLAY) display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
  if (display == EGL_NO_DISPLAY || !eglInitialize(display, nullptr, nullptr)) {
    std::printf("SKIP: no EGL display\n");
    return 0;
  }
  const bool es = run(display, EGL_OPENGL_ES_API, "gles");
  const bool gl = run(display, EGL_OPENGL_API, "gl");
  eglTerminate(display);
  if (!es && !gl) {
    std::printf("SKIP: EGL gives no OpenGL ES 3.0 or OpenGL 3.3 context\n");
    return 0;
  }
  if (!es) std::printf("(no OpenGL ES 3.0 context: not checked)\n");
  if (!gl) std::printf("(no OpenGL 3.3 context: not checked)\n");
  return regfx_test::finish();
}
