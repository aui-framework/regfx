#if defined(REGFX_GPU_OPENGL)

#include <regfx/backend_gl.hpp>
#include <algorithm>
#include <array>
#include <string>
#include <string_view>
#include <memory>
#include <util.hpp>
#include <vector>
#include <cstring>
#include <optional>
#include <chrono>
#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#endif

namespace regfx {

struct GLFormat {
  GLint internal_format = 0; // 0: the device has no such format
  GLenum format = 0;
  GLenum type = 0;
  /// The pixels are B, G, R, A in memory and the context takes R, G, B, A only (OpenGL ES,
  /// WebGL): an upload swaps the two channels on its way in. What is drawn into the texture
  /// and sampled from it is the same either way.
  bool swap_rb = false;
};

static auto isGLDepthStencilFormat(PixelFormat pf) -> bool {
  return pf == PixelFormat::Stencil8;
}

static auto getGLStencilAttachmentPoint() -> GLenum {
  return GL_STENCIL_ATTACHMENT;
}

/// `es`: OpenGL ES 3.0 / WebGL 2, which have no GL_BGRA uploads and whose 16 bit normalized
/// formats are an extension (`norm16`: GL_EXT_texture_norm16).
static auto toGLFormat(PixelFormat pf, bool es, bool norm16) -> GLFormat {
  if (es) {
    switch (pf) {
      case PixelFormat::B8G8R8A8Unorm:
        return {GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, true};
      case PixelFormat::B8G8R8A8UnormSrgb:
        return {GL_SRGB8_ALPHA8, GL_RGBA, GL_UNSIGNED_BYTE, true};
      case PixelFormat::B10G10R10A2Unorm:
        return {GL_RGB10_A2, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV, true};
      case PixelFormat::R16Unorm:
      case PixelFormat::R16G16Unorm:
      case PixelFormat::R16G16B16A16Unorm:
        if (!norm16) return {};
        break;
      default:
        break;
    }
  }
  switch (pf) {
    case PixelFormat::Stencil8:
      return {GL_STENCIL_INDEX8, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE};
    case PixelFormat::R8Unorm:
      return {GL_R8, GL_RED, GL_UNSIGNED_BYTE};
    case PixelFormat::R16Unorm:
      return {GL_R16, GL_RED, GL_UNSIGNED_SHORT};
    case PixelFormat::R8G8Unorm:
      return {GL_RG8, GL_RG, GL_UNSIGNED_BYTE};
    case PixelFormat::R16G16Unorm:
      return {GL_RG16, GL_RG, GL_UNSIGNED_SHORT};
    case PixelFormat::R16G16Uint:
      return {GL_RG16UI, GL_RG_INTEGER, GL_UNSIGNED_SHORT};
    case PixelFormat::R8G8B8A8Unorm:
      return {GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE};
    case PixelFormat::R8G8B8A8UnormSrgb:
      return {GL_SRGB8_ALPHA8, GL_RGBA, GL_UNSIGNED_BYTE};
    case PixelFormat::B8G8R8A8Unorm:
      return {GL_RGBA8, GL_BGRA, GL_UNSIGNED_BYTE};
    case PixelFormat::B8G8R8A8UnormSrgb:
      return {GL_SRGB8_ALPHA8, GL_BGRA, GL_UNSIGNED_BYTE};
    case PixelFormat::R10G10B10A2Unorm:
      return {GL_RGB10_A2, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV};
    case PixelFormat::B10G10R10A2Unorm:
      return {GL_RGB10_A2, GL_BGRA, GL_UNSIGNED_INT_2_10_10_10_REV};
    case PixelFormat::R16G16B16A16Unorm:
      return {GL_RGBA16, GL_RGBA, GL_UNSIGNED_SHORT};
    case PixelFormat::R16G16B16A16Uint:
      return {GL_RGBA16UI, GL_RGBA_INTEGER, GL_UNSIGNED_SHORT};
    case PixelFormat::R16G16B16A16Float:
      return {GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT};
    case PixelFormat::R32G32B32A32Float:
      return {GL_RGBA32F, GL_RGBA, GL_FLOAT};
    default:
      return {};
  }
}

static auto toGLMode(WrapMode mode) -> GLenum {
  switch (mode) {
    case WrapMode::Repeat:
      return GL_REPEAT;
    case WrapMode::MirrorRepeat:
      return GL_MIRRORED_REPEAT;
    case WrapMode::ClampToEdge:
    default:
      return GL_CLAMP_TO_EDGE;
  }
}

static auto toGLMagFilter(FilterMode mode) -> GLenum {
  return mode == FilterMode::Nearest ? GL_NEAREST : GL_LINEAR;
}

static auto toGLMinFilter(FilterMode mode, MipmapMode mipmap_mode) -> GLenum {
  if (mipmap_mode == MipmapMode::None) {
    return mode == FilterMode::Nearest ? GL_NEAREST : GL_LINEAR;
  }
  if (mode == FilterMode::Nearest) {
    return mipmap_mode == MipmapMode::Nearest ? GL_NEAREST_MIPMAP_NEAREST : GL_NEAREST_MIPMAP_LINEAR;
  }
  return mipmap_mode == MipmapMode::Nearest ? GL_LINEAR_MIPMAP_NEAREST : GL_LINEAR_MIPMAP_LINEAR;
}

static auto toGLBlendFactor(BlendFactor f) -> GLenum {
  switch (f) {
    case BlendFactor::Zero: return GL_ZERO;
    case BlendFactor::One: return GL_ONE;
    case BlendFactor::SrcColor: return GL_SRC_COLOR;
    case BlendFactor::OneMinusSrcColor: return GL_ONE_MINUS_SRC_COLOR;
    case BlendFactor::DstColor: return GL_DST_COLOR;
    case BlendFactor::OneMinusDstColor: return GL_ONE_MINUS_DST_COLOR;
    case BlendFactor::SrcAlpha: return GL_SRC_ALPHA;
    case BlendFactor::OneMinusSrcAlpha: return GL_ONE_MINUS_SRC_ALPHA;
    case BlendFactor::DstAlpha: return GL_DST_ALPHA;
    case BlendFactor::OneMinusDstAlpha: return GL_ONE_MINUS_DST_ALPHA;
    case BlendFactor::ConstantColor: return GL_CONSTANT_COLOR;
    case BlendFactor::OneMinusConstantColor: return GL_ONE_MINUS_CONSTANT_COLOR;
    case BlendFactor::ConstantAlpha: return GL_CONSTANT_ALPHA;
    case BlendFactor::OneMinusConstantAlpha: return GL_ONE_MINUS_CONSTANT_ALPHA;
    case BlendFactor::SrcAlphaSaturate: return GL_SRC_ALPHA_SATURATE;
    // ARB_blend_func_extended (core in GL 3.3); the fragment shader must declare its second
    // output at location 0 index 1, which the shader bundle does not carry yet.
    case BlendFactor::Src1Color: return GL_SRC1_COLOR;
    case BlendFactor::OneMinusSrc1Color: return GL_ONE_MINUS_SRC1_COLOR;
    case BlendFactor::Src1Alpha: return GL_SRC1_ALPHA;
    case BlendFactor::OneMinusSrc1Alpha: return GL_ONE_MINUS_SRC1_ALPHA;
  }
  return GL_ONE;
}

static auto toGLBlendOp(BlendOp op) -> GLenum  {
  switch (op) {
    case BlendOp::Add: return GL_FUNC_ADD;
    case BlendOp::Subtract: return GL_FUNC_SUBTRACT;
    case BlendOp::ReverseSubtract: return GL_FUNC_REVERSE_SUBTRACT;
    case BlendOp::Min: return GL_MIN;
    case BlendOp::Max: return GL_MAX;
  }
  return GL_FUNC_ADD;
}

static auto toGLCompareFunc(CompareFunc func) -> GLenum {
  switch (func) {
    case CompareFunc::Never: return GL_NEVER;
    case CompareFunc::Less: return GL_LESS;
    case CompareFunc::Equal: return GL_EQUAL;
    case CompareFunc::LessEqual: return GL_LEQUAL;
    case CompareFunc::Greater: return GL_GREATER;
    case CompareFunc::NotEqual: return GL_NOTEQUAL;
    case CompareFunc::GreaterEqual: return GL_GEQUAL;
    case CompareFunc::Always: return GL_ALWAYS;
  }
  return GL_ALWAYS;
}

static auto toGLStencilOp(StencilOp op) -> GLenum {
  switch (op) {
    case StencilOp::Keep: return GL_KEEP;
    case StencilOp::Zero: return GL_ZERO;
    case StencilOp::Replace: return GL_REPLACE;
    case StencilOp::IncrementClamp: return GL_INCR;
    case StencilOp::DecrementClamp: return GL_DECR;
    case StencilOp::Invert: return GL_INVERT;
    case StencilOp::IncrementWrap: return GL_INCR_WRAP;
    case StencilOp::DecrementWrap: return GL_DECR_WRAP;
  }
  return GL_KEEP;
}

#define FOR_EACH_REGFX_PROC(PROC)  \
PROC(ActiveTexture);             \
PROC(AttachShader);              \
PROC(BindAttribLocation);        \
PROC(BindBuffer);                \
PROC(BindBufferRange);           \
PROC(BindFramebuffer);           \
PROC(BindTexture);               \
PROC(BindVertexArray);           \
PROC(BlitFramebuffer);           \
PROC(BlendFuncSeparate);         \
PROC(BlendEquationSeparate);     \
PROC(BufferData);                \
PROC(BufferSubData);             \
PROC(CheckFramebufferStatus);    \
PROC(Clear);                     \
PROC(ClearColor);                \
PROC(ClearStencil);              \
PROC(ClearBufferfv);             \
PROC(ClientWaitSync);            \
PROC(CompileShader);             \
PROC(CreateProgram);             \
PROC(CreateShader);              \
PROC(DetachShader);              \
PROC(DeleteBuffers);             \
PROC(DeleteFramebuffers);        \
PROC(DeleteProgram);             \
PROC(DeleteSamplers);            \
PROC(DeleteSync);                \
PROC(DeleteShader);              \
PROC(DeleteTextures);            \
PROC(DeleteVertexArrays);        \
PROC(Disable);                   \
PROC(DrawArrays);                \
PROC(DrawArraysInstanced);       \
PROC(DrawBuffers);               \
PROC(DrawElements);              \
PROC(DrawElementsInstanced);     \
PROC(Enable);                    \
PROC(EnableVertexAttribArray);   \
PROC(Finish);                    \
PROC(Flush);                     \
PROC(FramebufferTexture2D);      \
PROC(FenceSync);                 \
PROC(FramebufferRenderbuffer);   \
PROC(GenBuffers);                \
PROC(GenFramebuffers);           \
PROC(GenRenderbuffers);          \
PROC(GenSamplers);               \
PROC(GenTextures);               \
PROC(GenVertexArrays);           \
PROC(GenerateMipmap);            \
PROC(GetActiveUniformBlockiv);   \
PROC(GetActiveUniformBlockName); \
PROC(GetError);                  \
PROC(GetFramebufferAttachmentParameteriv); \
PROC(GetIntegerv);               \
PROC(GetProgramInfoLog);         \
PROC(GetProgramiv);              \
PROC(GetShaderInfoLog);          \
PROC(GetShaderiv);               \
PROC(GetString);                 \
PROC(GetTexImage);               \
PROC(GetTexLevelParameteriv);    \
PROC(GetUniformBlockIndex);      \
PROC(GetUniformLocation);        \
PROC(IsEnabled);                 \
PROC(IsFramebuffer);             \
PROC(IsTexture);                 \
PROC(LinkProgram);               \
PROC(MapBuffer);                 \
PROC(PixelStorei);               \
PROC(BindRenderbuffer);          \
PROC(BindSampler);               \
PROC(RenderbufferStorage);       \
PROC(SamplerParameteri);         \
PROC(Scissor);                   \
PROC(ShaderSource);              \
PROC(TexImage2D);                \
PROC(TexParameteri);             \
PROC(TexSubImage2D);             \
PROC(TexStorage2D);              \
PROC(UnmapBuffer);               \
PROC(Uniform1i);                 \
PROC(UniformBlockBinding);       \
PROC(UseProgram);                \
PROC(VertexAttribDivisor);       \
PROC(VertexAttribIPointer);      \
PROC(VertexAttribPointer);       \
PROC(Viewport);                  \
PROC(StencilFuncSeparate);       \
PROC(StencilMaskSeparate);       \
PROC(StencilOpSeparate);         \
PROC(DeleteRenderbuffers);

template <class T>
struct GLProc {
  using GLFunctionType = std::conditional_t<std::is_function_v<T>, std::add_pointer_t<T>, T>;

  std::string_view name = {};
  GLFunctionType function = nullptr;

  template<class... Args>
  auto operator()(Args&&... args) const {
    return function(std::forward<Args>(args)...);
  }

  explicit operator bool() const {
    return function != nullptr;
  }
};

class GLProcTable {
public:
#define GLPROC(name) GLProc<decltype(gl##name)> name = {"gl" #name, nullptr};

  FOR_EACH_REGFX_PROC(GLPROC);

  // Vertex attribute bindings (OpenGL 4.3, OpenGL ES 3.1); null in an older context.
  GLProc<void APIENTRY(GLuint, GLuint, GLintptr, GLsizei)> BindVertexBuffer = {"glBindVertexBuffer", nullptr};
  GLProc<void APIENTRY(GLuint, GLint, GLenum, GLboolean, GLuint)> VertexAttribFormat = {"glVertexAttribFormat", nullptr};
  GLProc<void APIENTRY(GLuint, GLint, GLenum, GLuint)> VertexAttribIFormat = {"glVertexAttribIFormat", nullptr};
  GLProc<void APIENTRY(GLuint, GLuint)> VertexAttribBinding = {"glVertexAttribBinding", nullptr};
  GLProc<void APIENTRY(GLuint, GLuint)> VertexBindingDivisor = {"glVertexBindingDivisor", nullptr};

  // OpenGL 4.3, OpenGL ES 3.0; null in an older context.
  GLProc<void APIENTRY(GLenum, GLsizei, const GLenum*)> InvalidateFramebuffer = {"glInvalidateFramebuffer", nullptr};

  auto hasVertexBindings() const -> bool {
    return BindVertexBuffer && VertexAttribFormat && VertexAttribIFormat && VertexAttribBinding && VertexBindingDivisor;
  }

private:
  GLPROC(ObjectLabel);
  GLPROC(ObjectLabelKHR);
  GLPROC(GetObjectLabel);
  GLPROC(GetObjectLabelKHR);

#undef GLPROC

private:
  bool is_es = false;
  bool dual_source = false;
  bool norm16 = false;

  /// Dual-source blending: core since OpenGL 3.3, GL_EXT_blend_func_extended in OpenGL ES.
  void detectDualSource(GLLoadProc resolver, std::string_view version) {
    if (!is_es) {
      // "<major>.<minor>[.<release>] <vendor text>"
      const size_t dot = version.find('.');
      if (dot == std::string_view::npos || dot == 0 || dot + 1 >= version.size()) return;
      const int major = version[dot - 1] - '0';
      const int minor = version[dot + 1] - '0';
      dual_source = major > 3 || (major == 3 && minor >= 3);
      return;
    }
    auto* get_stringi = reinterpret_cast<PFNGLGETSTRINGIPROC>(resolver("glGetStringi"));
    auto* get_integerv = reinterpret_cast<PFNGLGETINTEGERVPROC>(resolver("glGetIntegerv"));
    if (!get_stringi || !get_integerv) return;
    constexpr GLenum NUM_EXTENSIONS = 0x821D; // GL_NUM_EXTENSIONS
    constexpr GLenum EXTENSIONS = 0x1F03;    // GL_EXTENSIONS
    GLint count = 0;
    get_integerv(NUM_EXTENSIONS, &count);
    for (GLint i = 0; i < count; i++) {
      const GLubyte* name = get_stringi(EXTENSIONS, static_cast<GLuint>(i));
      if (!name) continue;
      const std::string_view extension(reinterpret_cast<const char*>(name));
      if (extension == "GL_EXT_blend_func_extended") {
        dual_source = true;
      } else if (extension == "GL_EXT_texture_norm16") {
        norm16 = true;
      }
    }
  }

public:
  explicit GLProcTable(GLLoadProc resolver) {
    if (!resolver) return;

    auto* get_string_proc = reinterpret_cast<PFNGLGETSTRINGPROC>(resolver("glGetString"));
    if (!get_string_proc) return;
    const GLubyte* ret_string = get_string_proc(GL_VERSION);
    if (!ret_string) return;
    std::string_view version(reinterpret_cast<const char*>(ret_string));
    is_es = version.find("OpenGL ES") != std::string_view::npos;
    detectDualSource(resolver, version);

#define PROC(proc_ivar)                                           \
if (auto fn_ptr = resolver(proc_ivar.name.data())) {          \
proc_ivar.function =                                        \
reinterpret_cast<decltype(proc_ivar.function)>(fn_ptr); \
}

    FOR_EACH_REGFX_PROC(PROC);

    PROC(BindVertexBuffer);
    PROC(VertexAttribFormat);
    PROC(VertexAttribIFormat);
    PROC(VertexAttribBinding);
    PROC(VertexBindingDivisor);
    PROC(InvalidateFramebuffer);
    PROC(ObjectLabel);
    PROC(ObjectLabelKHR);
    PROC(GetObjectLabel);
    PROC(GetObjectLabelKHR);

#undef PROC
  }

  auto isES() const -> bool {
    return is_es;
  }

  auto hasDualSourceBlending() const -> bool {
    return dual_source;
  }

  /// R16 / RG16 / RGBA16 textures: core in OpenGL, GL_EXT_texture_norm16 in OpenGL ES.
  auto hasNorm16() const -> bool {
    return !is_es || norm16;
  }

  auto canLabel() const -> bool { return ObjectLabel || ObjectLabelKHR; }

  void setObjectLabel(GLenum identifier, GLuint name, std::string_view label) const {
    if (ObjectLabel) {
      ObjectLabel(identifier, name, label.size(), label.data());
    } else if (ObjectLabelKHR) {
      ObjectLabelKHR(identifier, name, label.size(), label.data());
    }
  }

  auto getObjectLabel(GLenum identifier, GLuint name) const -> std::string {
    if (!GetObjectLabel && !GetObjectLabelKHR) return {};
    GLsizei length = 0;
    if (GetObjectLabel) {
      GetObjectLabel(identifier, name, 0, &length, nullptr);
    } else if (GetObjectLabelKHR) {
      GetObjectLabelKHR(identifier, name, 0, &length, nullptr);
    }
    GLenum error = GetError();
    if (error != GL_NO_ERROR) {
      return {};
    }
    if (length > 0) {
      std::string label(length, '\0');
      GLsizei actual_length = 0;
      if (GetObjectLabel) {
        GetObjectLabel(identifier, name, length + 1, &actual_length, label.data());
      } else if (GetObjectLabelKHR) {
        GetObjectLabelKHR(identifier, name, length + 1, &actual_length, label.data());
      }
      label.resize(actual_length);
      return label;
    }
    return {};
  }
};

class GLRenderPipeline;

/// What the GL context was last told, so that a draw only says what differs from the draw
/// before it: consecutive draws of a canvas share nearly everything. It is only trusted
/// within one submit (the application draws with the same context in between) and until an
/// object is deleted (GL gives the name to the next one made).
struct GLState {
  static constexpr GLuint UNKNOWN = ~GLuint(0);
  static constexpr size_t UNITS = 16;
  static constexpr size_t UNIFORM_BINDINGS = 32;
  struct UniformRange {
    GLuint buffer = UNKNOWN;
    size_t offset = 0;
    size_t length = 0;
  };

  uint64_t generation = 0; // GLShared::generation this was filled under
  uint64_t submit = 0;     // counts submits; never 0 once one began

  GLuint framebuffer = UNKNOWN;
  bool viewport_known = false;
  GLint viewport[4] = {};
  int scissor_enabled = -1; // -1: unknown
  bool scissor_known = false;
  GLint scissor[4] = {};
  bool fixed_done = false; // culling and depth test are off
  int stencil_enabled = -1;
  // Stencil and blend state go by value: different pipelines often ask for the same one.
  // [0]: front faces, [1]: back faces.
  std::array<std::optional<std::array<GLuint, 3>>, 2> stencil_func; // func, reference, read mask
  std::array<std::optional<std::array<GLenum, 3>>, 2> stencil_ops;
  std::array<std::optional<GLuint>, 2> stencil_write_mask;
  int blend_enabled = -1;
  std::optional<std::array<GLenum, 4>> blend_func;
  std::optional<std::array<GLenum, 2>> blend_equation;
  bool unpack_known = false; // rows of an upload are tightly packed
  GLuint program = UNKNOWN;
  GLuint vao = UNKNOWN;
  GLuint array_buffer = UNKNOWN; // (the context's, not the VAO's)
  GLuint active_unit = UNKNOWN;
  std::array<GLuint, UNITS> unit_texture;
  std::array<GLuint, UNITS> unit_sampler;
  std::array<UniformRange, UNIFORM_BINDINGS> uniforms;

  GLState() { forget(); }

  /// Nothing is known any more (the per-object caches - a VAO's buffers, a framebuffer's
  /// stencil - go by `generation` and `submit`).
  void forget() {
    framebuffer = UNKNOWN;
    viewport_known = false;
    scissor_enabled = -1;
    scissor_known = false;
    fixed_done = false;
    stencil_enabled = -1;
    stencil_func.fill(std::nullopt);
    stencil_ops.fill(std::nullopt);
    stencil_write_mask.fill(std::nullopt);
    blend_enabled = -1;
    blend_func.reset();
    blend_equation.reset();
    unpack_known = false;
    program = UNKNOWN;
    vao = UNKNOWN;
    array_buffer = UNKNOWN;
    active_unit = UNKNOWN;
    unit_texture.fill(UNKNOWN);
    unit_sampler.fill(UNKNOWN);
    uniforms.fill({});
  }

  void bindFramebuffer(const GLProcTable& gl, GLuint fbo) {
    if (framebuffer == fbo) return;
    framebuffer = fbo;
    gl.BindFramebuffer(GL_FRAMEBUFFER, fbo);
  }

  void bindArrayBuffer(const GLProcTable& gl, GLuint buffer) {
    if (array_buffer == buffer) return;
    array_buffer = buffer;
    gl.BindBuffer(GL_ARRAY_BUFFER, buffer);
  }

  void setScissorEnabled(const GLProcTable& gl, bool enabled) {
    if (scissor_enabled == static_cast<int>(enabled)) return;
    scissor_enabled = static_cast<int>(enabled);
    if (enabled) {
      gl.Enable(GL_SCISSOR_TEST);
    } else {
      gl.Disable(GL_SCISSOR_TEST);
    }
  }

  void setStencilEnabled(const GLProcTable& gl, bool enabled) {
    if (stencil_enabled == static_cast<int>(enabled)) return;
    stencil_enabled = static_cast<int>(enabled);
    if (enabled) {
      gl.Enable(GL_STENCIL_TEST);
    } else {
      gl.Disable(GL_STENCIL_TEST);
    }
  }

  void setStencilFace(const GLProcTable& gl, size_t face, const std::array<GLuint, 3>& func,
                      const std::array<GLenum, 3>& ops, GLuint write_mask) {
    const GLenum gl_face = face == 0 ? GL_FRONT : GL_BACK;
    if (stencil_func[face] != func) {
      stencil_func[face] = func;
      gl.StencilFuncSeparate(gl_face, func[0], static_cast<GLint>(func[1]), func[2]);
    }
    if (stencil_ops[face] != ops) {
      stencil_ops[face] = ops;
      gl.StencilOpSeparate(gl_face, ops[0], ops[1], ops[2]);
    }
    if (stencil_write_mask[face] != write_mask) {
      stencil_write_mask[face] = write_mask;
      gl.StencilMaskSeparate(gl_face, write_mask);
    }
  }

  void setBlendEnabled(const GLProcTable& gl, bool enabled) {
    if (blend_enabled == static_cast<int>(enabled)) return;
    blend_enabled = static_cast<int>(enabled);
    if (enabled) {
      gl.Enable(GL_BLEND);
    } else {
      gl.Disable(GL_BLEND);
    }
  }

  void setBlend(const GLProcTable& gl, const std::array<GLenum, 4>& func, const std::array<GLenum, 2>& equation) {
    if (blend_func != func) {
      blend_func = func;
      gl.BlendFuncSeparate(func[0], func[1], func[2], func[3]);
    }
    if (blend_equation != equation) {
      blend_equation = equation;
      gl.BlendEquationSeparate(equation[0], equation[1]);
    }
  }

  /// Binds `texture` to whichever unit is active, for an upload or for its mipmaps.
  void bindTextureForUpload(const GLProcTable& gl, GLuint texture) {
    if (active_unit >= UNITS) { // unknown, or a unit past the cache that a draw left active
      active_unit = 0;
      gl.ActiveTexture(GL_TEXTURE0);
    }
    if (unit_texture[active_unit] == texture) return;
    unit_texture[active_unit] = texture;
    gl.BindTexture(GL_TEXTURE_2D, texture);
  }
};

class GLShared : public std::enable_shared_from_this<GLShared> {
public:
  GLProcTable gl;
  GLuint default_sampler = 0;
  /// Counts deleted objects, see GLState.
  uint64_t generation = 0;
  GLState state;

  explicit GLShared(GLLoadProc resolver) : gl(resolver) {}

  ~GLShared() {
    if (default_sampler) {
      gl.DeleteSamplers(1, &default_sampler);
    }
  }
};

static auto createGLSampler(const GLProcTable& gl, const SamplerDesc& desc) -> GLuint {
  GLuint sampler = 0;
  gl.GenSamplers(1, &sampler);
  if (!sampler) return 0;
  gl.SamplerParameteri(sampler, GL_TEXTURE_MIN_FILTER, toGLMinFilter(desc.min_filter, desc.mipmap_mode));
  gl.SamplerParameteri(sampler, GL_TEXTURE_MAG_FILTER, toGLMagFilter(desc.mag_filter));
  gl.SamplerParameteri(sampler, GL_TEXTURE_WRAP_S, toGLMode(desc.wrap_s));
  gl.SamplerParameteri(sampler, GL_TEXTURE_WRAP_T, toGLMode(desc.wrap_t));
  gl.SamplerParameteri(sampler, GL_TEXTURE_WRAP_R, toGLMode(desc.wrap_r));
  return sampler;
}

class GLTexture : public Texture {
public:
  std::shared_ptr<GLShared> shared;
  GLuint gl_texture = 0;
  GLuint gl_renderbuffer = 0;
  GLuint gl_framebuffer = 0;
  GLFormat gl_fmt;
  TextureDesc desc;
  Ownership ownership = Ownership::Borrowed;
  // The framebuffer was made here and the application has no name for it, so what it was
  // given stays. A wrapped one is told again every submit.
  bool private_framebuffer = false;
  // The stencil renderbuffer this framebuffer was given, and when.
  mutable GLuint attached_stencil = 0;
  mutable uint64_t attached_generation = ~uint64_t(0);
  mutable uint64_t attached_submit = 0;
  // The second color attachment of this framebuffer (RenderPassDesc::color_attachment1, a
  // texture or none), how many of its buffers are drawn into, and when that was said.
  mutable GLuint attached_color1 = 0;
  mutable int draw_buffer_count = 0;
  mutable uint64_t color1_generation = ~uint64_t(0);
  mutable uint64_t color1_submit = 0;

  GLTexture() = default;
  ~GLTexture() override {
    if (shared) {
      shared->generation++;
    }
    if (ownership == Ownership::Transfer) {
      const auto& gl = shared->gl;
      if (gl_texture) {
        gl.DeleteTextures(1, &gl_texture);
      }
      if (gl_renderbuffer) {
        gl.DeleteRenderbuffers(1, &gl_renderbuffer);
      }
      if (gl_framebuffer) {
        gl.DeleteFramebuffers(1, &gl_framebuffer);
      }
    }
  }

  auto getDesc() const -> const TextureDesc& override {
    return desc;
  }
};

class GLSampler : public Sampler {
public:
  std::shared_ptr<GLShared> shared;
  GLuint gl_sampler = 0;
  SamplerDesc desc = {};

  ~GLSampler() override {
    if (shared) {
      shared->generation++;
    }
    if (shared && gl_sampler) {
      shared->gl.DeleteSamplers(1, &gl_sampler);
    }
  }

  auto getDesc() const -> const SamplerDesc& final {
    return desc;
  }
};

enum class BufferBindingType {
  PixelUnpackBuffer,
  ArrayBuffer,
  ElementArrayBuffer,
  UniformBuffer,
};

class GLBuffer : public Buffer {
public:
  std::shared_ptr<GLShared> shared;
  std::vector<uint8_t> host_buffer;
  bool allocated = false;
  Range dirty_range;
  bool dynamic = false;
  GLuint gl_buffer = 0;

  explicit GLBuffer() {}
  ~GLBuffer() override {
    shared->generation++;
    const auto& gl = shared->gl;
    if (gl_buffer) {
      gl.DeleteBuffers(1, &gl_buffer);
    }
  }

  void copyHostBuffer(size_t offset, ByteView bytes) final {
    const uint8_t* data = bytes.data();
    const size_t len = bytes.size();
    RG_CHECK(data);
    RG_CHECK(len > 0 && "Buffer upload is empty");
    RG_CHECK(!host_buffer.empty() && "Buffer has no host storage");
    RG_CHECK(offset < host_buffer.size() && "Buffer upload offset out of bounds");
    RG_CHECK(offset + len <= host_buffer.size() && "Buffer upload out of bounds");
    // A range past the end is a write past the storage: refused in release builds too.
    if (!data || len == 0 || offset > host_buffer.size() || len > host_buffer.size() - offset) return;
    std::memcpy(host_buffer.data() + offset, data, len);
    dirty_range.join(Range{offset, len});
  }

  /// Sends what was written since the last time. The buffer is left bound to `type`; with
  /// `bind_only_to_upload` it is not bound at all if there was nothing to send.
  void bindAndUpload(BufferBindingType type, bool bind_only_to_upload = false) {
    GLenum target_type;
    switch (type) {
      case BufferBindingType::PixelUnpackBuffer:
        target_type = GL_PIXEL_UNPACK_BUFFER;
        break;
      case BufferBindingType::ArrayBuffer:
        target_type = GL_ARRAY_BUFFER;
        break;
      case BufferBindingType::ElementArrayBuffer:
        target_type = GL_ELEMENT_ARRAY_BUFFER;
        break;
      case BufferBindingType::UniformBuffer:
        target_type = GL_UNIFORM_BUFFER;
        break;
      default:
        return;
    }

    const auto& gl = shared->gl;
    if (bind_only_to_upload && allocated && dirty_range.length == 0) return;
    if (type == BufferBindingType::ArrayBuffer) {
      shared->state.bindArrayBuffer(gl, gl_buffer);
    } else {
      gl.BindBuffer(target_type, gl_buffer);
    }

    if (!allocated) {
      gl.BufferData(target_type, host_buffer.size(), nullptr, GL_DYNAMIC_DRAW);
      allocated = true;
    }

    if (dirty_range.length > 0) {
      gl.BufferSubData(target_type, dirty_range.offset, dirty_range.length, host_buffer.data() + dirty_range.offset);
      dirty_range = Range{};
    }
  }
};

class GLRenderProgram : public Program {
public:
  std::shared_ptr<GLShared> shared;
  GLuint gl_program = 0;
  GLuint gl_vao = 0;
  uint32_t geometry_stride = 0;
  uint32_t instance_stride = 0;
  StaticVector<VertexAttribute, 16> attributes = {};
  std::unordered_map<uint8_t, GLint> texture_locations;
  std::unordered_map<uint8_t, GLuint> ubo_locations;
  // Sampler uniform location currently assigned to each texture unit (-1 = unknown).
  // Sampler uniforms are program state, so they only need re-uploading when they change.
  mutable std::array<GLint, 16> unit_sampler_location = [] {
    std::array<GLint, 16> a {};
    a.fill(-1);
    return a;
  }();

  // What the VAO's attributes point at (a VAO keeps that), under which GLShared::generation.
  mutable GLuint vao_vertex_buffer = 0;
  mutable size_t vao_vertex_offset = 0;
  mutable GLuint vao_instance_buffer = 0;
  mutable size_t vao_instance_offset = 0;
  mutable GLuint vao_index_buffer = 0;
  mutable uint64_t vao_generation = ~uint64_t(0);
  mutable bool vao_formats_set = false;
  // What the VAO's attribute locations are up to without vertex attribute bindings (pre-GL4.3): which are enabled
  // and which divisor each has. The VAO keeps that state, and nothing outside this class binds this VAO, so it can
  // be cached under vao_generation. Most rebinds repeat the same enables/divisors, which the driver pays for.
  mutable uint32_t vao_enabled_mask = 0;
  mutable std::array<int8_t, 16> vao_divisor = [] {
    std::array<int8_t, 16> a {};
    a.fill(-1);
    return a;
  }();

  explicit GLRenderProgram() {}

  void setSamplerUnit(const GLProcTable& gl, GLint location, uint8_t unit) const {
    if (unit < unit_sampler_location.size() && unit_sampler_location[unit] == location) return;
    gl.Uniform1i(location, unit);
    if (unit < unit_sampler_location.size()) {
      for (auto& cached : unit_sampler_location) {
        if (cached == location) {
          cached = -1;
        }
      }
      unit_sampler_location[unit] = location;
    }
  }
  ~GLRenderProgram() override {
    const auto& gl = shared->gl;
    if (gl_program) {
      gl.DeleteProgram(gl_program);
    }
    if (gl_vao) {
      gl.DeleteVertexArrays(1, &gl_vao);
    }
  }

  void bindProgram(const GLProcTable& gl) const {
    gl.UseProgram(gl_program);
  }
  void unbindProgram(const GLProcTable& gl) const {
    gl.UseProgram(0);
  }

  static auto attributeType(VertexFormat format, GLint& size, GLenum& type) -> bool {
    switch (format) {
      case VertexFormat::Float:
        size = 1;
        type = GL_FLOAT;
        break;
      case VertexFormat::Float2:
        size = 2;
        type = GL_FLOAT;
        break;
      case VertexFormat::Float3:
        size = 3;
        type = GL_FLOAT;
        break;
      case VertexFormat::Float4:
        size = 4;
        type = GL_FLOAT;
        break;
      case VertexFormat::Int:
        size = 1;
        type = GL_INT;
        break;
      case VertexFormat::Int2:
        size = 2;
        type = GL_INT;
        break;
      case VertexFormat::Int3:
        size = 3;
        type = GL_INT;
        break;
      case VertexFormat::Int4:
        size = 4;
        type = GL_INT;
        break;
      case VertexFormat::UInt:
        size = 1;
        type = GL_UNSIGNED_INT;
        break;
      case VertexFormat::UInt2:
        size = 2;
        type = GL_UNSIGNED_INT;
        break;
      case VertexFormat::UInt3:
        size = 3;
        type = GL_UNSIGNED_INT;
        break;
      case VertexFormat::UInt4:
        size = 4;
        type = GL_UNSIGNED_INT;
        break;
      default: return false;
    }
    return true;
  }

  /// With vertex attribute bindings: what the attributes are made of is said once, and a
  /// draw only says where in which buffer they start (binding 0: geometry, 1: instances).
  void setVertexFormats(const GLProcTable& gl) const {
    for (const VertexAttribute& attr : attributes) {
      GLint size;
      GLenum type;
      if (!attributeType(attr.format, size, type)) continue;
      gl.EnableVertexAttribArray(attr.location);
      if (type == GL_INT || type == GL_UNSIGNED_INT) {
        gl.VertexAttribIFormat(attr.location, size, type, static_cast<GLuint>(attr.offset));
      } else {
        gl.VertexAttribFormat(attr.location, size, type, attr.normalized, static_cast<GLuint>(attr.offset));
      }
      gl.VertexAttribBinding(attr.location, attr.binding == VertexBinding::Instance ? 1 : 0);
    }
    gl.VertexBindingDivisor(0, 0);
    gl.VertexBindingDivisor(1, 1);
  }

  void bindVertexAttributes(const GLProcTable& gl, std::span<const VertexAttribute> attributes, VertexBinding binding, size_t stride, size_t buffer_offset) const {
    for (const VertexAttribute& attr : attributes) {
      if (attr.binding != binding) continue;
      GLint size;
      GLenum type;
      if (!attributeType(attr.format, size, type)) continue;
      // Locations the cache has no room for go to GL every time.
      const bool cached = attr.location < vao_divisor.size();
      const uint32_t mask = cached ? uint32_t(1) << attr.location : 0;
      if (!cached || (vao_enabled_mask & mask) == 0) {
        gl.EnableVertexAttribArray(attr.location);
        vao_enabled_mask |= mask;
      }
      if (type == GL_INT || type == GL_UNSIGNED_INT) {
        gl.VertexAttribIPointer(attr.location, size, type, stride, reinterpret_cast<void*>(attr.offset + buffer_offset));
      } else {
        gl.VertexAttribPointer(attr.location, size, type, attr.normalized, stride, reinterpret_cast<void*>(attr.offset + buffer_offset));
      }
      const int8_t divisor = binding == VertexBinding::Instance ? 1 : 0;
      if (!cached || vao_divisor[attr.location] != divisor) {
        gl.VertexAttribDivisor(attr.location, divisor);
        if (cached) vao_divisor[attr.location] = divisor;
      }
    }
  }

  /// Binds the VAO with its attributes on `vertex_buffer` and `instance_buffer` and its
  /// indices in `index_buffer` (may be null), and sends what was written to them.
  void bindVAO(const GLProcTable& gl, GLState& state, const BufferView& vertex_buffer, const BufferView& instance_buffer,
               GLBuffer* index_buffer) const {
    auto* gl_geometry_buf = DynamicCast<GLBuffer>(vertex_buffer.buffer.get());
    auto* gl_instance_buf = DynamicCast<GLBuffer>(instance_buffer.buffer.get());

    if (state.vao != gl_vao) {
      state.vao = gl_vao;
      gl.BindVertexArray(gl_vao);
    }
    if (vao_generation != shared->generation) {
      vao_generation = shared->generation;
      vao_vertex_buffer = 0;
      vao_instance_buffer = 0;
      vao_index_buffer = 0;
      vao_enabled_mask = 0;
      vao_divisor.fill(-1);
    }
    const bool bindings = gl.hasVertexBindings();
    if (bindings && !vao_formats_set) {
      vao_formats_set = true;
      setVertexFormats(gl);
    }

    if (gl_geometry_buf && vertex_buffer.range.length > 0) {
      const bool same = vao_vertex_buffer == gl_geometry_buf->gl_buffer && vao_vertex_offset == vertex_buffer.range.offset;
      gl_geometry_buf->bindAndUpload(BufferBindingType::ArrayBuffer, true);
      if (!same) {
        vao_vertex_buffer = gl_geometry_buf->gl_buffer;
        vao_vertex_offset = vertex_buffer.range.offset;
        if (bindings) {
          gl.BindVertexBuffer(0, gl_geometry_buf->gl_buffer, static_cast<GLintptr>(vertex_buffer.range.offset), static_cast<GLsizei>(geometry_stride));
        } else {
          state.bindArrayBuffer(gl, gl_geometry_buf->gl_buffer);
          bindVertexAttributes(gl, attributes, VertexBinding::Geometry, geometry_stride, vertex_buffer.range.offset);
        }
      }
    }
    if (gl_instance_buf && instance_buffer.range.length > 0) {
      const bool same = vao_instance_buffer == gl_instance_buf->gl_buffer && vao_instance_offset == instance_buffer.range.offset;
      gl_instance_buf->bindAndUpload(BufferBindingType::ArrayBuffer, true);
      if (!same) {
        vao_instance_buffer = gl_instance_buf->gl_buffer;
        vao_instance_offset = instance_buffer.range.offset;
        if (bindings) {
          gl.BindVertexBuffer(1, gl_instance_buf->gl_buffer, static_cast<GLintptr>(instance_buffer.range.offset), static_cast<GLsizei>(instance_stride));
        } else {
          state.bindArrayBuffer(gl, gl_instance_buf->gl_buffer);
          bindVertexAttributes(gl, attributes, VertexBinding::Instance, instance_stride, instance_buffer.range.offset);
        }
      }
    }
    if (index_buffer) {
      // (The element array binding is the VAO's.)
      index_buffer->bindAndUpload(BufferBindingType::ElementArrayBuffer, vao_index_buffer == index_buffer->gl_buffer);
      vao_index_buffer = index_buffer->gl_buffer;
    }
  }
};

class GLRenderPipeline : public Pipeline {
public:
  Arc<GLRenderProgram> program;
  StencilAttachmentDesc stencil_desc = {};
  // Writes the second color attachment of the pass, which GL blends as the first.
  bool writes_color1 = false;
  bool blending_enabled = false;
  GLenum sfactor_rgb = {};
  GLenum dfactor_rgb = {};
  GLenum sfactor_alpha = {};
  GLenum dfactor_alpha = {};
  GLenum mode_rgb = {};
  GLenum mode_alpha = {};
  GLenum primitive_mode = {};

  explicit GLRenderPipeline(Arc<GLRenderProgram> program_in) : program(std::move(program_in)) {}
  ~GLRenderPipeline() override = default;
};

struct GLCommand {
  virtual ~GLCommand() = default;
  virtual void execute(const GLProcTable& gl, GLState& state) const = 0;
};

class GLFence : public Fence {
public:
  std::shared_ptr<GLShared> shared;
  GLsync handle = nullptr;

  ~GLFence() override {
    reset();
  }

  void wait(uint64_t timeout_ns) final {
    if (!handle) return;
    const auto& gl = shared->gl;
    // The first call also flushes: a sync is not reached by a GPU that has not been given the commands before it.
    // The frame is usually done by now, and a poll costs nothing.
    GLenum result = gl.ClientWaitSync(handle, GL_SYNC_FLUSH_COMMANDS_BIT, 0);
    if (result == GL_ALREADY_SIGNALED || result == GL_CONDITION_SATISFIED) {
      return;
    }
    if (result == GL_WAIT_FAILED) {
      // A lost context or a sync that is not one: it would never be signaled.
      return;
    }
    if (timeout_ns == 0) {
      return;
    }
    const auto start_time = std::chrono::steady_clock::now();
    // What is left of the timeout, 0 once it has run out.
    const auto remaining = [&]() -> uint64_t {
      if (timeout_ns == UINT64_MAX) return UINT64_MAX;
      const auto elapsed = std::chrono::steady_clock::now() - start_time;
      const auto elapsed_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
      return elapsed_ns < timeout_ns ? timeout_ns - elapsed_ns : 0;
    };
#if defined(__EMSCRIPTEN__)
    // WebGL 2 signals a sync between tasks of the browser only, and clientWaitSync takes no timeout to speak of
    // (MAX_CLIENT_WAIT_TIMEOUT_WEBGL, 0 in Chrome; more is INVALID_OPERATION): only a stack that can be unwound can wait.
    if (!emscripten_has_asyncify()) return;
    while (remaining() != 0) {
      emscripten_sleep(1);
      result = gl.ClientWaitSync(handle, 0, 0);
      if (result == GL_ALREADY_SIGNALED || result == GL_CONDITION_SATISFIED || result == GL_WAIT_FAILED) {
        return;
      }
    }
#else
    // Then sleep in the driver until the sync is signaled: polling with yield() keeps a core busy for as long as the
    // GPU takes. The timeout is cut to a slice because drivers clamp it to a limit of their own.
    constexpr uint64_t SLICE_NS = 100'000'000;
    while (true) {
      const uint64_t left = remaining();
      if (left == 0) {
        return;
      }
      result = gl.ClientWaitSync(handle, 0, std::min(SLICE_NS, left));
      if (result == GL_ALREADY_SIGNALED || result == GL_CONDITION_SATISFIED || result == GL_WAIT_FAILED) {
        return;
      }
    }
#endif
  }

  void reset() final {
    if (handle) {
      shared->gl.DeleteSync(handle);
      handle = nullptr;
    }
  }

  auto isSignaled() -> bool final {
    if (!handle) {
      return false;
    }
    GLenum result = shared->gl.ClientWaitSync(handle, GL_SYNC_FLUSH_COMMANDS_BIT, 0);
    switch (result) {
      case GL_ALREADY_SIGNALED:
      case GL_CONDITION_SATISFIED:
        return true;
      case GL_TIMEOUT_EXPIRED:
        return false;
      default:
        return false;
    }
  }
};

class GLRenderPass;
class GLBlitPass;

class GLCommandBuffer : public CommandBuffer {
public:
  BlockAllocator allocator;
  std::vector<UniquePtr<GLRenderPass>> render_pass_pool;
  std::vector<UniquePtr<GLBlitPass>> blit_pass_pool;
  ForwardList<UniquePtr<GLCommand>> commands;

public:
  explicit GLCommandBuffer()
      : allocator(&heapAlloc()), commands(allocator) {}
  ~GLCommandBuffer() override = default;

  /// Records a command and hands it back, for what its constructor does not take.
  template<class T, typename... Args>
  auto emplaceCommand(Args&&... args) -> T* {
    auto command = MakeUnique<T>(allocator, std::forward<Args>(args)...);
    T* recorded = command.get();
    commands.emplace_back(std::move(command));
    return recorded;
  }

  void begin() final {}

  void end() final {}

  void reset() final {
    render_pass_pool.clear();
    blit_pass_pool.clear();
    commands.clear();
    allocator.clear();
  }

  auto beginRenderPass(RenderPassDesc desc) -> RenderPassEncoder* final;

  void endRenderPass(RenderPassEncoder* render_pass) final;

  auto beginBlitPass() -> BlitPassEncoder* final;

  void endBlitPass(BlitPassEncoder* blit_pass) final;

  auto beginComputePass() -> ComputePassEncoder* final { return nullptr; }

  void endComputePass(ComputePassEncoder* compute_pass) final {}
};

/// Gives the framebuffer of `color` the stencil renderbuffer, unless it has it already. The
/// framebuffer is the bound one.
static void attachGLStencil(const GLProcTable& gl, GLState& state, const GLTexture& color, const GLTexture* stencil) {
  if (color.gl_framebuffer == 0 || !stencil || !stencil->gl_renderbuffer) return;
  if (color.attached_stencil == stencil->gl_renderbuffer && color.attached_generation == state.generation &&
      (color.private_framebuffer || color.attached_submit == state.submit)) {
    return;
  }
  color.attached_stencil = stencil->gl_renderbuffer;
  color.attached_generation = state.generation;
  color.attached_submit = state.submit;
  gl.FramebufferRenderbuffer(GL_FRAMEBUFFER, getGLStencilAttachmentPoint(), GL_RENDERBUFFER, stencil->gl_renderbuffer);
}

/// Gives the framebuffer of `color` its second color attachment (or takes it away: an attachment
/// left on a framebuffer would cut the area every later pass draws to its size) and says whether
/// it is drawn into. Draw buffer 1 is only on for a program that writes it: what a fragment
/// shader does not write to a draw buffer is undefined. The framebuffer is the bound one.
static void setGLColor1(const GLProcTable& gl, GLState& state, const GLTexture& color, const GLTexture* color1, bool draw_color1) {
  if (color.gl_framebuffer == 0) {
    RG_CHECK(!color1 && "A second color attachment needs a framebuffer object");
    return;
  }
  const GLuint name = color1 ? color1->gl_texture : 0;
  const int count = (color1 && draw_color1) ? 2 : 1;
  const bool known = color.color1_generation == state.generation &&
                     (color.private_framebuffer || color.color1_submit == state.submit);
  if (!known || color.attached_color1 != name) {
    gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, name, 0);
    color.attached_color1 = name;
  }
  if (!known || color.draw_buffer_count != count) {
    const GLenum buffers[2] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    gl.DrawBuffers(count, buffers);
    color.draw_buffer_count = count;
  }
  color.color1_generation = state.generation;
  color.color1_submit = state.submit;
}

/// LoadOp::DontCare: tells the driver that what the color attachment holds is not needed.
/// Without it a tile-based GPU has to read the texture back into every tile the pass touches,
/// as if the pass had asked for LoadOp::Load.
struct GLInvalidateCommand : GLCommand {
  Arc<GLTexture> color_attachment;

  explicit GLInvalidateCommand(Arc<GLTexture> color_texture) : color_attachment(std::move(color_texture)) {}
  ~GLInvalidateCommand() override = default;

  void execute(const GLProcTable& gl, GLState& state) const override {
    if (!gl.InvalidateFramebuffer) return;
    state.bindFramebuffer(gl, color_attachment->gl_framebuffer);
    // The default framebuffer names its buffers, a framebuffer object its attachment points.
    constexpr GLenum COLOR = 0x1800; // GL_COLOR
    const GLenum attachment = color_attachment->gl_framebuffer == 0 ? COLOR : GL_COLOR_ATTACHMENT0;
    gl.InvalidateFramebuffer(GL_FRAMEBUFFER, 1, &attachment);
  }
};

struct GLClearCommand : GLCommand {
  Arc<GLTexture> color_attachment;
  Arc<GLTexture> stencil_attachment;
  Color clear_color;
  bool clear_color_enabled = false;
  bool clear_stencil_enabled = false;
  uint8_t clear_stencil = 0;
  // The second color attachment, and its clear color when it is cleared.
  Arc<GLTexture> color1_attachment;
  Color clear_color1;
  bool clear_color1_enabled = false;

  GLClearCommand(Arc<GLTexture> color_texture, Arc<GLTexture> stencil_texture, Color color, bool clear_color_in, bool clear_stencil_enabled_in, uint8_t clear_stencil_value)
      : color_attachment(std::move(color_texture)), stencil_attachment(std::move(stencil_texture)), clear_color(color), clear_color_enabled(clear_color_in), clear_stencil_enabled(clear_stencil_enabled_in), clear_stencil(clear_stencil_value) {}
  ~GLClearCommand() override = default;

  void execute(const GLProcTable& gl, GLState& state) const override {
    state.setScissorEnabled(gl, false);
    state.bindFramebuffer(gl, color_attachment->gl_framebuffer);
    attachGLStencil(gl, state, *color_attachment, stencil_attachment.get());
    // The first attachment alone: glClear clears every buffer drawn into.
    setGLColor1(gl, state, *color_attachment, color1_attachment.get(), false);
    if (clear_color1_enabled && color1_attachment) {
      setGLColor1(gl, state, *color_attachment, color1_attachment.get(), true);
      const GLfloat value[4] = {clear_color1.r, clear_color1.g, clear_color1.b, clear_color1.a};
      gl.ClearBufferfv(GL_COLOR, 1, value);
      setGLColor1(gl, state, *color_attachment, color1_attachment.get(), false);
    }

    GLbitfield clear_mask = 0;
    if (clear_color_enabled) {
      gl.ClearColor(clear_color.r, clear_color.g, clear_color.b, clear_color.a);
      clear_mask |= GL_COLOR_BUFFER_BIT;
    }
    if (clear_stencil_enabled) {
      bool can_clear_stencil = (color_attachment->gl_framebuffer == 0) || (stencil_attachment && stencil_attachment->gl_renderbuffer);
      if (can_clear_stencil) {
        // glClear obeys the stencil write mask a pipeline (or the application) left behind.
        if (state.stencil_write_mask[0] != 0xFFu || state.stencil_write_mask[1] != 0xFFu) {
          state.stencil_write_mask.fill(0xFFu);
          gl.StencilMaskSeparate(GL_FRONT_AND_BACK, 0xFF);
        }
        gl.ClearStencil(clear_stencil);
        clear_mask |= GL_STENCIL_BUFFER_BIT;
      }
    }
    if (clear_mask) {
      gl.Clear(clear_mask);
    }
  }
};

struct GLBoundTexture {
  uint8_t binding = 0;
  Arc<GLTexture> texture;
};

struct GLBoundSampler {
  uint8_t binding = 0;
  Arc<GLSampler> sampler;
};

struct GLBoundUniform {
  uint8_t binding = 0;
  BufferView buffer_view;
};

struct GLDrawCommand : GLCommand {
  std::optional<Viewport> viewport;
  std::optional<Scissor> scissor;

  Arc<GLTexture> color_attachment;
  Arc<GLTexture> stencil_attachment;
  Arc<GLTexture> color1_attachment;
  uint32_t stencil_reference = 0;

  Arc<GLRenderPipeline> pipeline;

  uint32_t element_count = 0;
  uint32_t instance_count = 0;

  BufferView vertex_buffer;
  BufferView index_buffer;
  BufferView instance_buffer;
  StaticVector<GLBoundTexture, 16> textures;
  StaticVector<GLBoundSampler, 16> samplers;
  StaticVector<GLBoundUniform, 8> uniforms;

  IndexType index_type = IndexType::None;

  GLDrawCommand() = default;
  GLDrawCommand(const GLDrawCommand& other) = default;
  GLDrawCommand(GLDrawCommand&& other) = default;
  auto operator=(const GLDrawCommand& other) -> GLDrawCommand& = default;
  ~GLDrawCommand() override = default;

  void execute(const GLProcTable& gl, GLState& state) const override {
    RG_CHECK(pipeline && "Render pipeline is not set");
    RG_CHECK(vertex_buffer && "Vertex buffer is not set");

    state.bindFramebuffer(gl, color_attachment->gl_framebuffer);

    // GL window coordinates are bottom-left based.
    const Size target_size = color_attachment->getDesc().size;
    auto flip_y = [&](uint16_t y, uint16_t height) -> GLint {
      return static_cast<GLint>(target_size.height) - static_cast<GLint>(y) - static_cast<GLint>(height);
    };

    GLint rect[4] = {0, 0, static_cast<GLint>(target_size.width), static_cast<GLint>(target_size.height)};
    if (viewport.has_value()) {
      rect[0] = static_cast<GLint>(viewport->x);
      rect[1] = flip_y(viewport->y, viewport->height);
      rect[2] = static_cast<GLint>(viewport->width);
      rect[3] = static_cast<GLint>(viewport->height);
    }
    if (!state.viewport_known || std::memcmp(state.viewport, rect, sizeof(rect)) != 0) {
      state.viewport_known = true;
      std::memcpy(state.viewport, rect, sizeof(rect));
      gl.Viewport(rect[0], rect[1], rect[2], rect[3]);
    }

    state.setScissorEnabled(gl, scissor.has_value());
    if (scissor.has_value()) {
      const GLint box[4] = {static_cast<GLint>(scissor->x), flip_y(scissor->y, scissor->height), static_cast<GLint>(scissor->width),
                            static_cast<GLint>(scissor->height)};
      if (!state.scissor_known || std::memcmp(state.scissor, box, sizeof(box)) != 0) {
        state.scissor_known = true;
        std::memcpy(state.scissor, box, sizeof(box));
        gl.Scissor(box[0], box[1], box[2], box[3]);
      }
    }

    if (!state.fixed_done) {
      state.fixed_done = true;
      gl.Disable(GL_CULL_FACE);
      gl.Disable(GL_DEPTH_TEST);
    }

    attachGLStencil(gl, state, *color_attachment, stencil_attachment.get());
    setGLColor1(gl, state, *color_attachment, color1_attachment.get(), pipeline->writes_color1);

    const bool stencil = pipeline->stencil_desc.enabled && stencil_attachment && stencil_attachment->gl_renderbuffer;
    state.setStencilEnabled(gl, stencil);
    if (stencil) {
      const auto set_face = [&](size_t face, const auto& desc) {
        state.setStencilFace(gl, face,
                             {toGLCompareFunc(desc.compare_func), stencil_reference, static_cast<GLuint>(desc.read_mask)},
                             {toGLStencilOp(desc.stencil_fail_op), toGLStencilOp(desc.depth_fail_op), toGLStencilOp(desc.pass_op)},
                             static_cast<GLuint>(desc.write_mask));
      };
      set_face(0, pipeline->stencil_desc.front);
      set_face(1, pipeline->stencil_desc.back);
    }

    const GLRenderProgram& program = *pipeline->program;
    if (state.program != program.gl_program) {
      state.program = program.gl_program;
      program.bindProgram(gl);
    }

    for (uint8_t i = 0; i < uniforms.size(); i++) {
      const auto& bound_uniform = uniforms[i];
      auto* buffer = DynamicCast<GLBuffer>(bound_uniform.buffer_view.buffer.get());
      if (!buffer) continue;
      auto ubo_it = program.ubo_locations.find(bound_uniform.binding);
      if (ubo_it == program.ubo_locations.end()) continue;
      buffer->bindAndUpload(BufferBindingType::UniformBuffer, true);
      const Range& range = bound_uniform.buffer_view.range;
      if (ubo_it->second < GLState::UNIFORM_BINDINGS) {
        GLState::UniformRange& bound = state.uniforms[ubo_it->second];
        if (bound.buffer == buffer->gl_buffer && bound.offset == range.offset && bound.length == range.length) continue;
        bound = {buffer->gl_buffer, range.offset, range.length};
      }
      gl.BindBufferRange(GL_UNIFORM_BUFFER, ubo_it->second, buffer->gl_buffer, range.offset, range.length);
    }

    for (uint8_t active_index = 0; active_index < textures.size(); active_index++) {
      const auto& bound_texture = textures[active_index];
      if (!bound_texture.texture) continue;
      auto location_it = program.texture_locations.find(bound_texture.binding);
      if (location_it == program.texture_locations.end()) continue;

      GLuint sampler = 0;
      for (uint8_t sampler_index = 0; sampler_index < samplers.size(); sampler_index++) {
        const auto& bound_sampler = samplers[sampler_index];
        if (bound_sampler.binding == bound_texture.binding && bound_sampler.sampler) {
          sampler = bound_sampler.sampler->gl_sampler;
          break;
        }
      }
      if (!sampler) {
        sampler = bound_texture.texture->shared->default_sampler;
      }
      const GLuint texture = bound_texture.texture->gl_texture;
      if (active_index >= GLState::UNITS || state.unit_texture[active_index] != texture) {
        if (state.active_unit != active_index) {
          state.active_unit = active_index;
          gl.ActiveTexture(GL_TEXTURE0 + active_index);
        }
        gl.BindTexture(GL_TEXTURE_2D, texture);
        if (active_index < GLState::UNITS) {
          state.unit_texture[active_index] = texture;
        }
      }
      if (active_index >= GLState::UNITS || state.unit_sampler[active_index] != sampler) {
        gl.BindSampler(active_index, sampler);
        if (active_index < GLState::UNITS) {
          state.unit_sampler[active_index] = sampler;
        }
      }
      program.setSamplerUnit(gl, location_it->second, active_index);
    }

    GLBuffer* gl_index_buf = nullptr;
    if (index_type != IndexType::None) {
      RG_CHECK(index_buffer && "Index buffer is not set");
      gl_index_buf = DynamicCast<GLBuffer>(index_buffer.buffer.get());
      RG_CHECK(gl_index_buf && "Index buffer is invalid");
    }
    program.bindVAO(gl, state, vertex_buffer, instance_buffer, gl_index_buf);

    state.setBlendEnabled(gl, pipeline->blending_enabled);
    if (pipeline->blending_enabled) {
      state.setBlend(gl, {pipeline->sfactor_rgb, pipeline->dfactor_rgb, pipeline->sfactor_alpha, pipeline->dfactor_alpha},
                     {pipeline->mode_rgb, pipeline->mode_alpha});
    }

    if (index_type == IndexType::None) {
      if (instance_count == 0 || !instance_buffer) {
        gl.DrawArrays(pipeline->primitive_mode, 0, element_count);
      } else {
        gl.DrawArraysInstanced(pipeline->primitive_mode, 0, element_count, instance_count);
      }
    } else {
      const void* indices_offset = reinterpret_cast<const void*>(index_buffer.range.offset);
      GLenum gl_index_type = index_type == IndexType::UInt16 ? GL_UNSIGNED_SHORT : GL_UNSIGNED_INT;
      if (instance_count == 0 || !instance_buffer) {
        gl.DrawElements(pipeline->primitive_mode, element_count, gl_index_type, indices_offset);
      } else {
        gl.DrawElementsInstanced(pipeline->primitive_mode, element_count, gl_index_type, indices_offset, instance_count);
      }
    }
  }
};

class GLRenderPass : public RenderPassEncoder {
private:
  Arc<GLTexture> color_attachment;
  GLCommandBuffer& command_encoder;
  GLDrawCommand pending_command = {};

public:
  explicit GLRenderPass(GLCommandBuffer& command_encoder) : command_encoder(command_encoder) {}
  ~GLRenderPass() override = default;

  void init(Arc<GLTexture> color_attachment_in, Arc<GLTexture> stencil_attachment_in, Arc<GLTexture> color1_attachment_in) {
    pending_command = {};
    color_attachment = std::move(color_attachment_in);
    pending_command.color_attachment = color_attachment;
    pending_command.stencil_attachment = std::move(stencil_attachment_in);
    pending_command.color1_attachment = std::move(color1_attachment_in);
  }

  void setPipeline(const Arc<Pipeline>& pipeline_ptr) final {
    auto pipeline = DynamicCast<GLRenderPipeline>(pipeline_ptr);
    RG_CHECK(pipeline);
    pending_command.pipeline = pipeline;
  }

  void setViewport(Viewport viewport) final {
    pending_command.viewport = viewport;
  }

  void setScissor(Scissor scissor) final {
    pending_command.scissor = scissor;
  }

  void setElementCount(uint32_t count) final {
    pending_command.element_count = count;
  }

  void setInstanceCount(uint32_t count) final {
    pending_command.instance_count = count;
  }

  void setIndexType(IndexType type) final {
    pending_command.index_type = type;
  }

  void setVertexBuffer(BufferView buffer_view) final {
    RG_CHECK(buffer_view && "Vertex buffer view is empty");
    RG_CHECK(DynamicCast<GLBuffer>(buffer_view.buffer.get()) && "Vertex buffer is not a GL buffer");
    pending_command.vertex_buffer = std::move(buffer_view);
  }

  void setIndexBuffer(BufferView buffer_view) final {
    RG_CHECK(buffer_view && "Index buffer view is empty");
    RG_CHECK(DynamicCast<GLBuffer>(buffer_view.buffer.get()) && "Index buffer is not a GL buffer");
    pending_command.index_buffer = std::move(buffer_view);
  }

  void setInstanceBuffer(BufferView buffer_view) final {
    RG_CHECK(buffer_view && "Instance buffer view is empty");
    RG_CHECK(DynamicCast<GLBuffer>(buffer_view.buffer.get()) && "Instance buffer is not a GL buffer");
    pending_command.instance_buffer = std::move(buffer_view);
  }

  void bindTexture(uint8_t binding, const Arc<Texture>& texture_ptr) final {
    auto texture = DynamicCast<GLTexture>(texture_ptr);
    RG_CHECK(texture && "Texture is not a GL texture");
    for (auto& bound_texture : pending_command.textures) {
      if (bound_texture.binding == binding) {
        bound_texture.texture = std::move(texture);
        return;
      }
    }
    GLBoundTexture bound_texture;
    bound_texture.binding = binding;
    bound_texture.texture = std::move(texture);
    [[maybe_unused]] auto* slot = pending_command.textures.emplace_back(std::move(bound_texture));
    RG_CHECK(slot && "Too many bound textures in one draw");
  }

  void bindSampler(uint8_t binding, const Arc<Sampler>& sampler_ptr) final {
    auto sampler = DynamicCast<GLSampler>(sampler_ptr);
    RG_CHECK(sampler && "Sampler is not a GL sampler");
    for (auto& bound_sampler : pending_command.samplers) {
      if (bound_sampler.binding == binding) {
        bound_sampler.sampler = std::move(sampler);
        return;
      }
    }
    GLBoundSampler bound_sampler;
    bound_sampler.binding = binding;
    bound_sampler.sampler = std::move(sampler);
    [[maybe_unused]] auto* slot = pending_command.samplers.emplace_back(std::move(bound_sampler));
    RG_CHECK(slot && "Too many bound samplers in one draw");
  }

  void bindUniform(uint8_t binding, BufferView buffer_view) final {
    RG_CHECK(buffer_view && "Uniform buffer view is empty");
    RG_CHECK(DynamicCast<GLBuffer>(buffer_view.buffer.get()) && "Uniform buffer is not a GL buffer");
    for (auto& bound_uniform : pending_command.uniforms) {
      if (bound_uniform.binding == binding) {
        bound_uniform.buffer_view = std::move(buffer_view);
        return;
      }
    }
    GLBoundUniform bound_uniform;
    bound_uniform.binding = binding;
    bound_uniform.buffer_view = std::move(buffer_view);
    [[maybe_unused]] auto* slot = pending_command.uniforms.emplace_back(std::move(bound_uniform));
    RG_CHECK(slot && "Too many bound uniforms in one draw");
  }

  void setStencilReference(uint32_t reference) final {
    pending_command.stencil_reference = reference;
  }

  void draw() final {
    RG_CHECK(pending_command.pipeline && "Render pipeline is not set");
    RG_CHECK(pending_command.vertex_buffer && "Vertex buffer is not set");
    RG_CHECK((pending_command.index_type == IndexType::None || pending_command.index_buffer) && "Index buffer is not set");
    // Record a copy: pass state persists across draws, like the Vulkan and D3D12 encoders.
    // init() clears it for each new pass.
    command_encoder.emplaceCommand<GLDrawCommand>(pending_command);
  }
};

struct GLBlitGenerateMipmapCommand : GLCommand {
  Arc<GLTexture> texture;

  explicit GLBlitGenerateMipmapCommand(Arc<GLTexture> texture_in) : texture(std::move(texture_in)) {}
  ~GLBlitGenerateMipmapCommand() override = default;

  void execute(const GLProcTable& gl, GLState& state) const override {
    state.bindTextureForUpload(gl, texture->gl_texture);
    gl.GenerateMipmap(GL_TEXTURE_2D);
  }
};

struct GLBlitCopyBufferToTextureCommand : GLCommand {
  BufferView src;
  Arc<GLTexture> dst;
  uint32_t dst_x;
  uint32_t dst_y;
  Size size;
  uint32_t level = 0;

  GLBlitCopyBufferToTextureCommand(const BufferView& src_in, Arc<GLTexture> dst_in, uint32_t dst_x_in, uint32_t dst_y_in, Size size_in, uint32_t level_in = 0)
    : src(src_in), dst(std::move(dst_in)), dst_x(dst_x_in), dst_y(dst_y_in), size(size_in), level(level_in) {}
  ~GLBlitCopyBufferToTextureCommand() override = default;

  void execute(const GLProcTable& gl, GLState& state) const override {
    auto* src_buf = DynamicCast<GLBuffer>(src.buffer.get());
    RG_CHECK(src_buf);
    RG_CHECK(dst && dst->gl_texture && "Destination texture is invalid");

    uint32_t bytes_per_pixel = bytesPerPixel(dst->desc.pixel_format);
    RG_CHECK(bytes_per_pixel != 0 && "Destination texture format is invalid");
    RG_CHECK(size.width > 0 && size.height > 0 && "Texture copy size is empty");
    uint32_t stride = bytes_per_pixel * size.width;

    [[maybe_unused]] const uint32_t required_size = stride * size.height;
    RG_CHECK(src.range.offset + required_size <= src_buf->host_buffer.size() && "Texture copy source out of bounds");

    RG_CHECK(dst_x + size.width <= std::max(dst->desc.size.width >> level, 1u) && dst_y + size.height <= std::max(dst->desc.size.height >> level, 1u) && "Texture copy destination out of bounds");

    const void* data = src_buf->host_buffer.data() + src.range.offset;
    std::vector<uint8_t> swapped;
    if (dst->gl_fmt.swap_rb) {
      // B, G, R, A pixels for a context that takes R, G, B, A (see GLFormat::swap_rb).
      const auto* bytes = static_cast<const uint8_t*>(data);
      swapped.assign(bytes, bytes + size_t(stride) * size.height);
      if (dst->gl_fmt.type == GL_UNSIGNED_INT_2_10_10_10_REV) {
        for (size_t i = 0; i + 4 <= swapped.size(); i += 4) {
          uint32_t pixel;
          std::memcpy(&pixel, swapped.data() + i, 4);
          pixel = (pixel & 0xC00FFC00u) | ((pixel & 0x3FFu) << 20) | ((pixel >> 20) & 0x3FFu);
          std::memcpy(swapped.data() + i, &pixel, 4);
        }
      } else {
        for (size_t i = 0; i + 4 <= swapped.size(); i += 4) {
          std::swap(swapped[i], swapped[i + 2]);
        }
      }
      data = swapped.data();
    }

    state.bindTextureForUpload(gl, dst->gl_texture);
    if (!state.unpack_known) {
      state.unpack_known = true;
      gl.PixelStorei(GL_UNPACK_ALIGNMENT, 1);
      gl.PixelStorei(GL_UNPACK_ROW_LENGTH, 0); // a row is as long as the copy is wide
    }

    gl.TexSubImage2D(GL_TEXTURE_2D,
                     static_cast<GLint>(level),
                     dst_x,
                     dst_y,
                     size.width,
                     size.height,
                     dst->gl_fmt.format,
                     dst->gl_fmt.type,
                     data);
  }
};

struct GLBlitCopyTextureCommand : GLCommand {
  Arc<GLTexture> src;
  Arc<GLTexture> dst;

  GLBlitCopyTextureCommand(Arc<GLTexture> src_in, Arc<GLTexture> dst_in) : src(std::move(src_in)), dst(std::move(dst_in)) {}
  ~GLBlitCopyTextureCommand() override = default;

  void execute(const GLProcTable& gl, GLState& state) const override {
    state.framebuffer = GLState::UNKNOWN; // what follows binds the read and the draw one apart
    const auto& src_desc = src->getDesc();
    const auto& dst_desc = dst->getDesc();

    GLuint read_fbo = 0;
    GLuint draw_fbo = 0;

    if ((src_desc.usage & RG_TEXTURE_USAGE_RENDER_TARGET) != 0) {
      gl.BindFramebuffer(GL_READ_FRAMEBUFFER, src->gl_framebuffer);
    } else {
      gl.GenFramebuffers(1, &read_fbo);
      gl.BindFramebuffer(GL_READ_FRAMEBUFFER, read_fbo);
      gl.FramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                             GL_TEXTURE_2D, src->gl_texture, 0);
    }

    if ((dst_desc.usage & RG_TEXTURE_USAGE_RENDER_TARGET) != 0) {
      gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, dst->gl_framebuffer);
    } else {
      gl.GenFramebuffers(1, &draw_fbo);
      gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, draw_fbo);
      gl.FramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                             GL_TEXTURE_2D, dst->gl_texture, 0);
    }

    state.setScissorEnabled(gl, false); // the only test a blit obeys

    gl.BlitFramebuffer(
          0, 0, src_desc.size.width, src_desc.size.height,
          0, 0, src_desc.size.width, src_desc.size.height,
          GL_COLOR_BUFFER_BIT, GL_NEAREST
    );

    gl.BindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);

    if (read_fbo) {
      gl.DeleteFramebuffers(1, &read_fbo);
    }
    if (draw_fbo) {
      gl.DeleteFramebuffers(1, &draw_fbo);
    }
  }
};

/// A rectangle of level 0 of one texture over a whole level of another. Rows count from the
/// first row of the texture's storage in both, which is where an uploaded image has its top
/// row and where an offscreen target is rendered to have it (see fx::TargetMap).
struct GLBlitCopyTextureToLevelCommand : GLCommand {
  Arc<GLTexture> src;
  Arc<GLTexture> dst;
  uint32_t src_x;
  uint32_t src_y;
  uint32_t level;
  Size size;

  GLBlitCopyTextureToLevelCommand(Arc<GLTexture> src_in, uint32_t src_x_in, uint32_t src_y_in, Arc<GLTexture> dst_in,
                                  uint32_t level_in, Size size_in)
    : src(std::move(src_in)), dst(std::move(dst_in)), src_x(src_x_in), src_y(src_y_in), level(level_in), size(size_in) {}
  ~GLBlitCopyTextureToLevelCommand() override = default;

  void execute(const GLProcTable& gl, GLState& state) const override {
    state.framebuffer = GLState::UNKNOWN; // what follows binds the read and the draw one apart
    RG_CHECK(src && src->gl_texture && "Source texture is invalid");
    RG_CHECK(dst && dst->gl_texture && "Destination texture is invalid");

    GLuint fbos[2] = {0, 0};
    gl.GenFramebuffers(2, fbos);
    gl.BindFramebuffer(GL_READ_FRAMEBUFFER, fbos[0]);
    gl.FramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, src->gl_texture, 0);
    gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, fbos[1]);
    gl.FramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dst->gl_texture, static_cast<GLint>(level));

    state.setScissorEnabled(gl, false); // the only test a blit obeys

    const GLint x0 = static_cast<GLint>(src_x);
    const GLint y0 = static_cast<GLint>(src_y);
    const GLint w = static_cast<GLint>(size.width);
    const GLint h = static_cast<GLint>(size.height);
    gl.BlitFramebuffer(x0, y0, x0 + w, y0 + h, 0, 0, w, h, GL_COLOR_BUFFER_BIT, GL_NEAREST);

    gl.BindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    gl.DeleteFramebuffers(2, fbos);
  }
};

class GLBlitPass : public BlitPassEncoder {
public:
  GLCommandBuffer& command_encoder;

  explicit GLBlitPass(GLCommandBuffer& command_encoder) : command_encoder(command_encoder) {}
  ~GLBlitPass() override = default;

  void generateMipmap(const Arc<Texture>& texture_ptr) final {
    auto texture = DynamicCast<GLTexture>(texture_ptr);
    RG_CHECK(texture);
    command_encoder.emplaceCommand<GLBlitGenerateMipmapCommand>(texture);
  }

  void copyBufferToTexture(BufferView src, const Arc<Texture>& dst_ptr, uint32_t dst_x, uint32_t dst_y, Size size) final {
    RG_CHECK(src && "Copy source buffer view is empty");
    RG_CHECK(DynamicCast<GLBuffer>(src.buffer.get()) && "Copy source is not a GL buffer");
    auto dst = DynamicCast<GLTexture>(dst_ptr);
    RG_CHECK(dst && "Copy destination is not a GL texture");
    command_encoder.emplaceCommand<GLBlitCopyBufferToTextureCommand>(src, dst, dst_x, dst_y, size);
  }

  void copyBufferToTextureLevel(BufferView src, const Arc<Texture>& dst_ptr, uint32_t mip_level, Size size) final {
    RG_CHECK(src && "Copy source buffer view is empty");
    RG_CHECK(DynamicCast<GLBuffer>(src.buffer.get()) && "Copy source is not a GL buffer");
    auto dst = DynamicCast<GLTexture>(dst_ptr);
    RG_CHECK(dst && "Copy destination is not a GL texture");
    RG_CHECK(mip_level < std::max(dst->getDesc().mip_levels, 1u) && "Copy destination mip level is out of range");
    command_encoder.emplaceCommand<GLBlitCopyBufferToTextureCommand>(src, dst, 0, 0, size, mip_level);
  }

  void copyTexture(const Arc<Texture>& src_ptr, const Arc<Texture>& dst_ptr) final {
    auto src = DynamicCast<GLTexture>(src_ptr);
    RG_CHECK(src);
    auto dst = DynamicCast<GLTexture>(dst_ptr);
    RG_CHECK(dst);
    command_encoder.emplaceCommand<GLBlitCopyTextureCommand>(src, dst);
  }

  void copyTextureToTextureLevel(const Arc<Texture>& src_ptr, uint32_t src_x, uint32_t src_y, const Arc<Texture>& dst_ptr,
                                 uint32_t dst_level, Size size) final {
    auto src = DynamicCast<GLTexture>(src_ptr);
    RG_CHECK(src && "Copy source is not a GL texture");
    auto dst = DynamicCast<GLTexture>(dst_ptr);
    RG_CHECK(dst && "Copy destination is not a GL texture");
    RG_CHECK(dst_level < std::max(dst->getDesc().mip_levels, 1u) && "Copy destination mip level is out of range");
    RG_CHECK(size.width > 0 && size.height > 0 && "Texture copy size is empty");
    command_encoder.emplaceCommand<GLBlitCopyTextureToLevelCommand>(src, src_x, src_y, dst, dst_level, size);
  }
};

auto GLCommandBuffer::beginRenderPass(RenderPassDesc desc) -> RenderPassEncoder* {
  auto texture = DynamicCast<GLTexture>(desc.color_attachment.texture);
  RG_CHECK(texture);
  // A second color attachment goes on the framebuffer of the first, which has to be an object
  // of its own. OpenGL ES 3.0 has no blend state per attachment: it is blended as the first
  // (DeviceFeatures::second_color_attachment_shared_blend), and a pipeline that does not write
  // it leaves it out of the draw buffers (setGLColor1).
  auto color1_texture = DynamicCast<GLTexture>(desc.color_attachment1.texture);
  RG_CHECK((!desc.color_attachment1.texture || (color1_texture && texture->gl_framebuffer != 0)) &&
           "A second color attachment needs a GL texture and a framebuffer object of the first");
  auto stencil_texture = DynamicCast<GLTexture>(desc.stencil_attachment.texture);
  GLRenderPass* render_pass = nullptr;
  if (!render_pass_pool.empty()) {
    render_pass = render_pass_pool.back().release();
    render_pass_pool.pop_back();
  } else {
    render_pass = New<GLRenderPass>(allocator, *this);
  }
  const bool clear_color1 = color1_texture && desc.color_attachment1.load_op == LoadOp::Clear;
  if (desc.color_attachment.load_op == LoadOp::Clear || desc.stencil_attachment.load_op == LoadOp::Clear || clear_color1) {
    auto* clear = emplaceCommand<GLClearCommand>(
        texture,
        stencil_texture,
        desc.color_attachment.clear_color,
        desc.color_attachment.load_op == LoadOp::Clear,
        desc.stencil_attachment.load_op == LoadOp::Clear,
        desc.stencil_attachment.clear_stencil);
    if (clear) {
      clear->color1_attachment = color1_texture;
      clear->clear_color1 = desc.color_attachment1.clear_color;
      clear->clear_color1_enabled = clear_color1;
    }
  }
  if (desc.color_attachment.load_op == LoadOp::DontCare) {
    emplaceCommand<GLInvalidateCommand>(texture);
  }
  render_pass->init(texture, stencil_texture, color1_texture);
  return render_pass;
}

void GLCommandBuffer::endRenderPass(RenderPassEncoder* render_pass_ptr) {
  auto* render_pass = DynamicCast<GLRenderPass>(render_pass_ptr);
  RG_CHECK(render_pass);
  render_pass_pool.emplace_back(render_pass, &allocator);
}

auto GLCommandBuffer::beginBlitPass() -> BlitPassEncoder* {
  GLBlitPass* blit_pass = nullptr;
  if (!blit_pass_pool.empty()) {
    blit_pass = blit_pass_pool.back().release();
    blit_pass_pool.pop_back();
  } else {
    blit_pass = New<GLBlitPass>(allocator, *this);
  }
  return blit_pass;
}

void GLCommandBuffer::endBlitPass(BlitPassEncoder* blit_pass_ptr) {
  auto* blit_pass = DynamicCast<GLBlitPass>(blit_pass_ptr);
  RG_CHECK(blit_pass);
  blit_pass_pool.emplace_back(blit_pass, &allocator);
}

class GLQueue : public Queue {
public:
  std::shared_ptr<GLShared> shared;

  void submit(CommandBuffer* command_encoder_ptr, Fence* fence_ptr) final {
    auto* command_encoder = DynamicCast<GLCommandBuffer>(command_encoder_ptr);
    RG_CHECK(command_encoder);
    auto* fence = DynamicCast<GLFence>(fence_ptr);
    RG_CHECK(fence || !fence_ptr);
    const auto& gl = shared->gl;
    // Whoever else draws with the context did so since the last submit.
    GLState& state = shared->state;
    state.forget();
    state.generation = shared->generation;
    state.submit++;
    for (const auto& command : command_encoder->commands) {
      if (!command) continue;
      command->execute(gl, state);
    }
    gl.Flush();
    if (fence) {
      if (fence->handle) {
        gl.DeleteSync(fence->handle);
      }
      fence->handle = gl.FenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    }
  }

  void waitIdle() final {
    shared->gl.Finish();
  }
};

class GLDevicePrivate {
public:
  std::shared_ptr<GLShared> shared;
  GLQueue queue;

  explicit GLDevicePrivate(GLLoadProc resolver) {
    shared = std::make_shared<GLShared>(resolver);
    shared->default_sampler = createGLSampler(shared->gl, {});
    queue.shared = shared;
  }
};

auto GLDevice::Create(GLLoadProc resolver) -> GLDevice* {
  auto* get_string_proc = reinterpret_cast<PFNGLGETSTRINGPROC>(resolver("glGetString"));
  if (get_string_proc == nullptr) return nullptr;
  auto* pimpl = New<GLDevicePrivate>(heapAlloc(), resolver);
  if (!pimpl) return nullptr;
  return new GLDevice(pimpl);
}

GLDevice::GLDevice(GLDevicePrivate* pimpl_in) : pimpl(pimpl_in) {}
GLDevice::~GLDevice() {
  Delete(heapAlloc(), pimpl);
}

auto GLDevice::isES() const -> bool {
  return pimpl->shared->gl.isES();
}

auto GLDevice::wrapTexture(GLuint gl_texture, Ownership ownership) -> Arc<Texture> {
  const auto& gl = pimpl->shared->gl;
  if (!gl.IsTexture(gl_texture)) {
    return {};
  }
  // (OpenGL ES 3.0 and WebGL 2 cannot ask a texture for its size.)
  if (!gl.GetTexLevelParameteriv) {
    return {};
  }
  GLint width = 0;
  GLint height = 0;
  gl.BindTexture(GL_TEXTURE_2D, gl_texture);
  gl.GetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &width);
  gl.GetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &height);
  gl.BindTexture(GL_TEXTURE_2D, 0);
  auto texture = NewResource<GLTexture>();
  texture->shared = pimpl->shared;
  texture->gl_texture = gl_texture;
  texture->desc.size.width = width;
  texture->desc.size.height = height;
  texture->desc.pixel_format = PixelFormat::Unknown;
  texture->desc.usage = RG_TEXTURE_USAGE_RENDER_TARGET;
  texture->desc.label = gl.getObjectLabel(GL_TEXTURE, gl_texture);
  texture->ownership = ownership;
  return texture;
}

/// The pixel format of what the bound draw framebuffer draws color into. Unknown when it is none
/// a canvas treats differently, or when GL does not say. `window`: it is framebuffer 0.
static auto drawFramebufferFormat(const GLProcTable& gl, bool window) -> PixelFormat {
  if (!gl.GetFramebufferAttachmentParameteriv) return PixelFormat::Unknown;
  const auto get = [&](GLenum attachment, GLenum name) {
    GLint value = 0;
    gl.GetFramebufferAttachmentParameteriv(GL_DRAW_FRAMEBUFFER, attachment, name, &value);
    return value;
  };
  // The default framebuffer names its buffers, a framebuffer object its attachment points.
  GLenum attachment = GL_COLOR_ATTACHMENT0;
  if (window) attachment = gl.isES() ? GL_BACK : GL_BACK_LEFT;
  GLint object = get(attachment, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE);
  if (object == GL_NONE && window && !gl.isES()) { // single buffered
    attachment = GL_FRONT_LEFT;
    object = get(attachment, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE);
  }
  if (object == GL_NONE) return PixelFormat::Unknown; // (asking for more is an error)

  // OpenGL calls many a window sRGB, but encodes what is written only where the application
  // turned that on; OpenGL ES always does. Such a target is not a plain unorm one.
  if (get(attachment, GL_FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING) == GL_SRGB && (gl.isES() || gl.IsEnabled(GL_FRAMEBUFFER_SRGB))) {
    return PixelFormat::Unknown;
  }
  const GLint type = get(attachment, GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE);
  const GLint bits = get(attachment, GL_FRAMEBUFFER_ATTACHMENT_RED_SIZE);
  if (type == GL_UNSIGNED_NORMALIZED && bits == 8) return PixelFormat::R8G8B8A8Unorm;
  if (type == GL_UNSIGNED_NORMALIZED && bits == 10) return PixelFormat::R10G10B10A2Unorm;
  if (type == GL_FLOAT && bits == 16) return PixelFormat::R16G16B16A16Float;
  if (type == GL_FLOAT && bits == 32) return PixelFormat::R32G32B32A32Float;
  return PixelFormat::Unknown;
}

auto GLDevice::wrapFramebuffer(GLuint gl_framebuffer, Ownership ownership, Size size) -> Arc<Texture> {
  const auto& gl = pimpl->shared->gl;
  if (gl_framebuffer != 0 && !gl.IsFramebuffer(gl_framebuffer)) {
    return nullptr;
  }
  GLint prev_fbo = 0;
  gl.GetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prev_fbo);
  gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, gl_framebuffer);
  // (A context without a window has no framebuffer 0, which is not refused here.)
  const bool complete = gl.CheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
  const PixelFormat format = complete ? drawFramebufferFormat(gl, gl_framebuffer == 0) : PixelFormat::Unknown;
  gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, static_cast<GLuint>(prev_fbo));
  if (gl_framebuffer != 0 && !complete) {
    return nullptr;
  }
  auto texture = NewResource<GLTexture>();
  texture->shared = pimpl->shared;
  texture->gl_framebuffer = gl_framebuffer;
  texture->desc.size = size;
  // The canvas makes its layers by it: F16 ones over a surface whose format it does not know.
  texture->desc.pixel_format = format;
  texture->desc.usage = RG_TEXTURE_USAGE_RENDER_TARGET;
  texture->ownership = ownership;
  return texture;
}

auto GLDevice::getNativeHandle(Texture* texture_ptr) -> GLuint {
  auto texture = DynamicCast<GLTexture>(texture_ptr);
  if (!texture) return 0;
  return texture->gl_texture;
}

static auto checkShaderCompilation(const GLProcTable& gl, Allocator& allocator, GLuint shader, std::string_view label, const ErrorCallback& error_callback) -> bool {
  GLint success;
  gl.GetShaderiv(shader, GL_COMPILE_STATUS, &success);

  if (!success) {
    GLint log_length;
    gl.GetShaderiv(shader, GL_INFO_LOG_LENGTH, &log_length);

    if (log_length > 0) {
      dynamic::Vector<char> log(log_length, allocator);
      gl.GetShaderInfoLog(shader, log_length, nullptr, log.data());

      if (error_callback.proc) {
        std::string message = regfx::format("{} shader compilation failed:\n{}", label, log.data());
        error_callback.proc(error_callback.context, message);
      }
    }
    return false;
  }

  return true;
}

static auto checkProgramLinking(const GLProcTable& gl, Allocator& allocator, GLuint program, std::string_view label, const ErrorCallback& error_callback) -> bool {
  GLint success;
  gl.GetProgramiv(program, GL_LINK_STATUS, &success);

  if (!success) {
    GLint log_length;
    gl.GetProgramiv(program, GL_INFO_LOG_LENGTH, &log_length);

    if (log_length > 0) {
      dynamic::Vector<char> log(log_length, allocator);
      gl.GetProgramInfoLog(program, log_length, nullptr, log.data());
      if (error_callback.proc) {
        std::string message = regfx::format("Shader program '{}' linking failed:\n{}", label, log.data());
        error_callback.proc(error_callback.context, message);
      }
    }
    return false;
  }

  return true;
}

static void setShaderSource(const GLProcTable& gl, GLuint shader, std::span<const uint8_t> code) {
  const char* source_ptr = reinterpret_cast<const GLchar*>(code.data());
  GLint source_len = code.size();
  gl.ShaderSource(shader, 1, &source_ptr, &source_len);
}

static auto linkProgram(
    const GLProcTable& gl,
    Allocator& allocator,
    std::span<const uint8_t> vert_code,
    std::span<const uint8_t> frag_code,
    std::string_view label,
    const ErrorCallback& error_callback) -> GLuint {
  auto vert_shader = gl.CreateShader(GL_VERTEX_SHADER);
  auto frag_shader = gl.CreateShader(GL_FRAGMENT_SHADER);

  if (vert_shader == 0 || frag_shader == 0) {
    if (vert_shader != 0) {
      gl.DeleteShader(vert_shader);
    }
    if (frag_shader != 0) {
      gl.DeleteShader(frag_shader);
    }
    if (error_callback.proc) {
      error_callback.proc(error_callback.context, "Failed to create shader object");
    }
    return 0;
  }

  setShaderSource(gl, vert_shader, vert_code);
  // A second colour output at index 1 is an extension in OpenGL ES and has to be asked for in
  // the source. Bundles made by a compiler that did not do it yet are helped here.
  std::string patched_frag;
  if (gl.isES()) {
    const std::string_view frag(reinterpret_cast<const char*>(frag_code.data()), frag_code.size());
    const size_t first_line_end = frag.find('\n');
    if (frag.find("index = 1") != std::string_view::npos && frag.find("GL_EXT_blend_func_extended") == std::string_view::npos &&
        frag.starts_with("#version") && first_line_end != std::string_view::npos) {
      patched_frag.assign(frag.substr(0, first_line_end + 1));
      patched_frag += "#extension GL_EXT_blend_func_extended : require\n";
      patched_frag += frag.substr(first_line_end + 1);
      frag_code = std::span(reinterpret_cast<const uint8_t*>(patched_frag.data()), patched_frag.size());
    }
  }
  setShaderSource(gl, frag_shader, frag_code);

  gl.CompileShader(vert_shader);
  gl.CompileShader(frag_shader);

  GLint vert_status = GL_FALSE;
  GLint frag_status = GL_FALSE;

  gl.GetShaderiv(vert_shader, GL_COMPILE_STATUS, &vert_status);
  gl.GetShaderiv(frag_shader, GL_COMPILE_STATUS, &frag_status);

  if (!checkShaderCompilation(gl, allocator, vert_shader, label, error_callback)) {
    gl.DeleteShader(vert_shader);
    gl.DeleteShader(frag_shader);
    return 0;
  }
  if (!checkShaderCompilation(gl, allocator, frag_shader, label, error_callback)) {
    gl.DeleteShader(vert_shader);
    gl.DeleteShader(frag_shader);
    return 0;
  }

  GLuint gl_program = gl.CreateProgram();
  if (gl_program == 0) {
    if (error_callback.proc) {
      error_callback.proc(error_callback.context, "Failed to create shader program");
    }
    gl.DeleteShader(vert_shader);
    gl.DeleteShader(frag_shader);
    return 0;
  }

  gl.AttachShader(gl_program, vert_shader);
  gl.AttachShader(gl_program, frag_shader);
  gl.LinkProgram(gl_program);

  if (!checkProgramLinking(gl, allocator, gl_program, label, error_callback)) {
    gl.DeleteProgram(gl_program);
    gl.DeleteShader(vert_shader);
    gl.DeleteShader(frag_shader);
    return 0;
  }

  gl.DetachShader(gl_program, vert_shader);
  gl.DetachShader(gl_program, frag_shader);

  gl.DeleteShader(vert_shader);
  gl.DeleteShader(frag_shader);

  return gl_program;
}

auto GLDevice::getBackendType() -> BackendType {
  return isES() ? BackendType::OpenGLES : BackendType::OpenGL;
}

auto GLDevice::getDeviceName() -> std::string {
  const auto& gl = pimpl->shared->gl;
  std::string_view renderer(reinterpret_cast<const char*>(gl.GetString(GL_RENDERER)));
  std::string_view version(reinterpret_cast<const char*>(gl.GetString(GL_VERSION)));
  std::string result;
  result.reserve(renderer.size() + 1 + version.size());
  if (!renderer.empty()) {
    result += renderer;
  }
  if (!version.empty()) {
    if (!result.empty()) {
      result += ' ';
    }
    result += version;
  }
  return result;
}

auto GLDevice::getFeatures() -> DeviceFeatures {
  DeviceFeatures features;
  features.dual_source_blending = pimpl->shared->gl.hasDualSourceBlending();
  features.texture_level_copy = true;
  // Draw buffers are core in OpenGL ES 3.0, blend state per attachment is not.
  features.second_color_attachment = static_cast<bool>(pimpl->shared->gl.ClearBufferfv);
  features.second_color_attachment_shared_blend = true;
  return features;
}

auto GLDevice::getMemoryInfo() -> MemoryInfo {
  MemoryInfo info;
  GLint uniform_alignment;
  const auto& gl = pimpl->shared->gl;
  gl.GetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &uniform_alignment);
  info.min_uniform_alignment = static_cast<size_t>(uniform_alignment);
  info.row_alignment = 16;
  return info;
}

auto GLDevice::getGraphicsQueue() -> Queue* {
  return &pimpl->queue;
}

auto GLDevice::getComputeQueue() -> Queue* {
  return nullptr;
}

auto GLDevice::createRenderProgram(RenderProgramDesc desc, ErrorCallback error_callback) -> Arc<Program> {
  const auto& gl = pimpl->shared->gl;
  GLuint gl_program = linkProgram(gl, heapAlloc(), desc.vertex_code, desc.fragment_code, desc.label, error_callback);
  if (gl_program == 0) return nullptr;

  if (!desc.label.empty()) {
    gl.setObjectLabel(GL_PROGRAM, gl_program, desc.label);
  }

  auto program = NewResource<GLRenderProgram>();
  program->shared = pimpl->shared;
  program->gl_program = gl_program;

  program->geometry_stride = desc.layout.geometry_stride;
  program->instance_stride = desc.layout.instance_stride;

  for (size_t i = 0; i < desc.layout.attributes.size(); i++) {
    if (i >= 16) break;
    program->attributes.emplace_back(desc.layout.attributes[i]);
  }

  for (size_t i = 0; i < desc.layout.bindings.size(); ++i) {
    const Binding& binding = desc.layout.bindings[i];
    std::string binding_name(binding.name);
    if (binding.type == BindingType::CombinedImageSampler) {
      GLint location = gl.GetUniformLocation(gl_program, binding_name.c_str());
      if (location != -1) {
        program->texture_locations[binding.binding] = location;
      }
    } else if (binding.type == BindingType::UniformBuffer) {
      GLuint block_index = gl.GetUniformBlockIndex(gl_program, binding_name.c_str());
      if (block_index != GL_INVALID_INDEX) {
        gl.UniformBlockBinding(gl_program, block_index, binding.binding);
        program->ubo_locations[binding.binding] = binding.binding;
      }
    }
  }

  gl.GenVertexArrays(1, &program->gl_vao);
  if (!program->gl_vao) {
    return nullptr;
  }

  if (!desc.label.empty()) {
    gl.BindVertexArray(program->gl_vao);
    gl.setObjectLabel(GL_VERTEX_ARRAY, program->gl_vao, desc.label);
    gl.BindVertexArray(0);
  }

  return program;
}

auto GLDevice::createComputeProgram(ComputeProgramDesc desc, ErrorCallback error_callback) -> Arc<Program> {
  if (error_callback.proc) {
    error_callback.proc(error_callback.context, "OpenGL compute is not supported");
  }
  return nullptr;
}

auto GLDevice::createRenderPipeline(RenderPipelineDesc desc) -> Arc<Pipeline> {
  auto program = DynamicCast<GLRenderProgram>(desc.program);
  if (!program) return nullptr;
  auto pipeline = NewResource<GLRenderPipeline>(program);
  pipeline->stencil_desc = desc.stencil_desc;
  pipeline->writes_color1 = desc.color_desc1.write_enabled && desc.color_desc1.pixel_format != PixelFormat::Unknown;
  // One blend state for both attachments (DeviceFeatures::second_color_attachment_shared_blend).
  const auto replaces = [](const ColorAttachmentDesc& d) {
    return !d.blending_enabled ||
           (d.src_color_blend_factor == BlendFactor::One && d.dst_color_blend_factor == BlendFactor::Zero &&
            d.src_alpha_blend_factor == BlendFactor::One && d.dst_alpha_blend_factor == BlendFactor::Zero &&
            d.color_blend_op == BlendOp::Add && d.alpha_blend_op == BlendOp::Add);
  };
  const auto same = [](const ColorAttachmentDesc& a, const ColorAttachmentDesc& b) {
    return a.blending_enabled && b.blending_enabled && a.src_color_blend_factor == b.src_color_blend_factor &&
           a.dst_color_blend_factor == b.dst_color_blend_factor && a.src_alpha_blend_factor == b.src_alpha_blend_factor &&
           a.dst_alpha_blend_factor == b.dst_alpha_blend_factor && a.color_blend_op == b.color_blend_op &&
           a.alpha_blend_op == b.alpha_blend_op;
  };
  RG_CHECK((!pipeline->writes_color1 || (replaces(desc.color_desc) && replaces(desc.color_desc1)) ||
            same(desc.color_desc, desc.color_desc1)) &&
           "OpenGL blends the second color attachment as the first");

  if ((pipeline->blending_enabled = desc.color_desc.blending_enabled)) {
    pipeline->sfactor_rgb = toGLBlendFactor(desc.color_desc.src_color_blend_factor);
    pipeline->dfactor_rgb = toGLBlendFactor(desc.color_desc.dst_color_blend_factor);
    pipeline->sfactor_alpha = toGLBlendFactor(desc.color_desc.src_alpha_blend_factor);
    pipeline->dfactor_alpha = toGLBlendFactor(desc.color_desc.dst_alpha_blend_factor);
    pipeline->mode_rgb = toGLBlendOp(desc.color_desc.color_blend_op);
    pipeline->mode_alpha = toGLBlendOp(desc.color_desc.alpha_blend_op);
  }

  switch (desc.primitive_mode) {
    case PrimitiveMode::Triangle:
      pipeline->primitive_mode = GL_TRIANGLES;
      break;
    case PrimitiveMode::TriangleStrip:
      pipeline->primitive_mode = GL_TRIANGLE_STRIP;
      break;
    default:
      pipeline->primitive_mode = GL_TRIANGLES;
      break;
  }

  return pipeline;
}

auto GLDevice::createComputePipeline(ComputePipelineDesc desc) -> Arc<Pipeline> {
  return nullptr;
}

auto GLDevice::createTexture(TextureDesc desc) -> Arc<Texture> {
  const auto& gl = pimpl->shared->gl;
  const GLFormat gl_fmt = toGLFormat(desc.pixel_format, gl.isES(), gl.hasNorm16());
  // (A format this context has none of, or no format at all: not a texture of another one.)
  if (gl_fmt.internal_format == 0 || desc.size.width == 0 || desc.size.height == 0) return nullptr;
  while (gl.GetError() != GL_NO_ERROR) {
    // What is left of earlier calls is not this texture's: the check below is.
  }

   auto texture = NewResource<GLTexture>();
   if (!texture) return nullptr;
   texture->shared = pimpl->shared;
   texture->desc = desc;
   texture->gl_fmt = gl_fmt;
   texture->ownership = Ownership::Transfer;

  if (isGLDepthStencilFormat(desc.pixel_format)) {
    GLuint gl_renderbuffer = 0;
    gl.GenRenderbuffers(1, &gl_renderbuffer);
    gl.BindRenderbuffer(GL_RENDERBUFFER, gl_renderbuffer);
    gl.RenderbufferStorage(GL_RENDERBUFFER, gl_fmt.internal_format, desc.size.width, desc.size.height);
    if (!desc.label.empty()) {
      gl.setObjectLabel(GL_RENDERBUFFER, gl_renderbuffer, desc.label);
    }
    gl.BindRenderbuffer(GL_RENDERBUFFER, 0);
    if (gl.GetError() != GL_NO_ERROR) {
      gl.DeleteRenderbuffers(1, &gl_renderbuffer);
      return nullptr;
    }
    texture->gl_renderbuffer = gl_renderbuffer;
    return texture;
  }

  GLuint gl_texture = 0;
  gl.GenTextures(1, &gl_texture);
  gl.BindTexture(GL_TEXTURE_2D, gl_texture);
  if (!desc.label.empty()) {
    gl.setObjectLabel(GL_TEXTURE, gl_texture, desc.label);
  }

  // (No more levels than the size has: immutable storage takes no others.)
  const uint32_t mip_levels = std::min(std::max(desc.mip_levels, 1u), calculateMipLevels(desc.size.width, desc.size.height));
  texture->desc.mip_levels = mip_levels;

  if (!isES()) {
    for (uint32_t level = 0; level < mip_levels; level++) {
      gl.TexImage2D(GL_TEXTURE_2D,
                   static_cast<GLint>(level),
                   gl_fmt.internal_format,
                   static_cast<GLsizei>(std::max(desc.size.width >> level, 1u)),
                   static_cast<GLsizei>(std::max(desc.size.height >> level, 1u)),
                   0,
                   gl_fmt.format,
                   gl_fmt.type,
                   nullptr);
    }
  } else {
    gl.TexStorage2D(GL_TEXTURE_2D,
                 static_cast<GLsizei>(mip_levels),
                 gl_fmt.internal_format,
                 desc.size.width,
                 desc.size.height);
  }

  gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
  gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, static_cast<GLint>(mip_levels - 1));
  if (gl.GetError() != GL_NO_ERROR) {
    // The context turned the format or the size down: a texture without storage would be
    // sampled as black and uploaded into with an error per call.
    gl.BindTexture(GL_TEXTURE_2D, 0);
    gl.DeleteTextures(1, &gl_texture);
    return nullptr;
  }

  GLuint gl_framebuffer = 0;
  if (desc.usage & RG_TEXTURE_USAGE_RENDER_TARGET) {
    GLint prev_fbo = 0;
    gl.GetIntegerv(GL_FRAMEBUFFER_BINDING, &prev_fbo);
    gl.GenFramebuffers(1, &gl_framebuffer);
    gl.BindFramebuffer(GL_FRAMEBUFFER, gl_framebuffer);
    gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, gl_texture, 0);
    GLenum draw_buffers[1] = {GL_COLOR_ATTACHMENT0};
    gl.DrawBuffers(1, draw_buffers);
    if (gl.CheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
      gl.DeleteFramebuffers(1, &gl_framebuffer);
      gl_framebuffer = 0;
    }
    gl.BindFramebuffer(GL_FRAMEBUFFER, prev_fbo);
    if (gl_framebuffer == 0) {
      // The format cannot be drawn into here (a float target without EXT_color_buffer_float,
      // say). Framebuffer 0 is the window: a target without one of its own is not made.
      gl.BindTexture(GL_TEXTURE_2D, 0);
      gl.DeleteTextures(1, &gl_texture);
      return nullptr;
    }
  }

  texture->gl_texture = gl_texture;
  texture->gl_framebuffer = gl_framebuffer;
  texture->private_framebuffer = gl_framebuffer != 0;

  gl.BindTexture(GL_TEXTURE_2D, 0);

  return texture;
}

auto GLDevice::createSampler(SamplerDesc desc) -> Arc<Sampler> {
  auto sampler = NewResource<GLSampler>();
  if (!sampler) return nullptr;
  sampler->shared = pimpl->shared;
  sampler->desc = std::move(desc);
  sampler->gl_sampler = createGLSampler(pimpl->shared->gl, sampler->desc);
  if (!sampler->gl_sampler) {
    return nullptr;
  }
  // (`desc` was moved from: the label is the sampler's now.)
  if (!sampler->desc.label.empty()) {
    pimpl->shared->gl.setObjectLabel(GL_SAMPLER, sampler->gl_sampler, sampler->desc.label);
  }
  return sampler;
}

auto GLDevice::createBuffer(BufferDesc desc) -> Arc<Buffer> {
  if (!desc.size) return nullptr;
  const auto& gl = pimpl->shared->gl;
  GLuint gl_buffer = 0;
  gl.GenBuffers(1, &gl_buffer);
  if (!gl_buffer) {
    return nullptr;
  }
  // The first binding decides in WebGL what the buffer may hold: don't bind just to set a label that nobody takes.
  if (!desc.label.empty() && gl.canLabel()) {
    gl.BindBuffer(GL_ARRAY_BUFFER, gl_buffer);
    gl.setObjectLabel(GL_BUFFER, gl_buffer, desc.label);
    gl.BindBuffer(GL_ARRAY_BUFFER, 0);
  }
  auto buffer = NewResource<GLBuffer>();
  buffer->shared = pimpl->shared;
  buffer->host_buffer.resize(desc.size, 0);
  buffer->gl_buffer = gl_buffer;
  return buffer;
}

auto GLDevice::createFence() -> Arc<Fence> {
  auto fence = NewResource<GLFence>();
  if (!fence) return nullptr;
  fence->shared = pimpl->shared;
  return fence;
}

auto GLDevice::createCommandBuffer() -> Arc<CommandBuffer> {
  return NewResource<GLCommandBuffer>();
}

void GLDevice::waitForAllFences(std::span<Fence*> fences, uint64_t timeout_ns) {
  auto start_time = std::chrono::steady_clock::now();

  for (Fence* fence_ptr : fences) {
    auto* fence = DynamicCast<GLFence>(fence_ptr);
    if (fence && fence->handle) {
      auto elapsed = std::chrono::steady_clock::now() - start_time;
      auto elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();

      if (elapsed_ns >= timeout_ns) {
        fence->shared->gl.ClientWaitSync(
          fence->handle,
          GL_SYNC_FLUSH_COMMANDS_BIT,
          0
        );
      } else {
        uint64_t remaining_ns = timeout_ns - elapsed_ns;
        fence->shared->gl.ClientWaitSync(
          fence->handle,
          GL_SYNC_FLUSH_COMMANDS_BIT,
          remaining_ns
        );
      }
    }
  }
}

} // namespace regfx

#endif
