#pragma once

#include <atomic>
#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <cmath>
#include <memory>
#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif
// Apple's own macros for the iOS deployment target: `__IPHONE_OS_VERSION_MIN_REQUIRED` (from TargetConditionals.h)
// on the older SDKs, the clang-predefined `__ENVIRONMENT_IPHONE_OS_VERSION_MIN_REQUIRED__` on the newer ones (both
// are the iOS Simulator's target there as well).
#if defined(__APPLE__) && (defined(__IPHONE_OS_VERSION_MIN_REQUIRED) && __IPHONE_OS_VERSION_MIN_REQUIRED < 160300 || \
                           defined(__ENVIRONMENT_IPHONE_OS_VERSION_MIN_REQUIRED__) && \
                           __ENVIRONMENT_IPHONE_OS_VERSION_MIN_REQUIRED__ < 160300)
#define REGFX_FORMAT_FALLBACK
#endif
// On the fallback targets <format> of libc++ stays out (see regfx::format below); everywhere else it is included
// here, because no standard library brings it in transitively (MSVC's does not).
#if defined(REGFX_FORMAT_FALLBACK)
#include <sstream>
#include <string_view>
#else
#include <format>
#endif
#include <vector>
#include <new>
#include <ranges>
#include <span>
#include <utility>
#include <forward_list>
#include <string>
#include <unordered_map>
#include <regfx/backend.hpp>

#define RG_CHECK(expr) assert(expr)

namespace regfx {

#if defined(REGFX_FORMAT_FALLBACK)
// libc++'s <format> cannot be included when targeting iOS below 16.3 (its floating-point to_chars is unavailable
// there). The call sites only use plain {} placeholders, so a minimal ostringstream-based substitution stands in.
// They spell regfx::format: an unqualified call would find std::format by argument-dependent lookup as well, which
// is as unavailable as its header.
template<class... Args>
inline auto format(std::string_view fmt, const Args&... args) -> std::string {
  std::ostringstream out;
  size_t pos = 0;
  auto put = [&](const auto& arg) {
    const size_t brace = fmt.find("{}", pos);
    if (brace == std::string_view::npos) return;
    out.write(fmt.data() + pos, static_cast<std::streamsize>(brace - pos));
    out << arg;
    pos = brace + 2;
  };
  (put(args), ...);
  out.write(fmt.data() + pos, static_cast<std::streamsize>(fmt.size() - pos));
  return out.str();
}
#else
using std::format;
#endif

template<class T, typename... Args>
inline auto New(Allocator& allocator, Args&&... args) -> T* {
  void* mem = allocator.allocate(sizeof(T), alignof(T));
  if (!mem) return nullptr;
  return new (mem) T(std::forward<Args>(args)...);
}

template<class T>
inline void Delete(Allocator& allocator, T* ptr) {
  if (!ptr) return;
  ptr->~T();
  allocator.free(ptr);
}

template<class A, class B>
inline auto DynamicCast(B* value) -> A* {
#if (defined(__GXX_RTTI) || defined(_CPPRTTI)) && !defined(NDEBUG)
  if (!value) {
    return nullptr;
  }
  A* result = dynamic_cast<A*>(value);
  if (!result) {
    RG_CHECK(false && "object type doesn't match expected type");
  }
  return result;
#else
  return static_cast<A*>(value);
#endif
}

template<class A, class B>
inline auto DynamicCast(const Arc<B>& value) -> Arc<A> {
#if (defined(__GXX_RTTI) || defined(_CPPRTTI)) && !defined(NDEBUG)
  if (!value) {
    return nullptr;
  }
  auto result = std::dynamic_pointer_cast<A>(value);
  if (!result) {
    RG_CHECK(false && "object type doesn't match expected type");
  }
  return result;
#else
  return std::static_pointer_cast<A>(value);
#endif
}

template<class T, size_t Capacity>
class StaticVector {
private:
  alignas(T) unsigned char data_[Capacity * sizeof(T)];
  size_t size_ = 0;

  auto get_ptr(size_t index) noexcept -> T* {
    return reinterpret_cast<T*>(&data_[index * sizeof(T)]);
  }

  auto get_ptr(size_t index) const noexcept -> const T* {
    return reinterpret_cast<const T*>(&data_[index * sizeof(T)]);
  }

public:
  StaticVector() = default;

  explicit StaticVector(size_t count) noexcept {
    const size_t actual_count = count < Capacity ? count : Capacity;
    for (size_t i = 0; i < actual_count; ++i) {
      new(get_ptr(i)) T();
    }
    size_ = actual_count;
  }

  StaticVector(size_t count, const T& value) noexcept(std::is_nothrow_copy_constructible_v<T>) {
    const size_t actual_count = count < Capacity ? count : Capacity;
    for (size_t i = 0; i < actual_count; ++i) {
      new(get_ptr(i)) T(value);
    }
    size_ = actual_count;
  }

  StaticVector(const StaticVector& other) noexcept(std::is_nothrow_copy_constructible_v<T>) {
    for (size_t i = 0; i < other.size_; ++i) {
      new(get_ptr(i)) T(other[i]);
    }
    size_ = other.size_;
  }

  StaticVector(StaticVector&& other) noexcept(std::is_nothrow_move_constructible_v<T>) {
    for (size_t i = 0; i < other.size_; ++i) {
      new(get_ptr(i)) T(std::move(other[i]));
    }
    size_ = other.size_;
  }

  ~StaticVector() {
    clear();
  }

  auto operator=(const StaticVector& other) noexcept(std::is_nothrow_copy_constructible_v<T>) -> StaticVector& {
    if (this != &other) {
      clear();
      for (size_t i = 0; i < other.size_; ++i) {
        new(get_ptr(i)) T(other[i]);
      }
      size_ = other.size_;
    }
    return *this;
  }

  auto operator=(StaticVector&& other) noexcept(std::is_nothrow_move_constructible_v<T>) -> StaticVector& {
    if (this != &other) {
      clear();
      for (size_t i = 0; i < other.size_; ++i) {
        new(get_ptr(i)) T(std::move(other[i]));
      }
      size_ = other.size_;
    }
    return *this;
  }

  auto operator[](size_t index) noexcept -> T& {
    RG_CHECK(index < size_ && "Index out of bounds");
    return *get_ptr(index);
  }

  auto operator[](size_t index) const noexcept -> const T& {
    RG_CHECK(index < size_ && "Index out of bounds");
    return *get_ptr(index);
  }

  auto at(size_t index) -> T& {
    RG_CHECK(index < size_ && "Index out of bounds");
    return *get_ptr(index);
  }

  auto at(size_t index) const -> const T& {
    RG_CHECK(index < size_ && "Index out of bounds");
    return *get_ptr(index);
  }

  auto front() -> T& {
    RG_CHECK(!empty() && "Container is empty");
    return *get_ptr(0);
  }

  auto front() const -> const T& {
    RG_CHECK(!empty() && "Container is empty");
    return *get_ptr(0);
  }

  auto back() -> T& {
    RG_CHECK(!empty() && "Container is empty");
    return *get_ptr(size_ - 1);
  }

  auto back() const -> const T& {
    RG_CHECK(!empty() && "Container is empty");
    return *get_ptr(size_ - 1);
  }

  auto data() noexcept -> T* {
    return get_ptr(0);
  }

  auto data() const noexcept -> const T* {
    return get_ptr(0);
  }

  auto begin() noexcept -> T* {
    return data();
  }

  auto begin() const noexcept -> const T* {
    return data();
  }

  auto end() -> T* {
    return data() + size_;
  }

  auto end() const -> const T* {
    return data() + size_;
  }

  auto empty() const -> bool {
    return size_ == 0;
  }

  auto size() const -> size_t {
    return size_;
  }

  static constexpr auto capacity() -> size_t {
    return Capacity;
  }

  auto full() const noexcept -> bool {
    return size_ == Capacity;
  }

  void clear() noexcept {
    while (size_ > 0) {
      get_ptr(--size_)->~T();
    }
  }

  auto push_back(const T& value) noexcept(std::is_nothrow_copy_constructible_v<T>) -> bool {
    if (size_ >= Capacity) {
      return false;
    }
    new(get_ptr(size_)) T(value);
    ++size_;
    return true;
  }

  auto push_back(T&& value) noexcept(std::is_nothrow_move_constructible_v<T>) -> bool {
    if (size_ >= Capacity) {
      return false;
    }
    new(get_ptr(size_)) T(std::move(value));
    ++size_;
    return true;
  }

  template<typename... Args>
  auto emplace_back(Args&&... args) noexcept(std::is_nothrow_constructible_v<T, Args...>) -> T* {
    if (size_ >= Capacity) {
      return nullptr;
    }
    T* ptr = new(get_ptr(size_)) T(std::forward<Args>(args)...);
    ++size_;
    return ptr;
  }

  auto pop_back() noexcept -> bool {
    if (empty()) {
      return false;
    }
    get_ptr(--size_)->~T();
    return true;
  }

  auto resize(size_t new_size) noexcept(std::is_nothrow_default_constructible_v<T>) -> bool {
    if (new_size > Capacity) {
      return false;
    }
    if (new_size < size_) {
      while (size_ > new_size) {
        get_ptr(--size_)->~T();
      }
    } else {
      while (size_ < new_size) {
        new(get_ptr(size_)) T();
        ++size_;
      }
    }
    return true;
  }

  auto resize(size_t new_size, const T& value) noexcept(std::is_nothrow_copy_constructible_v<T>) -> bool {
    if (new_size > Capacity) {
      return false;
    }
    if (new_size < size_) {
      while (size_ > new_size) {
        get_ptr(--size_)->~T();
      }
    } else {
      while (size_ < new_size) {
        new(get_ptr(size_)) T(value);
        ++size_;
      }
    }
    return true;
  }
};

template<class T>
class ForwardList {
private:
  struct Node {
    T data;
    Node* next = nullptr;

    template<typename... Args>
    explicit Node(Args&&... args) : data(std::forward<Args>(args)...) {}
  };

  Allocator* allocator = nullptr;
  Node* head = nullptr;
  Node* tail = nullptr;
  size_t m_size = 0;

  template<typename... Args>
  auto allocate_node(Args&&... args) -> Node* {
    void* mem = allocator->allocate(sizeof(Node), alignof(Node));
    return new (mem) Node(std::forward<Args>(args)...);
  }

  void deallocate_node(Node* node) {
    if (node) {
      node->~Node();
      allocator->free(node);
    }
  }

public:
  explicit ForwardList(Allocator& allocator) : allocator(&allocator) {}

  ~ForwardList() {
    clear();
  }

  template<typename... Args>
  void emplace_back(Args&&... args) {
    Node* new_node = allocate_node(std::forward<Args>(args)...);
    if (!head) {
      head = tail = new_node;
    } else {
      tail->next = new_node;
      tail = new_node;
    }
    ++m_size;
  }

  void pop_front() {
    if (!head) return;
    Node* temp = head;
    head = head->next;
    if (!head) {
      tail = nullptr;
    }
    deallocate_node(temp);
    --m_size;
  }

  void clear() {
    while (head) {
      pop_front();
    }
  }

  auto empty() const -> bool { return head == nullptr; }

  auto size() const -> size_t { return m_size; }

  auto front() -> T& {
    RG_CHECK(!empty() && "Container is empty");
    return head->data;
  }

  auto front() const -> const T& {
    RG_CHECK(!empty() && "Container is empty");
    return head->data;
  }
  class Iterator {
    friend class ForwardList;
    Node* node;
  public:
    explicit Iterator(Node* n = nullptr) : node(n) {}

    auto operator*() -> T& {
      return node->data;
    }
    auto operator->() -> T* {
      return &node->data;
    }

    auto operator++() -> Iterator& {
      if (node) {
        node = node->next;
      }
      return *this;
    }

    auto operator++(int) -> Iterator {
      Iterator tmp = *this;
      ++(*this);
      return tmp;
    }

    auto operator==(const Iterator& other) const -> bool {
      return node == other.node;
    }
    auto operator!=(const Iterator& other) const -> bool {
      return node != other.node;
    }
  };

  auto begin() -> Iterator {
    return Iterator(head);
  }
  auto end() -> Iterator {
    return Iterator(nullptr);
  }
};

template<class T>
class UniquePtr {
private:
  Allocator* allocator = nullptr;
  T* ptr = nullptr;

  template<class U>
  friend class UniquePtr;

public:
  UniquePtr() = default;

  explicit UniquePtr(T* pointer, Allocator* alloc = nullptr)
    : allocator(alloc), ptr(pointer) {}

  UniquePtr(const UniquePtr&) = delete;
  auto operator=(const UniquePtr&) = delete;

  UniquePtr(UniquePtr&& other) noexcept
    : allocator(other.allocator), ptr(other.ptr) {
    other.ptr = nullptr;
    other.allocator = nullptr;
  }

  template<class U>
  UniquePtr(UniquePtr<U>&& other) noexcept
    : allocator(other.allocator), ptr(other.ptr) {
    static_assert(std::is_convertible_v<U*, T*>,
                  "Cannot convert UniquePtr<U> to UniquePtr<T>");
    other.ptr = nullptr;
    other.allocator = nullptr;
  }

  auto operator=(UniquePtr&& other) noexcept -> UniquePtr& {
    if (this != &other) {
      reset();
      ptr = other.ptr;
      allocator = other.allocator;
      other.ptr = nullptr;
      other.allocator = nullptr;
    }
    return *this;
  }

  template<class U>
  auto operator=(UniquePtr<U>&& other) noexcept -> UniquePtr& {
    static_assert(std::is_convertible_v<U*, T*>,
                  "Cannot convert UniquePtr<U> to UniquePtr<T>");
    reset();
    ptr = other.ptr;
    allocator = other.allocator;
    other.ptr = nullptr;
    other.allocator = nullptr;
    return *this;
  }

  ~UniquePtr() {
    reset();
  }

  void reset() {
    if (ptr) {
      ptr->~T();
      if (allocator) {
        allocator->free(ptr);
      }
      ptr = nullptr;
      allocator = nullptr;
    }
  }

  void reset(T* pointer, Allocator* alloc = nullptr) {
    reset();
    ptr = pointer;
    allocator = alloc;
  }

  auto release() -> T* {
    T* released = ptr;
    ptr = nullptr;
    allocator = nullptr;
    return released;
  }

  auto get() const noexcept -> T* { return ptr; }

  auto operator*() const noexcept -> T& { return *ptr; }
  auto operator->() const noexcept -> T* { return ptr; }

  explicit operator bool() const noexcept { return ptr != nullptr; }
  auto operator!() const noexcept -> bool { return ptr == nullptr; }
};

template<class T, typename... Args>
auto MakeUnique(Allocator& allocator, Args&&... args) -> UniquePtr<T> {
  T* memory = static_cast<T*>(allocator.allocate(sizeof(T), alignof(T)));
#if defined(__cpp_exceptions)
  try {
    new (memory) T(std::forward<Args>(args)...);
  } catch (...) {
    allocator.free(memory);
    throw;
  }
#else
  new (memory) T(std::forward<Args>(args)...);
#endif
  return UniquePtr<T>(memory, &allocator);
}

/// Appends `cp` encoded as UTF-8 (invalid code points become U+FFFD).
inline void AppendUtf8(std::string& out, char32_t cp) {
  if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
    cp = 0xFFFD;
  }
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

class Utf8Iterator {
public:
  using value_type = char32_t;
  using pointer = const char*;
  using reference = char32_t;
  using iterator_category = std::forward_iterator_tag;
  using difference_type = std::ptrdiff_t;

private:
  const char* current;
  const char* end;

  static auto isContinuationByte(unsigned char b) -> bool {
    return (b & 0xC0) == 0x80;
  }

  static auto isOverlongEncoding(char32_t codepoint, int bytes) -> bool {
    if (bytes == 2) return codepoint < 0x80;
    if (bytes == 3) return codepoint < 0x800;
    if (bytes == 4) return codepoint < 0x10000;
    return false;
  }

public:
  Utf8Iterator()
      : current(nullptr), end(nullptr) {}

  Utf8Iterator(const char* ptr, const char* end_ptr = nullptr)
      : current(ptr), end(end_ptr) {}

  auto operator*() const -> reference {
    if (!current || current == end) {
      return 0xFFFD;
    }

    const unsigned char* s = reinterpret_cast<const unsigned char*>(current);
    const unsigned char* e = end ? reinterpret_cast<const unsigned char*>(end) : nullptr;

    if (*s < 0x80) {
      return *s;
    }

    if ((*s >> 5) == 0x6) {
      if (e && (current + 1 >= end)) return 0xFFFD;
      if (!isContinuationByte(s[1])) return 0xFFFD;

      char32_t codepoint = ((*s & 0x1F) << 6) | (s[1] & 0x3F);
      if (isOverlongEncoding(codepoint, 2)) return 0xFFFD;
      return codepoint;
    }

    if ((*s >> 4) == 0xE) {
      if (e && (current + 2 >= end)) return 0xFFFD;
      if (!isContinuationByte(s[1]) || !isContinuationByte(s[2])) return 0xFFFD;

      char32_t codepoint = ((*s & 0x0F) << 12) | ((s[1] & 0x3F) << 6) | (s[2] & 0x3F);

      if (codepoint >= 0xD800 && codepoint <= 0xDFFF) return 0xFFFD;
      if (isOverlongEncoding(codepoint, 3)) return 0xFFFD;
      return codepoint;
    }

    if ((*s >> 3) == 0x1E) {
      if (e && (current + 3 >= end)) return 0xFFFD;
      if (!isContinuationByte(s[1]) || !isContinuationByte(s[2]) || !isContinuationByte(s[3])) return 0xFFFD;

      char32_t codepoint = ((*s & 0x07) << 18) | ((s[1] & 0x3F) << 12) | ((s[2] & 0x3F) << 6) | (s[3] & 0x3F);

      if (codepoint > 0x10FFFF) return 0xFFFD;
      if (isOverlongEncoding(codepoint, 4)) return 0xFFFD;
      return codepoint;
    }

    return 0xFFFD;
  }

  auto operator++() -> Utf8Iterator& {
    if (!current) return *this;

    const unsigned char* s = reinterpret_cast<const unsigned char*>(current);

    if (*s < 0x80) {
      current += 1;
    } else if ((*s >> 5) == 0x6) {
      current += 2;
    } else if ((*s >> 4) == 0xE) {
      current += 3;
    } else if ((*s >> 3) == 0x1E) {
      current += 4;
    } else {
      current += 1;
    }

    if (end && current > end) {
      current = end;
    }

    return *this;
  }

  auto operator++(int) -> Utf8Iterator {
    Utf8Iterator tmp = *this;
    ++(*this);
    return tmp;
  }

  auto operator==(const Utf8Iterator& other) const -> bool {
    return current == other.current;
  }

  auto operator!=(const Utf8Iterator& other) const -> bool {
    return !(*this == other);
  }

  auto data() const -> const char* { return current; }
};

template<class T>
class StlAllocator {
private:
  Allocator* allocator_;

  template<class U>
  friend class StlAllocator;

public:
  using value_type = T;
  using size_type = std::size_t;
  using difference_type = std::ptrdiff_t;
  using propagate_on_container_copy_assignment = std::true_type;
  using propagate_on_container_move_assignment = std::true_type;
  using propagate_on_container_swap = std::true_type;
  using is_always_equal = std::false_type;

  template<class U>
  struct rebind {
    using other = StlAllocator<U>;
  };

  StlAllocator(Allocator& allocator) noexcept
      : allocator_(&allocator) {}

  template<class U>
  StlAllocator(const StlAllocator<U>& other) noexcept
      : allocator_(other.allocator_) {}

  auto allocate(size_type n) -> T* {
    if (n == 0) {
      return nullptr;
    }

    if (n > max_size()) {
#if defined(__cpp_exceptions)
      throw std::bad_array_new_length();
#else
      return nullptr;
#endif
    }

    const size_type bytes = n * sizeof(T);
    const size_type alignment = alignof(T);

    void* ptr = allocator_->allocate(bytes, alignment);
    if (!ptr) {
#if defined(__cpp_exceptions)
      throw std::bad_alloc();
#else
      return nullptr;
#endif
    }

    return static_cast<T*>(ptr);
  }

  void deallocate(T* p, size_type n) noexcept {
    if (p) {
      allocator_->free(p);
    }
  }

  template<class U>
  auto operator==(const StlAllocator<U>& other) const noexcept -> bool {
    return allocator_ == other.allocator_;
  }

  template<class U>
  auto operator!=(const StlAllocator<U>& other) const noexcept -> bool {
    return !(*this == other);
  }

  auto max_size() const noexcept -> size_type {
    return std::allocator_traits<std::allocator<T>>::max_size({});
  }

  auto select_on_container_copy_construction() const -> StlAllocator {
    return *this;
  }

  auto getAllocator() const -> Allocator* { return allocator_; }
};

namespace dynamic {

template<class T>
using Vector = std::vector<T, StlAllocator<T>>;

template<class Key, class Value, class Hash = std::hash<Key>, class Equal = std::equal_to<Key>>
using HashMap = std::unordered_map<Key, Value, Hash, Equal, StlAllocator<std::pair<const Key, Value>>>;

}

inline auto bytesPerPixel(PixelFormat pf) -> size_t {
  switch (pf) {
    case PixelFormat::Stencil8:
      return 1;
    case PixelFormat::R8Unorm:
      return 1;
    case PixelFormat::R8G8Unorm:
    case PixelFormat::R16Unorm:
      return 2;
    case PixelFormat::R16G16Unorm:
    case PixelFormat::R16G16Uint:
    case PixelFormat::R8G8B8A8Unorm:
    case PixelFormat::R8G8B8A8UnormSrgb:
    case PixelFormat::B8G8R8A8Unorm:
    case PixelFormat::B8G8R8A8UnormSrgb:
    case PixelFormat::R10G10B10A2Unorm:
    case PixelFormat::B10G10R10A2Unorm:
      return 4;
    case PixelFormat::R16G16B16A16Unorm:
    case PixelFormat::R16G16B16A16Float:
    case PixelFormat::R16G16B16A16Uint:
      return 8;
    case PixelFormat::R32G32B32A32Float:
      return 16;
    default:
      return 0;
  }
}

/// `value` rounded up to a multiple of `alignment` (any positive number; 0 and 1 leave it).
constexpr auto alignUp(size_t value, size_t alignment) noexcept -> size_t {
  return alignment <= 1 ? value : (value + alignment - 1) / alignment * alignment;
}

/// What the rows of a buffer-to-texture copy are pitched to on `device`: Direct3D 12 and WebGPU
/// read rows at a pitch of their own (MemoryInfo::row_alignment), the other backends tightly
/// packed ones (1).
inline auto uploadRowAlignment(Device& device) -> size_t {
  const BackendType type = device.getBackendType();
  if (type != BackendType::DirectX12 && type != BackendType::WebGPU) return 1;
  return std::max<size_t>(device.getMemoryInfo().row_alignment, 1);
}

/// The bytes of a contiguous range of trivially copyable values.
template<std::ranges::contiguous_range R>
auto bytesOf(const R& range) noexcept -> ByteView {
  return {reinterpret_cast<const uint8_t*>(std::ranges::data(range)),
          std::ranges::size(range) * sizeof(std::ranges::range_value_t<R>)};
}

constexpr void hashCombine(std::size_t& seed, std::size_t value) noexcept {
  seed ^= value + 0x9e3779b97f4a7c15ULL + (seed << 12) + (seed >> 4);
}

/// The calling thread's instance of `T`: working buffers that a non-reentrant routine (shaping,
/// line breaking) clears and refills on every call, so that their capacity outlives the call.
/// Nothing is to hold on to one past the call that took it.
template<class T>
auto threadScratch() -> T& {
  thread_local T scratch;
  return scratch;
}

constexpr uint32_t COMMON_MAX_TEXTURE_SIZE = 8192; // 99.5% devices

auto calculateMipLevels(uint32_t width, uint32_t height) -> uint32_t;

extern std::unique_ptr<Allocator> ALLOCATOR;

inline auto heapAlloc() -> Allocator& {
  return *ALLOCATOR.get();
}

inline auto normalize_alignment(size_t alignment) -> size_t {
  if (alignment < sizeof(void*)) {
    alignment = sizeof(void*);
  }
  alignment--;
  if constexpr (sizeof(size_t) > 4) { // 64-bit
    alignment |= alignment >> 1;
    alignment |= alignment >> 2;
    alignment |= alignment >> 4;
    alignment |= alignment >> 8;
    alignment |= alignment >> 16;
    alignment |= alignment >> 32;
  } else { // 32-bit
    alignment |= alignment >> 1;
    alignment |= alignment >> 2;
    alignment |= alignment >> 4;
    alignment |= alignment >> 8;
    alignment |= alignment >> 16;
  }
  alignment++;
  return alignment;
}

/// Not thread safe!
class BlockAllocator : public Allocator {
private:
  struct Block;
  Allocator* base_allocator;
  size_t block_size;
  size_t block_count;
  Block* head;
  Block* current;

public:
  explicit BlockAllocator(Allocator* base, size_t block_size = 8096);
  ~BlockAllocator() override;

  BlockAllocator(const BlockAllocator&) = delete;
  auto operator=(const BlockAllocator&) = delete;
  BlockAllocator(BlockAllocator&&) = delete;
  auto operator=(BlockAllocator&&) = delete;

  auto allocate(size_t size, size_t alignment) -> void* override;

  auto reallocate(void* original, size_t size, size_t alignment) -> void* override;

  void free(void* mem) override;

  void reserveBlocks(size_t num_blocks);

  void clear();

  void destroy();

  auto totalAllocated() const -> size_t;

  auto blockCount() const -> size_t;
};

template<class T, typename... Args>
inline auto NewResource(Args&&... args) -> Arc<T> {
#if defined(__cpp_exceptions)
  try {
#endif
    return std::make_shared<T>(std::forward<Args>(args)...);
#if defined(__cpp_exceptions)
  } catch (...) {
    return {};
  }
#endif
}

inline auto operator==(const Scissor& lhs, const Scissor& rhs) -> bool {
  return lhs.x == rhs.x &&
         lhs.y == rhs.y &&
         lhs.width == rhs.width &&
         lhs.height == rhs.height;
}

inline auto operator!=(const Scissor& lhs, const Scissor& rhs) -> bool {
  return !(lhs == rhs);
}

} // namespace regfx
