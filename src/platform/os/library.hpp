#ifndef BAINOVA_CORE_PLATFORM_LIBRARY_HPP_
#define BAINOVA_CORE_PLATFORM_LIBRARY_HPP_

#include <stdexcept>
#include <string>

namespace bainova::platform {
class LibraryError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

/// Loads one runtime library on demand. The caller keeps this object alive
/// while using any symbol obtained from it. Failures throw std::runtime_error.
class Library {
public:
  explicit Library(const std::string& name);
  ~Library();
  Library(const Library&) = delete;
  Library& operator=(const Library&) = delete;
  [[nodiscard]] void* Symbol(const char* name) const;

private:
  void* handle_{nullptr};
};
}  // namespace bainova::platform
#endif
