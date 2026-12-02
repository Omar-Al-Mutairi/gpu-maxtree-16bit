#pragma once
// Minimal stand-in for {fmt}: the authors' kernels only call fmt::print(stderr, msg, args...) to report CUDA
// errors. Each "{}" is replaced by the next argument, which is all those calls need.
#include <cstdio>
#include <sstream>
#include <string>

namespace fmt
{
  namespace detail
  {
    inline void format_into(std::ostringstream& os, const char* s) { os << s; }

    template <class A, class... R>
    void format_into(std::ostringstream& os, const char* s, A&& a, R&&... rest)
    {
      for (; *s; ++s)
      {
        if (s[0] == '{' && s[1] == '}')
        {
          os << a;
          format_into(os, s + 2, static_cast<R&&>(rest)...);
          return;
        }
        os << *s;
      }
    }
  } // namespace detail

  template <class... A>
  void print(std::FILE* f, const char* msg, A&&... args)
  {
    std::ostringstream os;
    detail::format_into(os, msg, static_cast<A&&>(args)...);
    std::fputs(os.str().c_str(), f);
  }
} // namespace fmt
