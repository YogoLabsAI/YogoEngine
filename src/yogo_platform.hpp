#pragma once
// YogoEngine - Cross-Platform OS Compatibility Layer (Windows Win32 + Linux POSIX)
// Copyright (c) 2026 Yogo Labs (MIT License)

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
  #define NOMINMAX
  #endif
  #include <windows.h>
  #include <malloc.h>

  namespace yogo {
  inline const uint8_t* yogo_mmap_readonly(const char* path, size_t& out_size) {
      out_size = 0;
      HANDLE hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
      if (hf == INVALID_HANDLE_VALUE) return nullptr;
      LARGE_INTEGER fsz{};
      GetFileSizeEx(hf, &fsz);
      out_size = (size_t)fsz.QuadPart;
      HANDLE hmap = CreateFileMappingA(hf, NULL, PAGE_READONLY, 0, 0, NULL);
      const uint8_t* ptr = hmap ? (const uint8_t*)MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0) : nullptr;
      if (hmap) CloseHandle(hmap);
      CloseHandle(hf);
      return ptr;
  }
  inline bool yogo_is_regular_file(const char* path) {
      DWORD attrs = GetFileAttributesA(path);
      return (attrs != INVALID_FILE_ATTRIBUTES) && !(attrs & FILE_ATTRIBUTE_DIRECTORY);
  }
  } // namespace yogo

#else // Linux / POSIX
  #include <cerrno>
  #include <fcntl.h>
  #include <sys/mman.h>
  #include <sys/stat.h>
  #include <sys/types.h>
  #include <unistd.h>

  using HANDLE = intptr_t;
  using DWORD  = uint32_t;
  using BOOL   = int;
  static constexpr HANDLE INVALID_HANDLE_VALUE = (HANDLE)-1;
  static constexpr DWORD  GENERIC_READ          = 0x80000000u;
  static constexpr DWORD  FILE_SHARE_READ       = 1u;
  static constexpr DWORD  OPEN_EXISTING         = 3u;
  static constexpr DWORD  FILE_ATTRIBUTE_NORMAL = 0x80u;
  static constexpr DWORD  FILE_FLAG_NO_BUFFERING   = 0x20000000u;
  static constexpr DWORD  FILE_FLAG_RANDOM_ACCESS  = 0x10000000u;
  static constexpr DWORD  FILE_FLAG_OVERLAPPED     = 0x40000000u;

  struct OVERLAPPED {
      DWORD Offset = 0;
      DWORD OffsetHigh = 0;
  };
  union LARGE_INTEGER {
      int64_t QuadPart;
  };

  inline HANDLE CreateFileA(const char* path, DWORD, DWORD, void*, DWORD, DWORD, void*) {
      int fd = ::open(path, O_RDONLY);
      return (fd < 0) ? INVALID_HANDLE_VALUE : (HANDLE)fd;
  }
  inline BOOL ReadFile(HANDLE h, void* buf, DWORD len, DWORD* got, OVERLAPPED* ov) {
      if (h == INVALID_HANDLE_VALUE) { if (got) *got = 0; return 0; }
      int fd = (int)h;
      ssize_t total = 0;
      if (ov) {
          off_t off = (off_t)(((uint64_t)ov->OffsetHigh << 32) | (uint64_t)ov->Offset);
          while ((DWORD)total < len) {
              ssize_t n = ::pread(fd, (uint8_t*)buf + total, len - (DWORD)total, off + total);
              if (n <= 0) break;
              total += n;
          }
      } else {
          while ((DWORD)total < len) {
              ssize_t n = ::read(fd, (uint8_t*)buf + total, len - (DWORD)total);
              if (n <= 0) break;
              total += n;
          }
      }
      if (got) *got = (DWORD)total;
      return (total == (ssize_t)len) ? 1 : 0;
  }
  inline BOOL CloseHandle(HANDLE h) {
      if (h != INVALID_HANDLE_VALUE) ::close((int)h);
      return 1;
  }
  inline BOOL GetFileSizeEx(HANDLE h, LARGE_INTEGER* out) {
      struct stat st{};
      if (::fstat((int)h, &st) != 0) return 0;
      out->QuadPart = (int64_t)st.st_size;
      return 1;
  }
  inline int _fseeki64(FILE* f, long long off, int whence) {
      return ::fseeko(f, (off_t)off, whence);
  }
  inline long long _ftelli64(FILE* f) {
      return (long long)::ftello(f);
  }
  inline void* _aligned_malloc(size_t size, size_t alignment) {
      void* p = nullptr;
      if (::posix_memalign(&p, alignment < sizeof(void*) ? sizeof(void*) : alignment, size) != 0) return nullptr;
      return p;
  }
  inline void _aligned_free(void* p) {
      ::free(p);
  }

  namespace yogo {
  inline const uint8_t* yogo_mmap_readonly(const char* path, size_t& out_size) {
      out_size = 0;
      int fd = ::open(path, O_RDONLY);
      if (fd < 0) return nullptr;
      struct stat st{};
      if (::fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); return nullptr; }
      out_size = (size_t)st.st_size;
      void* p = ::mmap(nullptr, out_size, PROT_READ, MAP_PRIVATE, fd, 0);
      ::close(fd);
      return (p == MAP_FAILED) ? nullptr : (const uint8_t*)p;
  }
  inline bool yogo_is_regular_file(const char* path) {
      struct stat st{};
      return (::stat(path, &st) == 0) && S_ISREG(st.st_mode);
  }
  } // namespace yogo
#endif
