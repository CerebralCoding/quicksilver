// Quicksilver Umbrella Versioned C ABI (`libquicksilver`).
//
// Single entry-point header for C, C++, Swift, Python, and other FFI consumers.
// Includes both the modular GPU backend loader ABI (`quicksilver_backend.h`) and
// the runtime extensions & custom-op plugin registry ABI (`quicksilver_ext.h`).

#ifndef QUICKSILVER_H
#define QUICKSILVER_H

#include <stdint.h>

#define QUICKSILVER_VERSION_MAJOR 0
#define QUICKSILVER_VERSION_MINOR 1
#define QUICKSILVER_VERSION_PATCH 0
#define QUICKSILVER_ABI_VERSION 1u
#define QUICKSILVER_VERSION_STRING "0.1.0"

#include "quicksilver_backend.h"
#include "quicksilver_ext.h"

#ifdef __cplusplus
extern "C" {
#endif

// Runtime C ABI version and semantic version string.
uint32_t qs_abi_version(void);
const char* qs_version_string(void);

#ifdef __cplusplus
}
#endif

#endif // QUICKSILVER_H
