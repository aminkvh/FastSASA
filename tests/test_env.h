/* setenv/unsetenv for the native tests, which MSVC's C library lacks. */
#ifndef FASTSASA_TEST_ENV_H
#define FASTSASA_TEST_ENV_H

#include <stdlib.h>

#ifdef _WIN32
#define setenv(name, value, overwrite) _putenv_s((name), (value))
#define unsetenv(name) _putenv_s((name), "")
#endif

#endif
