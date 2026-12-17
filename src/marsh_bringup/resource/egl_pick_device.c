#define _GNU_SOURCE
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>

typedef EGLBoolean (*query_devices_fn)(EGLint, EGLDeviceEXT *, EGLint *);
typedef const char *(*query_device_string_fn)(EGLDeviceEXT, EGLint);
typedef __eglMustCastToProperFunctionPointerType (*get_proc_fn)(const char *);

static get_proc_fn real_get_proc(void) {
  static get_proc_fn fn;
  if (!fn) {
    fn = (get_proc_fn)dlsym(RTLD_NEXT, "eglGetProcAddress");
    if (!fn) {
      void *h = dlopen("libEGL.so.1", RTLD_LAZY | RTLD_GLOBAL);
      if (h) fn = (get_proc_fn)dlsym(h, "eglGetProcAddress");
    }
  }
  return fn;
}

static query_devices_fn real_query_devices(void) {
  static query_devices_fn fn;
  if (!fn) {
    get_proc_fn gp = real_get_proc();
    fn = gp ? (query_devices_fn)gp("eglQueryDevicesEXT") : NULL;
  }
  return fn;
}

EGLBoolean eglQueryDevicesEXT(EGLint max_devices, EGLDeviceEXT *devices, EGLint *num_devices) {
  query_devices_fn real = real_query_devices();
  if (!real) return EGL_FALSE;
  EGLDeviceEXT all[16];
  EGLint n = 0;
  if (!real(16, all, &n) || n <= 0) return real(max_devices, devices, num_devices);
  get_proc_fn gp = real_get_proc();
  query_device_string_fn qs = gp ? (query_device_string_fn)gp("eglQueryDeviceStringEXT") : NULL;
  
  const char *prefs = getenv("MARSH_GPU");
  if (!prefs || !*prefs) prefs = "NVIDIA,Intel";
  if (qs) {
    char buf[256];
    strncpy(buf, prefs, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = 0;
    for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) {
      for (EGLint i = 0; i < n; i++) {
        const char *name = qs(all[i], EGL_RENDERER_EXT);
        const char *node = qs(all[i], EGL_DRM_RENDER_NODE_FILE_EXT);
        int hit = tok[0] == '/' ? (node && strcmp(node, tok) == 0) : (name && strstr(name, tok));
        if (hit) {
          
          if (num_devices) *num_devices = 2;
          for (EGLint k = 0; devices && k < max_devices && k < 2; k++) devices[k] = all[i];
          return EGL_TRUE;
        }
      }
    }
  }
  return real(max_devices, devices, num_devices);  
}

__eglMustCastToProperFunctionPointerType eglGetProcAddress(const char *name) {
  get_proc_fn real = real_get_proc();
  if (name && strcmp(name, "eglQueryDevicesEXT") == 0) return (__eglMustCastToProperFunctionPointerType)eglQueryDevicesEXT;
  return real ? real(name) : NULL;
}
