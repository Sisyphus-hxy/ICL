"""Match NVIDIA EGL_CUDA_DEVICE_NV to a CUDA UUID before opening a graphics context."""

import ctypes as C
import os
import subprocess
import sys
import uuid as uuids


def device_index(uuid):
    # EGL and the driver must enumerate the same unmasked ordinals. cuInit does not create a context.
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    return int(
        subprocess.check_output(
            [sys.executable, "-m", "e3.egl", uuid], env=env, text=True
        )
    )


def mapping():
    egl = C.CDLL("libEGL.so.1")
    cuda = C.CDLL("libcuda.so.1")
    if cuda.cuInit(0):
        raise RuntimeError("CUDA device discovery failed")
    egl.eglGetProcAddress.argtypes = [C.c_char_p]
    egl.eglGetProcAddress.restype = C.c_void_p

    def proc(name, ret, *args):
        return C.CFUNCTYPE(ret, *args)(egl.eglGetProcAddress(name))

    devices = (C.c_void_p * 32)()
    count = C.c_int()
    query = proc(
        b"eglQueryDevicesEXT",
        C.c_uint,
        C.c_int,
        C.POINTER(C.c_void_p),
        C.POINTER(C.c_int),
    )
    attr = proc(
        b"eglQueryDeviceAttribEXT",
        C.c_uint,
        C.c_void_p,
        C.c_int,
        C.POINTER(C.c_ssize_t),
    )
    if not query(len(devices), devices, C.byref(count)):
        raise RuntimeError("EGL enumeration failed")
    result = {}
    binary_addr = egl.eglGetProcAddress(b"eglQueryDeviceBinaryEXT")
    if binary_addr:
        binary = C.CFUNCTYPE(
            C.c_uint, C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.POINTER(C.c_int)
        )(binary_addr)
    for i in range(count.value):
        ordinal = C.c_ssize_t()
        if attr(devices[i], 0x323A, C.byref(ordinal)):  # EGL_CUDA_DEVICE_NV
            value = (C.c_ubyte * 16)()
            if cuda.cuDeviceGetUuid(C.byref(value), int(ordinal.value)):
                raise RuntimeError("CUDA UUID lookup failed")
            if binary_addr:
                egl_uuid = (C.c_ubyte * 16)()
                size = C.c_int()
                if (
                    binary(devices[i], 0x335C, 16, egl_uuid, C.byref(size))
                    and size.value == 16
                ):
                    if bytes(egl_uuid) != bytes(value):
                        raise RuntimeError("EGL and CUDA UUID disagree")
            result["GPU-" + str(uuids.UUID(bytes=bytes(value)))] = i
    return result


if __name__ == "__main__":
    if (
        "CUDA_VISIBLE_DEVICES" in os.environ
        or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
    ):
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID")
        env.pop("CUDA_VISIBLE_DEVICES", None)
        os.execve(sys.executable, [sys.executable, "-m", "e3.egl", *sys.argv[1:]], env)
    devices = mapping()
    if sys.argv[1:] == ["--list"]:
        rows = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,pci.bus_id,uuid,name",
                "--format=csv,noheader",
            ],
            text=True,
        )
        for row in rows.splitlines():
            idx, pci, uuid, name = row.split(", ")
            print(idx, pci, uuid, name, devices[uuid], sep=" | ")
    else:
        print(devices[sys.argv[1]])
