"""Ejecuta ONNX mediante la API C de la biblioteca incluida en la APK."""
import ctypes as C
import json
import os
from pathlib import Path
from threading import local

import numpy as np


Void = C.c_void_p
Size = C.c_size_t
Int = C.c_int
Text = C.c_char_p
Ptr = C.POINTER
Ref = C.byref
PathText = C.c_wchar_p if os.name == "nt" else Text

runtime = None
diagnostic = local()


def trace(*args):
    if getattr(diagnostic, "enabled", False):
        print("BRAILLE19", *args, flush=True)


class Runtime:
    def __init__(self, library, models, threads):
        self.library = C.CDLL(library)
        self.threads = threads
        access = self.library.OrtGetApiBase
        access.restype = Ptr(Void)
        access.argtypes = []
        get_api = C.CFUNCTYPE(Ptr(Void), C.c_uint32)(access()[0])
        contract = json.loads((models / "ort_api.json").read_text(encoding="utf-8"))
        self.table = get_api(contract["version"])
        self.slots = contract["funciones"]
        self.functions = {}
        if not self.table:
            raise RuntimeError("Falta la versión de ONNX Runtime de Braille Scan")
        self.env = Void()
        self.call("CreateEnv", (Int, Text, Ptr(Void)), 3, b"BrailleScan", Ref(self.env))
        self.memory = Void()
        self.call("CreateCpuMemoryInfo", (Int, Int, Ptr(Void)), 0, 0, Ref(self.memory))

    def bind(self, name, returned, types):
        if name not in self.functions:
            function = C.CFUNCTYPE(returned, *types)(self.table[self.slots[name]])
            self.functions[name] = function
        return self.functions[name]

    def call(self, name, types, *args):
        status = self.bind(name, Void, types)(*args)
        if status:
            message = self.bind("GetErrorMessage", Text, (Void,))(status)
            self.release("Status", status)
            raise RuntimeError(f"{name}: {message.decode('utf-8', errors='replace')}")

    def release(self, kind, ptr):
        if ptr:
            self.bind("Release" + kind, None, (Void,))(ptr)


def configure(library, models, threads):
    global runtime
    runtime = Runtime(library, Path(models), threads)


class Session:
    def __init__(self, filename, source="entrada", target="salida", fixed_shape=False):
        self.runtime = runtime
        self.name = Path(filename).name
        self.source = (Text * 1)(source.encode())
        self.target = (Text * 1)(target.encode())
        self.session = Void()
        ort = self.runtime
        options = Void()
        ort.call("CreateSessionOptions", (Ptr(Void),), Ref(options))
        try:
            ort.call("SetIntraOpNumThreads", (Void, Int), options, ort.threads)
            ort.call("SetSessionGraphOptimizationLevel", (Void, Int), options, 99)
            if not fixed_shape:
                ort.call("DisableCpuMemArena", (Void,), options)
                ort.call("DisableMemPattern", (Void,), options)
            ort.call("AddSessionConfigEntry", (Void, Text, Text), options, b"session.intra_op.allow_spinning", b"0")
            path = str(filename) if os.name == "nt" else os.fsencode(filename)
            trace("crea", self.name)
            ort.call("CreateSession", (Void, PathText, Void, Ptr(Void)), ort.env, path, options, Ref(self.session))
            trace("creado", self.name)
        finally:
            ort.release("SessionOptions", options)

    def close(self):
        self.runtime.release("Session", self.session)
        self.session = Void()

    def __call__(self, array):
        ort = self.runtime
        array = np.ascontiguousarray(array)
        kind = {np.dtype(np.float32): 1, np.dtype(np.uint8): 2}[array.dtype]
        shape = (C.c_int64 * array.ndim)(*array.shape)
        input_value = Void()
        output = (Void * 1)()
        try:
            trace("evalúa", self.name, array.shape)
            ort.call("CreateTensorWithDataAsOrtValue",
                     (Void, Void, Size, Ptr(C.c_int64), Size, Int, Ptr(Void)),
                     ort.memory, array.ctypes.data, array.nbytes, shape, array.ndim, kind, Ref(input_value))
            values = (Void * 1)(input_value.value)
            ort.call("Run", (Void, Void, Ptr(Text), Ptr(Void), Size, Ptr(Text), Size, Ptr(Void)),
                     self.session, None, self.source, values, 1, self.target, 1, output)
            result = self.read_output(output[0])
            trace("evaluado", self.name, result.shape)
            return result
        finally:
            ort.release("Value", output[0])
            ort.release("Value", input_value)

    def read_output(self, value):
        ort = self.runtime
        info = Void()
        ort.call("GetTensorTypeAndShape", (Void, Ptr(Void)), value, Ref(info))
        try:
            rank = Size()
            ort.call("GetDimensionsCount", (Void, Ptr(Size)), info, Ref(rank))
            shape = (C.c_int64 * rank.value)()
            ort.call("GetDimensions", (Void, Ptr(C.c_int64), Size), info, shape, rank)
            dtype = Int()
            ort.call("GetTensorElementType", (Void, Ptr(Int)), info, Ref(dtype))
            if dtype.value != 1:
                raise RuntimeError("El modelo devolvió un tipo de datos inesperado")
            data = Ptr(C.c_float)()
            ort.call("GetTensorMutableData", (Void, Ptr(Void)), value, C.cast(Ref(data), Ptr(Void)))
            return np.ctypeslib.as_array(data, shape=(int(np.prod(shape)),)).reshape(tuple(shape)).copy()
        finally:
            ort.release("TensorTypeAndShapeInfo", info)
