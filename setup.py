from setuptools import setup
from torch.utils.cpp_extension import CppExtension, BuildExtension

ext = CppExtension(
    name='int32_simd',
    sources=['int32_simd.cpp'],
    extra_compile_args={
        'cxx': [
            '-O3',
            '-march=native',           # or explicitly list AVX-512 flags below
            # '-mavx512f','-mavx512vl','-mavx512bw','-mavx512dq'
        ]
    },
)

setup(
    name='int32_simd',
    ext_modules=[ext],
    cmdclass={'build_ext': BuildExtension},
)