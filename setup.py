from __future__ import annotations

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup


def _make_extensions() -> list[Extension]:
    """Cython extension modules for SMartini."""
    # Build with OpenMP if the compiler supports it (Linux gcc/clang).
    # If OpenMP isn't available, remove "-fopenmp" or adjust for your toolchain.
    return [
        Extension(
            name="smartini.optimization_cy",
            sources=["smartini/optimization_cy.pyx"],
            include_dirs=[numpy.get_include()],
            extra_compile_args=["-O3", "-ffast-math", "-ftree-vectorize", "-fopenmp"],
            extra_link_args=["-fopenmp"],
        ),
        Extension(
            name="smartini.ligpar_cy",
            sources=["smartini/ligpar_cy.pyx"],
            include_dirs=[numpy.get_include()],
            extra_compile_args=["-O3", "-ffast-math", "-ftree-vectorize", "-fopenmp"],
            extra_link_args=["-fopenmp"],
        ),
    ]


setup(
    ext_modules=cythonize(
        _make_extensions(),
        compiler_directives={"language_level": "3"},
    ),
)
