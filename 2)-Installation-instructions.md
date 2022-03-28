[Updated for CIANNA_dev branch] 

A full step-by-step installation guide of CIANNA and its dependencies from a fresh Ubuntu 20.04 is accessible here.

#### Dependencies

CIANNA is codded in C99 and requires at least a C compiler to be used. Additionally, it supports several compute methods:
- **C_NAIV**: No dependency, very simple CPU implementation (mainly for pedagogical purpose). Support basic multi-CPU with OpenMP.
- **C_BLAS**: Require [OpenBLAS](https://github.com/xianyi/OpenBLAS), much more optimized multi-CPU implementation. Non-matrix operations can also be multi-threaded with OpenMP. An OpenMP installation for OpenBLAS is advised, **compilation with the USE_OPENMP=1 option**.
- **C_CUDA**: (Recommended) Most efficient implementation relying on Nvidia GPUs. It should work on GPUs from Maxwell to Ampere architecture, and can be compiled using CUDA 9.0 to [CUDA 11.6](https://developer.nvidia.com/cuda-downloads), most recent being recommended.

More details are provided on the [System Requirements](https://github.com/Deyht/CIANNA/wiki/1\)-System-Requirements) wiki page.

*Note: verify that you updated your PATH and LD\_LIBRARY\_PATH with the appropriate elements for OpenBLAS and CUDA before compiling CIANNA.*

#### How to install and compile

1. Clone the git repository

2. Edit the shell script *compile.cp* to update the few paths regarding your own system
   - Check the various paths (GCC, OpenBLAS, CUDA, ...)

   CUDA Only:
   - Check all the references to cublas and nvcc

     Edit cuda_arg="...":
     - Update the -arch parameter to fit your GPU architecture (sm_35 and bellow are not supported)
     - Add -D CUDA_OLD if using CUDA < 11.1
     - Add -D GEN_VOLTA (Volta, Pascal, Turing) or -D GEN_AMPERE (Ampere only) for various mixed precision type support)

3. Execute *compile.cp* to compile the source code.
Each of the following optional argument adds support for a given compute methode
   - CUDA 	   : compile additional cuda files
   - OPEN_MP   : add multi-thread for some operations (for C_NAIV and C_BLAS)
   - BLAS 	   : add OpenBLAS gemm (mutli-threaded) operations
   - PY_INTERF : build the Python interface at the end

   Multiple parameters can be used at the same time:
   ```
   ./compile.cp CUDA OPEN_MP BLAS PY_INTERF
   ```
   NB: These parameters ***allow*** the use of specific features, they do not ***enable*** it. For example: one can compile with all the parameters and choose to use CUDA or BLAS at execution time.

4. The previous compilation script creates a *main* executable which is a simple example performing MNIST classification by default.
The C interface works by editing *src/main.c* and recompile using *compile.cp*. (A more convenient C interface is at work.)

#### Optional step

5. Build the Python interface

    **Python dependencies :** building the python interface requires to have *distutils* and *distutils-extra* packages installed. It also requires the numpy library.

    First, check if any **path or compile option** need to be adapted for your need in *src/python_module_setup.py* (GCC, CUDA, OpenBLAS, ...).
Then, the interface can be build automatically by adding the PY_INTERF argument to the *compile.cp* command (re-compile with all arguments), or manually by going into the *src* directory and execute:
   ```
   python3 python_module_setup.py build
   ```
   To use the locally built interface the explicit build path must be given to the Python script (see [example](https://github.com/Deyht/CIANNA/wiki/3\)-How-to-use-(Python-interface))).
   
   To provide system-wide access to the framework (must also be done when using the PY_INTERF option), execute into the *src* directory:
   ```
   sudo python3 python_module_setup.py install
   ```

   The created Python interface module has no dependency with *main.c*. Any Python code invoking CIANNA can be written with no need for a new compilation.



