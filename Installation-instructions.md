## Installation

#### Dependencies

CIANNA is codded in C99 and requires at least a C compiler to be used. Additionally, it supports several compute methods:
- **C_NAIV**: No dependency, very simple CPU implementation (mainly for pedagogical purpose). Support basic multi-CPU with OpenMP.
- **C_BLAS**: Require OpenBLAS, much more optimized multi-CPU implementation. Non-matrix operations can also be multi-threaded with OpenMP. (We recommend an OpenMP installation for OpenBLAS)
- **C_CUDA**: (Recommended) Most efficient implementation relying on Nvidia GPU. Require a recent version of CUDA (At least CUDA 10.0, and latest CUDA 11.1 recommended)

#### How to install and compile

1. Clone the git repository

2. Edit the shell script *compile.cp* to update the few paths regarding your own system
(Check the various paths (GCC, CUDA, OpenBLAS, ...), for CUDA check all the references to cublas and nvcc, also think to update the -arch parameter to fit your GPU architecture)

3. Execute *compile.cp* to compile the source code.
The following arguments can be associated can be used to specify compute methods to compile
   - CUDA 	  : compile additional cuda files
   - OPEN_MP   : add multi-thread for some operations (for C_NAIV and C_BLAS)
   - BLAS 	  : add OpenBLAS gemm (mutli-threaded) operations
   - PY_INTERF : build the Python interface at the end

   Multiple parameters can be used at the same time:
   ```
   ./compile.cp CUDA OPEN_MP BLAS PY_INTERF
   ```
   NB: These parameters ***allow*** the use of specific features, they do not ***enable*** it. For example you can compile with all the parameters and choose to use CUDA or BLAS at execution time.

3. The previous script creates a *main* executable which is by default a simple example performing MNIST classification.
If you choose to work using the C interface you must edit *src/main.c* and recompile using *compile.cp*. (A more convenient C interface is at work.)

#### Optional step

4. You can build a Python interface to use the framework.
First check if any path or compile option need to be adapted for your need in the file *src/python_module_setup.py* (GCC, CUDA, OpenBLAS, ...).
Then, the interface can be build automatically by adding the PY_INTERF argument to the *compile.cp* command, or manually by going into the *src* directory and execute:
   ```
   python3 python_module_setup.py build
   ```
   If you want to provide access to the framework system wide, you can use:
   ```
   sudo python3 python_module_setup.py install
   ```
   If you want to call the locally built interface you must add the path in your Python script (see example).

   The created Python interface module has no dependency with *main.c* and therefore
any code can be written with the interface with no need for new compilation.


