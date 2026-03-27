**All pages from the wiki have been moved to the new cianna [website](https://cianna.obspm.fr). All new functionalities will be documented there. This wiki page is kept as an archive of CIANNA V-1.0.0 documentation.**

* [Manual installation (recommended)](#manual-installation-recommended)  
  * [Dependencies](#Dependencies)
  * [How to install and compile](#How-to-install-and-compile)
  * [Python interface (optional)](#Python-interface-optional)
* [Dockerfile installer](#Dockerfile-installer)
* [APT install](#APT-install)

&nbsp;

## Manual installation (recommended)

A complete **step-by-step installation guide** for CIANNA and its dependencies on a fresh Ubuntu 20.04 is available [here](https://github.com/Deyht/CIANNA/wiki/Step-by-step-installation-guide-\(Ubuntu-20.04\)).

#### Dependencies

CIANNA is coded in C99 and requires at least a C compiler. Additionally, it supports several computing methods:
- **C_NAIV**: No dependency, straightforward CPU implementation (mainly for pedagogical purposes). Support basic multi-CPU with OpenMP.
- **C_BLAS**: Require [OpenBLAS](https://github.com/xianyi/OpenBLAS), much more optimized multi-CPU implementation. Non-matrix operations can also be multi-threaded with OpenMP. An OpenMP installation for OpenBLAS is advised, **compilation with the USE_OPENMP=1 option**.
- **C_CUDA**: (Recommended) Most efficient implementation relying on Nvidia GPUs. It should work on GPUs from Maxwell to Ada Lovelace / Hopper architecture and can be compiled using CUDA 9.0 to [CUDA 13.0](https://developer.nvidia.com/cuda-downloads), the most recent being recommended.

More details are provided on the [System Requirements](https://github.com/Deyht/CIANNA/wiki/1\)-System-Requirements) wiki page.

*Note: verify that you updated your PATH and LD\_LIBRARY\_PATH with the appropriate elements for OpenBLAS and CUDA before compiling CIANNA.*

#### How to install and compile

1. Clone the git repository

2. Edit the shell script *compile.cp* to update the few paths regarding your system environment
   - Check the various paths (GCC, OpenBLAS, CUDA, ...)

   CUDA Only:
   - Check all the references to **cublas** and **nvcc**
     Edit cuda_arg="...":
     - Update the -arch parameter to fit your GPU architecture (sm_35 and below are not supported)
     - Add -D CUDA_OLD if using CUDA < 11.1
     - Add -D GEN_VOLTA (some Pascal cards, Volta and Turing) or -D GEN_AMPERE (Ampere, Ada Lovelace, Hopper, and Blackwell) for various mixed-precision type support

3. Use the *compile.cp* command with the appropriate arguments to compile the source code.
Each of the following optional arguments adds support for a given compute method
   - CUDA: compile additional CUDA files
   - OPEN_MP: add multi-thread for some operations (for C_NAIV and C_BLAS)
   - BLAS: add OpenBLAS gemm (multi-threaded) operations
   - PY_INTERF: build the Python interface at the end (need modifications described in step 5)

   Multiple arguments can be used simultaneously:
   ```
   ./compile.cp CUDA OPEN_MP BLAS PY_INTERF
   ```
   NB: These parameters ***allow*** the use of specific features; they do not ***enable*** them. For example, one can compile using all the arguments and choose to use CUDA or BLAS at execution time.

4. The previous compilation script creates a *main* executable that trains a simple network to perform MNIST classification (note that it relies on data downloaded by the MNIST Python example script).
The C interface works by editing *src/main.c* and re-compiling with *compile.cp*.

#### Python interface (optional)

5. Build the Python interface

	**Python dependencies:** building the python interface requires to have the *setuptools* package installed. It also requires the Numpy library.

    First, check if any **path or compile option** needs to be adapted for your need in *src/python_module_setup.py* (GCC, CUDA, OpenBLAS, ...).
Then, the interface can be built automatically by adding the PY_INTERF argument to the *compile.cp* command (re-compile with all arguments), or manually by going into the *src* directory and executing:
   ```
   python3 python_module_setup.py build
   ```
   To use the locally built interface, the explicit build path must be given to the Python script (see [example](https://github.com/Deyht/CIANNA/wiki/3\)-How-to-use-(Python-interface))).
   
   To provide system-wide access to the framework (must also be done when using the PY_INTERF option), execute into the *src* directory:
   ```
   sudo python3 python_module_setup.py install
   ```

   The Python interface module has no dependency on *main.c*. Any Python code invoking CIANNA can be written without a new compilation.  

   To remove a system-wide install of CIANNA (e.g., to update to a new version), go to */usr/local/lib/pythonX.X/dist-packages/* (or the corresponding setuptools path for your distro), and delete any CIANNA-related files/directories.

&nbsp;

## Dockerfile installer

We provide different Dockerfiles corresponding to the available compute methods (see [Dependencies](#dependencies)).  

- CPU compute with pre-compiled OpenBLAS (lightest): [cianna-cpu-precompiled-openblas.Dockerfile](https://github.com/Deyht/CIANNA/blob/CIANNA/cianna-cpu-precompiled-openblas.Dockerfile)
- CPU compute with locally-compiled OpenBLAS (medium): [cianna-cpu-local-openblas.Dockerfile](https://github.com/Deyht/CIANNA/blob/CIANNA/cianna-cpu-local-openblas.Dockerfile)
- GPU compute with CUDA (heavy): soon to come


To use these files, you must first install Docker. See [Docker installation](https://docs.docker.com/engine/install/).

To start the installation through one of the Dockerfile, use:

```shell
docker build -f cianna-cpu.Dockerfile -t cianna-cpu-precompiled-openblas:1.0 .
```

To run the installed docker, use:
```shell
docker run -it --init cianna-cpu:1.0
```

&nbsp;

## APT install

We recently added the option to install cianna through APT. It should work for Ubuntu from 20.04 to 24.04, although only minimal testing has been carried out so far. Note that this installation will allow access to CPU NAIV and CPU BLAS compute methods but it does not allow GPU CUDA at the moment.

```shell
sudo add-apt-repository ppa:dcornu/cianna
sudo apt update
sudo apt install cianna-cpu-blas
```

Once installed, you should be able to call "import CIANNA" in your Python scripts.
