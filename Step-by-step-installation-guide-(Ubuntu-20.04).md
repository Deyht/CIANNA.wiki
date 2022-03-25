
The objective of this guide is to thoroughly describe all the steps required to install CIANNA with all the compute methods over a fresh Ubuntu 20.04 LTS install.

*This guide is not a replacement for the [Installation instructions](https://github.com/Deyht/CIANNA/wiki/2\)-Installation-instructions) wiki page, which contains more details on some points and presents the installation process in a more generic way. Please read it first or have it along while following this guide.*

&nbsp;

## System info

For this guide we used a desktop workstation equipped with the following hardware:
* An [AMD Ryzen 9 5900X](https://www.techpowerup.com/cpu-specs/ryzen-9-5900x.c2363) CPU (a 12-core/24-thread)
* An [NVIDIA RTX 3090 FE](https://www.techpowerup.com/gpu-specs/geforce-rtx-3090.c3622) GPU (with 24 GB of GDDR6X-VRAM, gen. Ampere)
* 128 GB of system memory (DDR4 3600 MT/s - CL16)

*We acknowledge that it is already a high-end system that might not represent the usual astrophysicist workstation. It is also still far off a large compute GPU server. Therefore, some information presented in this guide are likely to not match with your system, but it should still represent the installation process relatively well.* 

&nbsp;

## Ubuntu installation

We used the latest [Ubuntu 20.04 LTS](https://releases.ubuntu.com/20.04/) image available at the time (ubuntu-20.04.4-desktop-amd64.iso dated from 2022-02-23).

During the installation process we advise to accept to "update during install" and the "installation of third-party software". This will result in a more stable system at first startup with an already installed NVIDIA graphical driver (that we will manually update later).


<img src="https://user-images.githubusercontent.com/21009408/159964238-564af9f1-e4c6-411c-840a-dd953381d2fa.png" alt="ubuntu_install" width="60%"/>

At the first system startup (after 1 or 2 min), the Software Updater will prompt to update the system and restart, which is strongly advised.


<img src="https://user-images.githubusercontent.com/21009408/159966363-a9223a49-3ece-40a5-a075-62a980d6b477.png" alt="ubuntu_update" width="50%"/>

After restarting the system we manually check that everything is up to date through the package manager in console with:

```
sudo apt update
sudo apt upgrade
```
*It might require an other reboot if some package where updated by the commands.*

&nbsp;

## Cloning CIANNA and C_NAIV installation

In order to clone CIANNA we first need to install git, and then use the clone command:

```
sudo apt install git
git clone https://github.com/Deyht/CIANNA
```

The minimum dependency for CIANNA using the C_NAIV compute method is a C compiler (we only tested with gcc, but it would work with other compiler after changing some command parameters in the *compile.cp* script):

```
sudo apt install gcc
```

Before compiling CIANNA using the *compile.cp* script we verify that it is setup with the appropriate path for gcc (here it is the default path, but your millage may vary, especially if you have several versions of gcc installed). The other paths can be ignored for now as they are not used for the C_NAIV only compilation.

<img src="https://user-images.githubusercontent.com/21009408/159974344-91c34d18-4ac8-4ee8-bcf5-1d59eee3975d.png" alt="compile_gcc" width="60%"/>

Now we can attempt a first basic compilation of CIANNA.

```
./compile.cp
```

This will build an executable called *main*, but it would not work as it. First we would need to modify the src/main.c source file and replace the C_CUDA compute methode in the init function by C_NAIV, and then recompile CIANNA.

&nbsp;

## Python interface compilation

While it is possible to use CIANNA in pure C, the use of the Python interface is strongly advised. The interface take the form of a library (similar to keras) allowing to construct and train custom network architectures by calling CIANNA high level generic functions. Python can also be very handy for handling dataset in various format and hand them to the CIANNA interface afterward.

The Python interface depend on the following packages:
```
sudo apt install python3-numpy
sudo apt install python3-distutils python3-distutils-extra
```

*While it is usually easier and safer to install python packages using pip, the library compilation actually requires that numpy is installed at the system level.*

Now, in order to compile the interface we just need to add the PY_INTERF parameter to the compile command. Also, because even the NAIV compute method support CPU parallelization through OpenMP (that comes with gcc) we can add the corresponding parameter to the compile command (optional).

```
./compile.cp OPEN_MP PY_INTERF
```

&nbsp;

## C_NAIV multi-threaded CPU execution


The next step is to execute the Python example script, but we first need to modify it for use with the C_NAIV compute method.

<img src="https://user-images.githubusercontent.com/21009408/159980010-5273e336-0066-49ae-94a4-a460af3db066.png" alt="ex_script_naiv" width="60%"/>

Then we need to decompress the provided MNIST data archive :

```
tar -xvzf mnist.tar.gz
```

In order to use the multi-threaded capabilities of the C_NAIV compute method, the following environment variable must be defined:

```
export OMP_NUM_THREADS=12
```

For our workstation, 12 is the number of physical cores on the CPU. This information can be obtained using the *lscpu* command.

Finally, we can execute the example script :

```
python3 ex_script.py
```

<img src="https://user-images.githubusercontent.com/21009408/159981488-8f8681ed-eb44-4400-bf1a-a5196d255b25.png" alt="naiv_result" width="90%"/>

*Note: The exact results provided by the confusion matrix are of relatively low importance here. Just 5 epoch is not enough to guaranty that this network converge and the actual results can vary significantly from one training to another. There is no relation between the compute method in use and the obtained accuracy (at least for the examples presented in this guide). The output result is presented here in order to compare the raw compute performance between the different compute methods. The interesting "compute performance" metrics are "Net. training perf", "Net forward perf", and the detailed performance analysis showed in the last table.*

&nbsp;

## OpenBLAS installation and C_BLAS compilation

The C_NAIV compute method is mainly maintained for pedagogical reasons. In contrast the C_BLAS compute method aims at providing decent real world performance on multi-threaded CPU by using a matrix formalism. For this, it relies on the combination of the OpenBLAS library for the supported operations and OpenMP directives for the rest. 

While there is an OpenBLAS packet manager installation (*libopenblas* and *libopenblas-dev*) that would work with CIANNA, this library strongly benefit of a local compilation in order to add several CPU-specific optimizations. Also, we advise to force it to use OpenMP (instead of pthread) so the number of execution threads can be controlled over a single environment variable (it also reduces latency in some cases).

We start by cloning the latest version of OpenBLAS:

```
cd ~/
git clone https://github.com/xianyi/OpenBLAS
```

There are two dependencies required for OpenBLAS to compile :

```
sudo apt install make
sudo apt install gfortran
```

We compile OpenBLAS with the following command :  
*(Note: OpenBLAS is a heavy library to compile, it will take several minutes even on a modern high-end CPU)*

```
cd OpenBLAS
make USE_OPENMP=1
```

Now that the library is compiled we want to deploy it system wide (optional for use only with CIANNA, but still advised).

```
sudo make install
```

Finally we need to update the PATH and LD_LIBRARY_PATH environment variable so every program can find OpenBLAS at compile and execution time. One solution for this is to add export command lines in the *.bashrc* file, so the path variables are updated at every terminal startup.

```
gedit ~/.bashrc &
```

Add the following at the end of the file:

```Sh
export PATH=/opt/OpenBLAS/include${PATH:+:${PATH}}
export LD_LIBRARY_PATH=/opt/OpenBLAS/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
```

We need to **restart the terminal** for this modification to take effect (simply close and open a new one).

Now, in order to compile and run CIANNA with OpenBLAS the corresponding paths must be updated in the compile and python setup scripts:

```
cd CIANNA
gedit compile.cp src/python_module_setup.py &
```

<img src="https://user-images.githubusercontent.com/21009408/160123349-43d94614-7455-4582-90e1-8289d0d847de.png" alt="compile_openblas" width="60%"/>

<img src="https://user-images.githubusercontent.com/21009408/160123952-6f44e0f7-00cc-4d5d-ab03-dcc86dd6cb04.png" alt="python_module_compile_openblas" width="63.7%"/>

The BLAS parameter option can now be added to the compile script execution in order to allow the use of both C_NAIV and C_BLAS compute methods:

```
./compile.cp BLAS OPEN_MP PY_INTERF
```

The C_BLAS compute method is then to specify in *ex_script.py* in place of C_NAIV : 

<img src="https://user-images.githubusercontent.com/21009408/160172686-b64acf46-30ff-4d47-a955-3897aeb8d64f.png" alt="ex_script_blas" width="60%"/>

As before, the number of threads has to be specified by the environment variable OMP_NUM_THREADS that will be used both by OpenMP and OpenBLAS. (In case you used the packet manager installation of OpenBLAS, or have a classic non-OpenMP installation, you have to *also* set the OPENBLAS_NUM_THREADS environment variable).

```
export OMP_NUM_THREADS=12
python3 ex_script.py
```

<img src="https://user-images.githubusercontent.com/21009408/160173876-db04ed26-91d4-40ee-8211-1e5d7f62cbb0.png" alt="blas_result" width="90%"/>

We observe that on this specific architecture CIANNA is more that 2x faster with the multi-threaded C_BLAS compute method than with the multi-threaded C_NAIV one. The detailed performance table also shows that the relative time spent for the 2nd convolutional layer is significantly lower than with C_NAIV, confirming that the OpenBLAS library scales better on larger matrix computation.


## CUDA installation and C_CUDA compilation
