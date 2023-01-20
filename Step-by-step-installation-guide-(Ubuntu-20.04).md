
The objective of this guide is to thoroughly describe all the steps required to install CIANNA with all the compute methods over a fresh Ubuntu 20.04 LTS install.

*This guide is not a replacement for the [Installation instructions](https://github.com/Deyht/CIANNA/wiki/2\)-Installation-instructions) wiki page, which contains more details on some points and presents the installation process in a more generic way. Please read it first or have it along while following this guide.*

&nbsp;

## System info

For this guide we used a desktop workstation equipped with the following hardware:
* An [AMD Ryzen 9 5900X](https://www.techpowerup.com/cpu-specs/ryzen-9-5900x.c2363) CPU (a 12-core/24-thread)
* An [NVIDIA RTX 3090 FE](https://www.techpowerup.com/gpu-specs/geforce-rtx-3090.c3622) GPU (with 24 GB of GDDR6X-VRAM, gen. Ampere)
* 128 GB of system memory (DDR4 3600 MT/s - CL16)

*We acknowledge that it is already a high-end system that might not represent the usual astrophysicist workstation. It is also still far off a large compute GPU server. Therefore, some information presented in this guide is likely to not match your system, but it should still represent the installation process relatively well.* 

&nbsp;

## Ubuntu installation

We used the latest [Ubuntu 20.04 LTS](https://releases.ubuntu.com/20.04/) image available at the time (ubuntu-20.04.4-desktop-amd64.iso dated from 2022-02-23).

During the installation process, we advise checking the "update during install" and the "installation of third-party software". This will result in a more stable system at first startup with an already installed NVIDIA graphical driver (that can be updated later).


<img src="https://user-images.githubusercontent.com/21009408/159964238-564af9f1-e4c6-411c-840a-dd953381d2fa.png" alt="ubuntu_install" width="60%"/>

At the first system startup (after 1 or 2 min), the Software Updater will prompt to update the system and restart, which is strongly advised.


<img src="https://user-images.githubusercontent.com/21009408/159966363-a9223a49-3ece-40a5-a075-62a980d6b477.png" alt="ubuntu_update" width="50%"/>

After restarting the system we manually check that everything is up to date through the package manager in the console with:

```
sudo apt update
sudo apt upgrade
```
*It might require another reboot if some packages were updated by the commands.*

&nbsp;

## Cloning CIANNA and C_NAIV installation

In order to clone CIANNA we first need to install git, and then use the clone command:

```
sudo apt install git
git clone https://github.com/Deyht/CIANNA
```

The minimum dependency for CIANNA using the C_NAIV compute method is a C compiler (we only tested with gcc, but it would work with other compilers after changing some command parameters in the *compile.cp* script):

```
sudo apt install gcc
```

Before compiling CIANNA using the *compile.cp* script we verify that it is set up with the appropriate path for gcc (here it is the default path, but your mileage may vary, especially if you have several versions of gcc installed). The other paths can be ignored for now as they are not used for the C_NAIV only compilation.

<img src="https://user-images.githubusercontent.com/21009408/159974344-91c34d18-4ac8-4ee8-bcf5-1d59eee3975d.png" alt="compile_gcc" width="60%"/>

Now we can attempt a first simple compilation of CIANNA.

```
./compile.cp
```

This will build an executable called *main*, but it would not work as it. First, we would need to modify the src/main.c source file and replace the C_CUDA compute method in the init function by C_NAIV, and then recompile CIANNA.

&nbsp;

## Python interface compilation

While it is possible to use CIANNA in pure C, the use of the Python interface is strongly advised. The interface takes the form of a library (similar to Keras) allowing the construction and training of custom network architectures by calling CIANNA high-level generic functions. Python can also be very practical for handling datasets in various formats and handing them to the CIANNA interface afterward.

The Python interface depends on the following packages:
```
sudo apt install python3-dev
sudo apt install python3-numpy
sudo apt install python3-distutils python3-distutils-extra
```

*While it is usually easier and safer to install python packages using pip, the library compilation actually requires that NumPy is installed at the system level.*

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

*Note: The exact results provided by the confusion matrix are of relatively low importance here. Just 5 epoch is not enough to guarantee that this network converge and the actual results can vary significantly from one training to another. There is no relation between the compute method in use and the obtained accuracy (at least for the examples presented in this guide). The output result is presented here in order to compare the raw compute performance between the different compute methods. The interesting "compute performance" metrics are "Net. training perf", "Net forward perf", and the detailed performance analysis shown in the last table.*

&nbsp;

## OpenBLAS installation and C_BLAS compilation

The C_NAIV compute method is mainly maintained for pedagogical reasons. In contrast, the C_BLAS compute method aims at providing decent real-world performance on multi-core CPUs by using a matrix formalism. For this, it relies on the combination of the OpenBLAS library for the supported operations and OpenMP directives for the rest. 

While there is an OpenBLAS package manager installation (*libopenblas* and *libopenblas-dev*) that would work with CIANNA, this library strongly benefit from a local compilation in order to add several CPU-specific optimizations. Also, we advise forcing it to use OpenMP (instead of pthreads) so the number of execution threads can be controlled over a single environment variable (it also reduces latency in some cases).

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

Now that the library is compiled we want to deploy it system-wide (optional for use only with CIANNA, but still advised).

```
sudo make install
```

Finally, we need to update the PATH and LD_LIBRARY_PATH environment variables so every program can find OpenBLAS at compile and execution time. One solution for this is to add export command lines in the *.bashrc* file, so the path variables are updated at every terminal startup.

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

As before, the number of threads has to be specified by the environment variable OMP_NUM_THREADS that will be used both by OpenMP and OpenBLAS. (In case you used the package manager installation of OpenBLAS, or have a classic non-OpenMP installation, you have to *also* set the OPENBLAS_NUM_THREADS environment variable).

```
export OMP_NUM_THREADS=12
python3 ex_script.py
```

<img src="https://user-images.githubusercontent.com/21009408/160173876-db04ed26-91d4-40ee-8211-1e5d7f62cbb0.png" alt="blas_result" width="90%"/>

We observe that, on this specific architecture, CIANNA is more than 2x faster with the multi-threaded C_BLAS compute method than with the multi-threaded C_NAIV one. The detailed performance table also shows that the relative time spent for the 2nd convolutional layer is significantly lower than with C_NAIV, confirming that the OpenBLAS library scales better on larger matrix computation.

&nbsp;

## CUDA installation and C_CUDA compilation

While it is possible to obtain decent performance on CPU using CIANNA, only little optimization investments were made in order to get the performances on par with widely adopted frameworks. In contrast, the development of CIANNA is strongly focused on GPU performance using CUDA with the inclusion of a maximum of the latest Machine Learning and Deep Learning optimization and dedicated hardware functionalities.

For this reason, we strongly recommend using CIANNA on a GPU-equipped workstation or server, for which the performances are very similar to other well-known frameworks (or even higher for some specific architectures). Note that CIANNA only supports NVIDIA GPUs at the moment.

**WARNING:** This guide presents one of the possible approaches for a CUDA installation on a desktop system with a single GPU that is also responsible for display. The installation process might differ significantly for systems equipped with both an iGPU and a dGPU (laptops), or for servers with multiple GPUs but not responsible for display.  
**PROCEED WITH THIS GUIDE AT YOU OWN RISK**, knowing that incorrect actions might results in a non-functioning video driver and therefore no graphical environment available to correct it. We strongly recommend a full data backup if you plan to install all of the following on your daily system. Plenty of other documentation can be found online on how to properly install CUDA that might be closer to your actual Hardware and Software environment.

&nbsp;

In order to proceed, one must identify which CUDA version is compatible with its configuration - check it on the [CUDA installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html) and [CUDA compatibility page](https://docs.nvidia.com/deploy/cuda-compatibility/index.html). Various parameters can impact the maximum version you can target, especially if you want to do a local install of CIANNA on a system without admin rights (Linux kernel / OS version, dependency versions, latest Nvidia driver available for your system).

Currently, the latest version of CUDA is 11.6, for which the recommended Linux NVIDIA drivers are 450.80 and later. In our case, we will use the latest 510.54 driver. With this install, CIANNA will be able to make use of GPUs of the following generations: Maxwell, Pascal, Volta, Turing, and Ampere.
While it would be possible to use older Kepler GPUs with older versions of CUDA (CIANNA supports as old as 9.0) we do not provide support for Kepler GPUs in CIANNA. Also, note that the support for Maxwell GPUs will be dropped in the next CUDA version (but it will still be usable with CIANNA using older versions of CUDA).

The first step is then to install the most up-to-date compatible driver for your configuration, which is 510.54 in our case (if your driver is already compatible and you have a working system, it might not be necessary to update the Nvidia driver, but you might leave some performance on the table). We recommend using the Software & Updates tool of Ubuntu in order to avoid conflict and allow automatic driver updates in the future.

<img src="https://user-images.githubusercontent.com/21009408/160180419-94083d29-be55-41f6-b8aa-a3f1f042a69e.png" alt="driver_470" width="60%"/>

In our case, it considers that we already manually installed a driver (namely the 470 driver), which is certainly due to our choice of installing it during the Ubuntu install. Still, we can force the change through the package manager and obtain the same result. After the installation of a graphical driver, it is strongly recommended to reboot the system.

```
sudo apt install nvidia-driver-510
sudo reboot
```

We then verify that the change is operational in the Software & Updates utility.

<img src="https://user-images.githubusercontent.com/21009408/160181243-2af2db3d-4037-4032-8ff2-0848589d3a16.png" alt="driver_510" width="60%"/>

It might also be useful to check that everything is running fine on the GPU level by using the nvidia-smi command that should have been installed with the driver (in the NVML package).

<img src="https://user-images.githubusercontent.com/21009408/160181881-47437112-6c43-4d7e-b86f-dc95522fc6dc.png" alt="nvidia-smi" width="50%"/>

&nbsp;

The next step is to install CUDA itself. While there are some package manager versions for Ubuntu we do not recommend this approach. Instead, we rather use the runfile install directly downloaded from the NVIDIA website. We found this type of install to be more stable in time, and it has the advantage of allowing multiple CUDA installations with different versions on the same system more easily. This is also a suitable way of installing CUDA locally without the need for admin rights on the system (under the condition of the presence of a compatible NVIDIA driver).

The runtime installer for CUDA 11.6 can be downloaded from [this page](https://developer.nvidia.com/cuda-downloads).

<img src="https://user-images.githubusercontent.com/21009408/160183360-a5cfdae2-58a9-4bd6-85cc-a4119855d61b.png" alt="cuda_download" width="70%"/>

The download and launch of the installation script can be done using :

```
cd ~/Downloads
wget https://developer.download.nvidia.com/compute/cuda/11.6.1/local_installers/cuda_11.6.1_510.47.03_linux.run
chmod u+x cuda_11.6.1_510.47.03_linux.run
sudo ./cuda_11.6.1_510.47.03_linux.run
```

**Warning**: the script takes a long time before giving any feedback, it is perfectly normal.  

One of the first messages from the install runtime will certainly be a warning about that a package manager NVIDIA driver installation being found. This warning can just be ignored as this is deliberate in our case and we will prevent the attached driver install from happening.

<img src="https://user-images.githubusercontent.com/21009408/160184336-ad399115-72b6-4eb9-8369-d3c56b4b0749.png" alt="cuda_install_warning" width="50%"/>

The next **important step is to deselect the driver installation** when prompted. The only required component is the CUDA toolkit and all its content. Samples, Demo Suits, and Documentation are all optional and left to your preference.

<img src="https://user-images.githubusercontent.com/21009408/160184759-04bb9e13-5bef-4dd6-b100-33f567060a68.png" alt="cuda_install_prompt" width="50%"/>

As the successful installation message will specify, it is necessary to update both PATH and LD_LIBRARY_PATH for your new CUDA install. As for OpenBLAS we add/update the corresponding lines at the end of the *~/.bashrc* file.

```Shell
export PATH=/usr/local/cuda-11.6/bin:/opt/OpenBLAS/include${PATH:+:${PATH}}
export LD_LIBRARY_PATH=/usr/local/cuda-11.6/lib64:/opt/OpenBLAS/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
```

The terminal must be closed and a new one opened for the changes to take effect.
One can then check its CUDA install by checking if the NVIDIA CUDA compiler is found : 
```
nvcc --version
```

&nbsp;

Now that we have a working CUDA installation, we can compile CIANNA with the C_CUDA compute method. The first step, as before, is to verify the compilation and Python interface installation scripts. But this time there are several parameters to verify.

```
cd CIANNA
gedit compile.cp src/python_module_setup.py &
```

As before the path for the CUDA lib64 location must be specified at l.38. In addition, it is necessary to adapt the global variable CUDA\_THREADS\_PER\_BLOCKS at l.29 to your GPU: the bigger the GPU the highest the value should be, but it should also be low enough to ensure good GPU occupancy for a wider variety of cases. In practice, this variable can be set empirically to maximize performance for your specific GPU / workflow. We found that a value of 256 works well for most of our workflows on this GPU.
Also at l.48, it is necessary to adapt the *arch\_sm* value to fit your specific GPU. Correspondence tables are available online, but the *arch\_sm* value should always be equivalent to the "compute capability" of your specific GPU, which is easier to find. For the RTX 3090 Ampere, the compute capability is 8.6, which corresponds to *-arch=sm\_86*. The other global variable set at compile-time specifies the generation of the GPU in terms of support for Tensor Core usage. Details are provided on the [Installation instructions](https://github.com/Deyht/CIANNA/wiki/2\)-Installation-instructions) and [System requirements](https://github.com/Deyht/CIANNA/wiki/1\)-System-Requirements) pages. For this system the appropriate keyword is GEN\_AMPERE.

<img src="https://user-images.githubusercontent.com/21009408/160189734-b5a429a6-4f58-4497-8a51-16459a1e2c56.png" alt="compile_cuda1" width="80%"/>

The last modification to perform is at l.94 where the NVIDIA CUDA compiler is called, which might require specifying the path (especially if you have multiple versions of CUDA installed). In the present case, it could just be replaced by a direct call to nvcc, as it is recognized system-wide.

<img src="https://user-images.githubusercontent.com/21009408/160192358-f99fe07c-842f-4152-b938-54bd63dc3b9e.png" alt="compile_cuda2" width="70%"/>


For the Python installation script we also need to specify the CUDA\_THREADS\_PER\_BLOCKS value (must be identical to the one in *compile.cp*), and the CUDA paths.

<img src="https://user-images.githubusercontent.com/21009408/160193287-9a64dbcf-e39b-466a-8165-eceb4d963a5f.png" alt="compile_cuda3" width="90%"/>

&nbsp;

Now that everything is set up properly, we can compile CIANNA with all the compute methods activated (we could also just compile it for CUDA).

```
./compile.cp CUDA BLAS OPEN_MP PY_INTERF
```

This time, instead of launching the script directly we will first deploy the complete version of the CIANNA python interface system-wide.

```
cd src/
sudo python3 python_module_setup.py install
cd ..
```

It means that in *ex\_script.py* we can now comment the lines 4 and 5 as the *import CIANNA* command will now work from everywhere as a regular library.  
In order to use the C_CUDA compute method we also need to specify it in the init function in the Python example script, in replacement of C_BLAS or C_NAIV.

<img src="https://user-images.githubusercontent.com/21009408/160195026-683dcb31-62a3-4dce-b225-849a18dbfcb3.png" alt="ex_script_cuda" width="60%"/>

We can finally execute the example script with CUDA acceleration : 

```
python3 ex_script.py
```

<img src="https://user-images.githubusercontent.com/21009408/160195269-b6fe8673-2f20-4006-a8b2-67d420b58561.png" alt="cuda_result" width="90%"/>

We observe that, on this specific architecture, CIANNA is more than 5x faster with the GPU compute method than with the multi-threaded C_BLAS one. However, we are comparing two different hardware this time, which is quite unfair. Still, it would require an already large compute server in order to catch up with the performance of a single RTX 3090.


&nbsp;

Finally, since we are using an Ampere GPU we can test the performance gain of using Mixed Precision with the Tensor Cores enable, which can be controlled by the init function. In practice, the gain will strongly depend on the actual bottleneck of the network (network architecture, programming, memory speed, compute speed, etc ...). On the default ex_scrip architecture, there is almost no gain in using mixed precision with a lower bit count datatype since it is mostly latency-dominated at this point. In order to observe a speedup we change it for a thicker one :

```Python
cnn.conv(f_size=i_ar([5,5]), nb_filters=32, padding=i_ar([2,2]), activation="RELU")
cnn.pool(p_size=i_ar([2,2]), p_type="MAX")
cnn.conv(f_size=i_ar([5,5]), nb_filters=64, padding=i_ar([2,2]), activation="RELU")
cnn.pool(p_size=i_ar([2,2]), p_type="MAX")
cnn.dense(nb_neurons=256, activation="RELU", drop_rate=0.5)
cnn.dense(nb_neurons=128, activation="RELU", drop_rate=0.2)
cnn.dense(nb_neurons=10, activation="SMAX")
``` 

And we then compare the result between FP32C_FP32A : 

<img src="https://user-images.githubusercontent.com/21009408/160196454-7ab0e7cb-2363-4e55-a888-44657c6fac68.png" alt="cuda_result2" width="90%"/>

against BF16C_FP32A : 

<img src="https://user-images.githubusercontent.com/21009408/160196475-65d8f14d-4096-43ff-b41c-c62aca1c2de3.png" alt="cuda_result3" width="90%"/>

With this architecture, the Mixed Precision with Tensor Cores activated provides a 60% performance improvement with the exact same prediction accuracy. This is already very significant, but depending on the workflow the gain might be much better, up to 3-4x times the training speed.
