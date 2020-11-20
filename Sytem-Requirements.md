System Requirements depends on the compute method in use:

### C_NAIV
Should work on any system compatible with a C compiler. Worked on every system i tried.  
Despite the high portability of this method it is very slow and should only be used for very light network architecture, or for pedagogical purposes.

###  C_BLAS
Rely on the OpenBLAS library, hence share the same requirements (check it [here](https://github.com/xianyi/OpenBLAS/)). Recent version of OpenBLAS should support both most recent Intel and AMD (Support for Zen) CPUs and also has a support for ARM based CPUs. Worked flawlessly on every system i tried.
- Consumer grade: i7-3770k,i5-8500, ... several dual and quad core light Intel desktop CPUs 
- Laptop consumer and pro: i7-4700HQ, Xeon E-2176m, ...
- Workstation and server Grade (Mono and Bi-socket): Xeon-E-2620V2, Xeon 4116, Xeon 4214, Xeon 6130, ...

**Note: there is a clear lack of AMD CPU testing, any feedback on these platforms would be greatly appreciated.** 

### C_CUDA
Presently, CIANNA only supports Nvidia GPUs. A longer discussion on the rational behind this choice will be covered here (under construction). It is also use only a single-GPU at a time, mutli-GPU support will come (Stay tuned !). 

First, the minimum CUDA version is set to 10.0 since this is the first version to support Tensor Cores operations (which are present in CIANNA in the form of Mixed Precision). The two main reasons are:
- Supporting both Tensor Cores AND older CUDA version would require version aware programming.
- Versions >=10.0 have been strongly optimized for Deep Learning (CIANNA compiled with CUDA 9.2 is half the speed of 10.1 on a V100 GPU).  

We emphasize that this is solely a software version requirement and that CIANNA can run on a broad variety of Nvidia GPUs.  
I successfully used CIANNA on: GeForce GTX780, Qadro M1200, Quadro P2000 mobile, Quadro RTX5000, Tesla V100, ...

We also observed that CIANNA can be strongly sensitive on the version of CUDA on more recent GPUs. See the example of CUDA 10.1 vs 11.1 on a Tesla V100 [here](https://github.com/Deyht/CIANNA/wiki/Performance-benchmarks). 
If needed, be aware that several versions of CUDA can be installed on the same system as long as the most recent Nvidia driver is installed, recommended for experienced users only (e.g Driver 455.38 can support CUDA 10.0 to 11.1 Update 1).

**Mixed Precision / Tensor core support**

Mixed precision is an approach to Neural Network training where most of the data of the network are stored in FP16 format (with the exception of master weights still stored in FP32) and all computations are made in FP16 with FP32 accumulators. This allows to strongly improve the memory bandwidth and to speed up computations. There is three cases here:
- **Old GPUs:** (Maxwell, Kepler and older) does not support FP16 Compute at all. They are certainly still compatible with CIANNA, but without mixed precision.
- **Middle age GPUs:** (Mainly Pascal and some Maxwell Pro grade): does support FP16 Compute but with very low compute power (Most of the time 1:64 of FP32 performance). However, depending on what is limiting for your neural network architecture it might be possible that the gain in memory bandwidth is stronger, and that CIANNA Mixed Precision is faster anyway (Most of the time the case on my P2000 Mobile). Also, since it uses *roughly* half the GPU memory, some problems become easier to solve on light systems.
- **Recent GPUs:** (Volta, Turing, Ampere) Those have been specialized for Deep Learning and Mixed precision, even with the addition of dedicated **Tensor Cores**. The gain of using CIANNA Mixed Precision with them will often be huge, but it will depend on the GPU Generation (very sensitive to the CUDA version).

**Last thoughts**

Training Deep Neural Networks is a computationally heavy task due to the large number of examples and epoch.  
**But** the Neural Network architecture itself is very computationally efficient, meaning that the performance prediction using a trained network can be really fast. A typical workflow could be to train on server grade systems but then perform the prediction on your local system where managing the data might be much easier.  

It can be useful to note that classical FP32 inference can be performed on a network trained with Mixed-Precision since master weights are stored in FP32.  
Also, GPU performance are strongly affected by the batch size parameter. While the exact value of this parameter can have strong effect during the training process, it is very unlikely that it will change the result when performing prediction. Consequently, one can rise the batch size much higher when performing prediction on lighter system to gain a significant speed-up.

I personally frequently use my laptop P2000 mobile GPU for prediction regardless of where my network was trained.