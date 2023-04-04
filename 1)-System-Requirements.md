[Updated for CIANNA_dev branch] System Requirements depend on the compute method in use:

### C_NAIV
Should work on any system compatible with a C compiler. Worked on every system we tried.  
Despite the high portability of this method, it is very slow and should only be used for very light network architecture or for pedagogical purposes. Most of the NAIV functions support multi-threading using OpenMP.


&nbsp;


###  C_BLAS
Rely on the OpenBLAS library, hence sharing the same requirements (check it [here](https://github.com/xianyi/OpenBLAS/)). Most of the non-BLAS functions support multi-threading using OpenMP. We recommend compiling OpenBLAS with the USE_OPENMP=1 flag for the best performance in CIANNA.

Recent versions of OpenBLAS should support both the most recent Intel and AMD (including Zen) CPUs and also have support for ARM-based CPUs. Worked flawlessly on every system we tried:
- Consumer-grade: i7-3770k, i5-8500, Ryzen9 5900x (Zen 3), ... several dual and quad-core light Intel desktop CPUs 
- Laptop consumer and pro-grade: i7-4700HQ, Xeon E-2176m, ...
- Workstation and server-grade (Mono and Bi-socket): Xeon (E-2620V2, 4110, 4116, 4214, 6130, ...)
- Portable device: ARM Snapdragon 888, ...


&nbsp;


### C_CUDA
Presently, CIANNA only supports Nvidia GPUs exclusively through CUDA (an OpenACC and/or OpenCL support might come at some point, with no ETA). It also only uses a single GPU at a time, multi-GPU support will come in a near future (no ETA). 

The minimum CUDA version is set to 9.0 (Strongly recommend 10+, and the latest 12.0 is the best) since this is the first version to support the cuBLAS GemmEX operations (which is the same reason why Kepler GPU (sm_30 and sm_35) are not supported). The two main reasons for no older versions are:
- Supporting both Tensor Cores capabilities AND older CUDA versions would require subsequent version-aware programming (already a substantial amount in the CUDA part of CIANNA) due to no guaranteed backward/forward compatibility in CUDA itself and between GPU generations.
- Versions >= 10.0 have been strongly optimized for Deep Learning (CIANNA compiled with CUDA 9.2 is half the speed of 10.1 on a V100 GPU), and it would be even worse with older versions.

We emphasize that this is solely a software version requirement and that CIANNA can run on a broad variety of Nvidia GPUs (Maxwell, Volta, Pascal, Turing, Ampere).  
We successfully used CIANNA on a wide variety of GPUs (almost-exhaustive list):  
Quadro M1200, Quadro P2000m, Quadro P40, Quadro RTX 5000, Tesla T4, Tesla P100, Tesla V100, RTX A6000, RTX A5000, Titan X, Titan Xp, Titan RTX, RTX 2080, RTX 3090, RTX 4090, ...  
(If you tested CIANNA on other GPUs, we would be happy to get feedback)

We also observed that CIANNA can be strongly sensitive to the used CUDA version on more recent GPUs. See the example of CUDA 10.1 vs 11.1 on a Tesla V100 [here](https://github.com/Deyht/CIANNA/wiki/4\)-Performance-benchmarks). 
If needed, be aware that several versions of CUDA can be installed on the same system as long as the most recent Nvidia driver is installed, recommended for experienced users only (e.g Driver 450.80 [Linux] can support up to CUDA 11.6 Update 1).


&nbsp;


**Mixed Precision / Tensor core support**
[will be moved to a dedicated Wiki page]

Mixed precision is an approach to Neural Network training where most of the network data are stored in a low bit count data format [TF32 (19-bit), FP16 (16-bit), BF16 (16-bit)] with all computations made in this format but with a higher bit count [usually FP32 (32-bit)] accumulators. Master weights are usually kept as high precision, but a smaller precision version is used for computation (detailed information on [Nvidia website](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html). 

This allows to strongly **improve the memory bandwidth**, **reduce/halve VRAM usage**, **speed up computations** and use dedicated hardware **Tensor-cores (TC)** for low precision matrix multiplications. There are presently three types of Mixed-precision support depending on the GPU architecture generation:
- **Old GPUs:** (Maxwell, and older) do not support anything other than FP32 compute. Maxwell is still compatible with CIANNA but without mixed precision.
- **Middle age GPUs:** (Pascal and some Maxwell Pro grade): do support FP16 compute but with very low computing performance (usually 1:64 of FP32 TFLOPS). (*Note 1*)
- **GPUs with AI accelerators:** (Volta, Turing, Ampere) Those have been specialized for Deep Learning and Mixed precision with the addition of dedicated **Tensor Cores**. The gain of using CIANNA Mixed Precision with them will often be huge, but it will depend on the GPU Generation (also very sensitive to the CUDA version). (*Note 2*)

Detailed CIANNA data type support per generation:
   - Maxwell (no TC): FP32
   - Pascal  (no TC): FP32, FP16.
   - Volta   (TC-v1): FP32, FP16 with FP16 or FP32 acc.
   - Turing  (TC-v2): FP32, FP16 with FP16 or FP32 acc.
   - Ampere  (TC-v3): FP32, FP16 with FP16 or FP32 acc, BF16 with FP32 acc, TF32 with FP32 acc.

CIANNA syntax detail in function *init_network* for argument *mixed_precision*: "*StoreComputeType*C_*AccumulatorType*A".
For the sake of simplicity, two modes are overloaded with "off" and "on" corresponding to "FP32C_FP32A" and "FP16C_FP32A" respectively.  
**Example:** "FP16C_FP32A" to store data in FP16 format and perform FP16 computation with FP32 accumulator.

&nbsp;

*Note 1: Depending on what is limiting your neural network throughput, it might be possible that the gain in memory bandwidth is stronger and that CIANNA FP16 Mixed Precision is faster (for example, it is the case on a P2000 Mobile). Also, since it uses *roughly* half the GPU memory, some problems become easier to solve on light systems.*

*Note 2: When using a recent version of CUDA (>=11.2) and an Ampere GPU, the default math computation for matrix operation will be the automated conversion to TF32 accelerated by the dedicated TC. Using CIANNA the default CUDA compute is an explicit pedantic FP32, and automated TF32 with TC acceleration is opt-in.*

*Note 3: Turing generation introduces quantized data types (int8, int4, ...) for TC acceleration, but none of them is supported by CIANNA.*

&nbsp;


**Last thoughts**

Training Deep Neural Networks is a computationally heavy task due to the numerous examples and epochs that are usually required.  
**But** the Neural Network architecture itself is very computationally efficient, meaning that the performance prediction using a trained network can be really fast. A typical workflow could be to train on server-grade systems but then perform the prediction on a local system where managing the data might be much easier.  

Note that classical FP32 inference can be performed on a network trained with Mixed-Precision since master weights are stored in FP32. (For best results, it is recommended to train with a low bit type that has the same numerical range as FP32, namely TF32 and BF16).
Also, GPU performances are strongly affected by the batch size parameter. While the exact value of this parameter can have substantial effects during the training process, it is very unlikely to change the result when performing prediction. Consequently, one can increase the batch size much higher when performing prediction on lighter systems to gain a significant speed-up.