[Up to date with V-1.0.0.0 release]  

This page details both software and hardware requirements as they are correlated.  

System Requirements depend on the compute method to be used:

### C_NAIV
Should work on any system compatible with a C compiler. Worked on every system we tried.  
Despite its high portability, this method is very slow and should only be used for very light network architecture or pedagogical purposes. Most of the NAIV functions support multi-threading using OpenMP.


&nbsp;


###  C_BLAS
Rely on the OpenBLAS library, hence sharing the same requirements (check it [here](https://github.com/xianyi/OpenBLAS/)). Most of the non-BLAS functions support multi-threading using OpenMP. We recommend compiling OpenBLAS with the USE_OPENMP=1 flag for the best performance in CIANNA.

Recent OpenBLAS versions should support the most recent Intel, AMD (including Zen), and ARM-based CPUs. It worked flawlessly on every system we tried (non-exhaustive list):
- Consumer-grade: i7-3770k, i5-8500, i7-12700, Ryzen9 5900x (Zen 3), ... several dual and quad-core light Intel desktop CPUs 
- Laptop consumer and pro-grade: i9-12900H, i7-4700HQ, Xeon E-2176m, ...
- Workstation and server-grade (Mono and Bi-socket): Xeon (E-2620V2, 4110, 4116, 4214, 6130, 6444Y, ...)
- Portable device: ARM Snapdragon 888, ...


&nbsp;


### C_CUDA
Presently, CIANNA only supports Nvidia GPUs exclusively through CUDA (we plan on adding a HIP version with no ETA). It also only uses one GPU at a time; multi-GPU support might come at some point (again, no ETA). However, for training, multiple GPUs can be used independently to explore the hyper-parameter space. For inference, the predictions being independent, items can be split on any number of GPUs in parallel. 

The minimum CUDA version is set to 9.0 since this is the first version to support the cuBLAS GemmEX operations (which also explains why Kepler GPU (sm_30 and sm_35) are not supported). We strongly recommend 10+, and the latest is usually the best (currently 12.8). The two main reasons for no older versions are:
- Supporting both Tensor Cores capabilities AND older CUDA versions would require subsequent version-aware programming (already a substantial amount in the CUDA part of CIANNA) due to no guaranteed backward/forward compatibility in CUDA itself and between GPU generations.
- Versions >= 10.0 have been strongly optimized for Deep Learning (CIANNA compiled with CUDA 9.2 is half the speed of 10.1 on a V100 GPU), and it is even worse with older versions.

We emphasize that this is solely a software version requirement. In practice, CIANNA can run on a broad range of Nvidia GPU generations: Maxwell, Volta, Pascal, Turing, Ampere, Ada Lovelace, and Hopper (untested).  
We successfully used CIANNA on a wide variety of GPUs (almost-exhaustive list):  
Quadro M1200, Quadro P2000m, Quadro P40, Quadro RTX 5000, Tesla T4, Tesla P100, Tesla V100, RTX A6000, RTX A5000, RTX 6000 Ada, Titan X, Titan Xp, Titan RTX, RTX 2080, RTX 3090, RTX 4090, ...  
(If you tested CIANNA on other GPUs, please send us some feedback).

*Note that several versions of CUDA can be installed on the same system as long as the most recent Nvidia driver is installed. Recommended for experienced users only.*


&nbsp;


## Mixed Precision / Tensor core support

Mixed precision is an approach where most of the network data are stored in a low bit count data format [TF32 (19-bit), FP16 (16-bit), BF16 (16-bit)] with all computations made in this format but with a higher bit count accumulator when necessary [usually FP32 (32-bit)]. Master weights are generally kept as high precision with a high bit count, but a smaller precision version is used for computation (detailed information on [Nvidia website](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html)). 

Mixed precision **improves the memory bandwidth**, **reduces/halves VRAM usage**, **speeds up computations**, and enables usage of dedicated hardware **Tensor-cores (TC)** for accelerated matrix multiplications. There are presently three main types of Mixed-precision support depending on the GPU architecture generation:
- **Old GPUs:** (Maxwell, and older) do not support anything besides FP32 computing. Maxwell is still compatible with CIANNA but without mixed precision.
- **Middle age GPUs:** (Pascal and some Maxwell Pro grade): do support FP16 computing but with very low performances (usually 1:64 of FP32 TFLOPS). (*Note 1*)
- **GPUs with AI accelerators:** (Volta, Turing, Ampere, Ada Lovelace, Hopper) Those have been specialized for Deep Learning and Mixed precision with the addition of dedicated **Tensor Cores**. The gain of using CIANNA Mixed Precision with them will often be significant, but it will depend on the GPU Generation (also very sensitive to the CUDA version). (*Note 2*)

Detailed CIANNA data type support per generation:
   - Maxwell    (no TC): FP32
   - Pascal     (no TC): FP32, FP16.
   - Volta      (TC-v1): FP32, FP16 with FP16 or FP32 acc.
   - Turing     (TC-v2): FP32, FP16 with FP16 or FP32 acc.
   - Ampere     (TC-v3): FP32, FP16 with FP16 or FP32 acc, BF16 with FP32 acc, TF32 with FP32 acc.
   - Ada/Hopper (TC-v4): FP32, FP16 with FP16 or FP32 acc, BF16 with FP32 acc, TF32 with FP32 acc (available FP8 but unsuported in CIANNA).


CIANNA syntax detail in function *init_network* for argument *mixed_precision*: "*StoreComputeType*C_*AccumulatorType*A".
For the sake of simplicity, two modes are overloaded with "off" and "on" corresponding to "FP32C_FP32A" and "FP16C_FP32A" respectively.  
**Example:** "FP16C_FP32A" to store data in FP16 format and perform FP16 computation with FP32 accumulator. Classical FP32 inference can be performed on a network trained with Mixed-Precision since master weights are stored in FP32. (For best results, it is recommended to train with a low bit type that has the same numerical range as FP32, namely TF32 and BF16).

&nbsp;

*Note 1: For GPUs that have lower compute performances using mixed precision types, depending on what is limiting your neural network throughput, it might be possible that the gain in memory bandwidth is stronger and that CIANNA FP16 Mixed Precision is faster (for example, it is the case on a P2000 Mobile). Also, since it uses *roughly* half the GPU memory, some problems become easier to solve on light systems.*  

*Note 2: When using a recent version of CUDA (>=11.2) and an Ampere GPU, the default math computation for matrix operation will be the automated conversion to TF32 accelerated by the dedicated TC. Using CIANNA, the default CUDA compute is an explicit pedantic FP32 and automated TF32 with TC acceleration is opt-in.*  

*Note 3: Turing generation introduces quantized data types (int8, int4, ...) for TC acceleration, but none of them is available in CIANNA at the moment.*  

*Note 4: Hopper generation introduces the FP8 data type with TC acceleration, which can be used with FP16 or FP32 accumulators. This data type is also available for Ada Lovelace cards using a CUDA version 12.1 Update 1 or later. Unfortunately, they require the use of the cuBLASLt API (CUDA >= 10.1, but there was a critical update in 12.2 Update 2) and are not available with the regular cuBLAS API currently used in CIANNA.*
