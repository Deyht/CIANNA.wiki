[Up to date with V-1.0.0.0 release]

## Main performance-related observations regarding CIANNA:
- On par with other widely adopted frameworks for raw compute performance.
- Takes a significant lead in latency-dominated workload (small networks)
- Scale well with the batch size on small systems or when using the CPU compute method.
- Perfectly usable for real-time applications on light systems (e.g., YOLO detection connected to a camera feed at a high framerate)


## Light individual system performance for all compute methods:

Some values are given in the [Step by step installation guide](https://github.com/Deyht/CIANNA/wiki/Step-by-step-installation-guide-\(Ubuntu-20.04\)).

## Inference performance benchmarks (06/2025)

**Configuration:** Free Google Colab environment from June 2025, using an Nvidia T4 GPU (Turing, 2560 Cuda cores, 16 GB RAM, peak FP32: 8.141 TFLOPS, and FP16: 65.13 TFLOPS). The used versions of each framework are: CIANNA 1.0 (Cuda 12.5), TensorFlow 2.71 (Cuda 12.5), PyTorch 2.6.0 (Cuda 12.4). All networks are evaluated for inference only, but most observations remain valid for training. Network architectures and notebooks are provided at the end of the page. 

![fused_benchmark_comparison_06_25](https://github.com/user-attachments/assets/43e340f9-55e4-457f-8192-73ca4c9f55ec)

**Observations:**
- CIANNA strongly outperforms both TF and Torch for small networks and small batch sizes (latency-dominated regime).
- For large batch sizes (2048 and above), CIANNA with FP32 compute gets slower than TF and Torch, but it remains the fastest with FP16 compute up to a batch size of 2048, where it matches TF's FP16 performance.
- All frameworks scale similarly with the input size.

**Remarks about the benchmark:**
- We acknowledge that the Google Colab environment is far from optimal for benchmarking, as performance can vary significantly with reruns or depending on the time of day. It still offers a relatively reproducible configuration that is easily accessible for anyone to reproduce the benchmark. Each measure corresponds to the maximum performance achieved over multiple runs, accounting for warm-up and variability. All tests were conducted within a relatively short time window to minimize the variability of global load on Colab servers.
- Comparing frameworks is a challenging task, as they operate differently at the lower level. We designed our benchmark based on what can be measured during a typical CIANNA inference and tried to reproduce the same set of operations with TF and Torch. In practice, performance measurement covers the following steps: data transformation into a framework-specific format, data transfer from the CPU to the GPU, and computation time over a fixed-size test dataset. When computing in FP16 mixed precision, we exclude the conversion of the original CPU-hosted dataset to FP16. However, converting to FP16 tensor and moving it from the CPU to the GPU is accounted for in the time measurement. These choices could be discussed, but the current setup should be quite close to real-world inference performance on a large dataset for all frameworks. 
- This benchmark was conducted without any form of JIT/XLA compilation or graph construction. We made this choice for two reasons: i) it is difficult to decouple compilation and graph construction, and since CIANNA does not yet support graphs, it would lead to an unfair comparison; ii) maximising performances with compilation and graphs usually requires much more insights and tinkering with both TF and Torch, when on the other side we test CIANNA only through the high level interface that remains vastly simpler. (For those who might be interested, preliminary tests using compilation and graphs with TF and Torch showed that for small batches, the improvement was not sufficient to get to CIANNA performances. However, for large batches, the improvement is significant up to the point where data movement dominates the execution time. For the deeper darknet19-like architecture, the effect is much more stricking with around 40% speedup for TF, and up to 80% speedup for Torch. 


## Architecture details, and benchmarking scripts
**LeNet-5 like**  
Run on MNIST with input size of 28x28
```python
cnn.conv(f_size=i_ar([5,5]), nb_filters=8 , padding=i_ar([2,2]), activation="RELU")
cnn.pool(p_size=i_ar([2,2]), p_type="MAX")
cnn.conv(f_size=i_ar([5,5]), nb_filters=16, padding=i_ar([2,2]), activation="RELU")
cnn.pool(p_size=i_ar([2,2]), p_type="MAX")
cnn.dense(nb_neurons=256, activation="RELU", drop_rate=0.5)
cnn.dense(nb_neurons=128, activation="RELU", drop_rate=0.2)
cnn.dense(nb_neurons=10, strict_size=1, activation="SMAX")
```



**Darknet-19 like**  
Run on ImageNet with input size of 224x224 or 448x448.
```python
cnn.conv(f_size=i_ar([3,3]), nb_filters=32  , padding=i_ar([1,1]), activation="RELU")
cnn.norm(group_size=4)
cnn.pool(p_size=i_ar([2,2]), p_type="MAX")

cnn.conv(f_size=i_ar([3,3]), nb_filters=64  , padding=i_ar([1,1]), activation="RELU")
cnn.norm(group_size=8)
cnn.pool(p_size=i_ar([2,2]), p_type="MAX")
	
cnn.conv(f_size=i_ar([3,3]), nb_filters=128 , padding=i_ar([1,1]), activation="RELU")
cnn.norm(group_size=8)
cnn.conv(f_size=i_ar([1,1]), nb_filters=64  , padding=i_ar([0,0]), activation="RELU")
cnn.norm(group_size=8)
cnn.conv(f_size=i_ar([3,3]), nb_filters=128 , padding=i_ar([1,1]), activation="RELU")
cnn.norm(group_size=8)
cnn.pool(p_size=i_ar([2,2]), p_type="MAX")
	
cnn.conv(f_size=i_ar([3,3]), nb_filters=256 , padding=i_ar([1,1]), activation="RELU")
cnn.norm(group_size=16)
cnn.conv(f_size=i_ar([1,1]), nb_filters=128 , padding=i_ar([0,0]), activation="RELU")
cnn.norm(group_size=16)
cnn.conv(f_size=i_ar([3,3]), nb_filters=256 , padding=i_ar([1,1]), activation="RELU")
cnn.norm(group_size=16)
cnn.pool(p_size=i_ar([2,2]), p_type="MAX")
	
cnn.conv(f_size=i_ar([3,3]), nb_filters=512 , padding=i_ar([1,1]), activation="RELU")
cnn.norm(group_size=16)
cnn.conv(f_size=i_ar([1,1]), nb_filters=256 , padding=i_ar([0,0]), activation="RELU")
cnn.norm(group_size=16)
cnn.conv(f_size=i_ar([3,3]), nb_filters=512 , padding=i_ar([1,1]), activation="RELU")
cnn.norm(group_size=16)
cnn.conv(f_size=i_ar([1,1]), nb_filters=256 , padding=i_ar([0,0]), activation="RELU")
cnn.norm(group_size=16)
cnn.conv(f_size=i_ar([3,3]), nb_filters=512 , padding=i_ar([1,1]), activation="RELU")
cnn.norm(group_size=16)
cnn.pool(p_size=i_ar([2,2]), p_type="MAX")
	
cnn.conv(f_size=i_ar([3,3]), nb_filters=1024, padding=i_ar([1,1]), activation="RELU")
cnn.norm(group_size=32)
cnn.conv(f_size=i_ar([1,1]), nb_filters=512 , padding=i_ar([0,0]), activation="RELU")
cnn.norm(group_size=16)
cnn.conv(f_size=i_ar([3,3]), nb_filters=1024, padding=i_ar([1,1]), activation="RELU")
cnn.norm(group_size=32)
cnn.conv(f_size=i_ar([1,1]), nb_filters=512 , padding=i_ar([0,0]), activation="RELU")
cnn.norm(group_size=16)
cnn.conv(f_size=i_ar([3,3]), nb_filters=1024, padding=i_ar([1,1]), activation="RELU")
cnn.norm(group_size=32)
cnn.conv(f_size=i_ar([1,1]), nb_filters=nb_class , padding=i_ar([0,0]), activation="LIN")
cnn.pool(p_size=i_ar([1,1]), p_type="AVG", p_global=1, activation="SMAX")
```


