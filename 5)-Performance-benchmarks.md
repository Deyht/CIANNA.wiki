
The results on this page are significantly outdated. We plan on defining an explicit benchmark process based on the example scripts and providing a table of observed performance for a subset of systems.  

The main performance-related ideas for CIANNA are:
- On par with other widely adopted ANN frameworks for raw compute performances.
- Takes a significant lead in cases where latency dominates the compute time (very small networks)
- Scale well with batch size on small systems or CPU applications but can be slower than other frameworks for low batch size in training for this type of system.
- Perfectly usable for real-time applications on light systems (e.g YOLO detection plugged on a camera feed at high framerate)


### Light individual system performance:

Some values are given in the [Step by step installation guide](https://github.com/Deyht/CIANNA/wiki/Step-by-step-installation-guide-\(Ubuntu-20.04\)).

### Heavy compute cluster node performance:
**[WARNING: Old master branch values - end of 2020]**

**Node configuration:** bi-Xeon Silver 4214 CPU (2.2GHz) (total 24C/48T), 192 Go RAM, 3 x Tesla V100 (PCIe-32GB).  
**Warning:** CIANNA presently supports solely mono-GPU acceleration (Stay tuned!).

The following benchmark where made using one Tesla V100 GPU, with a batch size of 256 using the following network architectures:
- **LeNet-5+:** [I-28.28, C-8.5, C-16.5, P-2, D-1024d0.5, D-256d0.2, D-10]
- **VGG16 light:** [I-28.28, C-64.5, C-128.3, P-2, C-128.1, C-256.3, C-256.1, C-512.3, P-2, 3x[C-256.1, C-512.3], C-256.1, D-4096d0.5, D-10]
- **Dense MLP:** [I-28.28, 3x[4096d0.4], D-10]

*Note:* every convolutional layer is used with padding that conserves input dimensions.

<img src="images/minerva_bench_lenet5.png" width="420">

<img src="images/minerva_bench_vgg16.png" width="420">

<img src="images/minerva_bench_dense_mlp.png" width="420">



