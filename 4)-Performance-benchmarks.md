**[WARNING: Old master branch values]**
### Light individual system performance:

In construction ...

### Heavy compute cluster node performance:

**Node configuration:** bi-Xeon Silver 4214 CPU (2.2GHz) (total 24C/48T), 192 Go RAM, 3 x Tesla V100 (PCIe-32GB).  
**Warning:** CIANNA presently supports solely mono-GPU acceleration (Stay tuned!).

The following benchmark where made using one Tesla V100 GPU, with a batch size of 256 using the following network architectures:
- **LeNet-5+:** [I-28.28, C-8.5, C-16.5, P-2, D-1024d0.5, D-256d0.2, D-10]
- **VGG16 light:** [I-28.28, C-64.5, C-128.3, P-2, C-128.1, C-256.3, C-256.1, C-512.3, P-2, 3x[C-256.1, C-512.3], C-256.1, D-4096d0.5, D-10]
- **Dense MLP:** [I-28.28, 3x[4096d0.4], D-10]

*Note:* every convolutional layer is used with a padding that conserves input dimensions.

<img src="images/minerva_bench_lenet5.png" width="420">

<img src="images/minerva_bench_vgg16.png" width="420">

<img src="images/minerva_bench_dense_mlp.png" width="420">



