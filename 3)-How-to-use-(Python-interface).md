[Updated for CIANNA_dev branch]

This page provides instructions on the use of the CIANNA Python interface for a very simple example.  
_Please note that this does not represent the full capabilities of CIANNA._

### Import CIANNA
Depending on the [installation](https://github.com/Deyht/CIANNA/wiki/2\)-Installation-instructions), CIANNA can be imported directly with:
```Python
import CIANNA as cnn
```
or after a path statement:
```Python
import sys
sys.path.insert(0,'/path/to/CIANNA/src/build/lib.linux-x86_64-X.X')
import CIANNA as cnn
```
&nbsp;

### Data format

The python interface make use of NumPy arrays. To be interpreted properly they need to be explicitly defined as dtype="float32" or as dtype="int" for some parameters.
Simple conversion functions (*f_ar*, *i_ar*) are used in the example script to improve code readability.
The dataset arrays must be flattened as a single line per object using the C data ordering, channels must be dissociated (e.g for a single RGB image the input vector must be made of all the R pixels flattened, then all the G pixels, and finally all the B pixels). For images the dimensions should be ordered as [depth][height][width] with continuous memory on the right index. No bias is required as it is automatically added by the framework based on the value specified in the *init_network* function.

For the example we provide properly formatted files in binary format corresponding to MNIST (an example image is 28x28 pixels), but ascii datafiles would work as well:
```Python
data = np.fromfile("mnist_dat/mnist_input.dat", dtype="float32")
data = np.reshape(data, (80000,28*28))
target = np.fromfile("mnist_dat/mnist_target.dat", dtype="float32")
target = np.reshape(target, (80000,10))
```
Data are then split in Training (60000), Validation (10000) and Test (10000) datasets.

From these data, properly formatted C tables can be created by the CIANNA framework using:
```Python
cnn.create_dataset("TRAIN", size=60000, input=data_train, target=target_train)
cnn.create_dataset("VALID", size=10000, input=data_valid, target=target_valid)
cnn.create_dataset("TEST", size=10000, input=data_test, target=target_test)
```
The NumPy arrays can be deleted after this point if they are not required anymore in order to save some RAM.  
**Warning:** the CIANNA framework must have been initialized before any call to *create_dataset*!

&nbsp;

### Initializing CIANNA

The first step before calling any interface function is to call
```Python
cnn.init_network(dims=i_ar([28,28,1,1]), out_dim=10, \
		bias=0.1, b_size=24, comp_meth="C_CUDA", dynamic_load=1, mixed_precision="FP32C_FP32A")
```
Only the input and out dimensions are mandatory for this function. 
However, many parameters of the network are tuned using this early function due to their impact on the datasets and layers construction.
The most useful parameters are:
   - *b_size*: defines the batch size.
   - *comp_meth*: states the compute method to use.
CUDA Only:
   - *dynamic_load*: prevents all data to be stored on the GPU VRAM at once.
   - *mixed_precision*: Specify the kind of mixed precision to use:
      - [off, on, FP32C_FP32A, FP16C_FP32A, FP16C_FP16A, BF16C_FP32A, TF32C_FP32A] (see [gpu compatibility](https://github.com/Deyht/CIANNA/wiki/1\)-System-Requirements))

All parameters have default values (*b_size=10*, *comp_meth="C_CUDA", ...*), but they should be changed for optimal training and performance regarding the use case and the available hardware. If no CUDA compatible GPU is availbale, change *comp_meth* value to *C_BLAS* (or *C_NAIV*).
Detailed information about the other parameters are accessible in the appropriate Wiki pages (..., [requirements](https://github.com/Deyht/CIANNA/wiki/1\)-System-Requirements), [installation](https://github.com/Deyht/CIANNA/wiki/2\)-Installation-instructions)).

&nbsp;

### Constructing the network

The appropriate input layer is automatically constructed from the dataset creation using the parameters provided in the *init_network* function. Successive layers can then be added in a sequential way (identical layers can be added in a loop).
All layer types follow the same construction and share the maximum number of parameters for simplicity.
Details for each layer parameters are given in the appropriate Wiki page.
The following code example constructs an enhanced version of an LeNet-5, and should be self explanatory:
```Python
cnn.conv_create(f_size=i_ar([5,5,1]), nb_filters=8, stride=i_ar([1,1,1]), padding=i_ar([2,2,0]), activation="RELU")
cnn.pool_create(p_size=i_ar([2,2,1]), p_type="MAX")
cnn.conv_create(f_size=i_ar([5,5,1]), nb_filters=16, stride=i_ar([1,1,1]), padding=i_ar([2,2,0]), activation="RELU")
cnn.pool_create(p_size=i_ar([2,2,1]), p_type="MAX")
cnn.dense_create(nb_neurons=512, activation="RELU", drop_rate=0.5)
cnn.dense_create(nb_neurons=256, activation="RELU", drop_rate=0.2)
cnn.dense_create(nb_neurons=10, activation="SOFTMAX")
```
**Warning**: This network can already be quite long to train on light systems whithout a GPU. In such case, it can be lightened by using half the convolutional filters and half the number of neurons on each layer, still achieving ~98.5% accuracy in 10 epochs.

&nbsp;

### Training the network

While it is possible to construct advanced training schemes with CIANNA, most of the time a simple call to the train function should be enough:
```Python
cnn.train_network(nb_epoch=10, learning_rate=0.0004, momentum=0.9, confmat=1, save_each=10)
```
The only mandatory parameters are the number of epochs and the learning rate.  
Still in this example we added the *momentum* parameter since it make a significant difference for this network architecture (default value to 0.0). The confmat parameter allows to show the confusion matrix on the valid dataset at each control step (by default after each epoch), only useful for classification problems. Finally, the *save_each* parameter states how regularly (frequency in number of epochs) the network weights are saved into the *./net_save* directory (**must be manually created before CIANNA execution**).
  
**Warning**: _In its present state, CIANNA sums the batch gradient contributions instead of averaging them. The consequence is that the weight updates scale with the batch size and the overall training dataset size. This is a deliberate design choice that does not have any consequence on training since it only correspond to a linear scaling compared to an averaging. Still users must be informed that they might have to adapt their learning rate if coming from other frameworks._

&nbsp;

### Performing prediction

Once the network is trained, a forward function can be called to perform prediction on a Test dataset or on any unlabelled dataset.
```Python
cnn.forward_network()
```
Usually this function does not require any parameter as it uses what was constructed as the "TEST" dataset. Note that in order to perform predictions on unlabelled data, it is still required to provide a target numpy array (that can be only zeros) when creating the "TEST" dataset.
The forward function save its prediction in the *fwd_res/* directory (**must be manually created before CIANNA execution**).

&nbsp;

### Full example code
Right here => [ex_script.py](https://github.com/Deyht/CIANNA/blob/CIANNA_dev/ex_script.py)

&nbsp;

### What is missing here ?

This simple "How to use" example do not cover many of the capabilities of CIANNA, for example:
- Default values for many parameters (Weight initialization, layers bias, normalization, ...)
- Learning rate schedule
- Dynamical data loading in CPU/GPU memory
- Host memory footprint reduction
- Pre-formatted binary datasets
- Prediction probability distribution with dropout
- Mixed Precision / Tensor Core usage
- ...

Most of these aspects are (or will be covered) in the different pages of the Wiki.
