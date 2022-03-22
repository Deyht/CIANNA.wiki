[Updated for CIANNA_dev branch]

This page provides basic instructions on the use of the CIANNA Python interface. 
_Please note that this does not represent the full capabilities of CIANNA._

This guide follow the example script => [ex_script.py](https://github.com/Deyht/CIANNA/blob/CIANNA_dev/ex_script.py) and provides details on most of the instructions.  
Only copying code portions from this guide is unlikely to result in a working script.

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

### Initializing CIANNA

The first step before calling any interface function is to call
```Python
cnn.init(in_dim=i_ar([28,28]), in_nb_ch=1, out_dim=10, \
		bias=0.1, b_size=24, comp_meth="C_CUDA", dynamic_load=1, mixed_precision="FP32C_FP32A")
```
This function creates some of the useful data structures and set up all the network parameters that will constrain all the dataset and layer structure.
The input dimension, the number of input channel, and the output dimension are mandatory. 
The other parameters are optional (fall back to default values).
   - *bias*: defines the bias value for the input layer
   - *b_size*: defines the batch size.
   - *comp_meth*: states the compute method to use.
CUDA Only:
   - *dynamic_load*: prevents all data to be stored on the GPU VRAM at once.
   - *mixed_precision*: Specify the kind of mixed precision to use:
      - [off, on, FP32C_FP32A, FP16C_FP32A, FP16C_FP16A, BF16C_FP32A, TF32C_FP32A] (see [gpu compatibility](https://github.com/Deyht/CIANNA/wiki/1\)-System-Requirements))

All parameters have default values (*bias=0.1*, *b_size=10*, *comp_meth="C_CUDA", ...*), but they should be changed for optimal training and performance regarding the use case and the available hardware. If no CUDA compatible GPU is available, change *comp_meth* value to *C_BLAS* (or *C_NAIV*).
Detailed information about the other parameters are accessible in the appropriate Wiki pages (..., [requirements](https://github.com/Deyht/CIANNA/wiki/1\)-System-Requirements), [installation](https://github.com/Deyht/CIANNA/wiki/2\)-Installation-instructions)).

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


### Constructing the network

The appropriate input layer is automatically constructed from the dataset creation using the parameters provided in the *init_network* function. Successive layers can then be added in a sequential way (identical layers can be added in a loop).
All layer types follow the same construction and share the maximum number of parameters for simplicity.
Details for each layer parameters are given in the appropriate Wiki page.
The following code example constructs an enhanced version of an LeNet-5, which should be self explanatory:
```Python
cnn.conv(f_size=i_ar([5,5]), nb_filters=8, padding=i_ar([2,2]), activation="RELU")
cnn.pool(p_size=i_ar([2,2]), p_type="MAX")
cnn.conv(f_size=i_ar([5,5]), nb_filters=16, padding=i_ar([2,2]), activation="RELU")
cnn.pool(p_size=i_ar([2,2]), p_type="MAX")
cnn.dense(nb_neurons=256, activation="RELU", drop_rate=0.5)
cnn.dense(nb_neurons=128, activation="RELU", drop_rate=0.2)
cnn.dense(nb_neurons=10, activation="SOFTMAX")
```
**Warning**: This network can already be quite long to train on light systems without a GPU. In such case, it can be lightened by using half the convolutional filters and half the number of neurons on each layer, still achieving ~98.5% accuracy in 10 epochs.

When loading a saved network, this step should be removed as it will automatically re-construct the saved network architecture.

```Python
load_step = 10
if(load_step > 0):
    cnn.load("net_save/net0_s%04d.dat"%(load_step), load_step)
else:
    cnn.conv(...)
    [...]
```

&nbsp;

### Training the network

While it is possible to construct advanced training schemes with CIANNA, most of the time a simple call to the train function should be enough:
```Python
cnn.train(nb_epoch=10, learning_rate=0.0004, momentum=0.9, confmat=1, save_every=0)
```
The only mandatory parameters are the number of epochs and the learning rate.  
For this classification example the *momentum=0.9* parameter is very useful (default value to 0.0). The confmat parameter allows to show the confusion matrix (used for classification only) on the valid dataset at each control step (by default after each epoch). Finally, the *save_every* parameter defines how regularly (frequency in number of epochs) the network weights are saved into the *./net_save* directory.
  
**Warning**: _In its present state, CIANNA sums the batch gradient contributions instead of averaging them. The consequence is that the weight updates scale with the batch size and the overall training dataset size. This is a deliberate design choice that does not have any consequence on training since it only correspond to a linear scaling compared to an averaging. Still, users must be informed that they might have to adapt their learning rate if coming from other frameworks._

&nbsp;

### Performing prediction

Once the network is trained, a forward function can be called to perform prediction on a Test dataset or on any unlabelled dataset.
```Python
cnn.forward()
```
Usually this function does not require any parameter as it uses what was constructed as the "TEST" dataset. In order to perform prediction on unlabelled data they must be stored in the TEST dataset and associated with a target numpy array (that can be only zeros). In this context the displayed "test set error" is irrelevant and does not impact the network inference.
The forward function save its prediction in the *fwd_res/* directory.

&nbsp;

### Dynamic data loading

Dynamic data loading serves different purposes: 
   - Handling very large dataset that can not be loaded at once in the host memory
   - Performing on the fly data-augmentation (without saving all the resulting examples)
   - Concurrently training the network on a batch of data while loading/augmenting the next one

This type of behavior can be achieved using the CIANNA interface through batch dataset buffers that can then "swap" role with the working batch dataset (no memory movement, just pointer update). An easy way to do so is to define an augmentation/loading function that generate the data and update the buffer dataset:

```Python
def data_augm_fct(data_raw, targ_raw, augm_size):
    data_augm, targ_augm = create_augm_batch(data_raw, targ_raw, augm_size)
    cnn.delete_dataset("TRAIN_buf")
    cnn.create_dataset("TRAIN_buf", 20000, data_augm, targ_augm)
    return
```

In practice this function could be any process (data loading, data modification, call to any advanced library, etc) in order to construct new data to train on. It is possible that in a near future CIANNA will contain efficient augmentation routines that could be used at this moment on the host CPU, or on a secondary GPU (for large images).

A concurrent python thread (using threading) can then be executed during the network training on the working batch dataset:

```Python
for k in range(0,20):
    
    t = Thread(target=data_augm_fct(data_train, target_train, 20000))
    t.start()
    
    cnn.train(nb_epoch=2, learning_rate=0.0004, momentum=0.9, confmat=1, save_every=0, silent=1)
    
    t.join()
    	
    cnn.swap_data_buffers("TRAIN")
```
After both the training and data generation are finished the batch dataset can be swapped. This process can be looped in order to achieve complete dynamic data loading. Depending on which process is the slowest it can be useful to train the network on the working batch dataset more than once (but not too much in order to avoid local over-training).

&nbsp;

### Full example code
For the basic script => [ex_script.py](https://github.com/Deyht/CIANNA/blob/CIANNA_dev/ex_script.py)

For the dynamic loading version => [ex_script_dyn_load.py](https://github.com/Deyht/CIANNA/blob/CIANNA_dev/ex_script_dyn_load.py)

&nbsp;

### What is missing here ?

This simple "How to use" example do not cover many of the capabilities of CIANNA, for example:
- Default values for many parameters (Weight initialization, layers bias, normalization, ...)
- Learning rate schedule
- Dynamic data loading in GPU memory
- Host memory footprint reduction
- Prediction probability distribution with dropout
- Mixed Precision / Tensor Core usage
- Specific architecture capabilities (YOLO, GAN, ...)
- ...

Most of these aspects are (or will be covered) in the different pages of the Wiki.
