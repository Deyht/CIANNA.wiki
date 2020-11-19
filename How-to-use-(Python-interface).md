This page aims at giving instructions on the use of the CIANNA's Python interface for a very simple example.  
_Please note that this does not represent the full capabilities of CIANNA._

### Import CIANNA
Depending of your installation, CIANNA can be imported directly with:
```Python
import CIANNA as cnn
```
of after a path statement:
```Python
import sys
sys.path.insert(0,'/path/to/CIANNA/src/build/lib.linux-x86_64-X.X')
import CIANNA as cnn
```

### Data format
The python interface make use of NumPy arrays. To be interpreted properly they need to be explicitly defined as dtype="float32".
These arrays must be 2D and can be formatted in two different ways.
- The first dimension is the number of objects, and the second one correspond to the size of the flattened input (type *flat=1*)
- The first dimension is the number of objects times the first dimension of an input, and the second dimension is the second dimension of the input (type *flat=0*). In the case of several channels in the input they must be stacked along the first dimension.

Example using our reformatted MNIST (an example image is 28 lines of 28 columns) provided in the CIANNA repo, using the second format:
```Python
data_train = np.loadtxt("mnist_dat/mnist.dat", skiprows=1,max_rows=60000*28,dtype="float32")
...
target_train = np.loadtxt("mnist_dat/mnist.dat", skiprows=(80000*28)+4,max_rows=60000,dtype="float32")
```
From these data, properly formatted C tables can be created by the CIANNA framework using:
```Python
cnn.create_dataset("TRAIN", size=60000, input=data_train, target=target_train, flat=0)
```
The NumPy arrays can be deleted after this point if they are not required anymore in order to save some RAM.  
**Warning:** the CIANNA framework must have been initialized before any call to *create_dataset*!


### Initializing CIANNA

The first step before calling any other interface function is to call
```Python
cnn.init_network(dims=np.array([28,28,1]), out_dim=10)
```
Only the input and out dimensions are mandatory for this function. 
However, many parameters of the network are tuned using this early function since it impact the construction of the datasets and layers.
The two most useful parameters are:
- *b_size* that simply defines the batch size.
- *comp_meth* that states the compute method to use.

Even if these two have default values (*b_size=10* and *comp_meth="C_CUDA"*), you are likely to want to change them. In the case you do not have a CUDA compatible GPU, change *comp_meth* value to *C_BLAS* (or *C_NAIV* if you have no other choice).
Detailed information about the other parameters are accessible in the appropriate Wiki page.


### Constructing the network
The appropriate input layer is automatically constructed from the dataset creation using the parameters provided in the *init_network* function. Successive layers can then be added in a sequential way (identical layers can be added in a loop).
All layer types follow the same construction and share the maximum number of parameters for simplicity.
Details for each layer parameters are given in the appropriate Wiki page.
The following code example constructs an enhanced version of an LeNet-5, and it should be self explanatory:
```Python
cnn.conv_create(f_size=5, nb_filters=8, stride=1, padding=2, activation="RELU")
cnn.pool_create(pool_size=2)
cnn.conv_create(f_size=5, nb_filters=16, stride=1, padding=2, activation="RELU")
cnn.pool_create(pool_size=2)
cnn.dense_create(nb_neurons=1024, activation="RELU", drop_rate=0.5)
cnn.dense_create(nb_neurons=256, activation="RELU", drop_rate=0.2)
cnn.dense_create(nb_neurons=10, activation="SOFTMAX")
```
**Warning**: This network can already be quite long to train on light systems whithout a GPU. In such case, it can be lightened by using half the convolutional filters and half the number of neurons on each layer, still achieving ~98.5% accuracy in 10 epochs.


### Training the network

While it is possible to construct advanced training schemes with CIANNA, most of the time a simple call to the train function should be enough:
```Python
cnn.train_network(nb_epoch=10, learning_rate=0.0002, momentum=0.9, confmat=1, save_each=5)
```
The only mandatory parameters are the number of epochs and the learning rate.  
Still in this example we added the *momentum* parameter since it make a significant difference for this network architecture (default value to 0.0). The confmat parameter allows to show the confusion matrix on the valid dataset at each control step (by default after each epoch), only useful for classification problems. Finally, the *save_each* parameter states how regularly (frequency in number of epochs) the network weights are saved into the *./net_save* directory (must be manually created before CIANNA execution).  
**Warning**: In its present state, CIANNA sums the batch gradient contributions instead of averaging them. The consequence is that the weight updates scale with the batch size and the overall training dataset size. This is a deliberate design choice from us, but users must be informed that they might have to adapt their learning rate if coming from other frameworks.

### Performing prediction

Once the network is trained, a forward function can be called to perform prediction on a Test dataset or on any unlabelled dataset.
```Python
cnn.forward_network()
```
Usually this function does not require any parameter as it uses what was constructed as the "TEST" dataset. Note that if you want to perform predictions on unlabelled data, you still have to provide a target numpy array (that can be only zeros) when creating the "TEST".
The forward function save its prediction in the fwd_res/ directory (must be manually created before CIANNA execution).

### Full example code
Right here => [ex_script.py](https://github.com/Deyht/CIANNA/blob/master/ex_script.py)

### What is missing here ?

This simple "How to use" example do not cover many of the capabilities of CIANNA like:
- Default values for many parameters (Weight initialization, layers bias, normalization, ...)
- Learning rate schedule
- Dynamical data loading in GPU memory
- Host memory footprint reduction
- Pre-formatted binary datasets
- Prediction probability distribution with dropout
- Mixed Precision / Tensor Core usage
- ...
Most of these aspects are (or will be covered) in the different pages of the Wiki.
