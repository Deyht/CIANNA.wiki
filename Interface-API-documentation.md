This page lists all the functions present in the CIANNA Python interface. Up to date for V-0.9.3.2.  

All these functions are declared in the [src/python_module.c](https://github.com/Deyht/CIANNA/blob/CIANNA_dev/src/python_module.c) file, which should always be the ultimate reference for each sub-version of CIANNA. Default values specified in the API documentation are either set in the Python interface or in the corresponding low-level C function.

***
## Initialization
***

```Python3
CIANNA.init(in_dim, in_nb_ch, out_dim, bias=0.1, b_size=8, comp_meth="C_CUDA", network_id=nb_networks-1,
            dynamic_load=0, mixed_precision="off", inference_only=0, no_logo=0, adv_size=48)
```

* **in_dim: array of int** 
* **in_nb_ch: int**
* **out_dim: int**
* **bias: int, optional**
* **b_size: int, optional**
* **comp_meth: str, optional**
* **network_id: int, optional**
* **dynamic_load: int, optional**
* **mixed_precision: str, optional**
* **inference_only: int, optional**
* **no_logo: int, optional**
* **adv_size: int, optional**

***
## Dataset management
***

```Python3 
CIANNA.create_dataset(dataset, size, input, target, network_id=nb_networks-1, silent=0)
```

* **dataset: str**
* **size: int**
* **input: array of float32**
* **target: array of float32**
* **network_id: int, optional**
* **silent: int, optional**

***

```Python3 
CIANNA.delete_dataset(dataset, network_id=nb_networks-1, silent=0)
```

* **dataset: str**
* **network_id: int, optional**
* **silent: int, optional**

***

```Python3 
CIANNA.swap_data_buffers(dataset, nb_networks-1)
```

* **dataset: str**
* **network_id: int, optional**

***


***

```Python3 

```

***

```Python3 

```

## Fine-tuned activation functions
***

```Python3 
CIANNA.linear(None)
```
* **Return:** A formatted string corresponding to a linear activation that can be used in various layer definition functions.

***

```Python3 
CIANNA.relu(saturation=800.0, leaking=0.05)
```

* **saturation: float, optional**
* **leaking: float, optional**

* **Return:** A formatted string corresponding to a customized leaky-rely activation that can be used in various layer definition functions.

***

```Python3 
CIANNA.logistic(saturation=6.0, beta=1.0)
```

* **saturation: float, optional**
* **beta: float, optional**

* **Return:** A formatted string corresponding to a logistic activation that can be used in various layer definition functions.

***

```Python3 
CIANNA.softmax(None)
```

* **Return:** A formatted string corresponding to a softmax activation that can be used in various layer definition functions.

***

```Python3 
CIANNA.YOLO(None)
```

* **Return:** A formatted string corresponding to a YOLO activation that can be used in various layer definition functions.

***