This page lists all the functions present in the CIANNA Python interface. Up to date for V-0.9.3.2.  

All these functions are declared in the [src/python_module.c](https://github.com/Deyht/CIANNA/blob/CIANNA_dev/src/python_module.c) file, which should always be the ultimate reference for each sub-version of CIANNA. Default values specified in the API documentation are either set in the Python interface or in the corresponding low-level C function.

***

```Python3
CIANNA.init(in_dim, in_nb_ch, out_dim, bias=0.1, b_size=8, comp_meth="C_CUDA", network_id=nb_networks,
            dynamic_load=0, mixed_precision="off", inference_only=0, no_logo=0, adv_size=48)
```

* in_dim: array of int 
* in_nb_ch: int
* out_dim: int
* bias: int, optional
* b_size: int, optional
* comp_meth: str, optional
* network_id: int, optional
* dynamic_load: int, optional
* mixed_precision: str, optional
* inference_only: int, optional
* no_logo: int, optional
* adv_size: int, optional

***

```Python3 
CIANNA.create_dataset(dataset, size, input, target, network_id, silent)
```

***

```Python3 

```

***

```Python3 

```

***