# Differentiable Parameter Learning (dPL) calibration uncertaints
This repository contains the code and data relevant for quantifying differentiable Parameter Learning (dPL) calibration uncertaints. Note that, although all data needed to reproduce our results are included, the input data is often derived from other base datasets. These base datasets are published elsewhere and cannot be duplicated in our repository. Users who want to generate their own inputs are encouraged to download these base datasets themselfs using the references listed below.

The main directory is the *surrogate* directory. This directory contains the code and data for (1) training the deep-learning surrogate model, (2) training the deep-learning transfer models, and (3) evaluating the models. The *example* directory is based on the surrogate directory and contains a subset of the data for testing. The *PCR-GLOBWB* directory contains the simulation data from the process-based hydrological model on which the deep-learning surrogate model is trained. 

## *surrogate* and *example*
There are 9 subdirectories in the *surrogate* and *example* directories: *nn*, *utils*, *prepare*, *setup*, *transform*, *train*, *predict*, *importance*, and *evaluate*. Where the nn and utils directories only contain code, the other directories are a combination of code and input/output data. Data is stored as .zip files and should be unpacked before running the scripts.

### nn
The *nn* directory contains code for the surrogate and transfer model's architecture (i.e. the deep-learning layers in the models) as well as for the transformers used to transform the input's and output's to the model.

### utils
The *utils* directory contains code for processing and loading data as well as for running, training and predicing with the surrogate and transfer model's. Some of the most important code is explained here.

The *run* directory contains code responsible for running models in certain configurations. For example, the *run/SurrogateRunner.py* class first runs the land-surface model and then the routing model with some of the outputs of the land-surface model. The *run/ModuleRunner.py* class actually runs a single model. These runners are modular and can be connected together.

The *train* and *predict* directories contains code that either trains or predicts. They hook on to the runners and do the operations required for training (i.e. calculating the loss and back-propagate) or prediction (i.e. copying data to from the GPU to the CPU and combining the minibatches). Where the runners do not keep any state (i.e. they just run), the trainers and predicters do.

The *data/AMData.py* class is used for loading and storing input and output data arrays in an efficient manner. The *load* directory contains various classes for splitting larger data arrays/tensors into smaller chunks (e.g. sample chunks, sequence chunks, or upstream-to-downstream chunks) when running the model, based on the samplers in the *sample* directory. Note that the load classes also contain the code for reconstructing the the larger array/tensor from the smaller chunks.

### prepare
The *prepare* directory contains data and code for determining the samples (and related information) for training, validation and testing.

### setup
The *setup* directory contains data and code for storing the input and output data for training. The data and code for training the surrogate model is in the *landsurface* and *routing* directories, whereas the data and code for training the transfer model is in the *worldwide*, *subbasins*, and *outflows* directories (depending on the domain). The data and code for the transfer functions are located in the *transfer* directory.

### transform
The *transform* directory contains data and code for transforming the input and output data through normal, square-root or logarithmic standardization. Transformations are stored in so-called transformers (see *nn/functional/ITransformer*).

### train
The *train* directory contains data and code for training the models. Specific training configurations can be found in the *train/utils* directory. Note that the trained models are included.

### predict
The *predict* directory contains data and code for predicting with the trained models. Specific prediction configurations can be found in the *predict/utils* directory. Note that the predicted outputs are included.

### importance
The *importance* directory contains data and code for a feature importance analysis of the trained models.

### evaluate
The *evaluate* directory contains code for evaluating (i.e. printing and plotting) the data, models, and importance. Many of the above mentioned subdirectories each have their own subdirectory in *evaluate* as well: *evaluate/prepare*, *evaluate/setup*, *evaluate/predict*, *evaluate/importance*.

## PCR-GLOBWB

There are 2 subdirectories in the *PCR-GLOBWB* directory: *output/05min_artificial* and *output/05min_synthetic*. Both contain process-based hydrological model simulations: *output/05min_artificial* contains the simulations that were used to train the deep-learning surrogate model, whereas *output/05min_synthetic* contains the simulations used to train the deep-learning transfer models. Each directory is split over 53 domains that together cover the world. The *output/05min_synthetic* is additionally split over the various transfer function forms.

## Base data references

PCR-GLOBWB: Sutanudjaja, E. H., Van Beek, R., Wanders, N., Wada, Y., Bosmans, J. H., Drost, N., ... & Bierkens, M. F. (2018). PCR-GLOBWB 2: a 5 arcmin global hydrological and water resources model. Geoscientific Model Development, 11(6), 2429-2453.

Meteorology: Dee, D. P., Uppala, S., Simmons, A. J., Berrisford, P., Poli, P., Kobayashi, S., ... & Vitart, F. (2011). The ERA‐Interim reanalysis: Configuration and performance of the data assimilation system. Quarterly Journal of the royal meteorological society, 137(656), 553-597.

Elevation: EROS, U. (2020). GTOPO30-Global 1-km digital raster data derived from a variety of sources.

Soil: Poggio, L., De Sousa, L. M., Batjes, N. H., Heuvelink, G., Kempen, B., Ribeiro, E., & Rossiter, D. (2021). SoilGrids 2.0: producing soil information for the globe with quantified spatial uncertainty. Soil, 7(1), 217-240.

Leaf area index: Mao, J., & Yan, B. (2019). Global Monthly Mean Leaf Area Index Climatology, 1981-2015 (Version 1). ORNL Distributed Active Archive Center. https://doi.org/10.3334/ORNLDAAC/1653 Date Accessed: 2026-03-11

Lithology: Gleeson, T., Moosdorf, N., Hartmann, J., & van Beek, L. V. (2014). A glimpse beneath earth's surface: GLobal HYdrogeology MaPS (GLHYMPS) of permeability and porosity. Geophysical Research Letters, 41(11), 3891-3898.

Groundwater: de Graaf, I. D., Sutanudjaja, E. H., Van Beek, L. P. H., & Bierkens, M. F. P. (2015). A high-resolution global-scale groundwater model. Hydrology and Earth System Sciences, 19(2), 823-837.