# MultiGFT
MultiGFT resolves disease state-associated spatial niches across multiple slices through graph fourier transform.<br>

## Installation

### Step1. Clone repository
Clone the MultiGFT repository:
```
git clone https://github.com/Gut2Sdu/MultiGFT.git
cd MultiGFT
```

### Step2. Create env
Create the environment using the provided configuration file:
```
conda create -n MultiGFT python=3.8
```
Activate the environment:
```
conda activate MultiGFT
```

### Step3. Install pytorch
Install PyTorch with CUDA support (Example: PyTorch 2.4.1 with CUDA 12.4 ):
```
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu124
```
Install the PyTorch Geometric dependencies (Example: compatible with PyTorch 2.4.1 and CUDA 12.4):
```
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.4.1+cu124.html
```
Install PyTorch Geometric:
```
pip install torch-geometric==2.5.2
```

### Step4. Install additional dependencies
Install environment.yml:
```
conda env update -n MultiGFT -f environment.yml
```

## Dataset
* Google Drive:[`Link`](https://drive.google.com/drive/folders/1icD36aDCUqMbg014oWeOWuA0-mFQOg74?usp=drive_link).

## Tutorial
Tutorial 1: Spatial domain label transfer and novel domain identification.<br>
* Tutorial 1: [`DLPFC dataset`](https://github.com/Gut2Sdu/MultiGFT/blob/main/tutorial/Tutorial%201.%20Spatial%20domain%20label%20transfer%20and%20novel%20domain%20identification.ipynb).<br>

Tutorial 2: Spatial domain label transfer and differential frequency domain analysis.<br>
* Tutorial 2: [`RCC dataset`](https://github.com/Gut2Sdu/MultiGFT/blob/main/tutorial/Tutorial%202.%20Spatial%20domain%20label%20transfer%20and%20differential%20frequency%20domain%20analysis.ipynb).<br>

Tutorial 3: Reference based spatial domain-phenotype association analysis.<br>
* Tutorial 3: [`IPF dataset`](https://github.com/Gut2Sdu/MultiGFT/blob/main/tutorial/Tutorial3.%20Reference%20based%20spatial%20domain-phenotype%20association%20analysis.py).<br>

Tutorial 4: Reference free spatial domain-phenotype association analysis.<br>
* Tutorial 4: [`TNBC dataset`](https://github.com/Gut2Sdu/MultiGFT/blob/main/tutorial/Tutorial4.%20Reference%20free%20spatial%20domain-phenotype%20association%20analysis.py).<br>

