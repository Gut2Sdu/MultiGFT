# MultiGFT
MultiGFT resolves disease state-associated spatial niches across multiple slices through graph fourier transform.<br>

## Installation

### Step1. Clone repository
Clone the MultiGFT repository:
```
git clone https://github.com/your-username/MultiGFT.git
cd MultiGFT
```

### Step2. Create env
Create the environment using the provided configuration file:
```
conda env create -f environment.yml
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
Install the PyTorch Geometric dependencies compatible with PyTorch 2.4.1 and CUDA 12.4:
```
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.4.1+cu124.html
```
Install PyTorch Geometric:
```
pip install torch-geometric==2.5.2
```

## Dataset
* Google Drive:[`Link`](https://drive.google.com/drive/folders/1icD36aDCUqMbg014oWeOWuA0-mFQOg74?usp=drive_link).

## Tutorial
Tutorial 1: Spatial domain label transfer and differential frequency domain analysis.<br>
* Tutorial 1: [`RCC dataset`](https://github.com/Gut2Sdu/MultiGFT/blob/main/tutorial/Tutorial%201.%20Spatial%20domain%20label%20transfer.ipynb).<br>
