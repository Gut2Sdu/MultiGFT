import torch
import os

class Config(object):
    def __init__(self, DB = None):
        self.use_cuda = torch.cuda.is_available()
        self.threads = 1

        if not self.use_cuda:
            self.device = torch.device('cpu')
        else:
            self.device = torch.device('cuda:0')
        
        if DB == "DLPFC_151507_151508":
            self.data_name = 'DLPFC_151507_151508'
            self.ref_folder = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_DLPFC/DLPFC_151507.h5ad"
            self.tar_folder = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_DLPFC/DLPFC_151508.h5ad"
            self.ref_env = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_DLPFC/DLPFC_151507_banksy.h5ad"
            self.tar_env = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_DLPFC/DLPFC_151508_banksy.h5ad"

            self.ref_resolution = "spot"
            self.tar_resolution = "spot"
            self.Domian_labels = "cluster"
            self.tar_labels = True

        elif DB == "RCC_c51_a3":
            self.data_name = 'RCC_c51_a3'
            self.ref_folder = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_RCC/RCC_c51.h5ad"
            self.tar_folder = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_RCC/RCC_a3.h5ad"
            self.ref_env = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_RCC/RCC_c51_banksy.h5ad"
            self.tar_env = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_RCC/RCC_a3_banksy.h5ad"

            self.ref_resolution = "spot"
            self.tar_resolution = "spot"
            self.Domian_labels = "cluster"
            self.tar_labels = True

        elif DB == "ME_1_2":
            self.data_name = 'ME_1_2'
            self.ref_folder = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_ME/ME1.h5ad"
            self.tar_folder = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_ME/ME2.h5ad"
            self.ref_env = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_ME/ME1_banksy.h5ad"
            self.tar_env = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_ME/ME2_banksy.h5ad"

            self.ref_resolution = "cell"
            self.tar_resolution = "cell"
            self.Domian_labels = "cluster"
            self.tar_labels = True

        elif DB == "DLPFC_151669_151507":
            self.data_name = 'DLPFC_151669_151507'
            self.ref_folder = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_DLPFC/DLPFC_151669.h5ad"
            self.tar_folder = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_DLPFC/DLPFC_151507.h5ad"
            self.ref_env = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_DLPFC/DLPFC_151669_banksy.h5ad"
            self.tar_env = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_DLPFC/DLPFC_151507_banksy.h5ad"

            self.ref_resolution = "spot"
            self.tar_resolution = "spot"
            self.Domian_labels = "cluster"
            self.tar_labels = False


        elif DB == "TNBC":
            self.data_name = "TNBC"
            self.DB_list = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_TNBC/"
            self.data_resolution = "spot"
            self.Domian_labels = "cluster"
            self.tar_labels = False

        elif DB == "DLPFC":
            self.data_name = "DLPFC"
            self.DB_list = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_DLPFC/"
            self.data_resolution = "spot"
            self.Domian_labels = "cluster"
            self.tar_labels = True

        elif DB == "CRCLM":
            self.data_name = "CRCLM"
            self.DB_list = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_CRCLM/"
            self.data_resolution = "spot"
            self.Domian_labels = "cluster"
            self.tar_labels = True

        elif DB == "IPF":
            self.data_name = "IPF"
            self.DB_list = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_IPF/"
            self.ref_env_dir = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_IPF/"
            self.tar_env_dir = "/home/chenzhitong/czt/MultiGFT/2-MultiGFT/data/data_IPF/"
            self.ref = "IPF_h"
            self.tar = "IPF_d"
            self.data_resolution = "spot"
            self.Domian_labels = "cluster"
            self.tar_labels = True

