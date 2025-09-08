import tenseal as ts
import numpy as np
import torch
from args import args_parser

args = args_parser()


class CKKSEncryptor:
    def __init__(self, poly_modulus_degree=8192):
        self.context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=poly_modulus_degree,
            coeff_mod_bit_sizes=[60, 40, 40, 60]
        )
        self.context.global_scale = 2 ** 40
        self.context.generate_galois_keys()

    def encrypt_tensor(self, tensor):
        array = tensor.cpu().numpy().flatten()
        enc_vector = ts.ckks_vector(self.context, array)

        return {
            "shape": tensor.shape,
            "encrypted": enc_vector
        }

    def decrypt_tensor(self, encrypted_data):
        decrypted = encrypted_data["encrypted"].decrypt()
        decrypted_np = np.array(decrypted).reshape(encrypted_data["shape"])

        return torch.from_numpy(decrypted_np).float()

