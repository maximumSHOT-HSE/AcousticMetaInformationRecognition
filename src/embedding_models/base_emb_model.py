import torch


class BaseEmbeddingModel:
    
    def __init__(self):
        pass
    
    def get_embeddings(self, wav_filepath: str) -> torch.tensor:
        raise NotImplementedError()
