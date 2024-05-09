import torch
from src.embedding_models.base_emb_model import BaseEmbeddingModel
from src.models.beats.BEATs import BEATs, BEATsConfig
import librosa


class BEATsEmbeddingModel(BaseEmbeddingModel):
    
    def __init__(self, checkpoint_path, sr):
        super().__init__()
        checkpoint = torch.load(checkpoint_path)
        cfg = BEATsConfig(checkpoint['cfg'])
        self.BEATs_model = BEATs(cfg)
        self.BEATs_model.load_state_dict(checkpoint['model'])
        self.BEATs_model.eval()
        self.sr = sr

    def get_embeddings(self, wav_filepath: str) -> torch.tensor:
        with torch.no_grad():
            audio_input_16khz, _ = librosa.load(wav_filepath, sr=self.sr)
            audio_input_16khz = torch.tensor(audio_input_16khz).unsqueeze(dim=0)
            padding_mask = torch.zeros_like(audio_input_16khz).bool()
            representation = self.BEATs_model.extract_features(audio_input_16khz, padding_mask=padding_mask)[0]  # [1, T, F]
            representation = representation.squeeze(dim=0)  # [T, F]
        return representation
