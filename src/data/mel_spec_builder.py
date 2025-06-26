import torchaudio.transforms as T
from src.utils import load_class_by_args
import librosa
import torch
import numpy as np
from torchaudio.transforms import FrequencyMasking, TimeMasking


class MelSpecBuilder:
    
    def __init__(
        self,
        sr=16000,
        n_fft=2048,
        win_length=2048,
        hop_length=160,
        n_mels=64,
        aug=None
    ):
        self.sr = sr
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.aug = aug

    def build_mel_spec(self, wav_path):
        sig, sr = librosa.load(wav_path, sr=self.sr)
        sig = torch.tensor(sig)
        mel_spec = T.MelSpectrogram(
            sample_rate=self.sr,
            n_fft=self.n_fft,
            win_length=self.win_length,
            hop_length=self.hop_length,
            n_mels=self.n_mels
        )(sig)
        return mel_spec  # [n_mels, T]

    def apply_aug(self, mel_spec):
        if self.aug is not None and np.random.uniform(0, 1) < self.aug.get("p", 0):
            freq_mask_param = int(self.aug.freq_mask_ratio * mel_spec.shape[0])
            mel_spec = FrequencyMasking(freq_mask_param=freq_mask_param)(mel_spec)

            time_mask_param = int(self.aug.time_mask_ratio * mel_spec.shape[1])
            mel_spec = TimeMasking(time_mask_param=time_mask_param)(mel_spec)
        
        return mel_spec

    def add_white_noise(self, mel_spec, alpha: float = 0.1, clip: list = [-5, 5]):
        noise = torch.randn_like(mel_spec)
        noise -= noise.mean()
        noise /= noise.std()
        
        noise = noise * (mel_spec + 1e-5).log().std() + (mel_spec + 1e-5).log().mean()
        noise = noise.clip(*clip).exp()
        
        return mel_spec * (1 - alpha) + noise * alpha
