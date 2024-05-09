import torch
from src.models.beats.BEATs import BEATs, BEATsConfig
import librosa

# load the fine-tuned checkpoints
checkpoint = torch.load("/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/checkpoints/beats/BEATs_iter3.pt")

wav_path = "/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/dcase_2024/task_4/desed_v2/out/audio/train/weak/Y074nzzlXf_g_70.000_80.000.wav"

sig, sr = librosa.load(wav_path, sr=16_000)
sig = torch.tensor(sig).unsqueeze(dim=0)

cfg = BEATsConfig(checkpoint['cfg'])
BEATs_model = BEATs(cfg)
BEATs_model.load_state_dict(checkpoint['model'])
BEATs_model.eval()

# extract the the audio representation
audio_input_16khz = sig
padding_mask = torch.zeros_like(sig).bool()

representation = BEATs_model.extract_features(audio_input_16khz, padding_mask=padding_mask)[0]

print(representation.shape)
