import torch
from pyannote.core import Segment, Annotation
from pyannote.metrics.diarization import DiarizationErrorRate


def annotate_speech_segments(x: torch.tensor):
    # x: [num_spk, T]
    num_spk, T = x.shape
    
    annotation = Annotation()
    for spk_id in range(num_spk):
        i = 0
        while i < T:
            if x[spk_id, i] == 0:
                i += 1
                continue
            j = i
            while j < T and x[spk_id, j] == 1:
                j += 1
            # [i, j)
            annotation[Segment(i, j)] = spk_id
            i = j

    return annotation
    

def calculate_diarization_error_rate(
    preds: torch.tensor,  # [num_spk, T]
    target: torch.tensor,  # [num_spk, T]
):
    metric_fn = DiarizationErrorRate()

    inference = annotate_speech_segments(preds.cpu().long())
    ground_truth = annotate_speech_segments(target.cpu().long())

    return torch.tensor(metric_fn(ground_truth, inference))
