# NOTES

The model leverages 36 acoustic and structural features extracted exclusively from the 1.5 seconds of audio immediately preceding the pause, strictly obeying the causality constraint. Key signals include energy decay (RMS delta), trailing pitch slope (via pyin), and language-agnostic timbral shifts (MFCCs). 

Where it fails: When rigorously evaluated on an unseen dataset (Hindi) after training on English, the model's AUC drops to 0.640, compared to a perfect 1.000 on its training data. This indicates that while it generalizes well enough to beat the silence-only baseline by nearly 800ms, it is still overfitting to speaker-specific or language-specific nuances in the English dataset.

With one more day: I would implement cross-corpus training by pooling multiple languages (if allowed), aggressively prune features that display high variance between languages, and introduce final-syllable lengthening metrics. I would also add speaker normalization (e.g., standardizing pitch to the speaker's baseline) to make the features more resilient to unseen voices.
