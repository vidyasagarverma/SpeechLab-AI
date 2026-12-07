
"""
SpeechLab AI - Speech Emotion Recognition Module
=================================================

Description
-----------
This module predicts emotional expression from speech
using a pretrained Wav2Vec2 audio classification model.

Model
-----
superb/wav2vec2-base-superb-er

The model classifies speech into four categories:

1. Neutral
2. Happy
3. Angry
4. Sad

Processing Pipeline
-------------------
Audio File
    |
    v
Load and Resample Audio (16 kHz)
    |
    v
Pretrained Wav2Vec2 Emotion Classifier
    |
    v
Emotion Probability Scores
    |
    v
Select Highest-Scoring Emotion
    |
    v
Return Prediction Results

The model is loaded only when first needed and is
cached in memory for subsequent predictions.

Important
---------
The predicted emotion represents acoustic emotional
expression, not the speaker's actual psychological state.

Project: SpeechLab AI
Module: Speech Emotion Recognition
"""


# ============================================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================

# Librosa is used to load, resample, and convert audio.
import librosa

# PyTorch is used to check GPU availability.
import torch

# Hugging Face pipeline provides a high-level interface
# for pretrained audio classification models.
from transformers import pipeline


# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

# Hugging Face model identifier.
#
# This pretrained model performs speech emotion
# recognition using Wav2Vec2.

MODEL_ID = "superb/wav2vec2-base-superb-er"

# Global variable used to cache the classifier.
#
# Initially, no model is loaded.
#
# After the first successful initialization, the same
# classifier is reused for later predictions.
#
# This avoids repeatedly loading the model.

_classifier = None

# Map the model's abbreviated emotion labels
# to full, readable names.
#
# neu = neutral
# hap = happy
# ang = angry
# sad = sad

LABELS = {
    "neu": "neutral",
    "hap": "happy",
    "ang": "angry",
    "sad": "sad",
}


# ============================================================
# 3. LOAD THE EMOTION CLASSIFIER
# ============================================================

def get_classifier():
    """
    Load and return the pretrained emotion classifier.

    The classifier is initialized only once and then
    cached for reuse.

    Returns
    -------
    transformers.Pipeline
        Audio classification pipeline.

    Device Selection
    ----------------
    device = 0:
        Use the first CUDA GPU if available.

    device = -1:
        Use the CPU if CUDA is unavailable.
    """

    # Access the module-level cached classifier.
    global _classifier

    # Check whether the classifier has already
    # been initialized.

    if _classifier is None:

        # ----------------------------------------------------
        # STEP 1: SELECT PROCESSING DEVICE
        # ----------------------------------------------------

        # Check whether CUDA is available.
        #
        # If CUDA is available, use GPU index 0.
        # Otherwise, use the CPU.

        device = (
            0 if torch.cuda.is_available() else -1
        )

        # ----------------------------------------------------
        # STEP 2: INITIALIZE THE CLASSIFIER
        # ----------------------------------------------------

        # Create the Hugging Face audio classification
        # pipeline using the pretrained emotion model.
        #
        # task="audio-classification":
        #     Specifies audio classification.
        #
        # model=MODEL_ID:
        #     Identifies the pretrained Wav2Vec2 model.
        #
        # device=device:
        #     Runs inference on GPU or CPU.
        #
        # model_kwargs={"use_safetensors": True}:
        #     Requests model weights in safetensors format.
        #
        # The model may be downloaded on first use
        # if it is not already cached locally.

        _classifier = pipeline(
            task="audio-classification",
            model=MODEL_ID,
            device=device,
            model_kwargs={"use_safetensors": True},
        )

    # Return the loaded or cached classifier.
    return _classifier


# ============================================================
# 4. PREDICT EMOTION FROM AN AUDIO FILE
# ============================================================

def predict_emotion(audio_path):
    """
    Predict acoustic emotional expression from speech.

    Parameters
    ----------
    audio_path : str or pathlib.Path
        Path to the input audio recording.

    Returns
    -------
    dict
        predicted_emotion:
            Emotion category with the highest score.

        scores:
            Dictionary containing the scores of the
            four emotion categories.

        note:
            Explanation of how to interpret the result.

    Raises
    ------
    ValueError
        If the audio is shorter than one second.
    """

    # --------------------------------------------------------
    # STEP 1: LOAD AND PREPROCESS AUDIO
    # --------------------------------------------------------

    # Load the audio recording using Librosa.
    #
    # sr=16000:
    #     Resamples the recording to 16,000 Hz.
    #
    # mono=True:
    #     Converts multichannel audio into mono.
    #
    # duration=10.0:
    #     Loads at most the first 10 seconds.
    #
    # audio:
    #     NumPy array containing audio samples.
    #
    # sr:
    #     Sampling rate returned by Librosa.

    audio, sr = librosa.load(
        str(audio_path),
        sr=16000,
        mono=True,
        duration=10.0,
    )

    # --------------------------------------------------------
    # STEP 2: VALIDATE AUDIO DURATION
    # --------------------------------------------------------

    # At a sampling rate of 16 kHz:
    #
    # 16,000 samples = 1 second.
    #
    # Reject recordings shorter than one second.

    if len(audio) < 16000:

        raise ValueError(
            "At least 1 second of audio is required."
        )

    # --------------------------------------------------------
    # STEP 3: RUN EMOTION CLASSIFICATION
    # --------------------------------------------------------

    # Get the pretrained emotion classifier.
    #
    # The classifier is loaded only once and reused.

    # Pass the audio samples and sampling rate
    # to the classification pipeline.
    #
    # top_k=4:
    #     Requests the four highest-scoring classes.
    #
    # Each prediction contains:
    #     "label" - Emotion category
    #     "score" - Model classification score

    predictions = get_classifier()(
        {
            "array": audio,
            "sampling_rate": 16000
        },
        top_k=4,
    )

    # --------------------------------------------------------
    # STEP 4: CONVERT MODEL LABELS
    # --------------------------------------------------------

    # Create a dictionary containing emotion names
    # and their corresponding prediction scores.
    #
    # p["label"].lower():
    #     Converts the label to lowercase.
    #
    # LABELS.get(...):
    #     Converts abbreviated labels into full names.
    #
    # float(p["score"]):
    #     Converts the score into a Python float.
    #
    # round(..., 4):
    #     Rounds the score to four decimal places.

    scores = {
        LABELS.get(
            p["label"].lower(),
            p["label"].lower()
        ): round(float(p["score"]), 4)

        for p in predictions
    }

    # --------------------------------------------------------
    # STEP 5: SELECT THE PREDICTED EMOTION
    # --------------------------------------------------------

    # Select the emotion with the highest
    # classification score.
    #
    # max(scores, key=scores.get):
    #     Returns the dictionary key associated
    #     with the highest score.

    best_label = max(
        scores,
        key=scores.get
    )

    # --------------------------------------------------------
    # STEP 6: RETURN PREDICTION RESULTS
    # --------------------------------------------------------

    # Return the selected emotion, all classification
    # scores, and an interpretation note.
    #
    # These predictions reflect patterns learned by
    # the model from training data.
    #
    # They do not establish the speaker's actual
    # psychological or emotional state.

    return {
        "predicted_emotion": best_label,

        "scores": scores,

        "note": (
            "This describes acoustic emotional expression, "
            "not the speaker's actual psychological state."
        ),
    }


# ============================================================
# 5. COMMAND-LINE TESTING
# ============================================================

# This block executes only when the module is run
# directly or using python -m.
#
# It does not run when predict_emotion is imported
# into another module.

if __name__ == "__main__":

    # Import sys to read command-line arguments.
    import sys

    # Import pprint to display dictionaries
    # in a readable format.
    from pprint import pprint

    # Check whether exactly one audio file path
    # has been provided.
    #
    # sys.argv[0] = module or script name
    # sys.argv[1] = audio file path

    if len(sys.argv) != 2:

        raise SystemExit(
            "Usage: python -m app.predictions.emotion audio.wav"
        )

    # Run emotion recognition on the audio file
    # provided through the command line.

    result = predict_emotion(
        sys.argv[1]
    )

    # Print the resulting dictionary
    # using readable formatting.

    pprint(result)
