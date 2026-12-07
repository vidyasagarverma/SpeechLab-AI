
"""
SpeechLab AI - Age and Gender Prediction Module
================================================

Description
-----------
This module estimates a speaker's age and predicts a
voice-related class using a pretrained Wav2Vec2 model.

The model processes an audio recording and produces:

1. Estimated age
2. Approximate age range
3. Predicted voice class (child, female, or male)
4. Probability scores for each voice class
5. Processing device (CPU or GPU)

Model Architecture
------------------
The model consists of:

1. Wav2Vec2
   Extracts contextual speech representations from audio.

2. Mean Pooling
   Combines frame-level representations into a single
   fixed-length vector.

3. Age Prediction Head
   Produces one continuous age-related output.

4. Gender Classification Head
   Produces scores for three voice classes.

The model weights and processor are loaded from a
local directory rather than downloaded at runtime.

Important
---------
Age and voice-class predictions are statistical estimates.
They should not be treated as reliable determinations of
a speaker's actual age or gender identity.

Project: SpeechLab AI
Module: Age and Gender Prediction
"""


# ============================================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================

# Used to work with file and directory paths.
from pathlib import Path

# Used to access command-line arguments.
import sys

# Used to load, convert, and resample audio recordings.
import librosa

# Used for numerical operations and finding the
# class with the highest prediction score.
import numpy as np

# PyTorch provides tensor operations and GPU acceleration.
import torch

# Neural network components such as Linear and Dropout.
import torch.nn as nn

# Processor used to prepare audio for Wav2Vec2.
from transformers import Wav2Vec2Processor

# Import the Wav2Vec2 base model and pretrained-model class.
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    Wav2Vec2Model,
    Wav2Vec2PreTrainedModel,
)


# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

# Directory containing the locally saved model files.
#
# Expected files include the model configuration,
# model weights, and processor-related files.

MODEL_DIR = Path(
    r"D:\speechlab_ai\models\age_gender"
)

# Select the device used for model inference.
#
# CUDA:
#     Uses an NVIDIA GPU when CUDA is available.
#
# CPU:
#     Used when CUDA is unavailable.

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Global variables used to cache the loaded model
# and processor.
#
# Initially, both variables are None.
#
# After the first successful load, the same model
# and processor are reused for subsequent predictions.
#
# This avoids loading the model for every request.

_model = None
_processor = None


# ============================================================
# 3. DEFINE THE PREDICTION HEAD
# ============================================================

class ModelHead(nn.Module):
    """
    Neural network prediction head.

    This class converts a speech representation into
    a specified number of output values.

    Architecture
    ------------
    Input features
         |
       Dropout
         |
    Linear layer
         |
       Tanh
         |
       Dropout
         |
    Output linear layer

    Parameters
    ----------
    config:
        Wav2Vec2 model configuration.

    num_labels : int
        Number of output values.

        Age prediction:
            num_labels = 1

        Voice-class prediction:
            num_labels = 3
    """

    def __init__(self, config, num_labels):

        # Initialize the parent PyTorch module.
        super().__init__()

        # Fully connected layer that transforms the
        # hidden representation while preserving
        # its dimensionality.

        self.dense = nn.Linear(
            config.hidden_size,
            config.hidden_size
        )

        # Dropout is a regularization technique used
        # during training.
        #
        # It is disabled during evaluation mode.

        self.dropout = nn.Dropout(
            config.final_dropout
        )

        # Final linear layer.
        #
        # Produces either:
        # 1 output for age, or
        # 3 outputs for voice classification.

        self.out_proj = nn.Linear(
            config.hidden_size,
            num_labels
        )

    def forward(self, features):
        """
        Process input features through the prediction head.

        Parameters
        ----------
        features : torch.Tensor
            Speech representation produced by Wav2Vec2.

        Returns
        -------
        torch.Tensor
            Prediction output.
        """

        # Apply dropout to the input representation.
        x = self.dropout(features)

        # Apply the first linear transformation
        # followed by the Tanh activation function.
        #
        # Tanh maps values into the range [-1, 1].

        x = torch.tanh(
            self.dense(x)
        )

        # Apply dropout again.
        x = self.dropout(x)

        # Produce the final prediction values.
        return self.out_proj(x)


# ============================================================
# 4. DEFINE THE WAV2VEC2 AGE-GENDER MODEL
# ============================================================

class AgeGenderModel(Wav2Vec2PreTrainedModel):
    """
    Wav2Vec2-based model for age estimation and
    voice-class prediction.

    Components
    ----------
    wav2vec2:
        Pretrained speech representation model.

    age:
        Regression head with one output.

    gender:
        Classification head with three outputs.
    """

    def __init__(self, config):

        # Initialize the pretrained-model parent class.
        super().__init__(config)

        # Create the Wav2Vec2 speech feature extractor
        # and contextual representation model.

        self.wav2vec2 = Wav2Vec2Model(config)

        # Create the age regression head.
        #
        # It produces one numerical value.

        self.age = ModelHead(
            config,
            1
        )

        # Create the voice-class classification head.
        #
        # The three outputs correspond to:
        # child, female, and male.

        self.gender = ModelHead(
            config,
            3
        )

        # Perform the initialization steps required
        # by the Hugging Face pretrained-model framework.

        self.post_init()

    def forward(self, input_values):
        """
        Run the model on an input audio tensor.

        Parameters
        ----------
        input_values : torch.Tensor
            Processed audio waveform.

        Returns
        -------
        tuple
            age:
                Raw age prediction.

            gender:
                Class probabilities for the three
                voice categories.
        """

        # ----------------------------------------------------
        # STEP 1: EXTRACT SPEECH REPRESENTATIONS
        # ----------------------------------------------------

        # Pass the waveform through Wav2Vec2.
        #
        # The output contains contextual representations
        # for multiple audio frames.

        outputs = self.wav2vec2(
            input_values
        )

        # ----------------------------------------------------
        # STEP 2: APPLY TEMPORAL MEAN POOLING
        # ----------------------------------------------------

        # Average the hidden representations across
        # the time dimension.
        #
        # This converts frame-level features into
        # one representation for the whole recording.
        #
        # Shape:
        # [batch, frames, hidden_size]
        #             |
        #             v
        # [batch, hidden_size]

        pooled = outputs.last_hidden_state.mean(
            dim=1
        )

        # ----------------------------------------------------
        # STEP 3: PREDICT AGE
        # ----------------------------------------------------

        # Pass the pooled representation through
        # the age regression head.

        age = self.age(pooled)

        # ----------------------------------------------------
        # STEP 4: PREDICT VOICE CLASS
        # ----------------------------------------------------

        # The classification head produces three logits.
        #
        # Softmax converts these logits into normalized
        # class probabilities.
        #
        # dim=1 applies softmax across the class dimension.

        gender = torch.softmax(
            self.gender(pooled),
            dim=1
        )

        # Return both predictions.
        return age, gender


# ============================================================
# 5. LOAD MODEL AND PROCESSOR
# ============================================================

def load_model():
    """
    Load the locally stored Wav2Vec2 model and processor.

    The model is loaded only once and cached in memory.

    Returns
    -------
    tuple
        model:
            Loaded AgeGenderModel.

        processor:
            Wav2Vec2 audio processor.

    Raises
    ------
    FileNotFoundError
        If config.json is missing from MODEL_DIR.
    """

    # Access the module-level cached variables.
    global _model, _processor

    # Load the model only when it has not
    # already been initialized.

    if _model is None:

        # Check whether the required model
        # configuration file exists.

        if not (MODEL_DIR / "config.json").exists():

            raise FileNotFoundError(
                f"Missing config.json in {MODEL_DIR}"
            )

        # ----------------------------------------------------
        # STEP 1: LOAD AUDIO PROCESSOR
        # ----------------------------------------------------

        # Load the processor from the local model directory.
        #
        # local_files_only=True prevents downloads
        # from Hugging Face during this operation.

        _processor = Wav2Vec2Processor.from_pretrained(
            str(MODEL_DIR),
            local_files_only=True,
        )

        # ----------------------------------------------------
        # STEP 2: LOAD MODEL WEIGHTS
        # ----------------------------------------------------

        # Load the model architecture and pretrained weights.
        #
        # use_safetensors=True requests the safetensors
        # weight format.
        #
        # .to(DEVICE) transfers the model to the selected
        # GPU or CPU.

        _model = AgeGenderModel.from_pretrained(
            str(MODEL_DIR),
            local_files_only=True,
            use_safetensors=True,
        ).to(DEVICE)

        # ----------------------------------------------------
        # STEP 3: ENABLE EVALUATION MODE
        # ----------------------------------------------------

        # Evaluation mode disables training-specific
        # behavior such as dropout.

        _model.eval()

    # Return the cached model and processor.
    return _model, _processor


# ============================================================
# 6. AGE AND VOICE-CLASS PREDICTION
# ============================================================

def predict_age_gender(audio_path):
    """
    Estimate age and voice class from an audio recording.

    Parameters
    ----------
    audio_path : str or Path
        Path to the audio file.

    Returns
    -------
    dict
        estimated_age:
            Predicted age in years.

        approximate_age_range:
            Display range of ±5 years around the estimate.

        voice_class:
            Class with the highest predicted probability.

        class_probabilities:
            Probability assigned to each voice class.

        device:
            Device used for inference.

    Raises
    ------
    ValueError
        If the loaded audio is shorter than one second.
    """

    # --------------------------------------------------------
    # STEP 1: LOAD AND PREPROCESS AUDIO
    # --------------------------------------------------------

    # Load the audio recording using Librosa.
    #
    # sr=16000:
    #     Resamples the audio to 16 kHz.
    #
    # mono=True:
    #     Converts multichannel audio to mono.
    #
    # duration=10.0:
    #     Loads at most the first 10 seconds.
    #
    # audio:
    #     NumPy array containing the waveform.
    #
    # sr:
    #     Actual sampling rate returned by Librosa.

    audio, sr = librosa.load(
        str(audio_path),
        sr=16000,
        mono=True,
        duration=10.0,
    )

    # --------------------------------------------------------
    # STEP 2: CHECK AUDIO DURATION
    # --------------------------------------------------------

    # At 16,000 samples per second:
    #
    # 16,000 samples = 1 second.
    #
    # Reject recordings shorter than one second.

    if len(audio) < 16000:

        raise ValueError(
            "Please provide at least 1 second of audio."
        )

    # --------------------------------------------------------
    # STEP 3: LOAD MODEL
    # --------------------------------------------------------

    # Retrieve the model and processor.
    #
    # If already loaded, the cached instances are reused.

    model, processor = load_model()

    # --------------------------------------------------------
    # STEP 4: PREPARE MODEL INPUT
    # --------------------------------------------------------

    # Convert the waveform into the input format
    # expected by Wav2Vec2.
    #
    # sampling_rate=16000:
    #     Specifies the sampling rate.
    #
    # return_tensors="pt":
    #     Returns PyTorch tensors.

    inputs = processor(
        audio,
        sampling_rate=16000,
        return_tensors="pt",
    )

    # Move the input waveform tensor to the
    # same device as the model.

    signal = inputs["input_values"].to(
        DEVICE
    )

    # --------------------------------------------------------
    # STEP 5: RUN MODEL INFERENCE
    # --------------------------------------------------------

    # inference_mode disables gradient tracking.
    #
    # This reduces memory usage and computational
    # overhead during prediction.

    with torch.inference_mode():

        # Run the model to obtain age and
        # voice-class predictions.

        age_output, gender_output = model(
            signal
        )

    # --------------------------------------------------------
    # STEP 6: CONVERT AGE OUTPUT INTO YEARS
    # --------------------------------------------------------

    # Extract the scalar age prediction.
    #
    # This model's age output is interpreted
    # on a 0-1 scale and multiplied by 100.

    estimated_age = float(
        age_output[0, 0].item() * 100
    )

    # Restrict the displayed estimate to
    # the range 0-100 years.

    estimated_age = max(
        0.0,
        min(100.0, estimated_age)
    )

    # --------------------------------------------------------
    # STEP 7: EXTRACT CLASS PROBABILITIES
    # --------------------------------------------------------

    # Select the first recording's class probabilities.
    #
    # .cpu() moves the tensor to CPU memory.
    #
    # .numpy() converts it to a NumPy array.

    scores = gender_output[0].cpu().numpy()

    # Define class labels in the same order
    # as the model's output neurons.
    #
    # This order must match the pretrained model.

    labels = [
        "child",
        "female",
        "male"
    ]

    # Create a dictionary mapping each class
    # to its probability.
    #
    # Round probabilities to four decimal places.

    probabilities = {
        label: round(float(score), 4)
        for label, score in zip(labels, scores)
    }

    # --------------------------------------------------------
    # STEP 8: PREPARE PREDICTION RESULTS
    # --------------------------------------------------------

    # np.argmax(scores):
    #     Finds the index of the highest class probability.
    #
    # The approximate age range is constructed by
    # subtracting and adding five years.
    #
    # This is a display heuristic, not a statistically
    # calibrated confidence interval.

    return {
        "estimated_age": round(
            estimated_age,
            1
        ),

        "approximate_age_range": (
            f"{max(0, int(estimated_age) - 5)}–"
            f"{min(100, int(estimated_age) + 5)} years"
        ),

        "voice_class": labels[
            int(np.argmax(scores))
        ],

        "class_probabilities": probabilities,

        "device": str(DEVICE),
    }


# ============================================================
# 7. COMMAND-LINE EXECUTION
# ============================================================

# This section executes only when the Python file
# is run directly or through python -m.
#
# It does not execute when the module is imported
# by another Python file.

if __name__ == "__main__":

    # Check whether an audio file path was supplied
    # as a command-line argument.
    #
    # sys.argv[0] contains the module/script name.
    # sys.argv[1] should contain the audio file path.

    if len(sys.argv) < 2:

        raise SystemExit(
            "Usage: python -m app.predictions.age_gender audio.wav"
        )

    # Run age and voice-class prediction
    # using the supplied audio file.

    result = predict_age_gender(
        sys.argv[1]
    )

    # Print a heading for the prediction results.

    print("\nAGE AND VOICE CLASSIFICATION")
    print("=" * 40)

    # Print each prediction field and its value.

    for key, value in result.items():
        print(f"{key}: {value}")
