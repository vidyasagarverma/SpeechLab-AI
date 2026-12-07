
"""
SpeechLab AI - Prediction Request Router
========================================

Description
-----------
This module identifies prediction requests in a user's
question and executes only the required prediction models.

Supported Predictions
---------------------
1. Age estimation
2. Voice classification
3. Speech emotion recognition

How It Works
------------
User Question
      |
      v
Keyword / Pattern Matching
      |
      v
Identify Requested Predictions
      |
      v
Check Audio File
      |
      v
Check Cached Predictions
      |
      v
Run Required Models (if not cached)
      |
      v
Collect Results and Errors
      |
      v
Return Prediction Context

Key Features
------------
- Uses regular expressions to detect prediction requests.
- Runs models only when the user asks for predictions.
- Reuses previously computed results from a cache.
- Supports multiple prediction requests in one question.
- Handles model failures independently.
- Logs prediction errors for debugging.

Project: SpeechLab AI
Module: Prediction Router
"""


# ============================================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================

# Provides logging functionality for recording errors.
import logging

# Provides regular expressions for detecting keywords.
import re

# Provides object-oriented filesystem path handling.
from pathlib import Path


# ============================================================
# 2. CONFIGURE LOGGER
# ============================================================

# Create a named logger for prediction-related operations.
#
# This logger records model failures and exception details.
#
# The logger's output destination and level are controlled
# by the application's logging configuration.

logger = logging.getLogger(
    "speechlab.predictions"
)


# ============================================================
# 3. DEFINE PREDICTION KEYWORD PATTERNS
# ============================================================

# Regular expressions identify which prediction
# the user is requesting.
#
# \b:
#     Represents a word boundary.
#
# re.IGNORECASE:
#     Makes matching case-insensitive.
#
# These patterns are keyword-based.
# They do not perform full semantic understanding.


# ------------------------------------------------------------
# AGE REQUEST PATTERN
# ------------------------------------------------------------

# Detect questions containing words related to age.
#
# Example questions:
# "What is my age?"
# "How old does my voice sound?"
# "What is my approximate age range?"

AGE_PATTERN = re.compile(
    r"\b(age|aged|old|years old|"
    r"age range|how young)\b",
    re.IGNORECASE,
)


# ------------------------------------------------------------
# VOICE CLASSIFICATION REQUEST PATTERN
# ------------------------------------------------------------

# Detect questions about perceived voice categories.
#
# Example questions:
# "Does my voice sound male or female?"
# "What is my voice classification?"
# "Does my voice sound masculine?"

VOICE_PATTERN = re.compile(
    r"\b(gender|male|female|masculine|"
    r"feminine|man|woman|boy|girl)\b",
    re.IGNORECASE,
)


# ------------------------------------------------------------
# EMOTION REQUEST PATTERN
# ------------------------------------------------------------

# Detect questions related to emotional expression.
#
# Example questions:
# "Does my voice sound happy?"
# "What emotion is expressed in my recording?"
# "Does my speech sound sad or angry?"

EMOTION_PATTERN = re.compile(
    r"\b(emotion|emotional|mood|happy|"
    r"happiness|sad|sadness|angry|anger|"
    r"neutral|feeling|feel|"
    r"expressive)\b",
    re.IGNORECASE,
)


# ============================================================
# 4. IDENTIFY REQUESTED PREDICTIONS
# ============================================================

def requested_predictions(question: str) -> list[str]:
    """
    Identify the prediction types requested in a question.

    Parameters
    ----------
    question : str
        User's natural-language question.

    Returns
    -------
    list[str]
        List containing one or more of:

        - "age"
        - "voice_classification"
        - "emotion"

        Returns an empty list if no matching
        prediction keywords are detected.

    Examples
    --------
    "How old do I sound?"
        -> ["age"]

    "Am I speaking happily?"
        -> ["emotion"] if the wording matches
           the configured keywords

    "What is my age and emotion?"
        -> ["age", "emotion"]
    """

    # Remove leading and trailing whitespace.
    #
    # Example:
    # "  What is my age?  "
    # becomes:
    # "What is my age?"

    question = question.strip()

    # Create an empty list for requested predictions.
    requested = []

    # --------------------------------------------------------
    # CHECK FOR AGE REQUESTS
    # --------------------------------------------------------

    # Search the question for age-related keywords.
    #
    # If a match is found, add "age" to the list.

    if AGE_PATTERN.search(question):
        requested.append("age")

    # --------------------------------------------------------
    # CHECK FOR VOICE CLASSIFICATION REQUESTS
    # --------------------------------------------------------

    # Search for voice-category keywords.

    if VOICE_PATTERN.search(question):
        requested.append("voice_classification")

    # --------------------------------------------------------
    # CHECK FOR EMOTION REQUESTS
    # --------------------------------------------------------

    # Search for emotion-related keywords.

    if EMOTION_PATTERN.search(question):
        requested.append("emotion")

    # Return all detected prediction types.
    return requested


# ============================================================
# 5. PREDICTION ORCHESTRATION
# ============================================================

def get_prediction_context(
    question: str,
    audio_path: str | Path,
    cache: dict,
) -> dict:
    """
    Execute the prediction models requested by the user.

    This function coordinates age estimation,
    voice classification, and emotion recognition.

    Predictions are computed only when requested.
    Successful results are stored in the supplied cache.

    Parameters
    ----------
    question : str
        User's question about the audio recording.

    audio_path : str or Path
        Path to the audio recording.

    cache : dict
        Mutable dictionary used to store prediction results.

        The caller should maintain a separate cache
        for each recording to prevent mixing results
        from different audio files.

    Returns
    -------
    dict
        Dictionary containing the requested predictions.

        Possible keys:
        - "age"
        - "voice_classification"
        - "emotion"
        - "prediction_errors"

    Notes
    -----
    - Age and voice classification share one model.
    - Emotion recognition uses a separate model.
    - Model failures are logged.
    - A failure in one model group does not stop
      the other model group from running.
    """

    # --------------------------------------------------------
    # STEP 1: IDENTIFY REQUESTED PREDICTIONS
    # --------------------------------------------------------

    # Analyze the user's question to determine which
    # prediction types are needed.

    requested = requested_predictions(question)

    # If no prediction-related keywords are found,
    # return an empty dictionary.
    #
    # This prevents unnecessary model execution.

    if not requested:
        return {}

    # --------------------------------------------------------
    # STEP 2: VALIDATE AUDIO FILE
    # --------------------------------------------------------

    # Convert the supplied audio path into a Path object.

    audio_path = Path(audio_path)

    # Check whether the recording exists and is a file.
    #
    # If it does not exist, return an error dictionary.

    if not audio_path.is_file():
        return {
            "prediction_errors": {
                "audio": "Recording file not found."
            }
        }

    # --------------------------------------------------------
    # STEP 3: INITIALIZE RESULT CONTAINERS
    # --------------------------------------------------------

    # Stores successful prediction results.

    results = {}

    # Stores user-facing error messages.

    errors = {}

    # ========================================================
    # 6. AGE AND VOICE CLASSIFICATION
    # ========================================================

    # Both age estimation and voice classification
    # use the same pretrained model.
    #
    # Therefore, one model execution can provide
    # results for both prediction types.

    if (
        "age" in requested
        or "voice_classification" in requested
    ):

        try:

            # ------------------------------------------------
            # STEP 4: CHECK AGE-GENDER CACHE
            # ------------------------------------------------

            # Check whether the age/voice prediction
            # has already been computed.
            #
            # If not cached, import the prediction
            # function and execute it.

            if "age_gender" not in cache:

                # Import only when needed.
                #
                # This avoids importing the prediction
                # module during unrelated requests.

                from .age_gender import predict_age_gender

                # Run the model and store the result
                # in the cache.

                cache["age_gender"] = (
                    predict_age_gender(audio_path)
                )

            # Retrieve the cached or newly computed result.

            prediction = cache["age_gender"]

            # ------------------------------------------------
            # STEP 5: PREPARE AGE ESTIMATION RESULT
            # ------------------------------------------------

            # Include age information only when
            # the user requested it.

            if "age" in requested:

                results["age"] = {

                    # Predicted age in years.

                    "estimated_age": prediction.get(
                        "estimated_age"
                    ),

                    # Approximate display range.

                    "approximate_age_range": prediction.get(
                        "approximate_age_range"
                    ),

                    # Explain the limitations
                    # of the model's estimate.

                    "warning": (
                        "The age estimate is approximate. "
                        "The displayed range is not a "
                        "calibrated confidence interval."
                    ),
                }

            # ------------------------------------------------
            # STEP 6: PREPARE VOICE CLASSIFICATION RESULT
            # ------------------------------------------------

            # Include voice classification only when
            # requested by the user.

            if "voice_classification" in requested:

                results["voice_classification"] = {

                    # Predicted voice category.

                    "class": prediction.get(
                        "voice_class"
                    ),

                    # Scores for the available
                    # voice categories.

                    "scores": prediction.get(
                        "class_probabilities",
                        {},
                    ),

                    # Clarify that the model predicts
                    # voice categories rather than
                    # a person's gender identity.

                    "warning": (
                        "These are model voice categories, "
                        "not a determination of gender "
                        "identity. The classification "
                        "may be unreliable."
                    ),
                }

        # ----------------------------------------------------
        # STEP 7: HANDLE AGE/VOICE MODEL ERRORS
        # ----------------------------------------------------

        except Exception as exc:

            # Record the full exception traceback
            # in the application logs.
            #
            # The exception is not returned directly
            # to the user.

            logger.exception(
                "Age/voice prediction failed"
            )

            # Return an age-specific error message
            # if age was requested.

            if "age" in requested:

                errors["age"] = (
                    "Age prediction unavailable."
                )

            # Return a voice-specific error message
            # if voice classification was requested.

            if "voice_classification" in requested:

                errors["voice_classification"] = (
                    "Voice classification unavailable."
                )

    # ========================================================
    # 7. EMOTION CLASSIFICATION
    # ========================================================

    # Emotion recognition uses a separate pretrained
    # audio classification model.
    #
    # It is executed only if the user's question
    # contains emotion-related keywords.

    if "emotion" in requested:

        try:

            # ------------------------------------------------
            # STEP 8: CHECK EMOTION CACHE
            # ------------------------------------------------

            # If the emotion result is not cached,
            # import the model function and run it.

            if "emotion" not in cache:

                # Import the emotion prediction function
                # only when needed.

                from .emotion import predict_emotion

                # Run emotion recognition and
                # cache the prediction result.

                cache["emotion"] = (
                    predict_emotion(audio_path)
                )

            # Retrieve the cached or computed prediction.

            prediction = cache["emotion"]

            # ------------------------------------------------
            # STEP 9: PREPARE EMOTION RESULT
            # ------------------------------------------------

            results["emotion"] = {

                # Highest-scoring emotion category.

                "predicted_emotion": prediction.get(
                    "predicted_emotion"
                ),

                # Scores for the emotion categories.

                "scores": prediction.get(
                    "scores",
                    {},
                ),

                # Clarify that vocal expression
                # does not necessarily reveal
                # a speaker's actual feelings.

                "warning": (
                    "This estimates vocal expression, "
                    "not the speaker's actual feelings "
                    "or psychological state."
                ),
            }

        # ----------------------------------------------------
        # STEP 10: HANDLE EMOTION MODEL ERRORS
        # ----------------------------------------------------

        except Exception:

            # Log the full error traceback
            # for debugging.

            logger.exception(
                "Emotion prediction failed"
            )

            # Return a user-friendly error message.

            errors["emotion"] = (
                "Emotion prediction unavailable."
            )

    # ========================================================
    # 8. INCLUDE PREDICTION ERRORS
    # ========================================================

    # If one or more predictions failed,
    # include the errors in the returned context.
    #
    # Successful predictions remain available
    # even when another model fails.

    if errors:

        results["prediction_errors"] = errors

    # --------------------------------------------------------
    # STEP 11: RETURN PREDICTION CONTEXT
    # --------------------------------------------------------

    # Return successful predictions and any
    # model-specific error messages.

    return results
