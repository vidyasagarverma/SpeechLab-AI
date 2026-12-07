
"""
SpeechLab AI - Grounded Acoustic Response Router
=================================================

Purpose
-------
This module processes user questions about an audio
recording and prepares responses using measured
acoustic features and model prediction results.

Main Responsibilities
---------------------
1. Detect requests for acoustic visualizations.
2. Retrieve previously calculated acoustic features.
3. Include age, voice-class, and emotion predictions.
4. Report unavailable measurements or model failures.
5. Generate URLs for requested acoustic plots.

The module uses rule-based keyword matching rather
than generating its own measurements.

Processing Flow
---------------
User Question
      |
      v
Detect Requested Plots and Predictions
      |
      v
Retrieve Acoustic Measurements
      |
      v
Retrieve Available Prediction Results
      |
      v
Construct Grounded Text Response
      |
      v
Return Answer and Plot URLs

Project: SpeechLab AI
Module: Grounded Acoustic Response Router
"""


# ============================================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================

# Regular expressions are used to identify specific
# words and phrases in the user's question.
import re

# Import the prediction request detector.
#
# This function identifies questions about:
# - Age estimation
# - Voice classification
# - Emotion recognition
#
# It does not run the prediction models itself.
from .predictions.router import requested_predictions


# ============================================================
# 2. DEFINE ACOUSTIC PLOT PATTERNS
# ============================================================

# Dictionary mapping each visualization type
# to the expressions that identify it.
#
# Three plot types are supported:
# 1. Waveform
# 2. Spectrogram
# 3. Pitch contour

PLOT_PATTERNS = {

    # Detect requests mentioning waveform-related terms.
    "waveform": [
        r"\bwaveform\b",
        r"\bwave\s+form\b",
        r"\baudio\s+wave\b",
    ],

    # Detect requests mentioning spectrogram-related terms.
    "spectrogram": [
        r"\bspectrogram\b",
        r"\bspectrograph\b",
        r"\bspectrum\b",
    ],

    # Detect requests for pitch or F0 plots.
    "pitch": [
        r"\bpitch\s+(?:contour|graph|plot|track)\b",
        r"\bf0\s+(?:contour|graph|plot|track)\b",
    ],
}


# ============================================================
# 3. DEFINE VISUALIZATION ACTION KEYWORDS
# ============================================================

# Identify whether the user explicitly requests
# a visualization.
#
# Examples:
# "Show my waveform"
# "Plot the spectrogram"
# "Generate a pitch contour"
#
# re.IGNORECASE makes the matching case-insensitive.

GRAPH_REQUEST = re.compile(
    r"\b(show|display|plot|draw|generate|open|visualize|"
    r"visualise|give me|let me see)\b",
    re.IGNORECASE,
)


# ============================================================
# 4. DETECT REQUESTED PLOTS
# ============================================================

def requested_plots(question: str) -> list[str]:
    """
    Identify acoustic plots requested by the user.

    Parameters
    ----------
    question : str
        User's natural-language question.

    Returns
    -------
    list[str]
        Requested visualization types.

        Possible values:
        - "waveform"
        - "spectrogram"
        - "pitch"

        Returns an empty list when no visualization
        request is detected.

    Examples
    --------
    "Show my waveform"
        -> ["waveform"]

    "Plot my pitch contour"
        -> ["pitch"]

    "Show all graphs"
        -> ["waveform", "spectrogram", "pitch"]
    """

    # Convert the question to lowercase and remove
    # surrounding whitespace.
    q = question.lower().strip()

    # --------------------------------------------------------
    # STEP 1: CHECK FOR REQUESTS FOR ALL PLOTS
    # --------------------------------------------------------

    # Detect phrases such as:
    # "all graphs"
    # "every plot"
    # "all the visualizations"
    #
    # If detected, return all three plot types.

    if re.search(
        r"\b(all|every)\s+(?:the\s+)?"
        r"(?:graphs|plots|visualizations)\b",
        q,
    ):
        return ["waveform", "spectrogram", "pitch"]

    # --------------------------------------------------------
    # STEP 2: CHECK FOR A VISUALIZATION ACTION
    # --------------------------------------------------------

    # If the user does not use a recognized
    # visualization action, do not request a plot.
    #
    # This helps avoid automatically displaying
    # graphs when the user only asks about a measurement.

    if not GRAPH_REQUEST.search(q):
        return []

    # Initialize a list for requested plot types.
    plots = []

    # --------------------------------------------------------
    # STEP 3: MATCH SPECIFIC PLOT TYPES
    # --------------------------------------------------------

    # Iterate over the supported plot categories.
    #
    # For each category, check whether any of its
    # regular expressions matches the question.

    for kind, patterns in PLOT_PATTERNS.items():

        # any() returns True when at least one
        # pattern matches the question.

        if any(re.search(p, q) for p in patterns):
            plots.append(kind)

    # --------------------------------------------------------
    # STEP 4: HANDLE GENERAL PITCH REQUESTS
    # --------------------------------------------------------

    # A question such as "Show my pitch" should
    # also request a pitch visualization.
    #
    # Avoid adding "pitch" more than once.

    if re.search(
        r"\bpitch\b|\bf0\b",
        q,
    ) and "pitch" not in plots:
        plots.append("pitch")

    # Return the identified plot types.
    return plots


# ============================================================
# 5. GENERATE GROUNDED CHAT RESPONSE
# ============================================================

def respond(
    question: str,
    features: dict,
    recording_id: str,
    predictions: dict | None = None,
) -> dict:
    """
    Construct a response using recorded acoustic data.

    Parameters
    ----------
    question : str
        User's question about the recording.

    features : dict
        Previously calculated acoustic measurements.

        Expected fields include:
        - mean_f0_hz
        - rms
        - duration_s
        - formant_medians_hz

    recording_id : str
        Identifier associated with the audio recording.

        Used to construct visualization URLs.

    predictions : dict or None
        Optional prediction results from the
        age, voice-class, and emotion models.

    Returns
    -------
    dict
        answer:
            Text containing the requested measurements
            and prediction information.

        plots:
            List of requested visualization URLs.

        mode:
            Identifier for the response-generation method.

    Raises
    ------
    ValueError
        If the question is empty.
    """

    # --------------------------------------------------------
    # STEP 1: PREPROCESS USER QUESTION
    # --------------------------------------------------------

    # Normalize the question for keyword matching.
    q = question.lower().strip()

    # Reject empty questions.
    if not q:
        raise ValueError("Please enter a question.")

    # --------------------------------------------------------
    # STEP 2: DETECT REQUESTS
    # --------------------------------------------------------

    # Identify requested acoustic visualizations.
    plots = requested_plots(question)

    # Identify requested age, voice-class,
    # and emotion predictions.
    prediction_types = requested_predictions(question)

    # Use an empty dictionary when prediction
    # results are not supplied.
    predictions = predictions or {}

    # --------------------------------------------------------
    # STEP 3: RETRIEVE ACOUSTIC MEASUREMENTS
    # --------------------------------------------------------

    # Mean fundamental frequency across voiced frames.
    f0 = features.get("mean_f0_hz")

    # Root Mean Square amplitude.
    rms = features.get("rms")

    # Recording duration in seconds.
    duration = features.get("duration_s")

    # Retrieve median formant estimates.
    #
    # Expected keys:
    # F1, F2, F3
    #
    # Use an empty dictionary if unavailable.

    formants = (
        features.get("formant_medians_hz")
        or {}
    )

    # Detect explicitly requested formants.
    #
    # Examples:
    # "What is my F1?"
    # "Compare F2 and F3"

    requested_formants = re.findall(
        r"\bf[123]\b",
        q,
    )

    # Store factual statements to include
    # in the final response.
    facts = []

    # ========================================================
    # 6. FUNDAMENTAL FREQUENCY (F0)
    # ========================================================

    # Detect questions about pitch or fundamental frequency.

    if (
        "pitch" in q
        or "f0" in q
        or "fundamental frequency" in q
    ):

        # Include the measured mean F0 if available.
        #
        # Otherwise, explain that it is unavailable.

        facts.append(
            f"Mean voiced F0: {f0} Hz."
            if f0 is not None
            else "Mean voiced F0 unavailable."
        )

    # ========================================================
    # 7. FORMANT FREQUENCIES
    # ========================================================

    # Detect questions mentioning formants generally
    # or explicitly mentioning F1, F2, or F3.

    if "formant" in q or requested_formants:

        # If specific formants are requested,
        # return only those formants.
        #
        # Otherwise, return all three.

        keys = (
            [x.upper() for x in requested_formants]
            if requested_formants
            else ["F1", "F2", "F3"]
        )

        # dict.fromkeys() removes duplicate formant names
        # while preserving their order.

        for key in dict.fromkeys(keys):

            # Retrieve the requested formant value.
            value = formants.get(key)

            # Add the measurement or an unavailable message.
            facts.append(
                f"{key}: {value} Hz."
                if value is not None
                else f"{key}: unavailable."
            )

        # Explain how the formant values were calculated.
        #
        # These values are exploratory medians across
        # voiced frames, not measurements from
        # individually segmented vowels.

        facts.append(
            "Formant values are exploratory "
            "medians across voiced frames, "
            "not vowel-specific measurements."
        )

    # ========================================================
    # 8. RMS AMPLITUDE
    # ========================================================

    # Detect questions about amplitude, intensity,
    # loudness, or RMS.
    #
    # RMS describes signal amplitude and is not
    # itself a calibrated perceptual loudness measure.

    if any(
        word in q
        for word in [
            "rms",
            "loud",
            "amplitude",
            "intensity",
        ]
    ):

        facts.append(
            f"Normalized RMS amplitude: {rms}."
            if rms is not None
            else "RMS amplitude unavailable."
        )

    # ========================================================
    # 9. RECORDING DURATION
    # ========================================================

    # Detect questions about how long the recording is.

    if any(
        word in q
        for word in [
            "duration",
            "how long",
            "length",
        ]
    ):

        facts.append(
            f"Recording duration: {duration} seconds."
            if duration is not None
            else "Recording duration unavailable."
        )

    # ========================================================
    # 10. AGE ESTIMATION
    # ========================================================

    # Include age prediction only when requested.

    if "age" in prediction_types:

        # Retrieve the previously computed age result.
        age = predictions.get("age")

        # Check whether an age estimate is available.

        if age and age.get("estimated_age") is not None:

            facts.append(
                f"Estimated voice age: "
                f"{age['estimated_age']} years. "
                f"Displayed age range: "
                f"{age.get('approximate_age_range', 'unavailable')}. "
                "This is an uncertain estimate, "
                "not a verified chronological age. "
                "The displayed range is not calibrated."
            )

        else:
            facts.append(
                "Age prediction is currently unavailable."
            )

    # ========================================================
    # 11. VOICE CLASSIFICATION
    # ========================================================

    # Include voice-class results only when requested.

    if "voice_classification" in prediction_types:

        voice = predictions.get("voice_classification")

        # Check whether a voice-class result exists.

        if voice and voice.get("class") is not None:

            voice_class = voice["class"]

            facts.append(
                f"Voice classifier output: {voice_class}. "
                "The model uses child, female, and male "
                "training labels. These do not determine "
                "a speaker's gender identity. "
                "The result may be unreliable."
            )

            # The child class should not be interpreted
            # as a confirmed age category or gender.

            if voice_class == "child":
                facts.append(
                    "The child category is not a gender "
                    "classification. Do not infer that "
                    "the speaker is actually a child."
                )

        else:
            facts.append(
                "Voice classification is currently unavailable."
            )

    # ========================================================
    # 12. EMOTION RECOGNITION
    # ========================================================

    # Include emotion results only when requested.

    if "emotion" in prediction_types:

        emotion = predictions.get("emotion")

        # Safely retrieve the predicted emotion
        # when the result is a dictionary.

        label = (
            emotion.get("predicted_emotion")
            if isinstance(emotion, dict)
            else None
        )

        if label:

            facts.append(
                f"Estimated vocal emotion: {str(label).capitalize()}. "
                "This describes vocal expression, not verified feelings."
            )

        else:
            facts.append(
                "Emotion prediction is currently unavailable."
            )

    # ========================================================
    # 13. MODEL ERROR REPORTING
    # ========================================================

    # Retrieve errors reported by the prediction router.
    #
    # If no errors exist, use an empty dictionary.

    prediction_errors = predictions.get(
        "prediction_errors",
        {},
    )

    # Add each model error to the response.
    #
    # This makes unavailable prediction services
    # visible to the user.

    for model_name, error_message in prediction_errors.items():

        facts.append(
            f"{model_name} model status: {error_message}"
        )

    # ========================================================
    # 14. REQUESTED VISUALIZATIONS
    # ========================================================

    # Include the requested plot names in the text answer.

    if plots:

        facts.append(
            "Requested visualization: "
            + ", ".join(plots)
            + "."
        )

    # ========================================================
    # 15. FALLBACK RESPONSE
    # ========================================================

    # If no acoustic or prediction keywords matched,
    # return a general availability message.

    if not facts:

        facts.append(
            "Acoustic measurements are available "
            "for the uploaded recording."
        )

    # ========================================================
    # 16. CONSTRUCT FINAL RESPONSE
    # ========================================================

    # Join the collected factual statements into
    # one response string.
    #
    # Construct plot URLs for the requested graphs.
    #
    # The plotting endpoint generates the actual images;
    # this function only returns their URLs.

    return {
        "answer": " ".join(facts),

        "plots": [
            {
                "kind": kind,
                "url": f"/plots/{recording_id}/{kind}",
            }
            for kind in plots
        ],

        # Identifies the rule-based response method.
        "mode": "grounded-rule-router",
    }
