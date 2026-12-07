
"""
SpeechLab AI - Groq Conversational Assistant
============================================

Purpose
-------
This module connects SpeechLab AI to a Groq-hosted
large language model through an OpenAI-compatible API.

It generates conversational explanations using:
1. Previously calculated acoustic measurements.
2. Grounded results from the rule-based router.
3. Visualization context.
4. Recent conversation history.
5. The user's current question.

The LLM explains supplied information rather than
directly analyzing the raw audio recording.

Main Functions
--------------
build_visualization_context():
    Describes the plots requested by the user.

explain():
    Sends grounded context to the LLM and returns
    its conversational response.
"""


# ============================================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================

# Access environment variables containing API settings.
import os

# Convert acoustic measurements into JSON text.
import json

# Handle filesystem paths.
from pathlib import Path

# Asynchronous HTTP client for communicating with Groq.
import httpx

# Load environment variables from a .env file.
from dotenv import load_dotenv

# Import the existing plot request detector.
from .chat import requested_plots


# ============================================================
# 2. ENVIRONMENT CONFIGURATION
# ============================================================

# Locate the project root directory.
#
# For app/llm.py, parents[1] refers to speechlab_ai/.

BASE_DIR = Path(__file__).resolve().parents[1]

# Load API configuration from the project's .env file.
#
# override=True allows values from .env to replace
# existing environment variables.

load_dotenv(BASE_DIR / ".env", override=True)


# ============================================================
# 3. SYSTEM INSTRUCTIONS FOR THE LLM
# ============================================================

# The system prompt defines the assistant's behavior.
#
# It instructs the LLM to:
# - Explain acoustic measurements in simple language.
# - Use only supplied measurements.
# - Avoid inventing model predictions.
# - Interpret visualization requests correctly.
# - Explain limitations of age and emotion predictions.
#
# This prompt guides model behavior but does not
# independently guarantee factual accuracy.

SYSTEM_PROMPT = """
You are SpeechLab AI, a friendly conversational assistant
helping beginners understand the acoustic characteristics
of their own voice.

GENERAL BEHAVIOR:
- Answer the user's actual question.
- Explain acoustic measurements in simple language.
- Assume the user may not know acoustic phonetics.
- Understand follow-up questions.
- Avoid repeating predefined answers unnecessarily.
- Respond conversationally, usually in 1-3 sentences.
- Use only measurements supplied by the application.
- Never invent measurements or prediction results.
- Never claim to have listened to the raw recording.
- Never claim to have visually inspected a graph.

ACOUSTIC MEASUREMENTS:
- F0 is the fundamental frequency of voiced speech
  and is closely related to perceived pitch.
- F1, F2 and F3 are formant frequencies associated
  with vocal-tract resonances.
- The supplied formant medians are exploratory
  aggregate estimates, not vowel-specific measurements.
- RMS represents the signal's amplitude level;
  it is not automatically an absolute loudness measure.
- A pitch value should not automatically be described
  as high or low without an appropriate comparison.
- Explain uncertainty when a measurement is unreliable.

VISUALIZATIONS:
The SpeechLab AI application can display:
1. Waveforms
2. Spectrograms
3. Pitch contours

The application handles generating and displaying graphs.
You provide the accompanying explanation.

When visualization context says that a plot URL
has been prepared:
- Acknowledge that the plot has been prepared.
- Say that it should appear below your response.
- Explain briefly what the plot represents.
- Do not say you cannot display the graph.
- Do not direct the user to another application or view.
- Do not claim the image loaded successfully.
- Do not invent observations about the actual graph.

For spectrograms:
- The horizontal axis represents time.
- The vertical axis represents frequency.
- Color or intensity represents acoustic energy.
- Do not claim particular bands or formants are visible
  unless actual plot analysis was supplied.

For pitch contours:
- Explain that they show estimated F0 over time
  during voiced portions of speech.
- Do not confuse pitch with intensity.

For waveforms:
- Explain that they show audio amplitude over time.

AGE AND VOICE CLASSIFICATION:
- Age predictions are uncertain model estimates.
- Never present estimated age as verified chronological age.
- Voice classification labels do not establish
  a person's gender identity.

EMOTION:
- Emotion predictions estimate patterns of vocal expression.
- They do not establish the speaker's actual feelings.
- Do not invent confidence values.
- If emotion prediction is unavailable, say so.

If information is unavailable, acknowledge the limitation
instead of guessing.
"""


# ============================================================
# 4. BUILD VISUALIZATION CONTEXT
# ============================================================

def build_visualization_context(question: str) -> str:
    """
    Generate textual context about requested plots.

    Parameters
    ----------
    question : str
        User's natural-language question.

    Returns
    -------
    str
        Description of the requested visualizations.

    Important
    ---------
    This function does not generate images or verify
    whether the frontend successfully displayed them.
    """

    # Identify the plots requested by the user.
    #
    # Possible values:
    # waveform, spectrogram, pitch.

    plots = requested_plots(question)

    # If no visualization is requested,
    # return a message indicating that no plot URL
    # was identified.

    if not plots:
        return (
            "No plot URL was identified from this question."
        )

    # Define a description for each supported plot type.
    #
    # These messages tell the LLM that the application
    # has prepared the corresponding plot URL.

    descriptions = {
        "spectrogram": (
            "A spectrogram URL has been prepared. "
            "The frontend is expected to display the "
            "spectrogram below the chat response."
        ),

        "waveform": (
            "A waveform URL has been prepared. "
            "The frontend is expected to display the "
            "waveform below the chat response."
        ),

        "pitch": (
            "A pitch contour URL has been prepared. "
            "The frontend is expected to display the "
            "pitch graph below the chat response."
        ),
    }

    # Return descriptions for the requested plot types.
    #
    # Multiple descriptions are separated by newlines.

    return "\n".join(
        descriptions[kind]
        for kind in plots
        if kind in descriptions
    )


# ============================================================
# 5. CONVERSATIONAL LLM FUNCTION
# ============================================================

async def explain(
    question: str,
    features: dict,
    rule_answer: str,
    history: list | None = None,
) -> str | None:
    """
    Generate a conversational acoustic explanation.

    Parameters
    ----------
    question : str
        User's current question.

    features : dict
        Acoustic measurements calculated by SpeechLab AI.

    rule_answer : str
        Grounded information produced by the
        rule-based response router.

    history : list or None
        Previous conversation messages.

    Returns
    -------
    str or None
        Generated conversational explanation.

    Raises
    ------
    RuntimeError
        If API configuration, communication,
        or response parsing fails.

    Notes
    -----
    This function uses asynchronous HTTP requests
    so the application can await the LLM response.
    """

    # --------------------------------------------------------
    # STEP 1: READ API KEY
    # --------------------------------------------------------

    # Retrieve the API key from environment variables.
    #
    # strip() removes surrounding whitespace.

    api_key = os.getenv(
        "SPEECHLAB_API_KEY", ""
    ).strip()

    # Stop if the API key is missing.
    #
    # Without a valid key, the service cannot
    # authenticate with the Groq API.

    if not api_key:
        raise RuntimeError(
            "SPEECHLAB_API_KEY is missing from .env"
        )

    # --------------------------------------------------------
    # STEP 2: READ API ENDPOINT CONFIGURATION
    # --------------------------------------------------------

    # Retrieve the API base URL.
    #
    # Use the Groq OpenAI-compatible endpoint
    # when no custom value is configured.
    #
    # rstrip("/") removes trailing slashes.

    base_url = os.getenv(
        "SPEECHLAB_API_BASE",
        "https://api.groq.com/openai/v1",
    ).strip().rstrip("/")

    # Retrieve the configured language model.
    #
    # The default model is openai/gpt-oss-20b.

    model = os.getenv(
        "SPEECHLAB_MODEL",
        "openai/gpt-oss-20b",
    ).strip()

    # Construct the chat completion endpoint.

    endpoint = f"{base_url}/chat/completions"

    # --------------------------------------------------------
    # STEP 3: DETERMINE VISUALIZATION CONTEXT
    # --------------------------------------------------------

    # Identify whether the question requests
    # a waveform, spectrogram, or pitch contour.

    visualization_context = build_visualization_context(
        question
    )

    # --------------------------------------------------------
    # STEP 4: INITIALIZE MESSAGE LIST
    # --------------------------------------------------------

    # Begin with the system instructions.
    #
    # The system role provides the assistant's
    # general behavior and interpretation rules.

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        }
    ]

    # --------------------------------------------------------
    # STEP 5: INCLUDE RECENT CONVERSATION HISTORY
    # --------------------------------------------------------

    # Include at most the last eight history entries.
    #
    # This helps the LLM understand follow-up questions.
    #
    # Only user and assistant messages are accepted.

    for turn in (history or [])[-8:]:

        if (
            isinstance(turn, dict)
            and turn.get("role") in ("user", "assistant")
        ):

            # Limit each message to 1200 characters.
            #
            # This reduces excessively large inputs.

            messages.append(
                {
                    "role": turn["role"],
                    "content": str(
                        turn.get("content", "")
                    )[:1200],
                }
            )

    # --------------------------------------------------------
    # STEP 6: ADD GROUNDED ACOUSTIC INFORMATION
    # --------------------------------------------------------

    # Construct the current user message using:
    #
    # 1. Acoustic measurements
    # 2. Grounded router output
    # 3. Visualization context
    # 4. Current user question
    #
    # json.dumps() converts the measurement dictionary
    # into readable JSON text.
    #
    # default=str allows values that are not directly
    # JSON-serializable to be represented as strings.

    messages.append(
        {
            "role": "user",
            "content": (
                "CURRENT ACOUSTIC MEASUREMENTS:\n"
                + json.dumps(
                    features,
                    indent=2,
                    default=str,
                )
                + "\n\nGROUNDED TOOL RESULT:\n"
                + str(rule_answer)
                + "\n\nVISUALIZATION CONTEXT:\n"
                + visualization_context
                + "\n\nUSER QUESTION:\n"
                + question
                + "\n\nAnswer the user's question "
                  "using the grounded information. "
                  "Do not contradict the visualization "
                  "context or invent plot observations."
            ),
        }
    )

    # --------------------------------------------------------
    # STEP 7: PREPARE API REQUEST
    # --------------------------------------------------------

    # Define the request payload.
    #
    # model:
    #     Selects the language model.
    #
    # messages:
    #     Contains system instructions, history,
    #     and the current grounded question.
    #
    # temperature=0.2:
    #     Requests relatively low output randomness.
    #
    # max_tokens=350:
    #     Limits the number of generated output tokens.

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 350,
    }

    # --------------------------------------------------------
    # STEP 8: SEND ASYNCHRONOUS HTTP REQUEST
    # --------------------------------------------------------

    # Create an asynchronous HTTP client.
    #
    # timeout=20.0 sets the request timeout configuration.

    async with httpx.AsyncClient(
        timeout=20.0
    ) as client:

        try:

            # Send the chat completion request.
            #
            # The API key is included in the
            # Authorization header.
            #
            # json=payload serializes the request
            # body into JSON.

            response = await client.post(
                endpoint,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )

            # Raise an exception for unsuccessful
            # HTTP status codes.

            response.raise_for_status()

        # ----------------------------------------------------
        # STEP 9: HANDLE HTTP ERRORS
        # ----------------------------------------------------

        except httpx.HTTPStatusError as exc:

            # Retrieve a limited portion of the API's
            # error response for debugging.

            error_body = exc.response.text[:1000]

            raise RuntimeError(
                f"Groq API error "
                f"{exc.response.status_code}: "
                f"{error_body}"
            ) from exc

        # ----------------------------------------------------
        # STEP 10: HANDLE CONNECTION ERRORS
        # ----------------------------------------------------

        except httpx.RequestError as exc:

            # Handle network failures, connection errors,
            # and request timeouts.

            raise RuntimeError(
                f"Groq connection error: {exc}"
            ) from exc

    # --------------------------------------------------------
    # STEP 11: PARSE THE LLM RESPONSE
    # --------------------------------------------------------

    try:

        # Convert the API response into a dictionary.

        result = response.json()

        # Extract the assistant's generated message.
        #
        # Expected response structure:
        #
        # choices[0]
        #     -> message
        #         -> content

        answer = result["choices"][0]["message"][
            "content"
        ]

        # Ensure the response content is text.

        if not isinstance(answer, str):
            raise ValueError(
                "Groq returned an invalid response."
            )

        # Remove surrounding whitespace and
        # return the generated explanation.

        return answer.strip()

    # --------------------------------------------------------
    # STEP 12: HANDLE INVALID API RESPONSES
    # --------------------------------------------------------

    except (KeyError, IndexError, TypeError, ValueError) as exc:

        # Raise a readable error when the API response
        # does not have the expected structure.

        raise RuntimeError(
            "Unable to parse the Groq response."
        ) from exc
