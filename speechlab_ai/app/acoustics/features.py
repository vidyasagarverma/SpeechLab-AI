
"""
SpeechLab AI - Acoustic Feature Analysis
========================================

Description
-----------
This module extracts basic acoustic features from a speech
recording using NumPy and Parselmouth (Praat).

Features Extracted
------------------
1. Duration - Total recording length in seconds.
2. F0 - Mean fundamental frequency (pitch) in Hz.
3. RMS - Root Mean Square amplitude of the signal.
4. F1 - First formant frequency in Hz.
5. F2 - Second formant frequency in Hz.
6. F3 - Third formant frequency in Hz.

The formant values are calculated as medians across
voiced frames. They are not specific to individual vowels.

Input
-----
audio : numpy.ndarray
    One-dimensional array containing audio samples.

sr : int
    Sampling rate of the audio in Hz.

Output
------
dict
    Dictionary containing extracted acoustic measurements.

Project: SpeechLab AI
Module: Acoustic Analysis
"""

# ============================================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================

# NumPy is used for numerical operations on audio samples.
import numpy as np

# Librosa is a library for audio and music signal processing.
# Note: It is imported here but not used in this function.
import librosa

# Parselmouth provides Python access to Praat's acoustic
# analysis algorithms, including pitch and formant estimation.
import parselmouth


# ============================================================
# 2. MAIN ACOUSTIC ANALYSIS FUNCTION
# ============================================================

def analyze(audio: np.ndarray, sr: int) -> dict:
    """
    Extract acoustic features from an audio recording.

    Parameters
    ----------
    audio : np.ndarray
        Audio waveform represented as a NumPy array.

    sr : int
        Audio sampling rate in Hz.

    Returns
    -------
    dict
        duration_s:
            Total duration of the recording in seconds.

        mean_f0_hz:
            Mean fundamental frequency across voiced frames.
            Returns None if no voiced frames are detected.

        rms:
            Root Mean Square amplitude of the audio signal.

        formant_medians_hz:
            Median values of F1, F2, and F3 across voiced
            frames. Missing estimates are returned as None.

        note:
            Explains the exploratory nature of the formant
            estimates.

    Raises
    ------
    ValueError
        If the input audio array is empty.
    """

    # --------------------------------------------------------
    # STEP 1: PREPARE THE AUDIO DATA
    # --------------------------------------------------------

    # Convert input audio into a NumPy array of float64.
    # Double precision is used for numerical calculations.

    audio = np.asarray(audio, dtype=np.float64)

    # Check whether the recording contains any samples.
    # If the audio array is empty, stop the analysis.

    if audio.size == 0:
        raise ValueError('Empty recording')

    # --------------------------------------------------------
    # STEP 2: CREATE A PARSELMOUTH SOUND OBJECT
    # --------------------------------------------------------

    # Convert the NumPy waveform into a Parselmouth Sound
    # object so that Praat's analysis methods can be used.
    #
    # sampling_frequency specifies the audio sample rate.

    sound = parselmouth.Sound(
        audio,
        sampling_frequency=sr
    )

    # --------------------------------------------------------
    # STEP 3: EXTRACT FUNDAMENTAL FREQUENCY (F0)
    # --------------------------------------------------------

    # Estimate the pitch contour using Praat.
    #
    # time_step=0.01:
    #     Requests pitch measurements at approximately
    #     10-millisecond intervals.

    pitch = sound.to_pitch(time_step=0.01)

    # Extract the estimated fundamental frequencies.
    #
    # In Parselmouth, unvoiced frames have frequency 0.

    voiced = pitch.selected_array['frequency']

    # Keep only positive F0 values.
    # This removes frames classified as unvoiced.

    voiced = voiced[voiced > 0]

    # --------------------------------------------------------
    # STEP 4: CALCULATE RMS AMPLITUDE
    # --------------------------------------------------------

    # RMS stands for Root Mean Square.
    #
    # It measures the average amplitude magnitude of
    # the recorded signal.
    #
    # Formula:
    # RMS = sqrt(mean(audio^2))
    #
    # RMS is not the same as perceived loudness.

    rms = float(
        np.sqrt(np.mean(audio ** 2))
    )

    # --------------------------------------------------------
    # STEP 5: ESTIMATE FORMANT FREQUENCIES
    # --------------------------------------------------------

    # Use Praat's Burg formant estimation algorithm.
    #
    # time_step=0.01:
    #     Requests formant measurements every 10 ms.
    #
    # maximum_formant=5500:
    #     Sets the maximum formant frequency used by
    #     the estimation algorithm to 5500 Hz.
    #
    # Formants represent resonances of the vocal tract.

    formants = sound.to_formant_burg(
        time_step=0.01,
        maximum_formant=5500
    )

    # Create a dictionary to store measurements for:
    #
    # F1 - First formant
    # F2 - Second formant
    # F3 - Third formant

    samples = {
        f'F{i}': []
        for i in (1, 2, 3)
    }

    # --------------------------------------------------------
    # STEP 6: COLLECT FORMANTS FROM VOICED FRAMES
    # --------------------------------------------------------

    # Loop through the time positions of the pitch frames.

    for t in pitch.xs():

        # Check whether the current frame is voiced.
        #
        # A pitch value <= 0 indicates an unvoiced frame.
        # Skip such frames when collecting formants.

        if pitch.get_value_at_time(float(t)) <= 0:
            continue

        # Extract the first three formant frequencies
        # at the current time position.

        for i in (1, 2, 3):

            # Obtain the estimated frequency of formant i.

            value = formants.get_value_at_time(
                i,
                float(t)
            )

            # Check that the estimated value is finite.
            #
            # This excludes NaN and infinite values.

            if np.isfinite(value):

                # Store the valid formant measurement.

                samples[f'F{i}'].append(
                    float(value)
                )

    # --------------------------------------------------------
    # STEP 7: PREPARE AND RETURN ANALYSIS RESULTS
    # --------------------------------------------------------

    # Duration:
    # Number of samples divided by sampling rate.
    #
    # Mean F0:
    # Average of all detected positive pitch values.
    #
    # RMS:
    # Root Mean Square amplitude.
    #
    # Formant medians:
    # Median of valid F1, F2, and F3 measurements.
    #
    # If no valid values exist, return None.

    return {
        'duration_s': round(
            len(audio) / sr,
            3
        ),

        'mean_f0_hz': (
            round(float(np.mean(voiced)), 1)
            if voiced.size
            else None
        ),

        'rms': round(
            rms,
            5
        ),

        'formant_medians_hz': {
            key: (
                round(float(np.median(vals)), 1)
                if vals
                else None
            )
            for key, vals in samples.items()
        },

        'note': (
            'Formant estimates across voiced frames '
            'are exploratory, not vowel-specific.'
        )
    }
