
"""
SpeechLab AI - Acoustic Visualization Module
=============================================

Description
-----------
This module generates visual representations of speech
signals using NumPy, Librosa, Parselmouth, and Matplotlib.

The module supports three types of acoustic plots:

1. Waveform
   Displays how the audio signal's amplitude changes
   over time.

2. Spectrogram
   Displays the frequency content of speech over time.
   The colors represent signal levels in decibels (dB)
   relative to the maximum spectral magnitude.

3. Pitch Contour
   Displays how the estimated fundamental frequency
   (F0) changes over time.
   Unvoiced frames are excluded from the plot.

All plots are generated as PNG images and returned
in an in-memory BytesIO buffer.

This module uses the non-interactive Matplotlib
backend, allowing plots to be generated on a server
without a graphical display.

Project: SpeechLab AI
Component: Acoustic Visualization
"""


# ============================================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================

# Provides an in-memory binary buffer for PNG output.
import io

# Used for numerical operations on audio arrays.
import numpy as np

# Provides audio processing functions, including STFT.
import librosa

# Provides plotting utilities for spectrograms.
import librosa.display

# Provides access to Praat's pitch estimation algorithm.
import parselmouth

# Matplotlib is used to create acoustic plots.
import matplotlib

# Select the non-interactive Agg backend.
#
# This allows Matplotlib to generate image files
# without opening a graphical window.
#
# The backend must be selected before importing pyplot.

matplotlib.use('Agg')

import matplotlib.pyplot as plt


# ============================================================
# 2. MAIN PLOTTING FUNCTION
# ============================================================

def make_plot(audio, sr, kind):
    """
    Generate an acoustic plot from an audio recording.

    Parameters
    ----------
    audio : array-like
        One-dimensional audio waveform containing samples.

    sr : int
        Sampling rate of the audio in Hz.

    kind : str
        Type of visualization to generate.

        Supported values:
            'waveform'
            'spectrogram'
            'pitch'

    Returns
    -------
    io.BytesIO
        In-memory buffer containing the PNG image.

        The buffer is positioned at the beginning
        so it can be read immediately.

    Raises
    ------
    ValueError
        If the requested plot type is unknown.

        Also raised when the recording is too short
        for the configured spectrogram calculation.

    Notes
    -----
    - The waveform is downsampled for plotting efficiency.
    - The spectrogram uses the Short-Time Fourier Transform.
    - Pitch is estimated using Praat via Parselmouth.
    - Unvoiced frames are not displayed in the pitch plot.
    """

    # --------------------------------------------------------
    # STEP 1: PREPARE AUDIO DATA
    # --------------------------------------------------------

    # Convert the input waveform into a NumPy array
    # with 64-bit floating-point precision.

    audio = np.asarray(
        audio,
        dtype=np.float64
    )

    # Calculate the total recording duration.
    #
    # Duration = number of samples / sampling rate

    duration = len(audio) / sr

    # --------------------------------------------------------
    # STEP 2: CREATE THE FIGURE
    # --------------------------------------------------------

    # Create a Matplotlib figure and axes.
    #
    # figsize=(11, 4):
    #     Sets figure width and height in inches.
    #
    # dpi=110:
    #     Sets the image resolution.

    fig, ax = plt.subplots(
        figsize=(11, 4),
        dpi=110
    )

    # ========================================================
    # OPTION 1: WAVEFORM
    # ========================================================

    if kind == 'waveform':

        # Reduce the number of plotted samples for efficiency.
        #
        # The step size is chosen to plot approximately
        # 12,000 samples or fewer.
        #
        # This only affects visualization, not the
        # original audio signal.

        step = max(
            1,
            len(audio) // 12000
        )

        # Create time values corresponding to the
        # selected audio samples.

        times = (
            np.arange(0, len(audio), step) / sr
        )

        # Plot amplitude against time.

        ax.plot(
            times,
            audio[::step],
            linewidth=0.65
        )

        # Set the vertical axis label.

        ax.set_ylabel('Amplitude')

        # Set the plot title.

        ax.set_title('Waveform')

    # ========================================================
    # OPTION 2: SPECTROGRAM
    # ========================================================

    elif kind == 'spectrogram':

        # Determine the FFT window size.
        #
        # The FFT size is the smaller of:
        # 1. 1024 samples
        # 2. The largest power of 2 not exceeding
        #    the recording length.
        #
        # This allows shorter recordings to use
        # a smaller FFT size.

        n_fft = min(
            1024,
            2 ** int(np.floor(np.log2(len(audio))))
        )

        # Reject recordings with fewer than
        # 64 samples for spectrogram generation.

        if n_fft < 64:
            raise ValueError(
                'Recording too short for spectrogram'
            )

        # Set hop length to one-quarter of FFT size.
        #
        # Hop length controls how far the analysis
        # window moves between consecutive frames.
        #
        # A smaller hop produces more closely spaced
        # time measurements.

        hop = max(
            1,
            n_fft // 4
        )

        # ----------------------------------------------------
        # STEP 3: COMPUTE SHORT-TIME FOURIER TRANSFORM
        # ----------------------------------------------------

        # STFT converts the audio waveform into
        # a time-frequency representation.
        #
        # Each column represents a short time frame.
        # Each row represents a frequency bin.

        stft = librosa.stft(
            audio,
            n_fft=n_fft,
            hop_length=hop
        )

        # ----------------------------------------------------
        # STEP 4: CONVERT MAGNITUDE TO DECIBELS
        # ----------------------------------------------------

        # np.abs(stft):
        #     Extracts the magnitude of the complex STFT.
        #
        # librosa.amplitude_to_db:
        #     Converts magnitude values into decibels.
        #
        # ref=np.max:
        #     Uses the maximum magnitude as the reference.
        #
        # The strongest magnitude is therefore
        # approximately 0 dB.

        db = librosa.amplitude_to_db(
            np.abs(stft),
            ref=np.max
        )

        # ----------------------------------------------------
        # STEP 5: DISPLAY THE SPECTROGRAM
        # ----------------------------------------------------

        # Display the time-frequency representation.
        #
        # x_axis='time':
        #     Horizontal axis represents time.
        #
        # y_axis='linear':
        #     Vertical axis represents frequency in Hz.
        #
        # cmap='magma':
        #     Uses the magma color map.
        #
        # vmin=-80, vmax=0:
        #     Sets the displayed decibel range.

        im = librosa.display.specshow(
            db,
            sr=sr,
            hop_length=hop,
            x_axis='time',
            y_axis='linear',
            ax=ax,
            cmap='magma',
            vmin=-80,
            vmax=0
        )

        # Add a color bar showing the relative
        # spectral level in decibels.

        fig.colorbar(
            im,
            ax=ax,
            label='Level (dB relative to peak)'
        )

        # Limit the displayed frequency range.
        #
        # Maximum displayed frequency is the smaller of:
        # 1. 5500 Hz
        # 2. Nyquist frequency (sr / 2)

        ax.set_ylim(
            0,
            min(5500, sr / 2)
        )

        # Add title and frequency-axis label.

        ax.set_title('Spectrogram')
        ax.set_ylabel('Frequency (Hz)')

    # ========================================================
    # OPTION 3: PITCH CONTOUR
    # ========================================================

    elif kind == 'pitch':

        # Convert the NumPy waveform into a
        # Parselmouth Sound object.

        sound = parselmouth.Sound(
            audio,
            sampling_frequency=sr
        )

        # Estimate pitch using Praat.
        #
        # time_step=0.01:
        #     Requests F0 estimates at approximately
        #     10-millisecond intervals.

        pitch = sound.to_pitch(
            time_step=0.01
        )

        # Extract estimated fundamental frequencies
        # and convert them to floating-point values.

        values = pitch.selected_array[
            'frequency'
        ].astype(float)

        # Replace unvoiced frames with NaN.
        #
        # Praat represents unvoiced frames using
        # zero frequency.
        #
        # Matplotlib does not draw lines through NaN,
        # so unvoiced intervals appear as gaps.

        values[values <= 0] = np.nan

        # Plot fundamental frequency against time.
        #
        # pitch.xs() returns the time positions
        # corresponding to pitch frames.

        ax.plot(
            pitch.xs(),
            values,
            linewidth=1.5
        )

        # Add labels and title.

        ax.set_ylabel('F0 (Hz)')

        ax.set_title(
            'Pitch contour (unvoiced frames omitted)'
        )

    # ========================================================
    # OPTION 4: INVALID PLOT TYPE
    # ========================================================

    else:

        # Reject unsupported visualization requests.

        raise ValueError(
            'Unknown plot type'
        )

    # ========================================================
    # 3. APPLY COMMON PLOT SETTINGS
    # ========================================================

    # Set the horizontal axis to cover the
    # complete recording duration.

    ax.set_xlim(
        0,
        duration
    )

    # Label the horizontal axis.

    ax.set_xlabel(
        'Time (seconds)'
    )

    # Add a light grid to make the plot easier to read.
    #
    # alpha=0.15 sets low grid opacity.

    ax.grid(
        alpha=0.15
    )

    # Adjust spacing to reduce overlap between
    # titles, labels, and plot elements.

    fig.tight_layout()

    # ========================================================
    # 4. SAVE THE PLOT INTO MEMORY
    # ========================================================

    # Create a binary memory buffer.
    #
    # The PNG image is stored here instead of
    # being saved as a physical file.

    output = io.BytesIO()

    # Save the figure into the buffer as PNG.

    fig.savefig(
        output,
        format='png'
    )

    # Close the figure to release Matplotlib resources.
    #
    # This is important for server applications that
    # may generate many plots.

    plt.close(fig)

    # Move the buffer pointer back to the beginning.
    #
    # This allows FastAPI or another function
    # to read the image data immediately.

    output.seek(0)

    # Return the PNG image buffer.

    return output
