const $ = id => document.getElementById(id);


let context = null;

let processor = null;

let source = null;

let stream = null;

let chunks = [];


let wav = null;

let audioFilename = "recording.wav";

let audioUrl = null;


let recordingId = null;

let history = [];

let waiting = false;

let processing = false;


// -------------------------------

// Interface helpers

// -------------------------------


function bubble(role, text) {

  const div = document.createElement("div");


  div.className = "bubble " + role;

  div.textContent = text;


  $("messages").appendChild(div);

  $("messages").scrollTop =

    $("messages").scrollHeight;


  return div;

}


// Speech-only acknowledgements: never inserted into chat bubbles.

let voiceGeneration = 0;

let activeVoice = null;

const intros = {

  age: ["Ooh, age from a voice? That's tricky. Let me guess!", "Hmm, let me make a careful guess!"],

  emotion: ["Hmm, let me listen to the expression in your voice.", "Ooh, interesting! Let me take a guess."],

  general: ["Hmm, interesting question!", "Let me think about that for a moment."]

};

function voiceKind(question) {

  if (/\b(age|how old|years old)\b/i.test(question)) return "age";

  if (/\b(emotion|emotional|happy|sad|angry|mood|feeling)\b/i.test(question)) return "emotion";

  return "general";

}

function stopVoice() {

  voiceGeneration++;

  if (activeVoice) { activeVoice.pause(); activeVoice = null; }

  if ("speechSynthesis" in window) speechSynthesis.cancel();

}

async function fetchVoice(text, emotion = "neutral") {

  const response = await fetch("/tts", {

    method: "POST", headers: { "Content-Type": "application/json" },

    body: JSON.stringify({ text, emotion, speaker: "emily" })

  });

  if (!response.ok) throw new Error("Voice unavailable");

  return URL.createObjectURL(await response.blob());

}

async function playVoiceUrl(url, generation) {

  if (generation !== voiceGeneration || !$('speak').checked) {

    URL.revokeObjectURL(url); return;

  }

  const audio = new Audio(url);

  activeVoice = audio;

  try {

    await audio.play();

    await new Promise(resolve => {

      audio.onended = resolve;

      audio.onerror = resolve;

      audio.onpause = resolve;

    });

  } finally {

    if (activeVoice === audio) activeVoice = null;

    URL.revokeObjectURL(url);

  }

}

function beginVoiceQuestion(question) {

  stopVoice();

  const generation = voiceGeneration;

  if (!$('speak').checked) return { generation, intro: Promise.resolve() };

  const kind = voiceKind(question);

  const choices = intros[kind];

  const phrase = choices[Math.floor(Math.random() * choices.length)];

  // Concurrent with /chat; if voice fails, analysis continues.

  const intro = fetchVoice(phrase, kind === "general" ? "neutral" : "surprised")

    .then(url => playVoiceUrl(url, generation))

    .catch(error => console.warn("Intro voice:", error));

  return { generation, intro };

}

async function finishVoiceQuestion(voice, text, emotion) {

  if (!$('speak').checked || voice.generation !== voiceGeneration) return;

  try {

    const audioUrl = await fetchVoice(text, emotion || "neutral");

    await voice.intro;

    await playVoiceUrl(audioUrl, voice.generation);

  } catch (error) {

    console.warn("SpeechLab voice:", error);

  }

}

$('speak').addEventListener('change', () => {

  if (!$('speak').checked) stopVoice();

});


function setChatEnabled(enabled) {

  $("question").disabled = !enabled;

  $("ask").disabled = !enabled;

  $("voiceask").disabled = !enabled;

}


function clearConversation() {

  stopVoice();

  recordingId = null;

  history = [];


  setChatEnabled(false);


  $("chatplots").replaceChildren();

  $("chatstatus").textContent =

    "Waiting for audio";


  $("messages").replaceChildren();


  bubble(

    "assistant",

    "Your new recording will be analyzed privately. " +

    "Once it is ready, ask me anything about its " +

    "acoustic characteristics."

  );

}


function setAudio(file, filename) {

  if (audioUrl) {

    URL.revokeObjectURL(audioUrl);

  }


  wav = file;

  audioFilename = filename;


  audioUrl = URL.createObjectURL(file);

  $("player").src = audioUrl;


  clearConversation();


  $("analyze").disabled = false;

  $("status").textContent =

    "Audio selected. Ready to process.";

}


// -------------------------------

// Convert microphone samples

// to WAV format

// -------------------------------


function makeWav(samples, rate) {

  const buffer =

    new ArrayBuffer(44 + samples.length * 2);


  const view = new DataView(buffer);


  function writeString(position, value) {

    for (let i = 0; i < value.length; i++) {

      view.setUint8(

        position + i,

        value.charCodeAt(i)

      );

    }

  }


  writeString(0, "RIFF");


  view.setUint32(

    4,

    36 + samples.length * 2,

    true

  );


  writeString(8, "WAVE");

  writeString(12, "fmt ");


  view.setUint32(16, 16, true);

  view.setUint16(20, 1, true);

  view.setUint16(22, 1, true);


  view.setUint32(24, rate, true);

  view.setUint32(28, rate * 2, true);


  view.setUint16(32, 2, true);

  view.setUint16(34, 16, true);


  writeString(36, "data");


  view.setUint32(

    40,

    samples.length * 2,

    true

  );


  samples.forEach((sample, i) => {

    const clamped = Math.max(

      -1,

      Math.min(1, sample)

    );


    view.setInt16(

      44 + i * 2,

      clamped < 0

        ? clamped * 32768

        : clamped * 32767,

      true

    );

  });


  return new Blob(

    [buffer],

    { type: "audio/wav" }

  );

}


// -------------------------------

// Start microphone recording

// -------------------------------


$("start").onclick = async () => {

  try {

    stream =

      await navigator.mediaDevices.getUserMedia({

        audio: true

      });


    context = new AudioContext();


    source =

      context.createMediaStreamSource(stream);


    processor =

      context.createScriptProcessor(4096, 1, 1);


    chunks = [];


    processor.onaudioprocess = event => {

      chunks.push(

        new Float32Array(

          event.inputBuffer.getChannelData(0)

        )

      );

    };


    source.connect(processor);

    processor.connect(context.destination);


    clearConversation();


    $("start").disabled = true;

    $("stop").disabled = false;

    $("analyze").disabled = true;

    $("audiofile").disabled = true;


    $("status").textContent =

      "Recording...";


  } catch (error) {

    $("status").textContent =

      "Microphone error: " + error.message;

  }

};


// -------------------------------

// Stop microphone recording

// -------------------------------


$("stop").onclick = async () => {

  if (!context || !processor) return;


  processor.disconnect();

  source.disconnect();


  stream.getTracks().forEach(track => {

    track.stop();

  });


  const rate = context.sampleRate;


  await context.close();


  const length = chunks.reduce(

    (total, chunk) => total + chunk.length,

    0

  );


  const samples = new Float32Array(length);


  let offset = 0;


  for (const chunk of chunks) {

    samples.set(chunk, offset);

    offset += chunk.length;

  }


  const audioBlob = makeWav(samples, rate);


  setAudio(audioBlob, "recording.wav");


  $("start").disabled = false;

  $("stop").disabled = true;

  $("audiofile").disabled = false;


  $("status").textContent =

    "Recording ready. Click Process audio.";

};


// -------------------------------

// Upload audio file

// -------------------------------


$("audiofile").addEventListener(

  "change",

  event => {

    const file = event.target.files[0];


    if (!file) return;


    setAudio(file, file.name);


    $("status").textContent =

      "Selected: " + file.name +

      ". Click Process audio.";

  }

);


// -------------------------------

// Background acoustic analysis

// -------------------------------


$("analyze").onclick = async () => {

  if (!wav || processing) return;


  processing = true;


  $("analyze").disabled = true;

  $("start").disabled = true;

  $("audiofile").disabled = true;


  setChatEnabled(false);


  $("status").textContent =

    "Processing your audio...";


  const form = new FormData();


  form.append(

    "file",

    wav,

    audioFilename

  );


  try {

    const response = await fetch(

      "/analyze",

      {

        method: "POST",

        body: form

      }

    );


    const result = await response.json();


    if (!response.ok) {

      throw new Error(

        typeof result.detail === "string"

          ? result.detail

          : JSON.stringify(result.detail)

      );

    }


    if (!result.recording_id) {

      throw new Error(

        "Server did not return a recording ID."

      );

    }


    recordingId = result.recording_id;


    // Measurements remain in the backend.

    // Do not display them automatically.

    // Do not load any plots here.


    setChatEnabled(true);


    $("status").textContent =

      "Audio ready. Ask me a question.";


    $("chatstatus").textContent =

      "Ready";


    bubble(

      "assistant",

      "I've processed your audio. " +

      "What would you like to know about it?"

    );


    $("question").focus();


  } catch (error) {

    $("status").textContent =

      "Processing error: " + error.message;


    $("chatstatus").textContent =

      "Audio processing failed";


  } finally {

    processing = false;


    $("analyze").disabled = false;

    $("start").disabled = false;

    $("audiofile").disabled = false;

  }

};


// -------------------------------

// Display requested graphs

// -------------------------------


function displayPlots(plots) {

  if (!Array.isArray(plots)) return;


  const target = $("chatplots");


  // Only display plots explicitly returned

  // by the chat endpoint.


  target.replaceChildren();


  for (const plot of plots) {

    if (!plot || !plot.url) continue;


    const heading =

      document.createElement("h3");


    heading.textContent =

      plot.kind || "Acoustic graph";


    const img =

      document.createElement("img");


    const separator =

      plot.url.includes("?") ? "&" : "?";


    img.src =

      plot.url +

      separator +

      "t=" +

      Date.now();


    img.alt =

      plot.kind || "Acoustic visualization";


    img.className = "graph";


    img.onerror = () => {

      heading.textContent +=

        " — failed to load";

    };


    target.append(heading, img);

  }

}


// -------------------------------

// Conversational questions

// -------------------------------


async function sendQuestion() {

  if (!recordingId || waiting) return;


  const question =

    $("question").value.trim();


  if (!question) return;


  $("question").value = "";


  bubble("user", question);


  waiting = true;


  $("ask").disabled = true;

  $("voiceask").disabled = true;


  $("chatstatus").textContent = "Ready";

  const voice = beginVoiceQuestion(question);

  let pending = null;


  try {

    const response = await fetch(

      "/chat",

      {

        method: "POST",


        headers: {

          "Content-Type": "application/json"

        },


        body: JSON.stringify({

          recording_id: recordingId,

          question: question,

          history: history

        })

      }

    );


    const result = await response.json();


    if (!response.ok) {

      throw new Error(

        typeof result.detail === "string"

          ? result.detail

          : JSON.stringify(result.detail)

      );

    }


    const answer =

      result.answer ||

      "I couldn't generate an answer.";


    pending = bubble("assistant", answer);


    history.push(

      {

        role: "user",

        content: question

      },

      {

        role: "assistant",

        content: answer

      }

    );


    history = history.slice(-12);


    if (result.llm_error) {

      console.warn(

        "SpeechLab AI:",

        result.llm_error

      );


      $("chatstatus").textContent =

        "AI unavailable: " +

        result.llm_error;

    } else {

      $("chatstatus").textContent =

        "Ready";

    }


    // Only display plots requested

    // through the backend chat logic.

    displayPlots(result.plots);


    // Don't await TTS: UI stays responsive and chat content remains factual.

    void finishVoiceQuestion(voice, result.spoken_answer || answer, result.spoken_emotion);


  } catch (error) {

    stopVoice();

    bubble("assistant", "I couldn't complete that request: " + error.message);


    $("chatstatus").textContent =

      "Request failed";


  } finally {

    waiting = false;


    if (recordingId) {

      $("ask").disabled = false;

      $("voiceask").disabled = false;

    }

  }

}


// -------------------------------

// Send text question

// -------------------------------


$("ask").onclick = sendQuestion;


$("question").addEventListener(

  "keydown",

  event => {

    if (event.key === "Enter") {

      sendQuestion();

    }

  }

);


// -------------------------------

// Voice questions

// -------------------------------


// ==========================================
// Faster-Whisper voice questions
// First click starts; second click stops and sends WAV to /asr.
// The existing long-form recording feature is unchanged.
// ==========================================

let questionCapture = null;
let questionTranscribing = false;

async function stopVoiceQuestion() {
  const capture = questionCapture;
  if (!capture) return;

  questionCapture = null;
  questionTranscribing = true;
  $("voiceask").disabled = true;

  try {
    capture.processor.disconnect();
    capture.source.disconnect();
    capture.output.disconnect();
    capture.stream.getTracks().forEach(track => track.stop());

    const sampleRate = capture.context.sampleRate;
    await capture.context.close();

    const total = capture.chunks.reduce((sum, item) => sum + item.length, 0);
    if (!total) throw new Error("No microphone audio captured");

    const samples = new Float32Array(total);
    let offset = 0;
    for (const item of capture.chunks) {
      samples.set(item, offset);
      offset += item.length;
    }

    const wavBlob = makeWav(samples, sampleRate);
    const form = new FormData();
    form.append("file", wavBlob, "question.wav");

    $("chatstatus").textContent = "Transcribing your question...";
    const response = await fetch("/asr", {
      method: "POST",
      body: form
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.detail || "Transcription failed");
    }

    const transcript = (result.text || "").trim();
    if (!transcript) throw new Error("No speech recognized. Please try again.");

    console.log("Faster-Whisper:", {
      language: result.language,
      asr_ms: result.asr_ms,
      text: transcript
    });

    $("question").value = transcript;
    $("chatstatus").textContent = "Question recognized";
    await sendQuestion();

  } catch (error) {
    console.error("Voice question failed:", error);
    $("chatstatus").textContent = "Voice question error: " + error.message;
  } finally {
    questionTranscribing = false;
    $("voiceask").disabled = !recordingId || waiting;
  }
}

$("voiceask").onclick = async () => {
  if (questionTranscribing || waiting || !recordingId) return;

  if (questionCapture) {
    await stopVoiceQuestion();
    return;
  }

  let micStream = null;
  let audioContext = null;
  try {
    stopVoice();
    micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioContext = new AudioContext();
    await audioContext.resume();

    const micSource = audioContext.createMediaStreamSource(micStream);
    const micProcessor = audioContext.createScriptProcessor(4096, 1, 1);
    const mutedOutput = audioContext.createGain();
    mutedOutput.gain.value = 0;
    const recordedChunks = [];

    micProcessor.onaudioprocess = event => {
      recordedChunks.push(
        new Float32Array(event.inputBuffer.getChannelData(0))
      );
    };

    micSource.connect(micProcessor);
    micProcessor.connect(mutedOutput);
    mutedOutput.connect(audioContext.destination);

    questionCapture = {
      stream: micStream,
      context: audioContext,
      source: micSource,
      processor: micProcessor,
      output: mutedOutput,
      chunks: recordedChunks
    };
    $("chatstatus").textContent =
      "Recording question... Click microphone again to stop.";
  } catch (error) {
    if (micStream) micStream.getTracks().forEach(track => track.stop());
    if (audioContext && audioContext.state !== "closed") {
      await audioContext.close();
    }
    $("chatstatus").textContent = "Microphone error: " + error.message;
  }
};
