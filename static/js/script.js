/* Frontend behaviour for the speech quality analysis UI.
 *
 * Responsibilities:
 * 1. Microphone capture with MediaRecorder, then client-side decoding and
 *    16-bit PCM WAV encoding via WebAudio. Encoding to WAV in the browser
 *    matters: the server then always receives a plain PCM container it can
 *    decode, even when Python soundfile/librosa on the lab machine lacks
 *    codec support for webm/opus.
 * 2. Upload submission with a status line, reusing the same /analyze
 *    endpoint that the plain HTML form uses when JavaScript is disabled.
 */

"use strict";

const MAX_BYTES = 25 * 1024 * 1024;

/* ---------- WAV encoding (mono, 16-bit PCM) ---------------------------- */

function encodeWavFromAudioBuffer(buffer) {
  const channelCount = buffer.numberOfChannels;
  const frames = buffer.length;
  const sampleRate = buffer.sampleRate;
  const channels = [];
  for (let c = 0; c < channelCount; c += 1) channels.push(buffer.getChannelData(c));

  const bytesPerSample = 2;
  const dataSize = frames * bytesPerSample;
  const arrayBuffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(arrayBuffer);

  const writeAscii = (offset, text) => {
    for (let i = 0; i < text.length; i += 1) view.setUint8(offset + i, text.charCodeAt(i));
  };

  writeAscii(0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);                 // PCM
  view.setUint16(22, 1, true);                 // mono after downmix
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * bytesPerSample, true);
  view.setUint16(32, bytesPerSample, true);
  view.setUint16(34, 16, true);
  writeAscii(36, "data");
  view.setUint32(40, dataSize, true);

  let offset = 44;
  for (let frame = 0; frame < frames; frame += 1) {
    let sample = 0;
    for (let c = 0; c < channelCount; c += 1) sample += channels[c][frame];
    sample = Math.max(-1, Math.min(1, sample / channelCount));
    view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
    offset += bytesPerSample;
  }
  return new Blob([arrayBuffer], { type: "audio/wav" });
}

async function blobToWavFile(blob) {
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  const context = new AudioContextClass();
  try {
    const decoded = await context.decodeAudioData(await blob.arrayBuffer());
    const wavBlob = encodeWavFromAudioBuffer(decoded);
    return new File([wavBlob], "microphone-recording.wav", { type: "audio/wav" });
  } finally {
    context.close();
  }
}

/* ---------- Recording flow ---------------------------------------------- */

let mediaRecorder = null;
let recordedChunks = [];

function setRecordStatus(text) {
  document.getElementById("recordStatus").textContent = text;
}

document.getElementById("startRecording").addEventListener("click", async () => {
  if (!navigator.mediaDevices || !window.MediaRecorder) {
    setRecordStatus("This browser cannot record audio.");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recordedChunks = [];
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = (event) => {
      if (event.data.size > 0) recordedChunks.push(event.data);
    };
    mediaRecorder.onstop = async () => {
      stream.getTracks().forEach((track) => track.stop());
      document.getElementById("stopRecording").disabled = true;
      setRecordStatus("Converting recording to WAV and analyzing...");
      try {
        const wavFile = await blobToWavFile(new Blob(recordedChunks, { type: mediaRecorder.mimeType }));
        await submitAnalysis(wavFile, document.getElementById("recordStatus"));
      } catch (error) {
        setRecordStatus("Conversion failed: " + error.message);
      }
    };
    mediaRecorder.start();
    document.getElementById("stopRecording").disabled = false;
    setRecordStatus("Recording... speak now, then press Stop & analyze.");
  } catch (error) {
    setRecordStatus("Microphone permission denied or unavailable.");
  }
});

document.getElementById("stopRecording").addEventListener("click", () => {
  if (mediaRecorder && mediaRecorder.state !== "inactive") mediaRecorder.stop();
});

/* ---------- Upload flow -------------------------------------------------- */

async function submitAnalysis(file, statusElement) {
  if (file.size > MAX_BYTES) {
    statusElement.textContent = "File is larger than 25 MB.";
    return;
  }
  const formData = new FormData();
  formData.append("audio", file, file.name);
  try {
    const response = await fetch("/analyze", { method: "POST", body: formData });
    if (!response.ok) {
      statusElement.textContent = "Analysis failed with status " + response.status + ".";
      return;
    }
    document.open();
    document.write(await response.text());
    document.close();
  } catch (error) {
    statusElement.textContent = "Network error while contacting the server.";
  }
}

document.getElementById("uploadForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = document.getElementById("audioFile");
  const status = document.getElementById("uploadStatus");
  if (!input.files || input.files.length === 0) {
    status.textContent = "Select an audio file first.";
    return;
  }
  status.textContent = "Analyzing " + input.files[0].name + "...";
  await submitAnalysis(input.files[0], status);
});
