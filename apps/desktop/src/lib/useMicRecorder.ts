import { useCallback, useEffect, useRef, useState } from "react";

import { translate } from "../app/i18n";
import { canRecordMic } from "./webCompat";

interface MicSession {
  recorder: MediaRecorder;
  release: () => void;
}

/** Follow the input level of `stream`; returns a cleanup function. */
function watchLevel(stream: MediaStream, onLevel: (level: number) => void): () => void {
  let frame = 0;
  let audioCtx: AudioContext | null = null;
  try {
    audioCtx = new AudioContext();
    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 256;
    audioCtx.createMediaStreamSource(stream).connect(analyser);
    const buf = new Uint8Array(analyser.frequencyBinCount);
    const tick = () => {
      analyser.getByteTimeDomainData(buf);
      let peak = 0;
      for (const sample of buf) peak = Math.max(peak, Math.abs((sample - 128) / 128));
      onLevel(Math.min(100, Math.round(peak * 180)));
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
  } catch {
    // The meter is optional; recording works without it.
  }
  return () => {
    cancelAnimationFrame(frame);
    audioCtx?.close().catch(() => {});
  };
}

/** Record the microphone. Leaving the page discards the recording and frees the device. */
export function useMicRecorder() {
  const [isRecording, setIsRecording] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [level, setLevel] = useState(0);
  const sessionRef = useRef<MicSession | null>(null);
  const startingRef = useRef(false);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      const session = sessionRef.current;
      sessionRef.current = null;
      if (!session) return;
      session.recorder.onstop = null;
      session.release();
    };
  }, []);

  /** Start recording; `onDone` receives the audio after `stop()`. Returns false if already busy. */
  const start = useCallback(
    async (baseName: string, onDone: (file: File) => void): Promise<boolean> => {
      if (startingRef.current || sessionRef.current) return false;
      if (!canRecordMic()) throw new Error(translate("micNeedsHttpsBody"));
      startingRef.current = true;
      let stream: MediaStream | null = null;
      try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        const activeStream = stream;
        const stopTracks = () => activeStream.getTracks().forEach((track) => track.stop());
        if (!mountedRef.current) {
          stopTracks();
          return false;
        }

        const recorder = new MediaRecorder(activeStream);
        const chunks: Blob[] = [];
        recorder.ondataavailable = (ev) => {
          if (ev.data.size > 0) chunks.push(ev.data);
        };
        recorder.start();

        const startedAt = Date.now();
        const timer = window.setInterval(
          () => setElapsedSec((Date.now() - startedAt) / 1000),
          250,
        );
        const stopLevel = watchLevel(activeStream, setLevel);
        const release = () => {
          window.clearInterval(timer);
          stopLevel();
          stopTracks();
        };
        recorder.onstop = () => {
          release();
          sessionRef.current = null;
          setIsRecording(false);
          setElapsedSec(0);
          setLevel(0);
          // Safari records MP4, other browsers WebM.
          const type = recorder.mimeType || "audio/webm";
          const ext = type.includes("mp4") ? "m4a" : "webm";
          onDone(new File(chunks, `${baseName}.${ext}`, { type }));
        };
        sessionRef.current = { recorder, release };
        setIsRecording(true);
        return true;
      } catch (err) {
        stream?.getTracks().forEach((track) => track.stop());
        if (err instanceof DOMException && err.name === "NotAllowedError") {
          throw new Error(translate("micDenied"));
        }
        throw err;
      } finally {
        startingRef.current = false;
      }
    },
    [],
  );

  const stop = useCallback(() => {
    const recorder = sessionRef.current?.recorder;
    if (recorder && recorder.state !== "inactive") recorder.stop();
  }, []);

  return { isRecording, elapsedSec, level, start, stop };
}
