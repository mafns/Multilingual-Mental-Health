"use client";

import React, { useState, useRef, useEffect } from "react";
import { Mic, Square, PhoneCall, ShieldAlert, ShieldCheck, CheckCircle2, Loader2, Volume2 } from "lucide-react";
import { isRtl, stringsFor } from "./i18n";

interface CrisisResource {
  region?: string;
  spoken_message: string;
  helpline_name: string;
  helpline_number: string;
  helpline_hours?: string;
  emergency_number?: string;
}

interface LocaleConfig {
  region: string;
  crisis_resource: CrisisResource;
  consent_version: string;
}

interface ChatMessage {
  role: "assistant" | "user";
  content: string;
  audioUrl?: string | null;
}

export default function PatientIntake() {
  const [language, setLanguage] = useState("en");
  const [sessionId, setSessionId] = useState("");
  const [started, setStarted] = useState(false);
  const [consentStep, setConsentStep] = useState(false);
  const [recordingConsent, setRecordingConsent] = useState(false);
  const [aiConsent, setAiConsent] = useState(false);
  const [localeConfig, setLocaleConfig] = useState<LocaleConfig | null>(null);
  const [isRecording, setIsRecording] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [isFinalizing, setIsFinalizing] = useState(false);
  const [conversation, setConversation] = useState<ChatMessage[]>([]);
  const [crisisHalt, setCrisisHalt] = useState<CrisisResource | null>(null);
  const [sessionCompleted, setSessionCompleted] = useState(false);
  const [currentlyPlayingUrl, setCurrentlyPlayingUrl] = useState<string | null>(null);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const activeAudioPlayerRef = useRef<HTMLAudioElement | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  // Issued by the backend with the first turn; proves later turns and finalize come from this browser.
  // Kept in memory only, so it is gone when the tab closes.
  const sessionTokenRef = useRef<string>("");
  const sessionHeaders = (): Record<string, string> =>
    sessionTokenRef.current ? { "X-Session-Token": sessionTokenRef.current } : {};

  // One microphone stream for the whole session: asking for it again on every turn costs
  // a noticeable delay before recording actually starts, and can clip the first words.
  const getMicStream = async () => {
    const live = micStreamRef.current?.getAudioTracks().some((t) => t.readyState === "live");
    if (micStreamRef.current && live) return micStreamRef.current;
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    micStreamRef.current = stream;
    return stream;
  };

  const releaseMic = () => {
    micStreamRef.current?.getTracks().forEach((track) => track.stop());
    micStreamRef.current = null;
  };

  useEffect(() => releaseMic, []);

  useEffect(() => {
    if (crisisHalt || sessionCompleted) releaseMic();
  }, [crisisHalt, sessionCompleted]);

  const t = stringsFor(language);
  const dir = isRtl(language) ? "rtl" : "ltr";

  useEffect(() => {
    document.documentElement.lang = language;
    document.documentElement.dir = dir;
  }, [language, dir]);

  const openConsent = async () => {
    setConsentStep(true);
    try {
      const res = await fetch(`http://localhost:8000/api/config/locale?language=${language}`);
      if (res.ok) setLocaleConfig(await res.json());
    } catch (e) {
      console.error("Failed to load locale config:", e);
    }
  };

  const playAudio = (url: string) => {
    if (!url) return;

    if (activeAudioPlayerRef.current) {
      activeAudioPlayerRef.current.pause();
    }

    console.log("🔊 Attempting playback for:", url);
    // The backend streams replies while they are synthesized, so playback starts on the first bytes.
    const audio = new Audio(url);
    audio.preload = "auto";
    activeAudioPlayerRef.current = audio;
    setCurrentlyPlayingUrl(url);

    audio.onended = () => setCurrentlyPlayingUrl(null);
    audio.onerror = (e) => {
      console.error("Audio playback error:", e);
      setCurrentlyPlayingUrl(null);
    };

    audio.play().catch((err) => {
      console.warn("⚠️ Browser blocked autoplay. Click the 'Play Voice' pill on the bubble to listen:", err);
      setCurrentlyPlayingUrl(null);
    });
  };

  const startSession = async () => {
    const cleanId = `SES-${crypto.randomUUID().replace(/-/g, "").slice(0, 12).toUpperCase()}`;
    setSessionId(cleanId);
    sessionTokenRef.current = "";
    setStarted(true);

    const initialPrompts: Record<string, string> = {
      en: "Hello. I'm here to listen. What has been weighing on your mind or causing you stress recently?",
      hi: "नमस्ते। मैं आपको सुनने के लिए यहाँ हूँ। हाल ही में किस बात से आपको सबसे ज़्यादा तनाव या परेशानी महसूस हो रही है?",
      ar: "مرحباً. أنا هنا للاستماع إليك. ما هي أكثر الأمور أو الضغوطات التي تثقل كاهلك مؤخراً؟",
      fil: "Kumusta. Narito ako upang makinig. Ano ang mga bagay o pagbabago na nagdudulot sa iyo ng matinding stress o bigat kamakailan?",
    };

    const promptText = initialPrompts[language] || initialPrompts.en;

    // Fetch and play initial greeting TTS
    try {
      const res = await fetch(`http://localhost:8000/api/intake/greeting?language=${language}`);
      let greetingAudioUrl: string | null = null;
      if (res.ok) {
        const data = await res.json();
        greetingAudioUrl = data.audio_url;
      }

      setConversation([{ role: "assistant", content: promptText, audioUrl: greetingAudioUrl }]);
      if (greetingAudioUrl) {
        playAudio(greetingAudioUrl);
      }
    } catch (e) {
      console.error("Failed to load greeting audio:", e);
      setConversation([{ role: "assistant", content: promptText }]);
    }
  };

  const startRecording = async () => {
    audioChunksRef.current = [];
    // Stop the assistant's voice so it does not bleed into the patient's recording.
    activeAudioPlayerRef.current?.pause();
    setCurrentlyPlayingUrl(null);
    try {
      const stream = await getMicStream();

      const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
        ? "audio/webm;codecs=opus"
        : MediaRecorder.isTypeSupported("audio/mp4")
        ? "audio/mp4"
        : "audio/webm";

      const mediaRecorder = new MediaRecorder(stream, { mimeType, audioBitsPerSecond: 64000 });
      mediaRecorderRef.current = mediaRecorder;

      mediaRecorder.ondataavailable = (e) => {
        if (e.data.size > 0) audioChunksRef.current.push(e.data);
      };

      mediaRecorder.onstop = async () => {
        const audioBlob = new Blob(audioChunksRef.current, { type: mimeType });
        await submitTurn(audioBlob);
      };

      mediaRecorder.start();
      setIsRecording(true);
    } catch (err) {
      console.error(err);
      alert("Microphone access is required. Please check permissions.");
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
    }
  };

  const finalizeSession = (sid: string, onDone?: () => void) => {
    fetch("http://localhost:8000/api/intake/finalize", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...sessionHeaders() },
      body: JSON.stringify({ session_id: sid }),
    })
      .catch((err) => console.error("Session finalize failed:", err))
      .finally(() => onDone?.());
  };

  const submitTurn = async (audioBlob: Blob) => {
    setIsProcessing(true);
    const formData = new FormData();
    formData.append("file", audioBlob, "voice_turn.webm");
    formData.append("language", language);
    formData.append("session_id", sessionId);
    formData.append("recording_consent", String(recordingConsent));
    formData.append("ai_consent", String(aiConsent));
    formData.append("consent_version", localeConfig?.consent_version ?? "");

    try {
      const res = await fetch("http://localhost:8000/api/intake/turn", {
        method: "POST",
        headers: sessionHeaders(),
        body: formData,
      });

      if (!res.ok) throw new Error("Turn failed.");

      const data = await res.json();
      if (data.session_token) sessionTokenRef.current = data.session_token;
      console.log("Turn response:", data);
      if (data.timings_ms) console.info("Turn timings (ms):", data.timings_ms);

      if (data.immediate_safety_risk && data.crisis_resource) {
        setCrisisHalt(data.crisis_resource);
        setConversation((prev) => [
          ...prev,
          { role: "user", content: data.user_transcript },
          { role: "assistant", content: data.assistant_reply, audioUrl: data.audio_url },
        ]);
        if (data.audio_url) playAudio(data.audio_url);
        finalizeSession(sessionId);
        return;
      }

      setConversation((prev) => [
        ...prev,
        { role: "user", content: data.user_transcript },
        { role: "assistant", content: data.assistant_reply, audioUrl: data.audio_url },
      ]);

      if (data.audio_url) {
        playAudio(data.audio_url);
      }

      if (data.session_complete) {
        setIsFinalizing(true);
        finalizeSession(sessionId, () => {
          setSessionCompleted(true);
          setIsFinalizing(false);
        });
      }
    } catch (err) {
      console.error(err);
      alert("Error sending response. Please try speaking again.");
    } finally {
      setIsProcessing(false);
    }
  };

  return (
    <main dir={dir} lang={language} className="min-h-screen bg-slate-950 text-slate-100 flex items-center justify-center p-4">
      <div className="w-full max-w-xl bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-6 shadow-xl">
        
        {!started && consentStep ? (
          <div className="space-y-5 py-2">
            <div className="flex items-center gap-2">
              <ShieldCheck className="text-sky-400" size={22} />
              <h1 className="text-lg font-bold text-white">{t.consentTitle}</h1>
            </div>
            <p className="text-xs text-slate-300 leading-relaxed">{t.consentIntro}</p>

            <div className="p-3 bg-red-950/40 border border-red-500/30 rounded-xl text-xs text-red-200 space-y-1">
              <p className="font-semibold">{t.emergencyNotice}</p>
              {localeConfig?.crisis_resource.emergency_number && (
                <p>
                  {t.emergencyLabel}: <bdi className="font-bold">{localeConfig.crisis_resource.emergency_number}</bdi>
                </p>
              )}
              {localeConfig?.crisis_resource.helpline_number && (
                <p>
                  {localeConfig.crisis_resource.helpline_name}: <bdi className="font-bold">{localeConfig.crisis_resource.helpline_number}</bdi>
                </p>
              )}
            </div>

            <label className="flex items-start gap-3 text-xs text-slate-200 leading-relaxed cursor-pointer">
              <input
                type="checkbox"
                checked={recordingConsent}
                onChange={(e) => setRecordingConsent(e.target.checked)}
                className="mt-0.5 h-4 w-4 accent-sky-500 shrink-0"
              />
              <span>{t.recordingConsent}</span>
            </label>
            <label className="flex items-start gap-3 text-xs text-slate-200 leading-relaxed cursor-pointer">
              <input
                type="checkbox"
                checked={aiConsent}
                onChange={(e) => setAiConsent(e.target.checked)}
                className="mt-0.5 h-4 w-4 accent-sky-500 shrink-0"
              />
              <span>{t.aiConsent}</span>
            </label>

            {!(recordingConsent && aiConsent) && (
              <p className="text-[11px] text-slate-500">{t.consentRequired}</p>
            )}

            <div className="flex justify-between gap-3">
              <button
                onClick={() => setConsentStep(false)}
                className="px-4 py-2.5 border border-slate-700 text-slate-300 text-sm rounded-xl transition hover:border-slate-500"
              >
                {t.back}
              </button>
              <button
                onClick={startSession}
                disabled={!(recordingConsent && aiConsent)}
                className="px-6 py-2.5 bg-sky-600 hover:bg-sky-500 disabled:opacity-50 disabled:hover:bg-sky-600 text-white text-sm font-medium rounded-xl transition"
              >
                {t.continue}
              </button>
            </div>
          </div>
        ) : !started ? (
          <div className="space-y-5 text-center py-6">
            <h1 className="text-xl font-bold text-white">Multilingual Voice Screening</h1>
            <p className="text-xs text-slate-400">Select your preferred language for the intake dialogue:</p>
            <div className="grid grid-cols-2 gap-3 max-w-xs mx-auto">
              {[
                { code: "en", label: "English" },
                { code: "hi", label: "हिन्दी (Hindi)" },
                { code: "ar", label: "العربية (Arabic)" },
                { code: "fil", label: "Tagalog" },
              ].map((lang) => (
                <button
                  key={lang.code}
                  onClick={() => setLanguage(lang.code)}
                  className={`p-3 rounded-xl border text-sm font-semibold transition ${
                    language === lang.code ? "border-sky-500 bg-sky-500/10 text-white" : "border-slate-800 bg-slate-950 text-slate-400"
                  }`}
                >
                  {lang.label}
                </button>
              ))}
            </div>
            <button
              onClick={openConsent}
              className="px-6 py-2.5 bg-sky-600 hover:bg-sky-500 text-white text-sm font-medium rounded-xl transition"
            >
              Start Consultation
            </button>
          </div>
        ) : crisisHalt ? (
          <div className="space-y-6 py-4 text-center">
            <div className="p-4 bg-red-950/60 border border-red-500/40 rounded-2xl space-y-3">
              <ShieldAlert className="text-red-400 mx-auto" size={40} />
              <h2 className="text-lg font-bold text-white">{t.crisisTitle}</h2>
              <p className="text-xs text-red-200 leading-relaxed">{crisisHalt.spoken_message}</p>
            </div>
            <div className="bg-slate-950 border border-slate-800 p-4 rounded-xl space-y-2">
              <span className="text-[10px] uppercase font-bold text-slate-400 tracking-wider">{t.directAssistance}</span>
              {crisisHalt.helpline_number && (
                <p className="text-base font-bold text-sky-400 flex items-center justify-center gap-2">
                  <PhoneCall size={18} /> {crisisHalt.helpline_name}: <bdi>{crisisHalt.helpline_number}</bdi>
                </p>
              )}
              {crisisHalt.emergency_number && (
                <p className="text-sm font-semibold text-red-300">
                  {t.emergencyLabel}: <bdi>{crisisHalt.emergency_number}</bdi>
                </p>
              )}
              <p className="text-[11px] text-slate-500">
                {t.availability}
                {crisisHalt.helpline_hours ? ` (${crisisHalt.helpline_hours})` : ""}
              </p>
            </div>
          </div>
        ) : sessionCompleted ? (
          <div className="text-center py-8 space-y-3">
            <CheckCircle2 className="text-emerald-400 mx-auto" size={48} />
            <h2 className="text-lg font-bold text-white">Intake Complete</h2>
            <p className="text-xs text-slate-400">Thank you for sharing. Your responses have been securely submitted to your healthcare team.</p>
          </div>
        ) : (
          <div className="space-y-4">
            <div className="h-80 overflow-y-auto space-y-3 pe-2 text-xs">
              {conversation.map((msg, i) => (
                <div
                  key={i}
                  className={`p-3.5 rounded-xl max-w-[85%] leading-relaxed flex flex-col gap-2 ${
                    msg.role === "assistant"
                      ? "bg-slate-800 text-slate-200 self-start"
                      : "bg-sky-600 text-white ms-auto"
                  }`}
                >
                  <div dir="auto">{msg.content}</div>

                  {/* Inline Audio Pill Button on Assistant Bubbles */}
                  {msg.role === "assistant" && msg.audioUrl && (
                    <button
                      onClick={() => playAudio(msg.audioUrl!)}
                      className={`self-start flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[11px] font-medium border transition ${
                        currentlyPlayingUrl === msg.audioUrl
                          ? "bg-sky-500/20 border-sky-400 text-sky-300 animate-pulse"
                          : "bg-slate-900/60 border-slate-700 hover:border-sky-500 text-slate-300 hover:text-white"
                      }`}
                    >
                      <Volume2 size={13} />
                      {currentlyPlayingUrl === msg.audioUrl ? "Playing..." : "Play Voice"}
                    </button>
                  )}
                </div>
              ))}
              {isProcessing && (
                <div className="flex items-center gap-2 text-slate-400 italic text-[11px]">
                  <Loader2 className="animate-spin" size={14} /> Processing audio...
                </div>
              )}
            </div>

            <div className="border-t border-slate-800 pt-4 flex flex-col items-center gap-2">
              {!isRecording ? (
                <button
                  onClick={startRecording}
                  disabled={isProcessing || isFinalizing}
                  className="flex items-center gap-2 px-6 py-2.5 bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-white font-medium rounded-full text-xs shadow-lg transition"
                >
                  <Mic size={16} /> Press to Respond
                </button>
              ) : (
                <button
                  onClick={stopRecording}
                  className="flex items-center gap-2 px-6 py-2.5 bg-red-600 hover:bg-red-500 text-white font-medium rounded-full text-xs animate-pulse shadow-lg transition"
                >
                  <Square size={16} /> Stop Recording
                </button>
              )}
            </div>
          </div>
        )}
      </div>
    </main>
  );
}