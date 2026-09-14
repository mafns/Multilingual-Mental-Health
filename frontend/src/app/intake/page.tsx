"use client";

import React, { useState, useRef } from "react";
import { Mic, Square, Languages, HeartHandshake, AlertTriangle, CheckCircle2, Loader2, ArrowRight } from "lucide-react";
import Link from "next/link";

interface TurnMessage {
  role: "user" | "assistant";
  content: string;
}

interface IntakeSessionSummary {
  session_id: string;
  summary_narrative: string;
  ranked_flags: Array<{
    severity: string;
    verbatim_quote: string;
    english_translation: string;
  }>;
}

const SUPPORTED_LANGUAGES = [
  { code: "en", label: "English", native: "English" },
  { code: "hi", label: "Hindi", native: "हिन्दी" },
  { code: "ar", label: "Arabic", native: "العربية" },
  { code: "fil", label: "Tagalog", native: "Tagalog" },
];

export default function PatientIntake() {
  const [language, setLanguage] = useState<string>("en");
  const [sessionId, setSessionId] = useState<string>("");
  const [sessionStarted, setSessionStarted] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [isFinalizing, setIsFinalizing] = useState(false);
  const [history, setHistory] = useState<TurnMessage[]>([]);
  const [currentTabsFocus, setCurrentTabsFocus] = useState<string>("trauma_stressor");
  const [sessionComplete, setSessionComplete] = useState(false);
  const [safetyRisk, setSafetyRisk] = useState(false);
  const [finalSummary, setFinalSummary] = useState<IntakeSessionSummary | null>(null);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const audioPlayerRef = useRef<HTMLAudioElement | null>(null);

  const startSession = () => {
    const generatedId = `SES-${Math.random().toString(36).substring(2, 9).toUpperCase()}`;
    setSessionId(generatedId);
    setSessionStarted(true);

    const greetings: Record<string, string> = {
      en: "Hello. I'm here to listen and help understand how you've been feeling lately. To start, have there been any major changes, pressures, or events weighing on your mind recently?",
      hi: "नमस्ते। मैं यह समझने के लिए यहाँ हूँ कि आप पिछले कुछ समय से कैसा महसूस कर रहे हैं। शुरुआत करने के लिए, क्या हाल ही में कोई बड़ा बदलाव या तनाव आपको परेशान कर रहा है?",
      ar: "مرحبًا. أنا هنا للاستماع إليك ومساعدتك في فهم ما تشعر به مؤخرًا. لنبدأ، هل كانت هناك أي تغييرات أو ضغوطات تؤثر عليك في الآونة الأخيرة؟",
      fil: "Kumusta. Narito ako upang makinig at intindihin ang iyong nararamdaman. Mayroon bang mga pagbabago o mabigat na sitwasyon na nagdudulot sa iyo ng pag-aalala kamakailan?",
    };

    setHistory([{ role: "assistant", content: greetings[language] || greetings["en"] }]);
  };

  const startRecording = async () => {
    audioChunksRef.current = [];
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mediaRecorder = new MediaRecorder(stream);
      mediaRecorderRef.current = mediaRecorder;

      mediaRecorder.ondataavailable = (event) => {
        if (event.data.size > 0) audioChunksRef.current.push(event.data);
      };

      mediaRecorder.onstop = async () => {
        const audioBlob = new Blob(audioChunksRef.current, { type: "audio/webm" });
        await sendVoiceTurn(audioBlob);
        stream.getTracks().forEach((track) => track.stop());
      };

      mediaRecorder.start();
      setIsRecording(true);
    } catch (err) {
      console.error("Microphone access error:", err);
      alert("Unable to access microphone. Please verify browser permissions.");
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
    }
  };

  const finalizeSession = async (currentHistory: TurnMessage[], riskFlag: boolean) => {
    setIsFinalizing(true);
    try {
      const res = await fetch("http://localhost:8000/api/intake/finalize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          history: currentHistory,
          language: language,
          immediate_safety_risk: riskFlag,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setFinalSummary(data);
      }
    } catch (err) {
      console.error("Error finalizing session:", err);
    } finally {
      setIsFinalizing(false);
    }
  };

  const sendVoiceTurn = async (audioBlob: Blob) => {
    setIsProcessing(true);
    const formData = new FormData();
    formData.append("file", audioBlob, "user_speech.webm");
    formData.append("language", language);
    formData.append("session_id", sessionId);
    formData.append("history", JSON.stringify(history));

    try {
      const res = await fetch("http://localhost:8000/api/intake/turn", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) throw new Error("Turn request failed");

      const data = await res.json();
      setHistory(data.updated_history);
      setCurrentTabsFocus(data.tabs_focus);
      setSessionComplete(data.session_complete);
      setSafetyRisk(data.immediate_safety_risk);

      if (data.audio_url && audioPlayerRef.current) {
        audioPlayerRef.current.src = data.audio_url;
        audioPlayerRef.current.play();
      }

      if (data.session_complete) {
        await finalizeSession(data.updated_history, data.immediate_safety_risk);
      }
    } catch (err) {
      console.error("Error communicating with intake agent:", err);
    } finally {
      setIsProcessing(false);
    }
  };

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100 flex flex-col items-center justify-center p-6">
      <div className="w-full max-w-2xl bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-2xl flex flex-col gap-6">
        <header className="flex items-center justify-between border-b border-slate-800 pb-4">
          <div className="flex items-center gap-2">
            <HeartHandshake className="text-sky-400" size={24} />
            <div>
              <h1 className="text-lg font-bold text-white">Wellness Voice Intake</h1>
              <p className="text-xs text-slate-400">Dynamic TABS Conversational Interview</p>
            </div>
          </div>
          {sessionStarted && !finalSummary && (
            <span className="text-xs font-mono uppercase bg-slate-800 px-2 py-1 rounded text-sky-300 border border-slate-700">
              Focus: {currentTabsFocus.replace("_", " ")}
            </span>
          )}
        </header>

        {!sessionStarted ? (
          <div className="space-y-6 py-8 text-center">
            <div className="space-y-2">
              <Languages className="mx-auto text-sky-400 mb-2" size={32} />
              <h2 className="text-xl font-semibold text-white">Choose your spoken language</h2>
              <p className="text-xs text-slate-400 max-w-sm mx-auto">
                Select your preferred language for the intake dialogue.
              </p>
            </div>

            <div className="grid grid-cols-2 gap-3 max-w-md mx-auto">
              {SUPPORTED_LANGUAGES.map((lang) => (
                <button
                  key={lang.code}
                  onClick={() => setLanguage(lang.code)}
                  className={`p-3 rounded-xl border text-left transition ${
                    language === lang.code
                      ? "border-sky-500 bg-sky-500/10 text-white"
                      : "border-slate-800 bg-slate-950 text-slate-400 hover:border-slate-700"
                  }`}
                >
                  <p className="text-sm font-semibold">{lang.native}</p>
                  <p className="text-xs opacity-60">{lang.label}</p>
                </button>
              ))}
            </div>

            <button
              onClick={startSession}
              className="px-6 py-2.5 bg-sky-600 hover:bg-sky-500 text-white text-sm font-semibold rounded-xl transition"
            >
              Begin Conversation
            </button>
          </div>
        ) : finalSummary ? (
          <div className="space-y-5 py-4">
            <div className="flex items-center gap-3 p-4 bg-emerald-950/40 border border-emerald-500/40 rounded-xl text-emerald-200">
              <CheckCircle2 className="text-emerald-400 shrink-0" size={24} />
              <div>
                <h2 className="text-sm font-bold text-white">Intake Completed & Forwarded</h2>
                <p className="text-xs text-emerald-300">
                  Your session has been securely compiled for provider review (ID: {finalSummary.session_id}).
                </p>
              </div>
            </div>

            <div className="bg-slate-950 p-4 rounded-xl border border-slate-800 space-y-2">
              <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Clinical Narrative Preview</span>
              <p className="text-xs text-slate-300 leading-relaxed">{finalSummary.summary_narrative}</p>
            </div>

            <div className="flex justify-end pt-2">
              <Link
                href="/clinician"
                className="flex items-center gap-2 text-xs font-semibold text-sky-400 hover:text-sky-300 transition"
              >
                Go to Clinician Review Dashboard <ArrowRight size={14} />
              </Link>
            </div>
          </div>
        ) : (
          <>
            {safetyRisk && (
              <div className="flex items-center gap-3 p-4 bg-red-950/60 border border-red-500/50 rounded-xl text-red-200">
                <AlertTriangle className="text-red-400 shrink-0" size={20} />
                <p className="text-xs leading-relaxed">
                  Support is available. If you are experiencing acute distress, please contact emergency health services immediately.
                </p>
              </div>
            )}

            <div className="h-80 overflow-y-auto space-y-4 pr-2 flex flex-col">
              {history.map((msg, idx) => (
                <div
                  key={idx}
                  className={`flex flex-col max-w-[85%] ${
                    msg.role === "assistant" ? "self-start items-start" : "self-end items-end"
                  }`}
                >
                  <span className="text-[10px] uppercase font-bold text-slate-500 mb-1 px-1">
                    {msg.role === "assistant" ? "Intake Guide" : "You"}
                  </span>
                  <div
                    className={`p-4 rounded-2xl text-sm leading-relaxed ${
                      msg.role === "assistant"
                        ? "bg-slate-800 text-slate-100 rounded-tl-sm border border-slate-700/60"
                        : "bg-sky-600 text-white rounded-tr-sm"
                    }`}
                  >
                    {msg.content}
                  </div>
                </div>
              ))}

              {isProcessing && (
                <div className="self-start text-xs text-slate-400 italic flex items-center gap-2 p-2">
                  <div className="w-2 h-2 rounded-full bg-sky-400 animate-pulse" />
                  Formulating clinical response...
                </div>
              )}

              {isFinalizing && (
                <div className="self-center text-xs text-sky-400 flex items-center gap-2 p-3 bg-slate-950 rounded-lg border border-slate-800">
                  <Loader2 className="animate-spin" size={14} />
                  Compiling session recording & ranking clinical flags...
                </div>
              )}
            </div>

            <div className="border-t border-slate-800 pt-4 flex flex-col items-center gap-3">
              {sessionComplete ? (
                <div className="flex items-center gap-2 text-emerald-400 text-xs font-semibold py-2">
                  <CheckCircle2 size={16} /> Interview complete. Wrapping up session...
                </div>
              ) : (
                <div className="flex flex-col items-center gap-2">
                  {!isRecording ? (
                    <button
                      onClick={startRecording}
                      disabled={isProcessing || isFinalizing}
                      className="flex items-center gap-2 px-6 py-3 bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-white font-medium rounded-full shadow-lg transition"
                    >
                      <Mic size={18} /> Press to Speak
                    </button>
                  ) : (
                    <button
                      onClick={stopRecording}
                      className="flex items-center gap-2 px-6 py-3 bg-red-600 hover:bg-red-500 text-white font-medium rounded-full animate-pulse shadow-lg transition"
                    >
                      <Square size={18} /> Stop Speaking
                    </button>
                  )}
                  <span className="text-[11px] text-slate-500">
                    {isRecording ? "Recording your voice... Click Stop when finished." : "Tap to speak your answer naturally."}
                  </span>
                </div>
              )}
            </div>
          </>
        )}

        <audio ref={audioPlayerRef} className="hidden" />
      </div>
    </main>
  );
}