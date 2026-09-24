"use client";

import React, { useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import RegionsPlugin from "wavesurfer.js/dist/plugins/regions.esm.js";
import { Play, Pause, CheckCircle2, XCircle, ShieldAlert, RefreshCw, FileText } from "lucide-react";

interface ClinicalFlag {
  flag_id: string;
  symptom_severity: "low" | "moderate" | "severe";
  safety_risk: "none" | "review" | "urgent";
  cluster: string;
  four_p_factor: string;
  idiom_id?: string | null;
  idiom_gloss?: string | null;
  verbatim_quote: string;
  english_translation: string;
  contextual_justification: string;
  audio_start: number;
  audio_end: number;
  verified_in_audio: boolean;
}

interface IntakeSessionSummary {
  session_id: string;
  patient_language: string;
  total_turns: number;
  immediate_safety_risk: boolean;
  summary_narrative: string;
  transcript: string;
  ranked_flags: ClinicalFlag[];
  audio_url?: string;
}

const RISK_COLORS: Record<string, string> = {
  urgent: "rgba(239, 68, 68, 0.4)",  // Red
  review: "rgba(249, 115, 22, 0.35)", // Orange
  none: "rgba(100, 116, 139, 0.25)",  // Slate
};

export default function ClinicianDashboard() {
  const AUTH_HEADER = {
    "Authorization": `Bearer ${process.env.NEXT_PUBLIC_CLINICIAN_TOKEN || "SlX-Bbf_wCTJeDiQwU2HI6w55kLWiiSe"}`
  };

  const [sessions, setSessions] = useState<IntakeSessionSummary[]>([]);
  const [selectedSession, setSelectedSession] = useState<IntakeSessionSummary | null>(null);
  const [selectedFlag, setSelectedFlag] = useState<ClinicalFlag | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [notes, setNotes] = useState("");
  
  // Split calibration states
  const [revisedSymptomSeverity, setRevisedSymptomSeverity] = useState<string>("moderate");
  const [revisedSafetyRisk, setRevisedSafetyRisk] = useState<string>("none");

  const waveformRef = useRef<HTMLDivElement>(null);
  const wavesurfer = useRef<WaveSurfer | null>(null);
  const regionsPlugin = useRef<any>(null);

  const loadSessions = async () => {
    try {
      const res = await fetch("http://localhost:8000/api/clinician/sessions", {
        headers: { ...AUTH_HEADER }
      });
      if (res.ok) {
        const data = await res.json();
        setSessions(data);
        if (data.length > 0 && !selectedSession) {
          handleSelectSession(data[0]);
        }
      }
    } catch (e) {
      console.error(e);
    }
  };

  useEffect(() => {
    loadSessions();
  }, []);

  useEffect(() => {
    if (!waveformRef.current) return;
    const wsRegions = RegionsPlugin.create();
    regionsPlugin.current = wsRegions;

    wavesurfer.current = WaveSurfer.create({
      container: waveformRef.current,
      waveColor: "#334155",
      progressColor: "#ef4444",
      cursorColor: "#f8fafc",
      barWidth: 2,
      barGap: 3,
      height: 64,
      plugins: [wsRegions],
    });

    wavesurfer.current.on("play", () => setIsPlaying(true));
    wavesurfer.current.on("pause", () => setIsPlaying(false));

    return () => {
      wavesurfer.current?.destroy();
    };
  }, []);

  const handleSelectSession = (s: IntakeSessionSummary) => {
    setSelectedSession(s);
    setSelectedFlag(s.ranked_flags[0] || null);
    if (s.ranked_flags[0]) {
      setRevisedSymptomSeverity(s.ranked_flags[0].symptom_severity);
      setRevisedSafetyRisk(s.ranked_flags[0].safety_risk);
    }

    if (regionsPlugin.current) {
      regionsPlugin.current.clearRegions();
    }

    if (wavesurfer.current) {
      if (s.audio_url) {
        fetch(s.audio_url, { headers: { ...AUTH_HEADER } })
          .then((response) => {
            if (!response.ok) throw new Error("Unauthorized or audio missing");
            return response.blob();
          })
          .then((blob) => {
            const objectUrl = URL.createObjectURL(blob);
            wavesurfer.current?.load(objectUrl);
            wavesurfer.current?.once("ready", () => {
              s.ranked_flags.forEach((flag) => {
                if (flag.verified_in_audio && flag.audio_end > flag.audio_start) {
                  // Color regions primarily by Safety Risk, defaulting to a softer blue if 'none'
                  regionsPlugin.current.addRegion({
                    id: flag.flag_id,
                    start: flag.audio_start,
                    end: flag.audio_end,
                    color: RISK_COLORS[flag.safety_risk] || "rgba(56, 189, 248, 0.25)",
                    drag: false,
                    resize: false,
                  });
                }
              });
            });
          })
          .catch((err) => console.error("Audio load failed:", err));
      } else {
        wavesurfer.current.empty();
      }
    }
  };

  const jumpToFlag = (flag: ClinicalFlag) => {
    setSelectedFlag(flag);
    setRevisedSymptomSeverity(flag.symptom_severity);
    setRevisedSafetyRisk(flag.safety_risk);
    if (wavesurfer.current && flag.verified_in_audio) {
      wavesurfer.current.setTime(flag.audio_start);
      wavesurfer.current.play();
    }
  };

  const submitCalibration = async (warranted: boolean) => {
    if (!selectedFlag || !selectedSession) return;
    await fetch("http://localhost:8000/api/clinician/review", {
      method: "POST",
      headers: { 
        "Content-Type": "application/json",
        ...AUTH_HEADER 
      },
      body: JSON.stringify({
        session_id: selectedSession.session_id,
        flag_id: selectedFlag.flag_id,
        is_warranted: warranted,
        revised_symptom_severity: revisedSymptomSeverity,
        revised_safety_risk: revisedSafetyRisk,
        clinician_notes: notes,
      }),
    });
    setNotes("");
    alert(`Evaluation recorded for ${selectedFlag.flag_id}`);
  };

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100 p-6">
      <div className="max-w-7xl mx-auto space-y-6">
        <header className="flex justify-between items-center border-b border-slate-800 pb-4">
          <div>
            <h1 className="text-xl font-bold flex items-center gap-2">
              <ShieldAlert className="text-red-400" size={22} /> Clinician Intake Audit & Calibration
            </h1>
            <p className="text-xs text-slate-400">Severity-ranked intake triage with verified acoustic alignment</p>
          </div>
          <button onClick={loadSessions} className="flex items-center gap-1 text-xs bg-slate-800 px-3 py-1.5 rounded hover:bg-slate-700">
            <RefreshCw size={13} /> Refresh
          </button>
        </header>

        {/* Audio Waveform View */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-2">
          <div className="flex justify-between text-xs text-slate-400 font-mono">
            <span>Waveform Timeline</span>
            {selectedFlag && (
              <span className="text-sky-400">
                {selectedFlag.verified_in_audio
                  ? `Active Interval: ${selectedFlag.audio_start}s - ${selectedFlag.audio_end}s`
                  : "Flag unverified in audio alignment"}
              </span>
            )}
          </div>
          <div ref={waveformRef} />
          <div className="pt-2">
            <button
              onClick={() => wavesurfer.current?.playPause()}
              className="p-2 bg-slate-800 rounded text-white hover:bg-slate-700"
            >
              {isPlaying ? <Pause size={14} /> : <Play size={14} />}
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
          {/* Triage Queue */}
          <div className="lg:col-span-1 space-y-2">
            <h2 className="text-xs font-semibold uppercase text-slate-400">Queue ({sessions.length})</h2>
            {sessions.map((s) => (
              <div
                key={s.session_id}
                onClick={() => handleSelectSession(s)}
                className={`p-3 rounded-xl border cursor-pointer text-xs transition ${
                  selectedSession?.session_id === s.session_id ? "border-sky-500 bg-sky-500/10" : "border-slate-800 bg-slate-900"
                }`}
              >
                <div className="flex justify-between font-mono font-bold mb-1">
                  <span>{s.session_id}</span>
                  <span className="uppercase text-[10px] bg-slate-800 px-1 rounded">{s.patient_language}</span>
                </div>
                {s.immediate_safety_risk && (
                  <span className="inline-block text-[10px] font-bold text-red-400 bg-red-950 px-1.5 py-0.5 rounded border border-red-500/40">
                    CRISIS FLAG
                  </span>
                )}
                <span className="text-slate-400 block mt-1">{s.ranked_flags.length} extracted flags</span>
              </div>
            ))}
          </div>

          {/* Transcript & Clinical Narrative */}
          <div className="lg:col-span-2 space-y-4">
            {selectedSession && (
              <>
                <div className="bg-slate-900 border border-slate-800 p-4 rounded-xl space-y-2 text-xs">
                  <span className="font-semibold uppercase text-slate-400">Provider Narrative</span>
                  <p className="text-slate-300 leading-relaxed">{selectedSession.summary_narrative}</p>
                </div>

                <div className="bg-slate-900 border border-slate-800 p-4 rounded-xl space-y-2 text-xs">
                  <span className="font-semibold uppercase text-slate-400 flex items-center gap-1">
                    <FileText size={13} /> Full Spoken Transcript
                  </span>
                  <p className="text-slate-300 bg-slate-950 p-3 rounded border border-slate-800 leading-relaxed font-sans select-text">
                    {selectedSession.transcript}
                  </p>
                </div>

                <div className="space-y-2">
                  <h2 className="text-xs font-semibold uppercase text-slate-400">Ranked Clinical Flags ({selectedSession.ranked_flags.length})</h2>
                  {selectedSession.ranked_flags.map((flag) => (
                    <div
                      key={flag.flag_id}
                      onClick={() => jumpToFlag(flag)}
                      className={`p-3.5 rounded-xl border text-xs cursor-pointer transition space-y-2 ${
                        selectedFlag?.flag_id === flag.flag_id
                          ? "border-sky-400 bg-slate-800/90 shadow-md"
                          : "border-slate-800 bg-slate-900 hover:border-slate-700"
                      }`}
                    >
                      {/* Flag Header: Two-Axis Severity */}
                      <div className="flex justify-between items-center font-bold uppercase text-[11px]">
                        <div className="flex items-center gap-2">
                          <span className={
                            flag.safety_risk === "urgent" ? "text-red-400" :
                            flag.safety_risk === "review" ? "text-orange-400" :
                            "text-slate-400"
                          }>
                            RISK: {flag.safety_risk} 
                          </span>
                          <span className="text-slate-600">|</span>
                          <span className={
                            flag.symptom_severity === "severe" ? "text-amber-400" : "text-slate-400"
                          }>
                            SEV: {flag.symptom_severity}
                          </span>
                        </div>
                        <span className="font-mono text-slate-500 text-[10px]">
                          {flag.verified_in_audio ? `${flag.audio_start}s - ${flag.audio_end}s` : "Unverified"}
                        </span>
                      </div>

                      {/* Domain and Factor tags */}
                      <div className="text-[10px] font-mono text-sky-200/60 uppercase">
                        {flag.cluster} ({flag.four_p_factor})
                      </div>

                      {/* Verbatim Patient Quote & Translation */}
                      <div>
                        <p className="font-medium text-white text-sm">"{flag.verbatim_quote}"</p>
                        <p className="text-slate-400 italic text-[11px]">Gloss: {flag.english_translation}</p>
                      </div>

                      {/* Cultural Idiom Box */}
                      {flag.idiom_gloss && (
                        <div className="bg-purple-950/30 border border-purple-800/40 rounded-lg p-2 text-[11px] text-purple-200 space-y-0.5 mt-2">
                          <span className="font-semibold text-purple-300 block text-[10px] uppercase tracking-wider">
                            Cultural Lexicon Match: {flag.idiom_id}
                          </span>
                          <p className="leading-snug text-purple-200/90">{flag.idiom_gloss}</p>
                        </div>
                      )}

                      {/* Clinical Justification */}
                      <p className="text-slate-400 text-[11px] border-t border-slate-800 pt-1.5 leading-relaxed mt-2">
                        {flag.contextual_justification}
                      </p>
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>

          {/* Clinician Ground Truth Panel */}
          <div className="lg:col-span-1 bg-slate-900 border border-slate-800 p-4 rounded-xl space-y-3 text-xs">
            <h2 className="font-semibold uppercase text-slate-400">Ground Truth Calibration</h2>
            {selectedFlag ? (
              <div className="space-y-4">
                <div>
                  <label className="text-slate-400 block mb-1">Target Flag</label>
                  <p className="font-mono text-sky-400">{selectedFlag.flag_id}</p>
                </div>
                
                <div className="space-y-2 border-l-2 border-slate-800 pl-2">
                  <div>
                    <label className="text-slate-400 block mb-1">Calibrate Safety Risk</label>
                    <select
                      value={revisedSafetyRisk}
                      onChange={(e) => setRevisedSafetyRisk(e.target.value)}
                      className="w-full bg-slate-950 border border-slate-800 p-1.5 rounded text-slate-200"
                    >
                      <option value="urgent">Urgent</option>
                      <option value="review">Review</option>
                      <option value="none">None</option>
                    </select>
                  </div>
                  <div>
                    <label className="text-slate-400 block mb-1">Calibrate Symptom Severity</label>
                    <select
                      value={revisedSymptomSeverity}
                      onChange={(e) => setRevisedSymptomSeverity(e.target.value)}
                      className="w-full bg-slate-950 border border-slate-800 p-1.5 rounded text-slate-200"
                    >
                      <option value="severe">Severe</option>
                      <option value="moderate">Moderate</option>
                      <option value="low">Low</option>
                    </select>
                  </div>
                </div>

                <div>
                  <label className="text-slate-400 block mb-1">Clinical Notes</label>
                  <textarea
                    rows={3}
                    value={notes}
                    onChange={(e) => setNotes(e.target.value)}
                    placeholder="Document justification for changes..."
                    className="w-full bg-slate-950 border border-slate-800 p-2 rounded text-slate-200"
                  />
                </div>
                
                <div className="grid grid-cols-2 gap-2 pt-2">
                  <button
                    onClick={() => submitCalibration(true)}
                    className="py-1.5 bg-emerald-600 hover:bg-emerald-500 rounded text-white font-medium flex items-center justify-center gap-1"
                  >
                    <CheckCircle2 size={13} /> Warranted
                  </button>
                  <button
                    onClick={() => submitCalibration(false)}
                    className="py-1.5 bg-red-600/80 hover:bg-red-600 rounded text-white font-medium flex items-center justify-center gap-1"
                  >
                    <XCircle size={13} /> Dismiss
                  </button>
                </div>
              </div>
            ) : (
              <p className="text-slate-500">Select a flag from the center column to verify.</p>
            )}
          </div>
        </div>
      </div>
    </main>
  );
}