"use client";

import React, { useState, useEffect } from "react";

interface ProsodyTelemetry {
  duration_s: number;
  speech_duration_s: number;
  pause_duration_s: number;
  pause_ratio: number;
  pause_count: number;
  words_per_minute: number;
  articulation_wpm: number;
  f0_mean_hz: number;
  f0_std_hz: number;
  pitch_cov_percent: number;
  flat_affect_detected: boolean;
  psychomotor_retardation_risk: boolean;
  clinical_insights: string[];
}

interface ClinicalFlag {
  flag_id: string;
  turn_idx?: number;
  symptom_severity: "low" | "moderate" | "severe";
  safety_risk: "none" | "review" | "urgent";
  cluster: string;
  four_p_factor: string;
  idiom_id?: string;
  idiom_gloss?: string;
  verbatim_quote: string;
  english_translation: string;
  contextual_justification: string;
  guideline_id: string;
  evidence_citation: string;
  guideline_title?: string;
  guideline_source?: string;
  citation_status?: "verified" | "excerpt_substituted" | "guideline_reassigned";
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
  prosody?: ProsodyTelemetry;
}

export default function ClinicianDashboard() {
  const [sessions, setSessions] = useState<string[]>([]);
  const [selectedSessionId, setSelectedSessionId] = useState<string>("");
  const [sessionData, setSessionData] = useState<IntakeSessionSummary | null>(null);
  const [loading, setLoading] = useState<boolean>(false);

  useEffect(() => {
    fetchSessions();
  }, []);

  const fetchSessions = async () => {
    try {
      const res = await fetch("http://localhost:8000/api/sessions");
      if (res.ok) {
        const data = await res.json();
        setSessions(data.sessions || []);
        if (data.sessions?.length > 0 && !selectedSessionId) {
          loadSession(data.sessions[0]);
        }
      }
    } catch (e) {
      console.error("Failed to load sessions:", e);
    }
  };

  const loadSession = async (id: string) => {
    setLoading(true);
    setSelectedSessionId(id);
    try {
      const res = await fetch(`http://localhost:8000/api/sessions/${id}`);
      if (res.ok) {
        const data = await res.json();
        setSessionData(data);
      }
    } catch (e) {
      console.error("Error loading session:", e);
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100 p-6 md:p-10">
      <div className="max-w-7xl mx-auto space-y-6">
        {/* Header */}
        <header className="flex flex-col md:flex-row md:items-center justify-between pb-6 border-b border-slate-800 gap-4">
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-white flex items-center gap-2">
              <span className="w-3 h-3 rounded-full bg-teal-400"></span>
              Clinical Audit & Telemetry Dashboard
            </h1>
            <p className="text-sm text-slate-400 mt-1">
              Grounded Evidence Review • Cross-Cultural Idioms • Acoustic Vocal Biomarkers
            </p>
          </div>

          <div className="flex items-center gap-3">
            <label className="text-xs uppercase font-medium text-slate-400">Session:</label>
            <select
              value={selectedSessionId}
              onChange={(e) => loadSession(e.target.value)}
              className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-slate-200 focus:outline-none focus:ring-1 focus:ring-teal-400"
            >
              {sessions.map((s) => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>
          </div>
        </header>

        {loading ? (
          <div className="py-20 text-center text-slate-400 animate-pulse">Loading clinical session telemetry...</div>
        ) : sessionData ? (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            
            {/* Left 2 Cols: Summary, Transcript & Acoustic Telemetry */}
            <div className="lg:col-span-2 space-y-6">
              
              {/* Clinical Narrative Card */}
              <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 shadow-sm">
                <h2 className="text-xs uppercase font-bold tracking-wider text-teal-400 mb-2">Diagnostic Synthesis</h2>
                <p className="text-sm text-slate-300 leading-relaxed">{sessionData.summary_narrative}</p>
                <div className="mt-4 flex gap-4 text-xs text-slate-400 border-t border-slate-800/80 pt-3">
                  <span>Language: <strong className="text-slate-200">{sessionData.patient_language.toUpperCase()}</strong></span>
                  <span>Turns: <strong className="text-slate-200">{sessionData.total_turns}</strong></span>
                  <span>Immediate Risk: <strong className={sessionData.immediate_safety_risk ? "text-rose-400" : "text-emerald-400"}>
                    {sessionData.immediate_safety_risk ? "CRITICAL TRIGGERED" : "CLEAR"}
                  </strong></span>
                </div>
              </section>

              {/* Acoustic Prosody Telemetry Card */}
              {sessionData.prosody && (
                <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 shadow-sm space-y-4">
                  <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
                    <h2 className="text-xs uppercase font-bold tracking-wider text-teal-400 flex items-center gap-2">
                      <span>🎙️</span> Acoustic Prosody Biomarkers
                    </h2>
                    <div className="flex gap-2">
                      {sessionData.prosody.flat_affect_detected && (
                        <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-rose-500/20 text-rose-300 border border-rose-500/30">
                          ⚠️ Blunted / Flat Affect
                        </span>
                      )}
                      {sessionData.prosody.psychomotor_retardation_risk && (
                        <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-amber-500/20 text-amber-300 border border-amber-500/30">
                          ⏱️ Psychomotor Slowing
                        </span>
                      )}
                      {!sessionData.prosody.flat_affect_detected && !sessionData.prosody.psychomotor_retardation_risk && (
                        <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                          ✓ Normal Vocal Dynamics
                        </span>
                      )}
                    </div>
                  </div>

                  {/* 4 Metric Tiles */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                    <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-3">
                      <span className="text-[10px] text-slate-400 uppercase font-medium">Pitch Variability</span>
                      <p className="text-lg font-bold text-white mt-1">±{sessionData.prosody.f0_std_hz} <span className="text-xs font-normal text-slate-400">Hz</span></p>
                      <span className="text-[11px] text-slate-500">Mean: {sessionData.prosody.f0_mean_hz} Hz</span>
                    </div>

                    <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-3">
                      <span className="text-[10px] text-slate-400 uppercase font-medium">Speech Rate</span>
                      <p className="text-lg font-bold text-white mt-1">{sessionData.prosody.words_per_minute} <span className="text-xs font-normal text-slate-400">WPM</span></p>
                      <span className="text-[11px] text-slate-500">Artic: {sessionData.prosody.articulation_wpm} WPM</span>
                    </div>

                    <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-3">
                      <span className="text-[10px] text-slate-400 uppercase font-medium">Pause Ratio</span>
                      <p className="text-lg font-bold text-white mt-1">{Math.round(sessionData.prosody.pause_ratio * 100)}%</p>
                      <span className="text-[11px] text-slate-500">{sessionData.prosody.pause_duration_s}s total pause</span>
                    </div>

                    <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-3">
                      <span className="text-[10px] text-slate-400 uppercase font-medium">Hesitation Latency</span>
                      <p className="text-lg font-bold text-white mt-1">{sessionData.prosody.pause_count} <span className="text-xs font-normal text-slate-400">pauses</span></p>
                      <span className="text-[11px] text-slate-500">&gt;350ms duration</span>
                    </div>
                  </div>

                  {/* Insights Bullet points */}
                  <div className="bg-slate-950/40 rounded-lg p-3 border border-slate-800/60">
                    <h3 className="text-[11px] font-semibold text-slate-400 uppercase mb-1">Clinical Acoustic Observations:</h3>
                    <ul className="text-xs text-slate-300 space-y-1 list-disc list-inside">
                      {sessionData.prosody.clinical_insights.map((insight, idx) => (
                        <li key={idx}>{insight}</li>
                      ))}
                    </ul>
                  </div>
                </section>
              )}

              {/* Full Transcript */}
              <section className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 shadow-sm">
                <h2 className="text-xs uppercase font-bold tracking-wider text-slate-400 mb-3">Verbatim Intake Transcript</h2>
                <div className="p-3 bg-slate-950/70 border border-slate-800/80 rounded-lg text-sm text-slate-300 font-mono leading-relaxed">
                  {sessionData.transcript || "No transcript recorded for this session."}
                </div>
              </section>
            </div>

            {/* Right 1 Col: Evidence-Grounded Clinical Flags */}
            <div className="space-y-4">
              <h2 className="text-xs uppercase font-bold tracking-wider text-slate-400">
                Extracted Clinical Flags ({sessionData.ranked_flags.length})
              </h2>

              <div className="space-y-3">
                {sessionData.ranked_flags.map((flag) => (
                  <div
                    key={flag.flag_id}
                    className="bg-slate-900/70 border border-slate-800 rounded-xl p-4 space-y-2.5 shadow-sm hover:border-slate-700 transition"
                  >
                    {/* Header Badges */}
                    <div className="flex items-center justify-between">
                      <span className={`px-2 py-0.5 rounded text-[11px] font-semibold uppercase ${
                        flag.safety_risk === "urgent" ? "bg-rose-500/20 text-rose-300 border border-rose-500/30" :
                        flag.safety_risk === "review" ? "bg-amber-500/20 text-amber-300 border border-amber-500/30" :
                        "bg-slate-800 text-slate-400"
                      }`}>
                        Risk: {flag.safety_risk}
                      </span>
                      <span className={`px-2 py-0.5 rounded text-[11px] font-semibold uppercase ${
                        flag.symptom_severity === "severe" ? "bg-rose-900/30 text-rose-400" :
                        flag.symptom_severity === "moderate" ? "bg-amber-900/30 text-amber-400" :
                        "bg-slate-800 text-slate-300"
                      }`}>
                        Sev: {flag.symptom_severity}
                      </span>
                    </div>

                    {/* Verbatim Quote */}
                    <blockquote className="border-l-2 border-teal-500 pl-3 text-xs italic text-slate-200">
                      &ldquo;{flag.verbatim_quote}&rdquo;
                    </blockquote>

                    {/* Translation & Cultural Formulation */}
                    {flag.english_translation !== flag.verbatim_quote && (
                      <p className="text-[11px] text-slate-400">
                        <strong className="text-slate-300">Gloss:</strong> {flag.english_translation}
                      </p>
                    )}

                    {/* 4P Formulation & Cluster */}
                    <div className="flex gap-2 text-[10px] text-slate-400">
                      <span className="bg-slate-800 px-1.5 py-0.5 rounded uppercase">{flag.four_p_factor}</span>
                      <span className="bg-slate-800 px-1.5 py-0.5 rounded uppercase">{flag.cluster}</span>
                    </div>

                    {/* Evidence & Guideline Grounding */}
                    <div className="border-t border-slate-800/80 pt-2 text-[11px] space-y-1">
                      <div className="flex items-center gap-1.5 text-teal-400 font-mono text-[10px]">
                        <span>📜</span>
                        <strong>{flag.guideline_id}</strong>
                        {flag.citation_status && flag.citation_status !== "verified" && (
                          <span
                            className="bg-amber-500/10 text-amber-400 px-1.5 py-0.5 rounded font-sans"
                            title="The model's citation did not match the guideline text, so the guideline excerpt is shown instead."
                          >
                            {flag.citation_status === "guideline_reassigned" ? "guideline auto-assigned" : "excerpt auto-quoted"}
                          </span>
                        )}
                      </div>
                      {flag.guideline_title && (
                        <p className="text-slate-300 text-[10px]" title={flag.guideline_source}>{flag.guideline_title}</p>
                      )}
                      <p className="text-slate-400 text-[10px] leading-normal">{flag.evidence_citation}</p>
                    </div>
                  </div>
                ))}
              </div>
            </div>

          </div>
        ) : (
          <div className="py-20 text-center text-slate-500">No active session found. Complete an intake consultation to view telemetry.</div>
        )}
      </div>
    </main>
  );
}