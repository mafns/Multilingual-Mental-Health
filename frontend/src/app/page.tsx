"use client";

import React, { useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import { Play, Pause, AlertTriangle, Clock, ShieldAlert, Sparkles } from "lucide-react";

interface ClinicalEntity {
  verbatim_native_text: str;
  english_translation: string;
  four_p_factor: "predisposing" | "precipitating" | "perpetuating" | "protective";
  symptom_domain: "affective" | "somatic" | "functional" | "risk" | "resource";
  severity: "mild" | "moderate" | "severe";
  audio_start: number;
  audio_end: number;
}

interface IntakeResponse {
  detected_language: string;
  transcript: string;
  immediate_safety_risk: boolean;
  entities: ClinicalEntity[];
}

const FACTOR_COLORS: Record<string, string> = {
  predisposing: "border-purple-500/30 bg-purple-500/10 text-purple-300",
  precipitating: "border-amber-500/30 bg-amber-500/10 text-amber-300",
  perpetuating: "border-red-500/30 bg-red-500/10 text-red-300",
  protective: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
};

export default function ClinicalDashboard() {
  const [file, setFile] = useState<File | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [loading, setLoading] = useState(false);
  const [data, setData] = useState<IntakeResponse | null>(null);
  const [activeEntity, setActiveEntity] = useState<ClinicalEntity | null>(null);

  const waveformRef = useRef<HTMLDivElement>(null);
  const wavesurfer = useRef<WaveSurfer | null>(null);

  useEffect(() => {
    if (!waveformRef.current) return;

    wavesurfer.current = WaveSurfer.create({
      container: waveformRef.current,
      waveColor: "#475569",
      progressColor: "#38bdf8",
      cursorColor: "#f8fafc",
      barWidth: 2,
      barGap: 3,
      height: 72,
      normalize: true,
    });

    wavesurfer.current.on("play", () => setIsPlaying(true));
    wavesurfer.current.on("pause", () => setIsPlaying(false));

    return () => {
      wavesurfer.current?.destroy();
    };
  }, []);

  const handleAudioUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFile = e.target.files?.[0];
    if (!selectedFile) return;

    setFile(selectedFile);
    const audioUrl = URL.createObjectURL(selectedFile);
    wavesurfer.current?.load(audioUrl);
  };

  const processAudio = async () => {
    if (!file) return;
    setLoading(true);
    setData(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("http://localhost:8000/api/intake/process", {
        method: "POST",
        body: formData,
      });
      const result = await res.json();
      setData(result);
    } catch (err) {
      console.error("Pipeline request failed:", err);
    } finally {
      setLoading(false);
    }
  };

  const jumpToTime = (entity: ClinicalEntity) => {
    if (!wavesurfer.current) return;
    setActiveEntity(entity);
    wavesurfer.current.setTime(entity.audio_start);
    wavesurfer.current.play();
  };

  return (
    <main className="min-vh-screen bg-slate-950 text-slate-100 p-8">
      <div className="max-w-4xl mx-auto space-y-6">
        <header className="border-b border-slate-800 pb-4">
          <h1 className="text-2xl font-bold tracking-tight text-white flex items-center gap-2">
            Clinical Voice Intake Dashboard
          </h1>
          <p className="text-sm text-slate-400">
            Multilingual ASR, 4P Clinical Formulation & Audio Sync
          </p>
        </header>

        {/* Audio Waveform Section */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 space-y-4">
          <div className="flex items-center justify-between">
            <input
              type="file"
              accept="audio/*"
              onChange={handleAudioUpload}
              className="text-sm text-slate-400 file:mr-4 file:py-2 file:px-4 file:rounded-md file:border-0 file:text-sm file:font-semibold file:bg-slate-800 file:text-slate-200 hover:file:bg-slate-700 cursor-pointer"
            />
            <button
              onClick={processAudio}
              disabled={!file || loading}
              className="px-4 py-2 bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-sm font-medium rounded-md transition"
            >
              {loading ? "Processing Intake..." : "Analyze Audio"}
            </button>
          </div>

          <div ref={waveformRef} className="w-full py-2" />

          <div className="flex items-center gap-3 pt-2">
            <button
              onClick={() => wavesurfer.current?.playPause()}
              disabled={!file}
              className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-white disabled:opacity-40"
            >
              {isPlaying ? <Pause size={18} /> : <Play size={18} />}
            </button>
            <span className="text-xs text-slate-400">
              Click any entity card below to seek the audio directly to that phrase.
            </span>
          </div>
        </div>

        {/* Crisis Safety Banner */}
        {data?.immediate_safety_risk && (
          <div className="flex items-center gap-3 p-4 bg-red-950/60 border border-red-500/50 rounded-lg text-red-200">
            <AlertTriangle className="text-red-400 shrink-0" size={20} />
            <div>
              <p className="text-sm font-semibold">Immediate Safety Risk Flagged</p>
              <p className="text-xs text-red-300">
                Deterministic regex or clinical extractor flagged urgent crisis markers.
              </p>
            </div>
          </div>
        )}

        {/* Results Overview */}
        {data && (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="md:col-span-1 bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-3">
              <h2 className="text-xs font-semibold uppercase text-slate-400 tracking-wider">
                Intake Metadata
              </h2>
              <div className="text-sm space-y-2">
                <p>
                  <span className="text-slate-500">Language:</span>{" "}
                  <span className="font-mono text-sky-400 uppercase">{data.detected_language}</span>
                </p>
                <div>
                  <span className="text-slate-500 block mb-1">Transcript:</span>
                  <p className="text-xs text-slate-300 bg-slate-950 p-2.5 rounded border border-slate-800/80 leading-relaxed">
                    {data.transcript}
                  </p>
                </div>
              </div>
            </div>

            {/* Extracted 4P Entities */}
            <div className="md:col-span-2 space-y-3">
              <h2 className="text-xs font-semibold uppercase text-slate-400 tracking-wider">
                Extracted Clinical Formulations ({data.entities.length})
              </h2>

              <div className="space-y-3">
                {data.entities.map((entity, idx) => (
                  <div
                    key={idx}
                    onClick={() => jumpToTime(entity)}
                    className={`cursor-pointer p-4 rounded-xl border transition hover:border-slate-600 ${
                      FACTOR_COLORS[entity.four_p_factor] || "border-slate-800 bg-slate-900"
                    } ${activeEntity === entity ? "ring-2 ring-sky-400" : ""}`}
                  >
                    <div className="flex items-center justify-between mb-1.5">
                      <span className="text-xs font-bold uppercase tracking-wider">
                        {entity.four_p_factor} • {entity.symptom_domain}
                      </span>
                      <span className="text-xs flex items-center gap-1 text-slate-400">
                        <Clock size={12} />
                        {entity.audio_start}s - {entity.audio_end}s
                      </span>
                    </div>
                    <p className="text-sm font-medium text-white mb-0.5">
                      "{entity.verbatim_native_text}"
                    </p>
                    <p className="text-xs text-slate-300 italic">
                      Gloss: {entity.english_translation}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </main>
  );
}