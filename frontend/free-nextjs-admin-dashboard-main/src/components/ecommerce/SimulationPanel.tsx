"use client";
import React, { useState, useCallback } from "react";
import dynamic from "next/dynamic";
import { ApexOptions } from "apexcharts";

const ReactApexChart = dynamic(() => import("react-apexcharts"), { ssr: false });

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const SLIDERS = [
  { key: "movement_consistency",    label: "Movement Consistency",   icon: "🏃", hint: "Lateral stability (ACC)" },
  { key: "activity_level",          label: "Activity Level",          icon: "⚡", hint: "Physical activity fraction (ACC)" },
  { key: "heart_rate",              label: "Heart Rate",              icon: "❤️", hint: "Median HR (BVP)" },
  { key: "heart_rate_variability",  label: "Heart Rate Variability",  icon: "📈", hint: "HR std dev — higher = better recovery (BVP)" },
  { key: "skin_conductance",        label: "Skin Conductance",        icon: "💧", hint: "EDA baseline — stress marker" },
  { key: "cognitive_load",          label: "Cognitive Load",          icon: "🧠", hint: "EDA signal complexity (entropy)" },
] as const;

type SliderKey = (typeof SLIDERS)[number]["key"];
type SimParams = Record<SliderKey, number>;

const DEFAULT_PARAMS: SimParams = {
  movement_consistency:   50,
  activity_level:         50,
  heart_rate:             50,
  heart_rate_variability: 50,
  skin_conductance:       50,
  cognitive_load:         50,
};

interface SimResult {
  readiness: number;
  features: { labels: string[]; you: number[]; benchmark: number[] };
  domains:  { labels: string[]; scores: number[] };
}

function ReadinessGauge({ value }: { value: number }) {
  const options: ApexOptions = {
    colors: ["#465FFF"],
    chart: { type: "radialBar", sparkline: { enabled: true }, fontFamily: "Outfit, sans-serif" },
    plotOptions: {
      radialBar: {
        startAngle: -90, endAngle: 90,
        hollow: { size: "70%" },
        track: { background: "#E4E7EC", strokeWidth: "100%" },
        dataLabels: {
          name: { show: false },
          value: { fontSize: "28px", fontWeight: "700", offsetY: -20, color: "#1D2939", formatter: (v) => `${v}%` },
        },
      },
    },
    fill: { type: "solid", colors: ["#465FFF"] },
    stroke: { lineCap: "round" },
    labels: ["Readiness"],
  };
  return (
    <ReactApexChart options={options} series={[value]} type="radialBar" height={200} />
  );
}

export default function SimulationPanel() {
  const [params, setParams]     = useState<SimParams>(DEFAULT_PARAMS);
  const [result, setResult]     = useState<SimResult | null>(null);
  const [loading, setLoading]   = useState(false);
  const [error, setError]       = useState<string | null>(null);

  const runSimulation = useCallback(async (p: SimParams) => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${API_URL}/api/simulate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(p),
      });
      if (!res.ok) throw new Error("Simulation failed");
      const data = await res.json();
      setResult(data);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  const handleSlider = (key: SliderKey, value: number) => {
    const next = { ...params, [key]: value };
    setParams(next);
    runSimulation(next);
  };

  const getColor = (value: number) => {
    if (value >= 70) return "text-green-600 dark:text-green-400";
    if (value >= 40) return "text-yellow-600 dark:text-yellow-400";
    return "text-red-500 dark:text-red-400";
  };

  return (
    <div className="rounded-2xl border border-gray-200 bg-white px-5 py-5 dark:border-gray-800 dark:bg-white/[0.03] sm:px-6">
      <div className="mb-4 flex items-center justify-between">
        <div>
          <h3 className="text-lg font-semibold text-gray-800 dark:text-white/90">
            🔬 Simulate Athlete Input
          </h3>
          <p className="mt-1 text-sm text-gray-500 dark:text-gray-400">
            Drag the sliders to simulate physiological readings — each value is a percentile within the training population (0 = lowest, 100 = highest). The model updates live.
          </p>
        </div>
        <button
          onClick={() => { setParams(DEFAULT_PARAMS); setResult(null); }}
          className="text-xs px-3 py-1.5 rounded-lg border border-gray-200 text-gray-500 hover:bg-gray-50 dark:border-gray-700 dark:text-gray-400 dark:hover:bg-white/5 transition"
        >
          Reset
        </button>
      </div>

      <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
        {/* ── Sliders ── */}
        <div className="space-y-5">
          {SLIDERS.map(({ key, label, icon, hint }) => (
            <div key={key}>
              <div className="flex items-center justify-between mb-1">
                <span className="text-sm font-medium text-gray-700 dark:text-gray-300">
                  {icon} {label}
                </span>
                <span className={`text-sm font-bold ${getColor(params[key])}`}>
                  {params[key]}
                  <span className="text-xs font-normal text-gray-400 ml-0.5">th %ile</span>
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={100}
                step={1}
                value={params[key]}
                onChange={(e) => handleSlider(key, Number(e.target.value))}
                className="w-full h-2 rounded-lg appearance-none cursor-pointer accent-blue-600"
              />
              <p className="mt-0.5 text-xs text-gray-400">{hint}</p>
            </div>
          ))}
        </div>

        {/* ── Live Result ── */}
        <div className="flex flex-col items-center justify-center">
          {loading && (
            <div className="text-sm text-gray-400 animate-pulse">Running model…</div>
          )}
          {error && (
            <div className="text-sm text-red-500">{error}</div>
          )}
          {!loading && !error && result && (
            <div className="w-full text-center">
              <ReadinessGauge value={result.readiness} />
              <p className="mt-1 text-2xl font-bold text-gray-800 dark:text-white">
                <span className={getColor(result.readiness)}>{result.readiness}%</span>
                <span className="text-base font-normal text-gray-500 ml-1">readiness</span>
              </p>
              <p className="mt-3 text-xs text-gray-400">
                Simulated prediction from EBM model — not a real athlete
              </p>

              {/* Feature contribution mini-table */}
              <div className="mt-4 text-left rounded-xl border border-gray-100 dark:border-gray-700 overflow-hidden">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="bg-gray-50 dark:bg-white/5">
                      <th className="px-3 py-2 text-left text-gray-500 font-medium">Feature</th>
                      <th className="px-3 py-2 text-right text-blue-500 font-medium">You</th>
                      <th className="px-3 py-2 text-right text-gray-400 font-medium">Benchmark</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.features.labels.map((label, i) => (
                      <tr key={label} className="border-t border-gray-100 dark:border-gray-800">
                        <td className="px-3 py-1.5 text-gray-600 dark:text-gray-400">{label}</td>
                        <td className={`px-3 py-1.5 text-right font-mono font-semibold ${result.features.you[i] >= 0 ? "text-green-600 dark:text-green-400" : "text-red-500"}`}>
                          {result.features.you[i] >= 0 ? "+" : ""}{result.features.you[i].toFixed(3)}
                        </td>
                        <td className="px-3 py-1.5 text-right font-mono text-gray-400">
                          {result.features.benchmark[i].toFixed(3)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
          {!loading && !error && !result && (
            <div className="flex flex-col items-center gap-3 text-center">
              <div className="text-4xl">🎛️</div>
              <p className="text-sm text-gray-500 dark:text-gray-400">
                Move any slider to run the model and see a live readiness prediction.
              </p>
              <button
                onClick={() => runSimulation(params)}
                className="mt-2 px-4 py-2 rounded-lg bg-blue-600 text-white text-sm font-medium hover:bg-blue-700 transition"
              >
                Run with defaults (50th percentile)
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
