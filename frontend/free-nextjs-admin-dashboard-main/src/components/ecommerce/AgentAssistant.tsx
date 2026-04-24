"use client";
import React from "react";
import { useDashboardData } from "@/hooks/useDashboardData";

export default function AgentAssistant() {
  const { data, loading } = useDashboardData();

  const text   = data?.agent_insight.text   ?? "";
  const source = data?.agent_insight.source ?? "PubMed";
  const url    = data?.agent_insight.url    ?? "https://doi.org/10.3389/fphys.2021.689920";

  return (
    <div className="rounded-2xl border border-gray-200 bg-white px-5 py-5 dark:border-gray-800 dark:bg-white/[0.03] sm:px-6">
      <h3 className="text-lg font-semibold text-gray-800 dark:text-white/90">
        Agent Assistant
      </h3>
      <p className="mt-2 text-sm text-gray-500 dark:text-gray-400">
        An AI agent generated overview based on your physiological signals and latest developments in the field
      </p>
      <div className="mt-4 rounded-xl border border-gray-100 bg-gray-50 p-4 text-sm text-gray-700 dark:border-gray-700 dark:bg-white/[0.02] dark:text-gray-300">
        {loading ? (
          <p className="animate-pulse text-gray-400">Loading insight…</p>
        ) : (
          <p>{text}</p>
        )}
        <p className="mt-2 text-xs text-gray-500 dark:text-gray-400">
          Source:{" "}
          <a
            href={url}
            target="_blank"
            rel="noopener noreferrer"
            className="hover:text-gray-700 dark:hover:text-gray-300 underline underline-offset-2"
          >
            {source}
          </a>
        </p>
      </div>
    </div>
  );
}
