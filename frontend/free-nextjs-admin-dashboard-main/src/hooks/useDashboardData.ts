import { useState, useEffect } from "react";

export interface DashboardData {
  readiness: number;
  target: number;
  participant: string;
  features: {
    labels: string[];
    you: number[];
    benchmark: number[];
  };
  domains: {
    labels: string[];
    scores: number[];
  };
  agent_insight: {
    text: string;
    source: string;
    url: string;
  };
}

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

let cachedData: DashboardData | null = null;
let cachedPromise: Promise<DashboardData> | null = null;

function fetchDashboard(): Promise<DashboardData> {
  if (cachedPromise) return cachedPromise;
  cachedPromise = fetch(`${API_URL}/api/dashboard`)
    .then((r) => {
      if (!r.ok) throw new Error("API error");
      return r.json() as Promise<DashboardData>;
    })
    .then((data) => {
      cachedData = data;
      return data;
    })
    .catch(() => {
      cachedPromise = null;
      throw new Error("Failed to fetch dashboard data");
    });
  return cachedPromise;
}

export function useDashboardData() {
  const [data, setData] = useState<DashboardData | null>(cachedData);
  const [loading, setLoading] = useState<boolean>(!cachedData);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (cachedData) return;
    fetchDashboard()
      .then((d) => {
        setData(d);
        setLoading(false);
      })
      .catch((e: Error) => {
        setError(e.message);
        setLoading(false);
      });
  }, []);

  return { data, loading, error };
}
