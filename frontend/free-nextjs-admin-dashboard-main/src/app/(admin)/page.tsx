import type { Metadata } from "next";
import React from "react";
import MonthlyTarget from "@/components/ecommerce/MonthlyTarget";
import MonthlySalesChart from "@/components/ecommerce/MonthlySalesChart";
import StatisticsChart from "@/components/ecommerce/StatisticsChart";
import SimulationPanel from "@/components/ecommerce/SimulationPanel";
import AgentAssistant from "@/components/ecommerce/AgentAssistant";

export const metadata: Metadata = {
  title: "Athlete Readiness Dashboard | ICC Hackathon",
  description: "Explainable AI fitness companion for athletes and coaches",
};

export default function Dashboard() {
  return (
    <div className="grid grid-cols-12 gap-4 md:gap-6">
      {/* Row 1: Training domains bar chart + Match Readiness gauge */}
      <div className="col-span-12 space-y-6 xl:col-span-7">
        <MonthlySalesChart />
      </div>
      <div className="col-span-12 xl:col-span-5">
        <MonthlyTarget />
      </div>

      {/* Row 2: Actionability line chart */}
      <div className="col-span-12">
        <StatisticsChart />
      </div>

      {/* Row 3: Simulation panel */}
      <div className="col-span-12">
        <SimulationPanel />
      </div>

      {/* Row 4: Agent Assistant */}
      <div className="col-span-12">
        <AgentAssistant />
      </div>
    </div>
  );
}
