import type { Metadata } from "next";
import { EcommerceMetrics } from "@/components/ecommerce/EcommerceMetrics";
import React from "react";
import MonthlyTarget from "@/components/ecommerce/MonthlyTarget";
import MonthlySalesChart from "@/components/ecommerce/MonthlySalesChart";
import StatisticsChart from "@/components/ecommerce/StatisticsChart";
import RecentOrders from "@/components/ecommerce/RecentOrders";
import DemographicCard from "@/components/ecommerce/DemographicCard";
import Calendar from "@/components/calendar/Calendar";
export const metadata: Metadata = {
  title:
    "Next.js E-commerce Dashboard | TailAdmin - Next.js Dashboard Template",
  description: "This is Next.js Home for TailAdmin Dashboard Template",
};

export default function Ecommerce() {
  return (
    <div className="grid grid-cols-12 gap-4 md:gap-6">
      <div className="col-span-12 space-y-6 xl:col-span-7">
        {/*<EcommerceMetrics />*/}
        
        <MonthlySalesChart />
      </div>

      <div className="col-span-12 xl:col-span-5">
        <MonthlyTarget />
      </div>

      <div className="col-span-12">
        <StatisticsChart />
      </div>
      <div className="col-span-12">
  <div className="rounded-2xl border border-gray-200 bg-white px-5 py-5 dark:border-gray-800 dark:bg-white/[0.03] sm:px-6">
    <h3 className="text-lg font-semibold text-gray-800 dark:text-white/90">
      Agent Assistant
    </h3>

    <p className="mt-2 text-sm text-gray-500 dark:text-gray-400">
      An AI agent generated overview based on your physiological signals and latest developments in the field
    </p>

    <div className="mt-4 rounded-xl border border-gray-100 bg-gray-50 p-4 text-sm text-gray-700 dark:border-gray-700 dark:bg-white/[0.02] dark:text-gray-300">
  <p>
    The pattern of suppressed HRV and breathing variability in your data matches
    findings in endurance physiology showing that these markers reflect both
    cardiovascular and respiratory load, and that female athletes often show
    distinct ventilatory control dynamics during training. Evidence from recent
    meta-analyses supports tailoring aerobic conditioning using HRV patterns to
    optimize VO₂max development and recovery, and integrating intentional
    recovery methods like HRV biofeedback can further improve cardiovascular
    readiness.
  </p>

  <p className="mt-2 text-xs text-gray-500 dark:text-gray-400">
    Source:{" "}
    <a
      href="https://doi.org/10.3389/fphys.2021.689920"
      target="_blank"
      rel="noopener noreferrer"
      className="hover:text-gray-700 dark:hover:text-gray-300 underline underline-offset-2"
    >
      PubMed
    </a>
  </p>
</div>

  </div>
</div>

{/*
    <div className="col-span-12 xl:col-span-5">
        <DemographicCard />
      </div>

      <div className="col-span-12 xl:col-span-7">
        <RecentOrders />
      </div>*/}
    </div>
  );
}
