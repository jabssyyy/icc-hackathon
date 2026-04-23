"use client";
import React from "react";
// import Chart from "react-apexcharts";
import { ApexOptions } from "apexcharts";
import ChartTab from "../common/ChartTab";
import dynamic from "next/dynamic";

// Dynamically import the ReactApexChart component
const ReactApexChart = dynamic(() => import("react-apexcharts"), {
  ssr: false,
});

export default function StatisticsChart() {
  const options: ApexOptions = {
    legend: {
      show: true, // Hide legend
      position: "top",
      horizontalAlign: "left",
    },
    colors: ["#465FFF", "#9CB9FF"], // Define line colors
    chart: {
      fontFamily: "Outfit, sans-serif",
      height: 310,
      type: "line", // Set the chart type to 'line'
      toolbar: {
        show: false, // Hide chart toolbar
      },
    },
    stroke: {
      curve: "straight", // Define the line style (straight, smooth, or step)
      width: [2, 2], // Line width for each dataset
    },

    fill: {
      type: "gradient",
      gradient: {
        opacityFrom: 0.55,
        opacityTo: 0,
      },
    },
    markers: {
      size: 0, // Size of the marker points
      strokeColors: "#fff", // Marker border color
      strokeWidth: 2,
      hover: {
        size: 6, // Marker size on hover
      },
    },
    grid: {
      xaxis: {
        lines: {
          show: false, // Hide grid lines on x-axis
        },
      },
      yaxis: {
        lines: {
          show: true, // Show grid lines on y-axis
        },
      },
    },
    dataLabels: {
      enabled: false, // Disable data labels
    },
    tooltip: {
      enabled: true, // Enable tooltip
      x: {
        format: "dd MMM yyyy", // Format for x-axis tooltip
      },
    },
    xaxis: {
      type: "category", // Category-based x-axis
      categories: ["ACC mean_x", "ACC activity_frac", "BVP hr_median_bpm", "BVP hr_std_bpm", "EDA median", "EDA shannon_entropy"],
      axisBorder: {
        show: false, // Hide x-axis border
      },
      axisTicks: {
        show: false, // Hide x-axis ticks
      },
      tooltip: {
        enabled: false, // Disable tooltip for x-axis points
      },
    },
    yaxis: {
      labels: {
    formatter: (val: number) => {
      const rounded = Math.round(val / 0.1) * 0.1;
      return rounded.toFixed(2);
    },
    style: {
      fontSize: "12px",
      colors: ["#6B7280"],
    },
  },
      title: {
        text: "", // Remove y-axis title
        style: {
          fontSize: "0px",
        },
      },
    },
  };

  const series = [
    {
      name: "You",
      data: [0.001714093447285575, -0.00215839629178685, 0.0019654776277574413, -0.001201171549326831, 0.002745396027810143, 0.0021511163775488496].map((x) => x * 100),
    },
    {
      name: "Benchmark",
      data: [0.0016413471930588545, 0.0028909185068376505, 0.0014499992392496474, 0.0017935342341770784, 0.0025519629321678647, 0.0028423638361864912].map((x) => x * 100),
    },
  ];
  return (
    <div className="rounded-2xl border border-gray-200 bg-white px-5 pb-5 pt-5 dark:border-gray-800 dark:bg-white/[0.03] sm:px-6 sm:pt-6">
      <div className="flex flex-col gap-5 mb-6 sm:flex-row sm:justify-between">
        <div className="w-full">
          <h3 className="text-lg font-semibold text-gray-800 dark:text-white/90">
            Actionability
          </h3>
          <p className="mt-1 text-gray-500 text-theme-sm dark:text-gray-400">
            See where you can improve the most
          </p>
        </div>
        <div className="flex items-start w-full gap-3 sm:justify-end">
          <ChartTab />
        </div>
      </div>

      <div className="max-w-full overflow-x-auto custom-scrollbar">
        <div className="min-w-[1000px] xl:min-w-full">
          <ReactApexChart
            options={options}
            series={series}
            type="area"
            height={310}
          />
        </div>
      </div>
    </div>
  );
}

/*
{'prediction': 0.6566224510087079, 
  'contributions': 
  {'num__ACC_acc_mean_x': 0.001714093447285575, 'num__ACC_acc_activity_frac': -0.00215839629178685, 'num__BVP_hr_median_bpm': 0.0019654776277574413, 'num__BVP_hr_std_bpm': -0.001201171549326831, 'num__EDA_eda_median': 0.002745396027810143, 'num__EDA_eda_shannon_entropy': 0.0021511163775488496}} 
  {'num__ACC_acc_activity_frac': 0.0028909185068376505, 'num__EDA_eda_shannon_entropy': 0.0028423638361864912, 'num__EDA_eda_median': 0.0025519629321678647, 'num__BVP_hr_median_bpm': 0.0014499992392496474, 'num__BVP_hr_std_bpm': 0.0017935342341770784, 'num__ACC_acc_mean_x': 0.0016413471930588545}
  */

  /*
  acc_mean_x, acc_activity_frac, BVP_hr_median_bpm, BVP_hr_std_bpm, eda_median, eda_shannon_entropy
  0.001714093447285575, -0.00215839629178685, 0.0019654776277574413, -0.001201171549326831, 0.002745396027810143, 0.0021511163775488496
  0.0016413471930588545, 0.0028909185068376505, 0.0014499992392496474, 0.0017935342341770784, 0.0025519629321678647, 0.0028423638361864912
  */