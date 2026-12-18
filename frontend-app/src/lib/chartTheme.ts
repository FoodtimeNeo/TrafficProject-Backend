// ECharts HUD theme — ported from buildingEnergy energy-twin-dashboard.tsx (hudTooltip/axisPointer/splitLine)
import * as echarts from 'echarts/core'
import { BarChart, LineChart, PieChart } from 'echarts/charts'
import { GraphicComponent, GridComponent, LegendComponent, TooltipComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import type { EChartsCoreOption } from 'echarts/core'

echarts.use([LineChart, BarChart, PieChart, GridComponent, TooltipComponent, LegendComponent, GraphicComponent, CanvasRenderer])
export { echarts }
export type Option = EChartsCoreOption

export const C = {
  cyan: '#00D4FF',
  bright: '#7AF7FF',
  amber: '#FFB800',
  rose: '#FF4D8D',
  blue: '#3A8FFF',
  emerald: '#22D3A0',
  violet: '#7C5CFF',
  label: 'rgba(206,244,255,0.72)',
  muted: 'rgba(164,211,226,0.48)',
  grid: 'rgba(122,247,255,0.14)',
  axis: 'rgba(122,247,255,0.22)',
}
export const SERIES = [C.cyan, C.amber, C.emerald, C.violet, '#FF6B9B', C.blue, C.bright, C.rose]
const FONT_CN = "AlimamaShuHeiTi, 'Microsoft YaHei', sans-serif"
const FONT_NUM = "Rajdhani, DINPro, sans-serif"

export function hudTooltip(trigger: 'axis' | 'item' = 'axis') {
  return {
    trigger,
    confine: true,
    backgroundColor: 'rgba(4, 21, 39, 0.94)',
    borderColor: 'rgba(122, 247, 255, 0.44)',
    borderWidth: 1,
    padding: [8, 10],
    textStyle: { color: '#E8FEFF', fontFamily: FONT_CN, fontSize: 11, lineHeight: 18 },
    extraCssText: 'box-shadow:0 0 18px rgba(0,212,255,0.24);backdrop-filter:blur(10px);border-radius:3px;',
  }
}
export const axisPointer = () => ({
  type: 'line',
  lineStyle: { color: 'rgba(122,247,255,0.42)', type: 'dashed', width: 1 },
})
export const axisLabel = (font = FONT_NUM) => ({ color: C.label, fontFamily: font, fontSize: 11 })
export const splitLine = () => ({ lineStyle: { color: C.grid, type: 'dashed', width: 1 } })

const areaGradient = (hex: string) => ({
  type: 'linear',
  x: 0,
  y: 0,
  x2: 0,
  y2: 1,
  colorStops: [
    { offset: 0, color: hex + '4D' },
    { offset: 0.55, color: hex + '1A' },
    { offset: 1, color: hex + '00' },
  ],
})

export interface LineSeries {
  name: string
  data: number[]
  color: string
  dashed?: boolean
  area?: boolean
  yAxisIndex?: number
}

export function buildLineOption(labels: string[], series: LineSeries[], opts: { dualAxis?: boolean; units?: string[] } = {}): Option {
  const yAxis = (i: number) => ({
    type: 'value',
    name: opts.units?.[i],
    nameTextStyle: { color: C.muted, fontFamily: FONT_CN, fontSize: 10, padding: [0, 0, 0, i ? 0 : -20] },
    splitLine: i === 0 ? splitLine() : { show: false },
    axisLabel: axisLabel(),
    axisTick: { show: false },
    axisLine: { show: false },
    scale: true,
  })
  return {
    backgroundColor: 'transparent',
    animationDurationUpdate: 400,
    grid: { top: 30, right: opts.dualAxis ? 36 : 12, bottom: 22, left: 36 },
    tooltip: { ...hudTooltip('axis'), axisPointer: axisPointer() },
    legend: {
      right: 4,
      top: 0,
      itemWidth: 14,
      itemHeight: 6,
      textStyle: { color: C.label, fontFamily: FONT_CN, fontSize: 11 },
    },
    xAxis: {
      type: 'category',
      data: labels,
      boundaryGap: false,
      axisLabel: { ...axisLabel(), hideOverlap: true },
      axisTick: { show: false },
      axisLine: { lineStyle: { color: C.axis } },
    },
    yAxis: opts.dualAxis ? [yAxis(0), yAxis(1)] : yAxis(0),
    series: series.map((s) => ({
      name: s.name,
      type: 'line',
      data: s.data,
      yAxisIndex: s.yAxisIndex ?? 0,
      smooth: true,
      symbol: 'circle',
      symbolSize: 5,
      showSymbol: false,
      itemStyle: { color: s.color, borderColor: '#E8FEFF', borderWidth: 1 },
      lineStyle: {
        color: s.color,
        width: s.dashed ? 2 : 2.6,
        type: s.dashed ? 'dashed' : 'solid',
        shadowBlur: 12,
        shadowColor: s.color + '8F',
      },
      areaStyle: s.area === false || s.dashed ? undefined : { color: areaGradient(s.color) },
    })),
  }
}

export function buildDonutOption(
  data: { name: string; value: number; color?: string }[],
  center: { value: string; label: string },
): Option {
  const total = data.reduce((a, d) => a + d.value, 0)
  return {
    backgroundColor: 'transparent',
    tooltip: {
      ...hudTooltip('item'),
      formatter: (p: { name: string; value: number; percent: number }) =>
        `${p.name}<br/><b style="font-family:${FONT_NUM};font-size:14px">${p.value}</b>  (${p.percent}%)`,
    },
    legend: {
      orient: 'vertical',
      right: 0,
      top: 'middle',
      itemWidth: 9,
      itemHeight: 9,
      itemGap: 9,
      icon: 'rect',
      textStyle: { color: C.label, fontFamily: FONT_CN, fontSize: 11 },
      formatter: (name: string) => {
        const d = data.find((x) => x.name === name)
        const pct = total ? Math.round(((d?.value ?? 0) / total) * 100) : 0
        return `${name}  ${pct}%`
      },
    },
    series: [
      {
        // inner glow ring; its centred label carries the total (always centred on the donut)
        type: 'pie',
        radius: ['32%', '36%'],
        center: ['26%', '50%'],
        silent: true,
        label: {
          show: true,
          position: 'center',
          formatter: `{v|${center.value}}\n{l|${center.label}}`,
          rich: {
            v: { color: '#E8F4FF', fontFamily: FONT_NUM, fontSize: 22, fontWeight: 700, lineHeight: 24 },
            l: { color: C.muted, fontFamily: FONT_CN, fontSize: 10, lineHeight: 14 },
          },
        },
        data: [{ value: 1, itemStyle: { color: 'rgba(0,212,255,0.25)' } }],
      },
      {
        type: 'pie',
        radius: ['46%', '64%'],
        center: ['26%', '50%'],
        padAngle: 2,
        minAngle: 3,
        avoidLabelOverlap: true,
        label: { show: false },
        emphasis: { scale: true, scaleSize: 6 },
        itemStyle: { borderColor: 'rgba(2,8,23,0.9)', borderWidth: 1, shadowBlur: 12, shadowColor: 'rgba(0,212,255,0.35)' },
        data: data.map((d, i) => ({ ...d, itemStyle: { color: d.color ?? SERIES[i % SERIES.length] } })),
      },
    ],
  }
}

export function buildBarOption(
  labels: string[],
  series: { name: string; data: number[]; color: string; yAxisIndex?: number }[],
  opts: { horizontal?: boolean; units?: string[]; dualAxis?: boolean } = {},
): Option {
  const valueAxis = (i: number) => ({
    type: 'value',
    name: opts.units?.[i],
    nameTextStyle: { color: C.muted, fontFamily: FONT_CN, fontSize: 10 },
    splitLine: i === 0 ? splitLine() : { show: false },
    axisLabel: axisLabel(),
    axisTick: { show: false },
    axisLine: { show: false },
  })
  const catAxis = {
    type: 'category',
    data: labels,
    axisLabel: { ...axisLabel(labels.length > 8 ? FONT_NUM : FONT_CN), interval: labels.length > 8 ? 'auto' : 0, hideOverlap: true },
    axisTick: { show: false },
    axisLine: { lineStyle: { color: C.axis } },
    inverse: opts.horizontal,
  }
  const grad = (hex: string) =>
    opts.horizontal
      ? { type: 'linear', x: 0, y: 0, x2: 1, y2: 0, colorStops: [{ offset: 0, color: hex + '33' }, { offset: 1, color: hex }] }
      : { type: 'linear', x: 0, y: 1, x2: 0, y2: 0, colorStops: [{ offset: 0, color: hex + '22' }, { offset: 1, color: hex }] }
  return {
    backgroundColor: 'transparent',
    grid: { top: series.length > 1 ? 30 : 16, right: opts.dualAxis ? 34 : 14, bottom: 22, left: opts.horizontal ? 70 : 34 },
    tooltip: { ...hudTooltip('axis'), axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(0,212,255,0.06)' } } },
    legend:
      series.length > 1
        ? { right: 4, top: 0, itemWidth: 10, itemHeight: 6, textStyle: { color: C.label, fontFamily: FONT_CN, fontSize: 11 } }
        : undefined,
    xAxis: opts.horizontal ? valueAxis(0) : catAxis,
    yAxis: opts.horizontal ? catAxis : opts.dualAxis ? [valueAxis(0), valueAxis(1)] : valueAxis(0),
    series: series.map((s) => ({
      name: s.name,
      type: 'bar',
      data: s.data,
      yAxisIndex: s.yAxisIndex ?? 0,
      barMaxWidth: opts.horizontal ? 10 : 14,
      barGap: '30%',
      itemStyle: { color: grad(s.color), shadowBlur: 8, shadowColor: s.color + '66' },
      emphasis: { itemStyle: { color: s.color } },
    })),
  }
}
