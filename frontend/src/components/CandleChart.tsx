import { useEffect, useRef } from 'react'
import { createChart, type IChartApi, type ISeriesApi } from 'lightweight-charts'

interface Bar {
  time: number
  open: number
  high: number
  low: number
  close: number
}

interface Props {
  candles: Bar[]
  overlays?: Record<string, { time: number; value: number }[]>
  markers?: { price: number; label: string; colour: string }[]
  height?: number
  // Intraday bars need an hour:minute axis label; a daily view only needs
  // the date, which is all `timeVisible: false` (the default) ever showed.
  timeVisible?: boolean
  // The currently-forming bar, refreshed on every live tick. Kept separate
  // from `candles` deliberately: feeding a new array through `candles` on
  // every tick would tear the whole chart down and rebuild it (see the main
  // effect below), which is what made the intraday view look static in the
  // first place - a chart destroyed and recreated every few seconds never
  // looks "live", it looks like it keeps reloading. `series.update()` is the
  // library's own streaming API: same `time` as the last bar updates it in
  // place, a newer `time` appends a bar - neither tears anything down.
  liveBar?: Bar | null
}

const OVERLAY_COLOURS: Record<string, string> = {
  ema20: '#60a5fa',
  ema50: '#f59e0b',
  ema200: '#a78bfa',
}

export default function CandleChart({
  candles, overlays, markers, height = 420, timeVisible = false, liveBar,
}: Props) {
  const box = useRef<HTMLDivElement>(null)
  const chart = useRef<IChartApi | null>(null)
  const series = useRef<ISeriesApi<'Candlestick'> | null>(null)

  useEffect(() => {
    if (!box.current || !candles.length) return

    const c = createChart(box.current, {
      height,
      layout: { background: { color: '#11151f' }, textColor: '#94a3b8', fontSize: 11 },
      grid: { vertLines: { color: '#1a1f2e' }, horzLines: { color: '#1a1f2e' } },
      rightPriceScale: { borderColor: '#2a3145' },
      timeScale: { borderColor: '#2a3145', timeVisible },
      crosshair: { mode: 1 },
    })
    chart.current = c

    const s = c.addCandlestickSeries({
      upColor: '#22c55e',
      downColor: '#ef4444',
      borderUpColor: '#22c55e',
      borderDownColor: '#ef4444',
      wickUpColor: '#22c55e',
      wickDownColor: '#ef4444',
    })
    s.setData(candles as any)
    series.current = s

    Object.entries(overlays || {}).forEach(([name, data]) => {
      const line = c.addLineSeries({
        color: OVERLAY_COLOURS[name] || '#64748b',
        lineWidth: 1,
        priceLineVisible: false,
        lastValueVisible: false,
        title: name,
      })
      line.setData(data as any)
    })

    // entry / stop / target drawn as price lines, so they stay put while panning
    ;(markers || []).forEach((m) => {
      s.createPriceLine({
        price: m.price,
        color: m.colour,
        lineWidth: 1,
        lineStyle: 2,
        axisLabelVisible: true,
        title: m.label,
      })
    })

    c.timeScale().fitContent()

    const resize = () => box.current && c.applyOptions({ width: box.current.clientWidth })
    resize()
    window.addEventListener('resize', resize)
    return () => {
      window.removeEventListener('resize', resize)
      series.current = null
      c.remove()
    }
  }, [candles, overlays, markers, height, timeVisible])

  // Deliberately its own effect, not folded into the one above: this must
  // never rebuild the chart, only push one bar into the series already on
  // screen - that is the entire difference between "live" and "reloading".
  useEffect(() => {
    if (!liveBar || !series.current) return
    series.current.update(liveBar as any)
  }, [liveBar])

  if (!candles.length) {
    return (
      <div
        style={{ height }}
        className="flex items-center justify-center rounded border border-edge text-sm text-slate-600"
      >
        no chart data
      </div>
    )
  }
  return <div ref={box} className="w-full overflow-hidden rounded" />
}
