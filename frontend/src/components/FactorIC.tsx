import { Card } from './ui'
import type { FactorICReport } from '../lib/api'

/**
 * The Information Coefficient table.
 *
 * This is the panel that answers "is any of this real". Everything else in the
 * product proposes an answer; the IC is the cross-sectional correlation between
 * a factor's value and the return that followed, and it is how a desk separates
 * a signal from a story.
 *
 * Two things it must never hide:
 *
 * **The FDR column.** Seven factors are tested together, so a p-value of 0.045
 * is exactly what you would expect from noise. Showing p alone — the way most
 * factor tables do — turns a null result into a discovery.
 *
 * **A negative IC.** A factor whose IC is significantly below zero is not weak,
 * it is inverted, and that is a louder finding than a positive one.
 */
export function FactorICPanel({ report }: { report: FactorICReport | undefined }) {
  if (!report) return null

  if (!report.measured) {
    return (
      <Card title="Factor information coefficient">
        <p className="text-xs text-slate-500">
          Not measured: {report.reason ?? 'no factor history was collected.'}
        </p>
      </Card>
    )
  }

  const factors = Object.entries(report.factors ?? {})
  const survivors = report.survivors ?? []
  const inverted = factors.filter(([, f]) => f.survives_fdr && f.mean_ic < 0)

  return (
    <Card
      title="Factor information coefficient"
      subtitle={`Rank IC against ${report.horizon_days}-day forward returns · FDR ${report.fdr}`}
    >
      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-edge text-left text-[10px] uppercase text-slate-500">
              <th className="pb-2 font-medium">Factor</th>
              <th className="pb-2 text-right font-medium">IC</th>
              <th className="pb-2 text-right font-medium">ICIR</th>
              <th className="pb-2 text-right font-medium">t</th>
              <th className="pb-2 text-right font-medium">p</th>
              <th className="pb-2 text-right font-medium">Periods</th>
              <th className="pb-2 text-center font-medium" title="Survives correction for the number of factors tested together">
                Survives FDR
              </th>
            </tr>
          </thead>
          <tbody>
            {factors.map(([name, f]) => (
              <tr
                key={name}
                className="border-b border-edge/40 last:border-0"
                title={f.verdict}
              >
                <td className="py-1.5 text-slate-200">{name.replace(/_/g, ' ')}</td>
                <td
                  className={`tabular py-1.5 text-right ${
                    !f.interpretable
                      ? 'text-slate-600'
                      : f.mean_ic > 0
                        ? 'text-bull'
                        : 'text-bear'
                  }`}
                >
                  {Number.isFinite(f.mean_ic)
                    ? `${f.mean_ic >= 0 ? '+' : ''}${f.mean_ic.toFixed(4)}`
                    : '—'}
                </td>
                <td className="tabular py-1.5 text-right text-slate-400">
                  {Number.isFinite(f.icir) ? f.icir.toFixed(2) : '—'}
                </td>
                <td className="tabular py-1.5 text-right text-slate-400">
                  {Number.isFinite(f.t_stat) ? f.t_stat.toFixed(2) : '—'}
                </td>
                <td className="tabular py-1.5 text-right text-slate-400">
                  {f.p_value.toFixed(3)}
                </td>
                <td className="tabular py-1.5 text-right text-slate-600">{f.n_periods}</td>
                <td className="py-1.5 text-center">
                  {!f.interpretable ? (
                    <span className="text-[10px] text-slate-600" title={f.verdict}>
                      too few
                    </span>
                  ) : f.survives_fdr ? (
                    <span
                      className={`rounded border px-1.5 py-0.5 text-[10px] ${
                        f.mean_ic < 0
                          ? 'border-bear/40 text-bear'
                          : 'border-bull/40 text-bull'
                      }`}
                    >
                      yes
                    </span>
                  ) : (
                    <span className="text-[10px] text-slate-600">no</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="mt-3 space-y-1.5 border-t border-edge pt-3 text-[11px]">
        {inverted.length > 0 && (
          <p className="text-bear">
            <strong>{inverted.map(([n]) => n).join(', ')}</strong> has a significantly{' '}
            <em>negative</em> IC — the ranking is inverted on this data, not merely weak.
          </p>
        )}
        {!survivors.length ? (
          <p className="text-warn">
            No factor survives correction for multiple testing. Any single p-value below 0.05
            here is what you would expect from {factors.length} independent coin flips.
          </p>
        ) : (
          <p className="text-slate-400">
            Survives correction: <strong>{survivors.join(', ')}</strong>
          </p>
        )}
        <p className="text-slate-600">{report.note}</p>
      </div>
    </Card>
  )
}
