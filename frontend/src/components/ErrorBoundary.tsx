import { Component, type ErrorInfo, type ReactNode } from 'react'

/**
 * Without this, an uncaught render error anywhere below (a null field from
 * real, sparse market data calling `.toFixed()`, say) unmounts the entire
 * React tree — the header, the nav, everything — leaving a blank page with no
 * way back except a manual reload. `App.tsx` gives this a `key={pathname}`,
 * so navigating to a different page remounts it and clears the error; staying
 * on the broken page shows this instead of nothing.
 */
interface Props {
  children: ReactNode
}

interface State {
  error: Error | null
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null }

  static getDerivedStateFromError(error: Error): State {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('render error caught by ErrorBoundary', error, info.componentStack)
  }

  render() {
    if (this.state.error) {
      return (
        <div className="rounded-md border border-bear/40 bg-bear/10 p-6 text-sm text-slate-300">
          <p className="mb-2 font-semibold text-bear">This page hit an error and could not render.</p>
          <p className="mb-3 text-xs text-slate-500">
            Nothing else on the site is affected — pick another page from the nav above, or reload
            this one.
          </p>
          <pre className="overflow-x-auto rounded bg-ink-900 p-2 text-[11px] text-slate-500">
            {this.state.error.message}
          </pre>
        </div>
      )
    }
    return this.props.children
  }
}
