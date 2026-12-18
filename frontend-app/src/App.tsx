import { useCallback, useEffect, useState } from 'react'
import { Background, Header, ToastStack, type PageKey } from './components/shell/Shell'
import { LiveDataProvider } from './lib/live'
import { ToastProvider, WorkOrderProvider } from './lib/workorders'
import { RoadPage } from './pages/RoadPage'
import { MonitorPage } from './pages/MonitorPage'
import { OrdersPage } from './pages/OrdersPage'

const VALID: PageKey[] = ['road', 'monitor', 'orders']

/** Hash format: #road | #monitor?cam=cam06 | #orders?id=WO-... */
function parseHash(): { page: PageKey; params: URLSearchParams } {
  const raw = location.hash.replace(/^#/, '')
  const [p, q] = raw.split('?')
  return { page: VALID.includes(p as PageKey) ? (p as PageKey) : 'road', params: new URLSearchParams(q ?? '') }
}

export interface NavFn {
  (page: PageKey, params?: Record<string, string>): void
}

export default function App() {
  const [route, setRoute] = useState(parseHash)

  useEffect(() => {
    const onHash = () => setRoute(parseHash())
    addEventListener('hashchange', onHash)
    return () => removeEventListener('hashchange', onHash)
  }, [])

  const navigate = useCallback<NavFn>((page, params) => {
    const q = params ? new URLSearchParams(params).toString() : ''
    const next = `#${page}${q ? `?${q}` : ''}`
    if (location.hash !== next) location.hash = next
    else setRoute(parseHash())
  }, [])

  return (
    <ToastProvider>
      <LiveDataProvider>
        <WorkOrderProvider>
          <Background />
          <div className="app">
            <Header page={route.page} onNavigate={(p) => navigate(p)} />
            <main className="app-pages">
              <section className="app-page" data-active={route.page === 'road'}>
                <RoadPage active={route.page === 'road'} navigate={navigate} />
              </section>
              <section className="app-page" data-active={route.page === 'monitor'}>
                <MonitorPage active={route.page === 'monitor'} navigate={navigate} focusCam={route.params.get('cam')} />
              </section>
              <section className="app-page" data-active={route.page === 'orders'}>
                <OrdersPage active={route.page === 'orders'} navigate={navigate} focusId={route.params.get('id')} />
              </section>
            </main>
          </div>
          <ToastStack />
        </WorkOrderProvider>
      </LiveDataProvider>
    </ToastProvider>
  )
}
