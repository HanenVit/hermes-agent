import { useVirtualizer } from '@tanstack/react-virtual'
import { type ReactNode, useLayoutEffect, useRef, useState } from 'react'

/** Lists up to this many rows render every row; longer ones mount only what the sidebar shows. */
export const WINDOW_ROWS_AT = 60

const OVERSCAN_ROWS = 12
const ROW_ESTIMATE_PX = 40

function scrollParent(node: HTMLElement | null): HTMLElement | null {
  for (let el = node?.parentElement ?? null; el; el = el.parentElement) {
    const { overflowY } = getComputedStyle(el)

    if (overflowY === 'auto' || overflowY === 'scroll') {
      return el
    }
  }

  return null
}

/**
 * Rows of a long list mounted only near the viewport of the scroller they sit in (the sidebar's
 * own, shared with every other section), in normal flow: padding stands in for the rows above
 * and below, so row styles, hover, drag transforms and the parent's gap behave as before.
 */
export function WindowedRows({
  count,
  getKey,
  renderRow
}: {
  count: number
  getKey: (index: number) => string
  renderRow: (index: number) => ReactNode
}) {
  const listRef = useRef<HTMLDivElement>(null)
  const [scroller, setScroller] = useState<HTMLElement | null>(null)
  const [scrollMargin, setScrollMargin] = useState(0)
  const [gap, setGap] = useState(0)

  // Where this list starts inside its scroller: anything above it (other agents, projects opening
  // or closing) moves it, so re-read it when a section resizes or the scroller scrolls.
  useLayoutEffect(() => {
    const list = listRef.current
    const parent = scroller ?? scrollParent(list)

    if (!list || !parent) {
      return
    }

    if (parent !== scroller) {
      setScroller(parent)

      return
    }

    const sync = () => {
      const offset = list.getBoundingClientRect().top - parent.getBoundingClientRect().top + parent.scrollTop
      setScrollMargin(current => (Math.abs(current - offset) > 0.5 ? offset : current))
    }

    setGap(parseFloat(getComputedStyle(list).rowGap) || 0)
    sync()
    // Sections above are siblings in the scroller: watch each one's size, and re-read on scroll
    // for sections added since.
    parent.addEventListener('scroll', sync, { passive: true })
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(sync)

    for (const child of parent.children) {
      observer?.observe(child)
    }

    return () => {
      parent.removeEventListener('scroll', sync)
      observer?.disconnect()
    }
  }, [scroller])

  const virtualizer = useVirtualizer({
    count,
    estimateSize: () => ROW_ESTIMATE_PX,
    gap,
    getItemKey: getKey,
    getScrollElement: () => scroller,
    // jsdom and the first paint have no scroller yet; the real rect takes over on first observe.
    initialRect: { height: 800, width: 300 },
    overscan: OVERSCAN_ROWS,
    scrollMargin
  })

  const items = virtualizer.getVirtualItems()
  const first = items[0]
  const last = items[items.length - 1]
  const paddingTop = first ? first.start - scrollMargin : 0
  const paddingBottom = last ? Math.max(0, virtualizer.getTotalSize() - (last.end - scrollMargin)) : 0

  return (
    <div
      data-slot="windowed-rows"
      ref={listRef}
      style={{ display: 'flex', flexDirection: 'column', gap: 'inherit', paddingBottom, paddingTop }}
    >
      {items.map(item => (
        <div data-index={item.index} key={item.key} ref={virtualizer.measureElement}>
          {renderRow(item.index)}
        </div>
      ))}
    </div>
  )
}
