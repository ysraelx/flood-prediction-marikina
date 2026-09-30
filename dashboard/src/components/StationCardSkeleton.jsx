// Shown in place of StationCard while data hasn't loaded yet, or when the
// API is unreachable — keeps the layout stable instead of leaving blank
// gaps that read as broken.
export default function StationCardSkeleton({ name }) {
  return (
    <div className="rounded-xl bg-card border border-river/10 p-4 opacity-60">
      <p className="text-sm text-river/40 mb-1">{name}</p>
      <div className="h-7 w-20 rounded bg-river/5 mb-3 animate-pulse" />
      <div className="h-1.5 rounded-full bg-river/5 mb-2" />
      <div className="h-4 w-14 rounded bg-river/5 animate-pulse" />
    </div>
  )
}
