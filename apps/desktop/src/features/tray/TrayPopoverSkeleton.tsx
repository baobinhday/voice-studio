import { Skeleton } from "@heroui/react";

export function TrayPopoverSkeleton() {
  return (
    <div
      aria-busy="true"
      className="flex h-screen w-full flex-col overflow-hidden rounded-xl border border-black/10 bg-background text-foreground select-none dark:border-white/12"
    >
      {/* Header */}
      <header className="flex shrink-0 items-center justify-between gap-2 border-b border-separator bg-surface px-3 py-2.5">
        <div className="flex min-w-0 items-center gap-2">
          <Skeleton className="h-2.5 w-2.5 shrink-0 rounded-full" />
          <div className="space-y-1">
            <Skeleton className="h-3 w-32 rounded" />
            <Skeleton className="h-2.5 w-16 rounded" />
          </div>
        </div>
        <Skeleton className="h-7 w-7 shrink-0 rounded-md" />
      </header>

      {/* Body */}
      <main className="min-h-0 flex-1 space-y-2 overflow-hidden px-2.5 py-2.5">
        {/* 1. Resources */}
        <section className="space-y-2 rounded-lg border border-separator bg-surface p-2.5">
          <div className="flex items-center justify-between">
            <Skeleton className="h-3 w-20 rounded" />
            <Skeleton className="h-4 w-10 rounded-full" />
          </div>
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <Skeleton className="h-2.5 w-8 rounded" />
              <Skeleton className="h-2.5 w-8 rounded" />
            </div>
            <Skeleton className="h-1.5 w-full rounded-full" />
          </div>
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <Skeleton className="h-2.5 w-12 rounded" />
              <Skeleton className="h-2.5 w-24 rounded" />
            </div>
            <Skeleton className="h-1.5 w-full rounded-full" />
          </div>
          <div className="flex items-center justify-between border-t border-separator pt-1.5">
            <Skeleton className="h-2.5 w-24 rounded" />
            <Skeleton className="h-2.5 w-14 rounded" />
          </div>
        </section>

        {/* 2. Loaded Models */}
        <section className="space-y-2 rounded-lg border border-separator bg-surface p-2.5">
          <Skeleton className="h-3 w-24 rounded" />
          <div className="space-y-1.5 rounded-md border border-separator bg-surface-secondary px-2 py-1.5">
            <Skeleton className="h-3 w-2/3 rounded" />
            <Skeleton className="h-2.5 w-1/3 rounded" />
          </div>
        </section>

        {/* 3. Stats */}
        <section className="space-y-2 rounded-lg border border-separator bg-surface p-2.5">
          <Skeleton className="h-3 w-24 rounded" />
          <div className="grid grid-cols-3 gap-1.5">
            {[0, 1, 2].map((i) => (
              <div
                key={i}
                className="flex flex-col items-center gap-1 rounded-md bg-surface-secondary px-2 py-1.5"
              >
                <Skeleton className="h-4 w-8 rounded" />
                <Skeleton className="h-2.5 w-10 rounded" />
              </div>
            ))}
          </div>
        </section>

        {/* 4. Storage */}
        <section className="space-y-2 rounded-lg border border-separator bg-surface p-2.5">
          <div className="flex items-center justify-between">
            <Skeleton className="h-3 w-20 rounded" />
            <Skeleton className="h-4 w-12 rounded" />
          </div>
          <div className="grid grid-cols-3 gap-1.5">
            {[0, 1, 2].map((i) => (
              <div
                key={i}
                className="space-y-1 rounded-md bg-surface-secondary px-2 py-1"
              >
                <Skeleton className="h-2.5 w-10 rounded" />
                <Skeleton className="h-3.5 w-12 rounded" />
              </div>
            ))}
          </div>
        </section>

        {/* 5. Quick Controls & Endpoints */}
        <section className="space-y-2 rounded-lg border border-separator bg-surface p-2.5">
          <div className="flex items-center justify-between gap-2">
            <div className="space-y-1">
              <Skeleton className="h-3 w-24 rounded" />
              <Skeleton className="h-2.5 w-16 rounded" />
            </div>
            <Skeleton className="h-6 w-14 rounded-md" />
          </div>
          <div className="space-y-1 border-t border-separator pt-2">
            <Skeleton className="h-6 w-full rounded-md" />
            <Skeleton className="h-6 w-full rounded-md" />
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="flex shrink-0 items-center justify-between gap-2 border-t border-separator bg-surface px-2.5 py-2">
        <Skeleton className="h-8 flex-1 rounded-md" />
        <Skeleton className="h-8 w-16 rounded-md" />
      </footer>
    </div>
  );
}

export default TrayPopoverSkeleton;
