"use client";

import { useEffect, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  FileText,
  ZoomIn,
  ZoomOut,
} from "lucide-react";

interface PdfPreviewProps {
  pdfUrl: string;
  filename?: string;
}

interface PdfDocHandle {
  numPages: number;
  getPage: (pageNum: number) => Promise<{
    getViewport: (opts: { scale: number }) => { width: number; height: number };
    render: (opts: {
      canvasContext: CanvasRenderingContext2D;
      viewport: { width: number; height: number };
    }) => { promise: Promise<void>; cancel?: () => void };
  }>;
  destroy?: () => Promise<void>;
}

const MIN_ZOOM = 0.5;
const MAX_ZOOM = 2.25;
const ZOOM_STEP = 0.25;

export function PdfPreview({ pdfUrl, filename }: PdfPreviewProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [pdfDoc, setPdfDoc] = useState<PdfDocHandle | null>(null);
  const [numPages, setNumPages] = useState<number>(1);
  const [currentPage, setCurrentPage] = useState<number>(1);
  const [zoom, setZoom] = useState<number>(1.0);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [useIframeFallback, setUseIframeFallback] = useState<boolean>(false);

  useEffect(() => {
    let cancelled = false;
    let activeDoc: PdfDocHandle | null = null;

    async function loadDocument() {
      setIsLoading(true);
      setUseIframeFallback(false);
      setCurrentPage(1);

      try {
        const pdfjs = await import("pdfjs-dist");
        pdfjs.GlobalWorkerOptions.workerSrc = "/pdf.worker.min.mjs";

        const loadingTask = pdfjs.getDocument({
          url: pdfUrl,
        });
        const doc = (await loadingTask.promise) as unknown as PdfDocHandle;
        if (cancelled) {
          await doc.destroy?.();
          return;
        }
        activeDoc = doc;
        setPdfDoc(doc);
        setNumPages(doc.numPages || 1);
      } catch {
        if (!cancelled) {
          setUseIframeFallback(true);
          setPdfDoc(null);
        }
      } finally {
        if (!cancelled) {
          setIsLoading(false);
        }
      }
    }

    void loadDocument();

    return () => {
      cancelled = true;
      void activeDoc?.destroy?.();
    };
  }, [pdfUrl]);

  useEffect(() => {
    if (!pdfDoc || useIframeFallback) return;
    let cancelled = false;
    let activeRenderTask: { promise: Promise<void>; cancel?: () => void } | null =
      null;

    async function renderPage() {
      const canvas = canvasRef.current;
      if (!canvas || !pdfDoc) return;

      try {
        const page = await pdfDoc.getPage(currentPage);
        if (cancelled) return;

        const dpr =
          typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1;
        const viewport = page.getViewport({ scale: zoom * dpr });
        const displayViewport = page.getViewport({ scale: zoom });

        const context = canvas.getContext("2d");
        if (!context) {
          setUseIframeFallback(true);
          return;
        }

        canvas.width = Math.floor(viewport.width);
        canvas.height = Math.floor(viewport.height);
        canvas.style.width = `${Math.floor(displayViewport.width)}px`;
        canvas.style.height = `${Math.floor(displayViewport.height)}px`;

        activeRenderTask = page.render({
          canvasContext: context,
          viewport,
        });
        await activeRenderTask.promise;
      } catch {
        if (!cancelled) {
          setUseIframeFallback(true);
        }
      }
    }

    void renderPage();

    return () => {
      cancelled = true;
      activeRenderTask?.cancel?.();
    };
  }, [pdfDoc, currentPage, zoom, useIframeFallback]);

  const handlePrevPage = () => setCurrentPage((p) => Math.max(1, p - 1));
  const handleNextPage = () =>
    setCurrentPage((p) => Math.min(numPages, p + 1));
  const handleZoomOut = () =>
    setZoom((z) => Math.max(MIN_ZOOM, Number((z - ZOOM_STEP).toFixed(2))));
  const handleZoomIn = () =>
    setZoom((z) => Math.min(MAX_ZOOM, Number((z + ZOOM_STEP).toFixed(2))));

  return (
    <section
      data-testid="pdf-preview-container"
      aria-label="Drum score PDF preview"
      className="flex flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xs"
    >
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-slate-50/80 px-4 py-3">
        <div className="flex items-center gap-2">
          <FileText className="h-4 w-4 text-slate-500" />
          <span className="text-sm font-semibold text-slate-800">
            Score Preview
          </span>
          {filename ? (
            <span className="hidden text-xs text-slate-500 sm:inline">
              · {filename}
            </span>
          ) : null}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Page navigation */}
          <div className="flex items-center rounded-lg border border-slate-200 bg-white p-0.5 shadow-2xs">
            <button
              type="button"
              onClick={handlePrevPage}
              disabled={useIframeFallback || currentPage <= 1}
              data-testid="pdf-prev-page"
              aria-label="Previous page"
              className="rounded-md p-1.5 text-slate-600 transition hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
            <span
              data-testid="pdf-page-indicator"
              className="min-w-[4.5rem] px-2 text-center font-mono text-xs font-medium tabular-nums text-slate-700"
            >
              {currentPage} / {numPages}
            </span>
            <button
              type="button"
              onClick={handleNextPage}
              disabled={useIframeFallback || currentPage >= numPages}
              data-testid="pdf-next-page"
              aria-label="Next page"
              className="rounded-md p-1.5 text-slate-600 transition hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <ChevronRight className="h-4 w-4" />
            </button>
          </div>

          {/* Zoom controls */}
          <div className="flex items-center rounded-lg border border-slate-200 bg-white p-0.5 shadow-2xs">
            <button
              type="button"
              onClick={handleZoomOut}
              disabled={useIframeFallback || zoom <= MIN_ZOOM}
              data-testid="pdf-zoom-out"
              aria-label="Zoom out"
              className="rounded-md p-1.5 text-slate-600 transition hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <ZoomOut className="h-4 w-4" />
            </button>
            <span
              data-testid="pdf-zoom-level"
              className="min-w-[3.25rem] px-1.5 text-center font-mono text-xs font-medium tabular-nums text-slate-700"
            >
              {Math.round(zoom * 100)}%
            </span>
            <button
              type="button"
              onClick={handleZoomIn}
              disabled={useIframeFallback || zoom >= MAX_ZOOM}
              data-testid="pdf-zoom-in"
              aria-label="Zoom in"
              className="rounded-md p-1.5 text-slate-600 transition hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <ZoomIn className="h-4 w-4" />
            </button>
          </div>

          <a
            href={pdfUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-100"
          >
            <ExternalLink className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Open</span>
          </a>
        </div>
      </div>

      {/* Canvas / Fallback Viewer */}
      <div className="relative flex min-h-[420px] items-start justify-center overflow-auto bg-slate-100/80 p-4 sm:min-h-[560px] sm:p-6">
        {isLoading ? (
          <div className="flex h-64 items-center justify-center text-sm text-slate-500">
            Loading drum score PDF...
          </div>
        ) : useIframeFallback ? (
          <iframe
            src={pdfUrl}
            title="Drum Score PDF Preview"
            data-testid="pdf-iframe-fallback"
            className="h-[520px] w-full rounded-lg border border-slate-200 bg-white"
          />
        ) : (
          <div className="rounded-lg border border-slate-200 bg-white p-2 shadow-sm">
            <canvas
              ref={canvasRef}
              data-testid="pdf-canvas"
              className="block max-w-full"
            />
          </div>
        )}
      </div>
    </section>
  );
}
