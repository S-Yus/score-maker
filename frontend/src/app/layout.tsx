import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Drum Score Maker — Studio Transcription & Engraving",
  description:
    "Upload band audio (MP3, WAV, FLAC), isolate drums, transcribe grooves, and export engraved drum sheet music, MIDI, and MusicXML.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-50 text-slate-900 antialiased">
        {children}
      </body>
    </html>
  );
}
